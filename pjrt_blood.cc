// C ABI for Blood's extern service. The host owns the model and experiment.
// All objects are scoped to one client. A stale ID never becomes a pointer.
#include "pjrt_core.h"

#include <atomic>
#include <limits>
#include <set>
#include <string_view>

namespace {
using Id = uint64_t;
thread_local char reason[2048];
std::atomic<Id> next_id{1};

enum class Platform { Cpu, Cuda };

struct Session {
  Runtime runtime;
  std::map<Id, Program> programs;
  std::map<Id, Buffer> buffers;

  Session(std::string path, Platform target) : runtime(path) {
    if (target == Platform::Cpu) {
      if (runtime.platform != "cpu")
        throw std::invalid_argument("expected CPU PJRT, got " + runtime.platform);
      return;
    }
    if (runtime.platform != "cuda" && runtime.platform != "gpu")
      throw std::invalid_argument("expected CUDA PJRT, got " + runtime.platform);
    PJRT_Client_AddressableDevices_Args devices{};
    devices.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    devices.client = runtime.client.get();
    check(runtime.api, runtime.api->PJRT_Client_AddressableDevices(&devices));
    if (devices.num_addressable_devices != 1)
      throw std::invalid_argument(
          "select one GPU with CUDA_VISIBLE_DEVICES before launching");
  }

  Id save(Buffer buffer) {
    const Id id = next_id++;
    buffers.emplace(id, std::move(buffer));
    return id;
  }

  Buffer& get(Id id) {
    auto it = buffers.find(id);
    if (it == buffers.end()) throw std::invalid_argument("unknown PJRT buffer");
    return it->second;
  }
};

// The non-shareable Blood service binds a session to its calling thread.
thread_local std::map<Id, Session> sessions;

template <class Fn>
Id checked(Fn fn) noexcept {
  try {
    return fn();
  } catch (const std::exception& e) {
    std::snprintf(reason, sizeof(reason), "%s", e.what());
  } catch (...) {
    std::snprintf(reason, sizeof(reason), "unknown PJRT error");
  }
  return 0;
}

std::vector<int64_t> shape(const uint64_t* dims, size_t rank,
                           size_t elements = 0) {
  std::vector<int64_t> sizes;
  size_t size = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (!dims[i] || dims[i] > std::numeric_limits<int64_t>::max() / size)
      throw std::invalid_argument("invalid PJRT shape");
    size *= dims[i];
    sizes.push_back(dims[i]);
  }
  if (elements && size != elements)
    throw std::invalid_argument("wrong host buffer length");
  return sizes;
}

PJRT_Buffer_Type type(std::string_view name) {
  if (name == "f32") return PJRT_Buffer_Type_F32;
  if (name == "i32") return PJRT_Buffer_Type_S32;
  if (name == "bf16") return PJRT_Buffer_Type_BF16;
  if (name == "i64") return PJRT_Buffer_Type_S64;
  if (name == "ui32") return PJRT_Buffer_Type_U32;
  if (name == "ui8") return PJRT_Buffer_Type_U8;
  if (name == "i1") return PJRT_Buffer_Type_PRED;
  if (name == "f8E4M3FN") return PJRT_Buffer_Type_F8E4M3FN;
  if (name == "f8E8M0FNU") return PJRT_Buffer_Type_F8E8M0FNU;
  throw std::invalid_argument("unknown Blood port dtype");
}

// CompileOptionsProto field 7 maps flag names to OptionOverrideProto. The
// only payloads here are one-byte varints with short, fixed ASCII keys.
enum class Override : char { Boolean = 0x10, Integer = 0x18 };

void set_option(std::string& options, std::string_view key, Override type,
                char value) {
  if (key.size() + 6 >= 128 || value < 0)
    throw std::invalid_argument("invalid short PJRT option");
  options.push_back(0x3a);
  options.push_back(static_cast<char>(key.size() + 6));
  options.push_back(0x0a);
  options.push_back(static_cast<char>(key.size()));
  options.append(key);
  options.append("\x12\x02", 2);
  options.push_back(static_cast<char>(type));
  options.push_back(value);
}

std::string strict_options(const std::string& platform) {
  // Single replica, one partition, SPMD.
  std::string options = "\x1a\x06\x20\x01\x28\x01\x30\x01";
  set_option(options, "xla_allow_excess_precision", Override::Boolean, 0);
  // Recompilation on resume must keep the order of repeated expert updates.
  if (platform != "cpu") {
    set_option(options, "xla_gpu_deterministic_ops", Override::Boolean, 1);
    set_option(options, "xla_gpu_autotune_level", Override::Integer, 0);
  }
  return options;
}
}  // namespace

// Symbol names include the ABI version. All fallible calls return zero on
// failure. The diagnostic is valid until the next failure on this thread.
extern "C" const char* ep1_error() noexcept { return reason; }

static Id open_session(const char* path, size_t len, Platform target) noexcept {
  return checked([&] {
    if (!len) throw std::invalid_argument("missing PJRT library path");
    const Id id = next_id++;
    sessions.try_emplace(id, std::string(path, len), target);
    return id;
  });
}

extern "C" Id ep1_open(const char* path, size_t len) noexcept {
  return open_session(path, len, Platform::Cpu);
}

extern "C" Id ep1_open_cuda(const char* path, size_t len) noexcept {
  return open_session(path, len, Platform::Cuda);
}

extern "C" void ep1_close(Id session) noexcept { sessions.erase(session); }

extern "C" Id ep1_compile(Id session, const char* ir, size_t length,
                           size_t outputs) noexcept {
  return checked([&] {
    if (!length) throw std::invalid_argument("empty MLIR program");
    auto& s = sessions.at(session);
    auto program = s.runtime.compile(std::string(ir, length), strict_options(s.runtime.platform));
    if (program.outputs != outputs)
      throw std::invalid_argument("wrong number of PJRT results");
    const Id id = next_id++;
    s.programs.emplace(id, std::move(program));
    return id;
  });
}

extern "C" Id ep1_put(Id session, const char* dtype, size_t len,
                       const uint64_t* dims, size_t rank,
                       const void* data, size_t elements) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    auto kind = type({dtype, len});
    if (!elements || (kind != PJRT_Buffer_Type_F32 && kind != PJRT_Buffer_Type_S32))
      throw std::invalid_argument("expected a nonempty f32 or i32 array");
    return s.save(s.runtime.put(data, kind, shape(dims, rank, elements)));
  });
}

extern "C" Id ep1_read(Id session, Id buffer, const char* dtype, size_t len,
                        const uint64_t* dims, size_t rank, void* data,
                        size_t elements) noexcept {
  return checked([&] {
    auto kind = type({dtype, len});
    if (!elements || (kind != PJRT_Buffer_Type_F32 && kind != PJRT_Buffer_Type_S32))
      throw std::invalid_argument("expected a nonempty f32 or i32 array");
    sessions.at(session).get(buffer).read(data, elements * 4, kind,
                                          shape(dims, rank, elements));
    return 1;
  });
}

extern "C" Id ep1_validate(Id session, Id buffer, const char* dtype, size_t len,
                            const uint64_t* dims, size_t rank) noexcept {
  return checked([&] {
    sessions.at(session).get(buffer).validate(type({dtype, len}), shape(dims, rank));
    return 1;
  });
}

extern "C" Id ep1_run(Id session, Id program, const Id* ids, size_t count,
                       Id* out, size_t outputs) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    auto& fn = s.programs.at(program);
    if (outputs != fn.outputs) throw std::invalid_argument("wrong result count");
    std::vector<Buffer> inputs;
    inputs.reserve(count);
    for (size_t i = 0; i < count; ++i) inputs.push_back(s.get(ids[i]));
    auto results = fn.run(inputs);
    for (size_t i = 0; i < outputs; ++i) out[i] = s.save(std::move(results[i]));
    return 1;
  });
}

extern "C" Id ep1_retain(Id session, const Id* ids, size_t count) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    std::set<Id> keep;
    for (size_t i = 0; i < count; ++i) {
      s.get(ids[i]).require_live();
      keep.insert(ids[i]);
    }
    auto& table = s.buffers;
    for (auto it = table.begin(); it != table.end();) {
      if (keep.count(it->first))
        ++it;
      else
        it = table.erase(it);
    }
    return 1;
  });
}
