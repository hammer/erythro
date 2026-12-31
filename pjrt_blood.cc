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
  std::map<Id, Array> buffers;

  Session(std::string path, Platform target, size_t partitions)
      : runtime(path, partitions, target == Platform::Cpu) {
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
    if (devices.num_addressable_devices != partitions)
      throw std::invalid_argument(
          "select exactly as many visible GPUs as training partitions with CUDA_VISIBLE_DEVICES");
  }

  Id save(Array buffer) {
    const Id id = next_id++;
    buffers.emplace(id, std::move(buffer));
    return id;
  }

  Array& get(Id id) {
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

}  // namespace

// Symbol names include the ABI version. All fallible calls return zero on
// failure. The diagnostic is valid until the next failure on this thread.
extern "C" const char* ep2_error() noexcept { return reason; }

static Id open_session(const char* path, size_t len, Platform target, size_t count) noexcept {
  return checked([&] {
    if (!len) throw std::invalid_argument("missing PJRT library path");
    const Id id = next_id++;
    sessions.try_emplace(id, std::string(path, len), target, count);
    return id;
  });
}

extern "C" Id ep2_open(const char* path, size_t len, size_t count) noexcept {
  return open_session(path, len, Platform::Cpu, count);
}

extern "C" Id ep2_open_cuda(const char* path, size_t len, size_t count) noexcept {
  return open_session(path, len, Platform::Cuda, count);
}

extern "C" void ep2_close(Id session) noexcept { sessions.erase(session); }

extern "C" Id ep2_compile(Id session, const char* ir, size_t length, size_t mesh,
                           const int64_t* inputs, size_t nin,
                           const int64_t* outputs, size_t nout) noexcept {
  return checked([&] {
    if (!length) throw std::invalid_argument("empty MLIR program");
    auto& s = sessions.at(session);
    auto program = s.runtime.compile(std::string(ir, length), mesh,
        {inputs, inputs + nin}, {outputs, outputs + nout});
    const Id id = next_id++;
    s.programs.emplace(id, std::move(program));
    return id;
  });
}

extern "C" Id ep2_put(Id session, int64_t axis, const char* dtype, size_t len,
                       const uint64_t* dims, size_t rank,
                       const void* data, size_t elements) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    auto kind = type({dtype, len});
    if (!elements || (kind != PJRT_Buffer_Type_F32 && kind != PJRT_Buffer_Type_S32))
      throw std::invalid_argument("expected a nonempty f32 or i32 array");
    return s.save(s.runtime.put(data, kind, shape(dims, rank, elements), 4, axis));
  });
}

extern "C" Id ep2_read(Id session, Id buffer, const char* dtype, size_t len,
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

extern "C" Id ep2_validate(Id session, Id buffer, const char* dtype, size_t len,
                            const uint64_t* dims, size_t rank) noexcept {
  return checked([&] {
    sessions.at(session).get(buffer).validate(type({dtype, len}), shape(dims, rank));
    return 1;
  });
}

extern "C" Id ep2_run(Id session, Id program, const Id* ids, size_t count,
                       Id* out, size_t outputs) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    auto& fn = s.programs.at(program);
    if (outputs != fn.output_axes.size()) throw std::invalid_argument("wrong result count");
    std::vector<Array> inputs;
    inputs.reserve(count);
    for (size_t i = 0; i < count; ++i) inputs.push_back(s.get(ids[i]));
    auto results = fn.run(inputs);
    for (size_t i = 0; i < outputs; ++i) out[i] = s.save(std::move(results[i]));
    return 1;
  });
}

extern "C" Id ep2_retain(Id session, const Id* ids, size_t count) noexcept {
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
