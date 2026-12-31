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

enum class Platform { Cpu, Cuda, Rocm, Tpu };

struct Session {
  Runtime runtime;
  std::unique_ptr<Staging> staging;
  std::map<Id, Program> programs;
  std::map<Id, Array> buffers;
  std::map<Id, Pending> launches;

  Session(std::string path, Platform target, size_t partitions)
      : runtime(path, partitions, target == Platform::Cpu) {
    if (const char* mode = std::getenv("ERYTHRO_PJRT_TRANSFER"); mode && *mode) {
      if (std::string_view(mode) == "pinned")
        staging = std::make_unique<Staging>(runtime.api, runtime.client);
      else if (std::string_view(mode) != "copy")
        throw std::invalid_argument("ERYTHRO_PJRT_TRANSFER must be pinned or copy");
    }
    if (target == Platform::Cpu) {
      if (runtime.platform != "cpu")
        throw std::invalid_argument("expected CPU PJRT, got " + runtime.platform);
      return;
    }
    const std::string backend = target == Platform::Cuda ? "cuda" :
                                target == Platform::Rocm ? "rocm" : "tpu";
    if (runtime.platform != backend && !(target == Platform::Cuda && runtime.platform == "gpu"))
      throw std::invalid_argument("expected " + backend + " PJRT, got " + runtime.platform);
    PJRT_Client_AddressableDevices_Args devices{};
    devices.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE;
    devices.client = runtime.client.get();
    check(runtime.api, runtime.api->PJRT_Client_AddressableDevices(&devices));
    if (devices.num_addressable_devices != partitions)
      throw std::invalid_argument(
          "select exactly as many visible devices as training partitions");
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

extern "C" Id ep2_open_rocm(const char* path, size_t len, size_t count) noexcept {
  return open_session(path, len, Platform::Rocm, count);
}

extern "C" Id ep2_open_tpu(const char* path, size_t len, size_t count) noexcept {
  return open_session(path, len, Platform::Tpu, count);
}

extern "C" Id ep2_register(Id session, const char* library, size_t len, const char* symbol,
                           size_t symbol_len, const char* target, size_t target_len) noexcept {
  return checked([&] {
    sessions.at(session).runtime.register_ffi(
        {library, len}, {symbol, symbol_len}, {target, target_len});
    return 1;
  });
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
    return s.save(s.runtime.put(data, kind, shape(dims, rank, elements), 4, axis, rank ? s.staging.get() : nullptr));
  });
}

extern "C" Id ep2_read(Id session, Id buffer, const char* dtype, size_t len,
                        const uint64_t* dims, size_t rank, void* data,
                        size_t elements) noexcept {
  return checked([&] {
    auto kind = type({dtype, len});
    if (!elements || (kind != PJRT_Buffer_Type_F32 && kind != PJRT_Buffer_Type_S32))
      throw std::invalid_argument("expected a nonempty f32 or i32 array");
    auto& s = sessions.at(session);
    auto dims_checked = shape(dims, rank, elements);
    auto& array = s.get(buffer);
    // Replicated arrays include the full FP32 checkpoint state.
    void* dst = s.staging && rank && array.axis == -1 ? s.staging->reserve(elements * 4) : data;
    array.read(dst, elements * 4, kind, dims_checked);
    if (dst != data) std::memcpy(data, dst, elements * 4);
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

extern "C" Id ep2_submit(Id session, Id program, const Id* ids, size_t count) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    std::vector<Array> inputs;
    inputs.reserve(count);
    for (size_t i = 0; i < count; ++i) inputs.push_back(s.get(ids[i]));
    const Id event = next_id++;
    s.launches.emplace(event, s.programs.at(program).submit(inputs));
    return event;
  });
}

extern "C" Id ep2_wait(Id session, Id event, Id* out, size_t outputs) noexcept {
  return checked([&] {
    auto& s = sessions.at(session);
    auto pending = s.launches.extract(event);
    if (pending.empty()) throw std::invalid_argument("unknown or consumed PJRT launch");
    if (outputs != pending.mapped().arrays.size()) throw std::invalid_argument("wrong result count");
    auto results = std::move(pending.mapped()).finish();
    for (size_t i = 0; i < outputs; ++i) out[i] = s.save(std::move(results[i]));
    return 1;
  });
}

extern "C" Id ep2_peaks(Id session, Id* bytes, size_t count) noexcept {
  return checked([&] {
    const auto& rt = sessions.at(session).runtime;
    if (rt.devices.size() != count || !rt.api->PJRT_Device_MemoryStats)
      throw std::invalid_argument("expected memory statistics for each addressable device");
    for (size_t i = 0; i < count; ++i) {
      auto a = ERYTHRO_PJRT_INIT(PJRT_Device_MemoryStats_Args);
      a.device = rt.devices[i];
      check(rt.api, rt.api->PJRT_Device_MemoryStats(&a));
      if (!a.peak_bytes_in_use_is_set || a.peak_bytes_in_use < 0)
        throw std::runtime_error("plugin does not report peak_bytes_in_use");
      bytes[i] = a.peak_bytes_in_use;
    }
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
