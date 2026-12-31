// Single-host PJRT C API for Erythro's native and Python entry points.
#pragma once

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "pjrt_c_api.h"
#include "pjrt_options.h"

struct PortTypeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using Api = const PJRT_Api*;
using Client = std::shared_ptr<PJRT_Client>;

#include "pjrt_args.h"

inline std::string message(Api api, PJRT_Error* error) {
  ARGS(m, Error_Message);
  m.error = error;
  api->PJRT_Error_Message(&m);
  std::string reason(m.message, m.message_size);
  ARGS(d, Error_Destroy);
  d.error = error;
  api->PJRT_Error_Destroy(&d);
  return reason;
}

inline void check(Api api, PJRT_Error* error) {
  if (error) throw std::runtime_error(message(api, error));
}

// A client outlives all the buffers and programs it owns. Destruction can
// happen during exception unwinding, so report cleanup failures to stderr.
#define OWNER(kind, field)                                                   \
  inline auto own(Api api, PJRT_##kind* value) {                             \
    return std::shared_ptr<PJRT_##kind>(value, [api](auto* ptr) {           \
      ARGS(d, kind##_Destroy);                                              \
      d.field = ptr;                                                        \
      if (auto* e = api->PJRT_##kind##_Destroy(&d))                         \
        std::fprintf(stderr, "PJRT " #kind ": %s\n", message(api, e).c_str()); \
    });                                                                     \
  }
OWNER(Client, client)
OWNER(LoadedExecutable, executable)
OWNER(Executable, executable)
OWNER(Buffer, buffer)
OWNER(Event, event)

inline void wait(Api api, PJRT_Event* event) {
  if (!event) return;
  auto handle = own(api, event);
  ARGS(a, Event_Await);
  a.event = handle.get();
  check(api, api->PJRT_Event_Await(&a));
}

struct Buffer {
  Api api;
  Client client;
  std::shared_ptr<PJRT_Buffer> handle;

  void require_live() const {
    ARGS(test, Buffer_IsDeleted);
    test.buffer = handle.get();
    check(api, api->PJRT_Buffer_IsDeleted(&test));
    if (test.is_deleted) throw std::invalid_argument("PJRT buffer has been donated");
  }

  void read(void* dst, size_t dst_bytes, PJRT_Buffer_Type type,
            const std::vector<int64_t>& dims) const {
    validate(type, dims);
    std::vector<int64_t> order(dims.size());
    std::iota(order.rbegin(), order.rend(), 0);
    PJRT_Buffer_MemoryLayout layout{};
    layout.struct_size = PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
    layout.type = PJRT_Buffer_MemoryLayout_Type_Tiled;
    layout.tiled.struct_size = PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
    layout.tiled.minor_to_major = order.data();
    layout.tiled.minor_to_major_size = order.size();
    ARGS(a, Buffer_ToHostBuffer);
    a.host_layout = &layout;
    a.src = handle.get();
    a.dst = dst;
    a.dst_size = dst_bytes;
    check(api, api->PJRT_Buffer_ToHostBuffer(&a));
    wait(api, a.event);
  }

  void validate(int type, const std::vector<int64_t>& shape) const {
    require_live();
    ARGS(t, Buffer_ElementType);
    t.buffer = handle.get();
    check(api, api->PJRT_Buffer_ElementType(&t));
    ARGS(d, Buffer_Dimensions);
    d.buffer = handle.get();
    check(api, api->PJRT_Buffer_Dimensions(&d));
    if (t.type != type || shape.size() != d.num_dims ||
        !std::equal(shape.begin(), shape.end(), d.dims))
      throw PortTypeError("PJRT buffer disagrees with the Blood port");
  }
};

// A logical port is replicated (axis -1) or split evenly on a single axis.
// The local pieces are contiguous even for [microbatch, batch, length].
struct Split {
  std::vector<int64_t> shape;
  size_t rows = 1;
  size_t chunk = 0;

  Split(const std::vector<int64_t>& global, int64_t axis, size_t count)
      : shape(global) {
    if (axis == -1) return;
    if (axis < 0 || size_t(axis) >= shape.size() || !count ||
        shape[axis] <= 0 || shape[axis] % count)
      throw std::invalid_argument("PJRT split must evenly divide the selected dimension");
    shape[axis] /= count;
    for (int64_t i = 0; i < axis; ++i) rows *= shape[i];
    chunk = 1;
    for (size_t i = axis; i < shape.size(); ++i) chunk *= shape[i];
  }
};

struct Array {
  std::vector<Buffer> shards;
  int64_t axis;

  void require_live() const {
    for (const auto& shard : shards) shard.require_live();
  }

  void validate(int type, const std::vector<int64_t>& dims) const {
    Split local(dims, axis, shards.size());
    for (const auto& shard : shards) shard.validate(type, local.shape);
  }

  void read(void* dst, size_t bytes, PJRT_Buffer_Type type,
            const std::vector<int64_t>& dims) const {
    if (axis == -1) {
      shards.front().read(dst, bytes, type, dims);
      return;
    }
    Split local(dims, axis, shards.size());
    const size_t n = shards.size();
    if (!local.rows || bytes % n || (bytes / n) % local.rows)
      throw std::invalid_argument("invalid PJRT read size");
    const size_t width = bytes / n / local.rows;
    std::vector<char> part(bytes / n);
    for (size_t i = 0; i < n; ++i) {
      shards[i].read(part.data(), part.size(), type, local.shape);
      for (size_t row = 0; row < local.rows; ++row)
        std::memcpy(static_cast<char*>(dst) + (row * n + i) * width,
                    part.data() + row * width, width);
    }
  }
};

// Own all outputs and completion events until the host consumes the launch.
// Destroying a pending launch releases the handles even on an early error.
struct Pending {
  Api api;
  std::vector<Array> arrays;
  std::vector<std::shared_ptr<PJRT_Event>> events;

  std::vector<Array> finish() && {
    for (const auto& event : events) {
      ARGS(done, Event_Await);
      done.event = event.get();
      check(api, api->PJRT_Event_Await(&done));
    }
    return std::move(arrays);
  }
};

struct Program {
  Api api;
  Client client;
  std::shared_ptr<PJRT_LoadedExecutable> handle;
  size_t partitions;
  std::vector<int64_t> input_axes, output_axes;

  std::vector<Array> run(const std::vector<Array>& inputs) const {
    return submit(inputs).finish();
  }

  Pending submit(const std::vector<Array>& inputs) const {
    if (inputs.size() != input_axes.size())
      throw std::invalid_argument("wrong PJRT argument count");
    const size_t outputs = output_axes.size();
    std::vector<PJRT_Buffer*> args(partitions * inputs.size());
    std::vector<PJRT_Buffer*> raw(partitions * outputs);
    std::vector<PJRT_Buffer**> argv(partitions), results(partitions);
    std::vector<PJRT_Event*> completed(partitions);
    std::vector<int64_t> shared;
    for (size_t i = 0; i < inputs.size(); ++i) {
      const auto& item = inputs[i];
      if (item.axis != input_axes[i] || item.shards.size() < partitions ||
          (item.axis >= 0 && item.shards.size() != partitions))
        throw std::invalid_argument("PJRT argument has the wrong sharding");
      // A one-device scorer may read the first replica of the training state.
      // Donating that buffer would invalidate only part of the logical array.
      if (item.shards.size() != partitions) shared.push_back(i);
      for (size_t d = 0; d < partitions; ++d) {
        auto& shard = item.shards[d];
        if (shard.client != client) throw std::invalid_argument("foreign PJRT buffer");
        shard.require_live();
        args[d * inputs.size() + i] = shard.handle.get();
      }
      // Repeated logical arguments alias on every device. Protect both uses.
      auto previous = std::find(args.begin(), args.begin() + i, args[i]);
      if (previous != args.begin() + i) {
        shared.push_back(previous - args.begin());
        shared.push_back(i);
      }
    }
    for (size_t d = 0; d < partitions; ++d) {
      argv[d] = inputs.empty() ? nullptr : args.data() + d * inputs.size();
      results[d] = outputs ? raw.data() + d * outputs : nullptr;
    }
    std::sort(shared.begin(), shared.end());
    shared.erase(std::unique(shared.begin(), shared.end()), shared.end());
    PJRT_ExecuteOptions opts{};
    opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    opts.non_donatable_input_indices = shared.data();
    opts.num_non_donatable_input_indices = shared.size();
    ARGS(a, LoadedExecutable_Execute);
    a.executable = handle.get();
    a.options = &opts;
    a.argument_lists = argv.data();
    a.num_devices = partitions;
    a.num_args = inputs.size();
    a.output_lists = results.data();
    a.device_complete_events = completed.data();
    check(api, api->PJRT_LoadedExecutable_Execute(&a));
    // Adopt every returned handle before awaiting any one device. Failed
    // collectives must still free all result buffers and completion events.
    std::vector<Array> arrays;
    for (size_t i = 0; i < outputs; ++i) {
      Array array{{}, output_axes[i]};
      for (size_t d = 0; d < partitions; ++d)
        array.shards.push_back({api, client, own(api, raw[d * outputs + i])});
      arrays.push_back(std::move(array));
    }
    std::vector<std::shared_ptr<PJRT_Event>> events;
    for (auto* event : completed) if (event) events.push_back(own(api, event));
    return {api, std::move(arrays), std::move(events)};
  }
};
// PJRT_Plugin_Initialize is a one-time operation, even when several clients
// open the same library through different paths. Keep the successful dlopen
// reference alive for the process lifetime because XLA may retain threads.
inline Api load_pjrt_api(const std::string& path) {
  if (path.empty() || path.find('\0') != std::string::npos)
    throw std::invalid_argument("invalid PJRT plugin path");
  static std::mutex mutex;
  static std::map<void*, Api> plugins;
  std::unique_ptr<void, decltype(&dlclose)> library(
      dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW), dlclose);
  if (!library) throw std::runtime_error(dlerror());
  std::lock_guard<std::mutex> lock(mutex);
  auto known = plugins.find(library.get());
  if (known != plugins.end()) return known->second;

  using Entry = Api (*)();
  auto entry = reinterpret_cast<Entry>(dlsym(library.get(), "GetPjrtApi"));
  if (!entry) throw std::runtime_error("plugin lacks GetPjrtApi");
  Api api = entry();
  if (!api || api->pjrt_api_version.major_version != PJRT_API_MAJOR ||
      api->pjrt_api_version.minor_version < PJRT_API_MINOR ||
      api->struct_size < PJRT_Api_STRUCT_SIZE)
    throw std::runtime_error("incompatible PJRT C API version");
  ARGS(init, Plugin_Initialize);
  check(api, api->PJRT_Plugin_Initialize(&init));
  plugins.emplace(library.release(), api);
  return api;
}

#include "pjrt_executables.h"
#include "pjrt_ffi.h"
#include "pjrt_staging.h"

struct Runtime {
  Api api;
  Client client;
  std::vector<PJRT_Device*> devices;
  std::vector<int> device_ids;
  std::string platform, cache_dir, target;
  bool custom_handlers = false;

  void register_ffi(const std::string& library, const std::string& symbol, const std::string& name) {
    erythro::register_handler(api, platform, library, symbol, name);
    // Registered native code can change separately from the PJRT installation.
    custom_handlers = true;
  }

  explicit Runtime(const std::string& path, size_t partitions = 1,
                   bool logical_cpu = false) : api(load_pjrt_api(path)) {
    if (!partitions || partitions > 1024)
      throw std::invalid_argument("expected 1..1024 local PJRT partitions");
    ARGS(create, Client_Create);
    PJRT_NamedValue count{};
    if (logical_cpu && partitions > 1) {
      count.struct_size = PJRT_NamedValue_STRUCT_SIZE;
      count.name = "cpu_device_count";
      count.name_size = std::strlen(count.name);
      count.type = PJRT_NamedValue_kInt64;
      count.int64_value = partitions;
      count.value_size = 1;
      create.create_options = &count;
      create.num_options = 1;
    }
    check(api, api->PJRT_Client_Create(&create));
    client = own(api, create.client);
    ARGS(p, Client_PlatformName);
    p.client = client.get();
    check(api, api->PJRT_Client_PlatformName(&p));
    platform.assign(p.platform_name, p.platform_name_size);
    ARGS(d, Client_AddressableDevices);
    d.client = client.get();
    check(api, api->PJRT_Client_AddressableDevices(&d));
    if (d.num_addressable_devices < partitions)
      throw std::invalid_argument("requested " + std::to_string(partitions) +
          " PJRT devices, found " + std::to_string(d.num_addressable_devices));
    for (size_t i = 0; i < partitions; ++i) {
      auto* device = d.addressable_devices[i];
      ARGS(description, Device_GetDescription);
      description.device = device;
      check(api, api->PJRT_Device_GetDescription(&description));
      ARGS(id, DeviceDescription_Id);
      id.device_description = description.device_description;
      check(api, api->PJRT_DeviceDescription_Id(&id));
      devices.push_back(device);
      device_ids.push_back(id.id);
    }
    if (const char* dir = std::getenv("ERYTHRO_PJRT_CACHE_DIR"); dir && *dir) {
      cache_dir = dir;
      target = erythro::cache_target(api, client, path, devices);
    }
  }

  Program compile(std::string code, size_t mesh_size,
                  const std::vector<int64_t>& inputs,
                  const std::vector<int64_t>& outputs, bool strict = true) const {
    for (const auto* ports : {&inputs, &outputs}) {
      for (int64_t dim : *ports)
        if (dim < -1 || (!mesh_size && dim != -1))
          throw std::invalid_argument("invalid PJRT partition axis");
    }
    if (mesh_size && mesh_size != devices.size())
      throw std::invalid_argument("PJRT program mesh does not match client");
    const size_t ndevices = mesh_size ? mesh_size : 1;
    std::vector<int> assignment(device_ids.begin(), device_ids.begin() + ndevices);
    auto options = erythro::compile_options(assignment, mesh_size != 0,
        strict ? erythro::strict_options(platform) : erythro::Overrides{});
    PJRT_Program p{};
    p.struct_size = PJRT_Program_STRUCT_SIZE;
    p.code = code.data();
    p.code_size = code.size();
    p.format = "mlir";
    p.format_size = 4;
    ARGS(a, Client_Compile);
    a.client = client.get();
    a.program = &p;
    a.compile_options = options.data();
    a.compile_options_size = options.size();
    if (code.find("__cudnn$fmha") != code.npos) {
      if (platform != "cuda" && platform != "gpu")
        throw std::invalid_argument("cuDNN FMHA requires the CUDA PJRT plugin");
      if (!strict)
        throw std::invalid_argument("cuDNN FMHA requires deterministic compiler settings");
    }
    auto loaded = erythro::compile_cached(api, client, a, custom_handlers ? "" : cache_dir, target);
    ARGS(d, LoadedExecutable_AddressableDevices);
    d.executable = loaded.get();
    check(api, api->PJRT_LoadedExecutable_AddressableDevices(&d));
    if (d.num_addressable_devices != ndevices ||
        !std::equal(devices.begin(), devices.begin() + ndevices, d.addressable_devices))
      throw std::runtime_error("compiled PJRT device order differs from the assignment");
    // Allocate the result table from the compiled executable. Taking the count
    // from user-supplied port metadata could let PJRT write past the array.
    ARGS(get, LoadedExecutable_GetExecutable);
    get.loaded_executable = loaded.get();
    check(api, api->PJRT_LoadedExecutable_GetExecutable(&get));
    auto executable = own(api, get.executable);
    ARGS(n, Executable_NumOutputs);
    n.executable = executable.get();
    check(api, api->PJRT_Executable_NumOutputs(&n));
    if (outputs.size() != n.num_outputs)
      throw std::invalid_argument("wrong number of PJRT results");
    return {api, client, loaded, ndevices, inputs, outputs};
  }

  // The caller supplies a contiguous, native-endian view of the declared type.
  Array put(const void* data, PJRT_Buffer_Type type, const std::vector<int64_t>& dims,
            size_t itemsize, int64_t axis, Staging* staging = nullptr) const {
    const size_t count = devices.size();
    Split local(dims, axis, count);
    const size_t width = local.chunk * itemsize;
    std::vector<char> copy;
    if (!staging && axis >= 0 && local.rows > 1) copy.resize(width * local.rows);
    size_t bytes = itemsize;
    for (auto dim : local.shape) bytes *= dim;
    auto* pinned = staging ? static_cast<char*>(staging->reserve(bytes)) : nullptr;
    Array result{{}, axis};
    for (size_t d = 0; d < count; ++d) {
      ARGS(a, Client_BufferFromHostBuffer);
      a.client = client.get();
      a.data = data;
      if (axis >= 0) {
        const auto* start = static_cast<const char*>(data) + d * width;
        if (local.rows == 1) {
          a.data = start;
        } else {
          char* target = pinned ? pinned : copy.data();
          for (size_t row = 0; row < local.rows; ++row)
            std::memcpy(target + row * width, start + row * count * width, width);
          a.data = target;
        }
      }
      a.type = type;
      a.dims = local.shape.data();
      a.num_dims = local.shape.size();
      if (pinned && a.data != pinned) {
        std::memcpy(pinned, a.data, bytes);
        a.data = pinned;
      }
      a.host_buffer_semantics = pinned ? PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes
                                       : PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
      a.device = devices[d];
      check(api, api->PJRT_Client_BufferFromHostBuffer(&a));
      result.shards.push_back({api, client, own(api, a.buffer)});
      wait(api, a.done_with_host_buffer);
    }
    return result;
  }
};
#undef OWNER
#undef ARGS
