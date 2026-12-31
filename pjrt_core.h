// Single-device PJRT C API for Erythro's native and Python entry points.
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

struct PortTypeError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

using Api = const PJRT_Api*;
using Client = std::shared_ptr<PJRT_Client>;

#define ARGS(name, type) \
  PJRT_##type##_Args name{}; \
  name.struct_size = PJRT_##type##_Args_STRUCT_SIZE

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

struct Program {
  Api api;
  Client client;
  std::shared_ptr<PJRT_LoadedExecutable> handle;
  size_t outputs;

  std::vector<Buffer> run(const std::vector<Buffer>& inputs) const {
    std::vector<PJRT_Buffer*> args;
    std::vector<int64_t> shared;
    for (const auto& item : inputs) {
      if (item.client != client) throw std::invalid_argument("foreign PJRT buffer");
      item.require_live();
      // A repeated argument cannot be donated to either of its uses.
      auto previous = std::find(args.begin(), args.end(), item.handle.get());
      if (previous != args.end()) {
        shared.push_back(previous - args.begin());
        shared.push_back(args.size());
      }
      args.push_back(item.handle.get());
    }
    std::vector<PJRT_Buffer*> raw(outputs);
    auto* argv = args.data();
    auto* results = raw.data();
    PJRT_Event* completed = nullptr;
    PJRT_ExecuteOptions opts{};
    opts.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE;
    opts.non_donatable_input_indices = shared.data();
    opts.num_non_donatable_input_indices = shared.size();
    ARGS(a, LoadedExecutable_Execute);
    a.executable = handle.get();
    a.options = &opts;
    a.argument_lists = &argv;
    a.num_devices = 1;
    a.num_args = args.size();
    a.output_lists = &results;
    a.device_complete_events = &completed;
    check(api, api->PJRT_LoadedExecutable_Execute(&a));
    std::vector<Buffer> buffers;
    for (auto* b : raw) buffers.push_back({api, client, own(api, b)});
    wait(api, completed);
    return buffers;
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

struct Runtime {
  Api api;
  Client client;
  PJRT_Device* device;
  std::string platform;

  explicit Runtime(const std::string& path) : api(load_pjrt_api(path)) {
    ARGS(create, Client_Create);
    check(api, api->PJRT_Client_Create(&create));
    client = own(api, create.client);
    ARGS(p, Client_PlatformName);
    p.client = client.get();
    check(api, api->PJRT_Client_PlatformName(&p));
    platform.assign(p.platform_name, p.platform_name_size);
    ARGS(d, Client_AddressableDevices);
    d.client = client.get();
    check(api, api->PJRT_Client_AddressableDevices(&d));
    if (!d.num_addressable_devices) throw std::runtime_error("no PJRT device");
    device = d.addressable_devices[0];
  }

  Program compile(std::string code, std::string options) const {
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
    check(api, api->PJRT_Client_Compile(&a));
    auto loaded = own(api, a.executable);
    ARGS(d, LoadedExecutable_AddressableDevices);
    d.executable = loaded.get();
    check(api, api->PJRT_LoadedExecutable_AddressableDevices(&d));
    if (d.num_addressable_devices != 1 || d.addressable_devices[0] != device)
      throw std::runtime_error("program must target the first local device");
    // Allocate the result table from the compiled executable. Taking the count
    // from user-supplied port metadata could let PJRT write past the array.
    ARGS(get, LoadedExecutable_GetExecutable);
    get.loaded_executable = loaded.get();
    check(api, api->PJRT_LoadedExecutable_GetExecutable(&get));
    auto executable = own(api, get.executable);
    ARGS(n, Executable_NumOutputs);
    n.executable = executable.get();
    check(api, api->PJRT_Executable_NumOutputs(&n));
    return {api, client, loaded, n.num_outputs};
  }

  // The caller supplies a contiguous, native-endian view of the declared type.
  Buffer put(const void* data, PJRT_Buffer_Type type,
             const std::vector<int64_t>& dims) const {
    ARGS(a, Client_BufferFromHostBuffer);
    a.client = client.get();
    a.data = data;
    a.type = type;
    a.dims = dims.data();
    a.num_dims = dims.size();
    a.host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
    a.device = device;
    check(api, api->PJRT_Client_BufferFromHostBuffer(&a));
    Buffer result{api, client, own(api, a.buffer)};
    wait(api, a.done_with_host_buffer);
    return result;
  }
};

#undef OWNER
#undef ARGS
