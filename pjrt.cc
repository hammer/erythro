// Single-device PJRT C API binding for the StableHLO emitted by Blood.
// Compiled against an exact, checksummed OpenXLA header by build_pjrt.py.
#include <dlfcn.h>

#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pjrt_c_api.h"

namespace py = pybind11;
using Api = const PJRT_Api*;
using Client = std::shared_ptr<PJRT_Client>;

#define ARGS(name, type) \
  PJRT_##type##_Args name{}; \
  name.struct_size = PJRT_##type##_Args_STRUCT_SIZE

static std::string message(Api api, PJRT_Error* error) {
  ARGS(m, Error_Message);
  m.error = error;
  api->PJRT_Error_Message(&m);
  std::string reason(m.message, m.message_size);
  ARGS(d, Error_Destroy);
  d.error = error;
  api->PJRT_Error_Destroy(&d);
  return reason;
}

static void check(Api api, PJRT_Error* error) {
  if (error) throw std::runtime_error(message(api, error));
}

// A client outlives all the buffers and programs it owns. Destruction can
// happen during exception unwinding, so report cleanup failures to stderr.
#define OWNER(kind, field)                                                   \
  static auto own(Api api, PJRT_##kind* value) {                             \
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

static void wait(Api api, PJRT_Event* event) {
  if (!event) return;
  auto handle = own(api, event);
  ARGS(a, Event_Await);
  a.event = handle.get();
  check(api, api->PJRT_Event_Await(&a));
}

static PJRT_Buffer_Type element_type(const py::array& array) {
  // Infer the read size from the actual allocation, never a caller's type ID.
  static const std::map<std::string, PJRT_Buffer_Type> types = {
      {"float32", PJRT_Buffer_Type_F32}, {"bfloat16", PJRT_Buffer_Type_BF16},
      {"int32", PJRT_Buffer_Type_S32}, {"int64", PJRT_Buffer_Type_S64},
      {"uint32", PJRT_Buffer_Type_U32}, {"uint8", PJRT_Buffer_Type_U8},
      {"bool", PJRT_Buffer_Type_PRED},
      {"float8_e4m3fn", PJRT_Buffer_Type_F8E4M3FN},
      {"float8_e8m0fnu", PJRT_Buffer_Type_F8E8M0FNU}};
  auto it = types.find(array.dtype().attr("name").cast<std::string>());
  if (it == types.end() || !array.dtype().attr("isnative").cast<bool>() ||
      array.dtype().has_fields() || array.dtype().attr("hasobject").cast<bool>())
    throw py::type_error("expected a supported native numeric dtype");
  return it->second;
}

struct Buffer {
  Api api;
  Client client;
  std::shared_ptr<PJRT_Buffer> handle;

  void require_live() const {
    ARGS(test, Buffer_IsDeleted);
    test.buffer = handle.get();
    check(api, api->PJRT_Buffer_IsDeleted(&test));
    if (test.is_deleted) throw py::value_error("PJRT buffer has been donated");
  }

  void read(py::array dst) const {
    if (!(dst.flags() & py::array::c_style) || !dst.writeable())
      throw py::value_error("need a contiguous writable result array");
    validate(element_type(dst), std::vector<int64_t>(dst.shape(), dst.shape() + dst.ndim()));
    std::vector<int64_t> order(dst.ndim());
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
    a.dst = dst.mutable_data();
    a.dst_size = dst.nbytes();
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
      throw py::type_error("PJRT buffer disagrees with the Blood port");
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
      if (item.client != client) throw py::value_error("foreign PJRT buffer");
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

struct Runtime {
  Api api;
  Client client;
  PJRT_Device* device;
  std::string platform;

  explicit Runtime(const std::string& path) {
    // Keep the plugin loaded for the process lifetime. XLA may retain threads
    // and static registries after the last client has been destroyed.
    void* library = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
    if (!library) throw std::runtime_error(dlerror());
    using Entry = Api (*)();
    auto entry = reinterpret_cast<Entry>(dlsym(library, "GetPjrtApi"));
    if (!entry) throw std::runtime_error("plugin lacks GetPjrtApi");
    api = entry();
    if (!api || api->pjrt_api_version.major_version != PJRT_API_MAJOR ||
        api->pjrt_api_version.minor_version < PJRT_API_MINOR ||
        api->struct_size < PJRT_Api_STRUCT_SIZE)
      throw std::runtime_error("incompatible PJRT C API version");
    ARGS(init, Plugin_Initialize);
    check(api, api->PJRT_Plugin_Initialize(&init));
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

  Buffer put(py::array array) const {
    if (!(array.flags() & py::array::c_style))
      throw py::type_error("wrong host array layout");
    auto type = element_type(array);
    std::vector<int64_t> dims(array.shape(), array.shape() + array.ndim());
    ARGS(a, Client_BufferFromHostBuffer);
    a.client = client.get();
    a.data = array.data();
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

PYBIND11_MODULE(_erythro_pjrt, m) {
  py::class_<Runtime>(m, "Runtime")
      .def(py::init<const std::string&>())
      .def_readonly("platform", &Runtime::platform)
      .def("compile", &Runtime::compile)
      .def("put", &Runtime::put);
  py::class_<Buffer>(m, "Buffer")
      .def("read", &Buffer::read)
      .def("validate", &Buffer::validate);
  py::class_<Program>(m, "Program")
      .def_readonly("outputs", &Program::outputs)
      .def("run", &Program::run);
  m.attr("types") = py::dict(
      py::arg("f32") = int(PJRT_Buffer_Type_F32),
      py::arg("bf16") = int(PJRT_Buffer_Type_BF16),
      py::arg("i32") = int(PJRT_Buffer_Type_S32),
      py::arg("i64") = int(PJRT_Buffer_Type_S64),
      py::arg("ui32") = int(PJRT_Buffer_Type_U32),
      py::arg("ui8") = int(PJRT_Buffer_Type_U8),
      py::arg("i1") = int(PJRT_Buffer_Type_PRED),
      py::arg("f8E4M3FN") = int(PJRT_Buffer_Type_F8E4M3FN),
      py::arg("f8E8M0FNU") = int(PJRT_Buffer_Type_F8E8M0FNU));
}
