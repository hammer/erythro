// NumPy adapters for the same single-host runtime used by Blood.
#include <map>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pjrt_core.h"

namespace py = pybind11;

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

static std::vector<int64_t> shape(const py::array& array) {
  return std::vector<int64_t>(array.shape(), array.shape() + array.ndim());
}

static Array put_array(const Runtime& runtime, const py::array& array, int64_t axis) {
  if (!(array.flags() & py::array::c_style))
    throw py::type_error("wrong host array layout");
  return runtime.put(array.data(), element_type(array), shape(array), array.itemsize(), axis);
}

static void read_array(const Array& buffer, py::array dst) {
  if (!(dst.flags() & py::array::c_style) || !dst.writeable())
    throw py::value_error("need a contiguous writable result array");
  buffer.read(dst.mutable_data(), dst.nbytes(), element_type(dst), shape(dst));
}

PYBIND11_MODULE(_erythro_pjrt, m) {
  py::register_local_exception<PortTypeError>(m, "PortTypeError", PyExc_TypeError);
  py::class_<Runtime>(m, "Runtime")
      .def(py::init<const std::string&, size_t, bool>(), py::arg("path"),
           py::arg("partitions") = 1, py::arg("logical_cpu") = false)
      .def_readonly("platform", &Runtime::platform)
      .def("compile", &Runtime::compile)
      .def("register_ffi", &Runtime::register_ffi)
      .def("put", &put_array, py::arg("array"), py::arg("axis") = -1);
  py::class_<Array>(m, "Buffer")
      .def("read", &read_array)
      .def("validate", &Array::validate);
  py::class_<Program>(m, "Program")
      .def_readonly("partitions", &Program::partitions)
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
