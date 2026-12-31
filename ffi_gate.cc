// CPU test handlers. The activations are column-major and the forward result
// aliases the first operand. Each row either uses the entire gate or skips it.
#include <algorithm>
#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Matrix = ffi::BufferR2<ffi::F32>;
using Vector = ffi::BufferR1<ffi::F32>;
using Mask = ffi::BufferR1<ffi::S32>;
using Output = ffi::ResultBufferR2<ffi::F32>;
using WeightGrad = ffi::ResultBufferR1<ffi::F32>;

static bool same_shape(Matrix a, Matrix b) {
  return a.dimensions()[0] == b.dimensions()[0] &&
         a.dimensions()[1] == b.dimensions()[1];
}

static bool compatible(Matrix x, Vector w, Mask mask) {
  return x.dimensions()[0] == mask.dimensions()[0] &&
         x.dimensions()[1] == w.dimensions()[0];
}

static ffi::Error gate(Matrix x, Vector w, Mask mask, Output result, float scale,
                       int64_t enabled) {
  if (!compatible(x, w, mask) || !same_shape(x, *result) ||
      x.typed_data() != result->typed_data()) {
    return ffi::Error::InvalidArgument("expected matching shapes and aliased x");
  }
  for (int64_t col = 0; col < x.dimensions()[1]; ++col) {
    for (int64_t row = 0; row < x.dimensions()[0]; ++row) {
      const int64_t i = col * x.dimensions()[0] + row;
      float h = std::max(x.typed_data()[i], 0.0f);
      result->typed_data()[i] = mask.typed_data()[row] == enabled
                                    ? scale * h * h * w.typed_data()[col]
                                    : 0.0f;
    }
  }
  return ffi::Error::Success();
}

static ffi::Error gate_vjp(Matrix x, Vector w, Mask mask, Matrix cot, Output dx,
                           WeightGrad dw, float scale, int64_t enabled) {
  if (!compatible(x, w, mask) || !same_shape(x, cot) || !same_shape(x, *dx) ||
      w.dimensions()[0] != dw->dimensions()[0]) {
    return ffi::Error::InvalidArgument("expected matching gradient shapes");
  }
  for (int64_t col = 0; col < x.dimensions()[1]; ++col) {
    float grad = 0.0f;
    for (int64_t row = 0; row < x.dimensions()[0]; ++row) {
      const int64_t i = col * x.dimensions()[0] + row;
      const float h = std::max(x.typed_data()[i], 0.0f);
      const float g = mask.typed_data()[row] == enabled
                          ? scale * cot.typed_data()[i]
                          : 0.0f;
      dx->typed_data()[i] = g * 2 * h * w.typed_data()[col];
      grad += g * h * h;
    }
    dw->typed_data()[col] = grad;
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_gate, gate,
    ffi::Ffi::Bind().Arg<Matrix>().Arg<Vector>().Arg<Mask>().Ret<Matrix>()
        .Attr<float>("scale").Attr<int64_t>("enabled"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_gate_vjp, gate_vjp,
    ffi::Ffi::Bind().Arg<Matrix>().Arg<Vector>().Arg<Mask>().Arg<Matrix>()
        .Ret<Matrix>().Ret<Vector>().Attr<float>("scale").Attr<int64_t>("enabled"));

// Default layouts, scalar output and one differentiable input.
using Scalar = ffi::BufferR0<ffi::F32>;

static ffi::Error norm2(Matrix x, ffi::ResultBufferR0<ffi::F32> result) {
  float total = 0;
  for (size_t i = 0; i < x.element_count(); ++i) {
    total += x.typed_data()[i] * x.typed_data()[i];
  }
  *result->typed_data() = total;
  return ffi::Error::Success();
}

static ffi::Error norm2_vjp(Matrix x, Scalar cot, Output dx) {
  if (!same_shape(x, *dx)) {
    return ffi::Error::InvalidArgument("expected matching gradient shape");
  }
  for (size_t i = 0; i < x.element_count(); ++i) {
    dx->typed_data()[i] = 2 * x.typed_data()[i] * *cot.typed_data();
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(erythro_norm2, norm2,
                              ffi::Ffi::Bind().Arg<Matrix>().Ret<Scalar>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_norm2_vjp, norm2_vjp,
    ffi::Ffi::Bind().Arg<Matrix>().Arg<Scalar>().Ret<Matrix>());
