// Minimal correctness kernels for the same contracts as ffi_gate.cc. Use the
// XLA-provided stream for every launch, including both pullbacks.
#include <cuda_runtime.h>

#include "ffi_gate.h"

using Stream = ffi::PlatformStream<cudaStream_t>;

static ffi::Error launch_status() {
  const cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    return ffi::Error::Internal(cudaGetErrorString(status));
  }
  return ffi::Error::Success();
}

// One thread per column keeps the weight reduction deterministic. The gate
// overwrites the aliased XLA buffer. The caller retains x for the residual.
__global__ void gate_kernel(float* x, const float* w, const int32_t* mask,
                            int64_t rows, int64_t cols, float scale,
                            int64_t enabled) {
  const int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t i = col * rows + row;
    const float h = fmaxf(x[i], 0.0f);
    x[i] = mask[row] == enabled ? scale * h * h * w[col] : 0.0f;
  }
}

__global__ void gate_grad_kernel(
    const float* x, const float* w, const int32_t* mask, const float* cot,
    float* dx, float* dw, int64_t rows, int64_t cols, float scale,
    int64_t enabled) {
  const int64_t col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= cols) return;
  float grad = 0.0f;
  for (int64_t row = 0; row < rows; ++row) {
    const int64_t i = col * rows + row;
    const float h = fmaxf(x[i], 0.0f);
    const float g = mask[row] == enabled ? scale * cot[i] : 0.0f;
    dx[i] = g * 2 * h * w[col];
    grad += g * h * h;
  }
  dw[col] = grad;
}

static ffi::Error gate(cudaStream_t stream, Matrix x, Vector w, Mask mask,
                       Output result, float scale, int64_t enabled) {
  if (!compatible(x, w, mask) || !same_shape(x, *result) ||
      x.typed_data() != result->typed_data()) {
    return ffi::Error::InvalidArgument("expected matching shapes and aliased x");
  }
  const int64_t cols = x.dimensions()[1];
  gate_kernel<<<(cols + 31) / 32, 32, 0, stream>>>(
      result->typed_data(), w.typed_data(), mask.typed_data(),
      x.dimensions()[0], cols, scale, enabled);
  return launch_status();
}

static ffi::Error gate_vjp(cudaStream_t stream, Matrix x, Vector w, Mask mask,
                           Matrix cot, Output dx, WeightGrad dw, float scale,
                           int64_t enabled) {
  if (!compatible(x, w, mask) || !same_shape(x, cot) || !same_shape(x, *dx) ||
      w.dimensions()[0] != dw->dimensions()[0]) {
    return ffi::Error::InvalidArgument("expected matching gradient shapes");
  }
  const int64_t cols = x.dimensions()[1];
  gate_grad_kernel<<<(cols + 31) / 32, 32, 0, stream>>>(
      x.typed_data(), w.typed_data(), mask.typed_data(), cot.typed_data(),
      dx->typed_data(), dw->typed_data(), x.dimensions()[0], cols, scale, enabled);
  return launch_status();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_gate, gate,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Matrix>().Arg<Vector>().Arg<Mask>()
        .Ret<Matrix>().Attr<float>("scale").Attr<int64_t>("enabled"));

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_gate_vjp, gate_vjp,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Matrix>().Arg<Vector>().Arg<Mask>()
        .Arg<Matrix>().Ret<Matrix>().Ret<Vector>().Attr<float>("scale")
        .Attr<int64_t>("enabled"));

// A serial reduction is enough for the 35-element gate fixture.
__global__ void norm_kernel(const float* x, float* result, size_t count) {
  float total = 0.0f;
  for (size_t i = 0; i < count; ++i) total += x[i] * x[i];
  *result = total;
}

__global__ void norm_grad_kernel(const float* x, const float* cot, float* dx,
                                 size_t count) {
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dx[i] = 2 * x[i] * *cot;
}

static ffi::Error norm2(cudaStream_t stream, Matrix x,
                        ffi::ResultBufferR0<ffi::F32> result) {
  norm_kernel<<<1, 1, 0, stream>>>(x.typed_data(), result->typed_data(),
                                   x.element_count());
  return launch_status();
}

static ffi::Error norm2_vjp(cudaStream_t stream, Matrix x, Scalar cot, Output dx) {
  if (!same_shape(x, *dx)) {
    return ffi::Error::InvalidArgument("expected matching gradient shape");
  }
  const size_t n = x.element_count();
  norm_grad_kernel<<<(n + 31) / 32, 32, 0, stream>>>(
      x.typed_data(), cot.typed_data(), dx->typed_data(), n);
  return launch_status();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_norm2, norm2,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Matrix>().Ret<Scalar>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_norm2_vjp, norm2_vjp,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Matrix>().Arg<Scalar>().Ret<Matrix>());
