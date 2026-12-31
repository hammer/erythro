// A deterministic pullback for small vocabularies. One thread owns each
// output element and rounds to the table dtype once after summing all hits.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

template <typename T>
__global__ void sum_rows(const int32_t* ids, const T* cot, T* dw,
                         int64_t tokens, int64_t width, int64_t elements) {
  auto index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= elements) return;
  auto row = index / width;
  auto col = index % width;
  float sum = 0.0f;
  for (int64_t i = 0; i < tokens; ++i) {
    if (ids[i] == row) sum += float(cot[i * width + col]);
  }
  dw[index] = T(sum);
}

using Tokens = ffi::BufferR2<ffi::S32>;

template <ffi::DataType D, typename T>
static ffi::Error embedding(cudaStream_t stream, Tokens ids,
                            ffi::BufferR3<D> cot, ffi::Result<ffi::BufferR2<D>> dw) {
  const auto shape = cot.dimensions();
  if (ids.dimensions()[0] != shape[0] || ids.dimensions()[1] != shape[1] ||
      dw->dimensions()[1] != shape[2] || dw->element_count() == 0) {
    return ffi::Error::InvalidArgument("incompatible embedding gradient shapes");
  }
  // Rill validates every token on the host before submitting the batch.
  const int64_t blocks = (dw->element_count() + 255) / 256;
  if (blocks > INT32_MAX) return ffi::Error::InvalidArgument("embedding table too large");
  sum_rows<T><<<blocks, 256, 0, stream>>>(
      ids.typed_data(), reinterpret_cast<const T*>(cot.typed_data()),
      reinterpret_cast<T*>(dw->typed_data()), ids.element_count(), shape[2], dw->element_count());
  const auto err = cudaGetLastError();
  return err == cudaSuccess ? ffi::Error::Success() : ffi::Error::Internal(cudaGetErrorString(err));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_embedding_vjp, (embedding<ffi::F32, float>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<Tokens>().Arg<ffi::BufferR3<ffi::F32>>().Ret<ffi::BufferR2<ffi::F32>>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_embedding_bf16_vjp, (embedding<ffi::BF16, __nv_bfloat16>),
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<Tokens>().Arg<ffi::BufferR3<ffi::BF16>>().Ret<ffi::BufferR2<ffi::BF16>>());
