// Row-major CPU pullback for embedding lookup, including repeated token IDs.
#include <algorithm>
#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Tokens = ffi::BufferR2<ffi::S32>;
using Cotangent = ffi::BufferR3<ffi::F32>;
using Table = ffi::BufferR2<ffi::F32>;

static ffi::Error embedding_vjp(Tokens ids, Cotangent cot, ffi::Result<Table> dw) {
  const auto shape = cot.dimensions();
  if (ids.dimensions()[0] != shape[0] || ids.dimensions()[1] != shape[1] ||
      dw->dimensions()[1] != shape[2]) {
    return ffi::Error::InvalidArgument("incompatible embedding gradient shapes");
  }

  const int64_t width = shape[2];
  std::fill_n(dw->typed_data(), dw->element_count(), 0.0f);
  for (size_t i = 0; i < ids.element_count(); ++i) {
    const int32_t token = ids.typed_data()[i];
    if (token < 0 || token >= dw->dimensions()[0]) {
      return ffi::Error::InvalidArgument("embedding token out of range");
    }
    float* row = dw->typed_data() + token * width;
    const float* gradient = cot.typed_data() + i * width;
    for (int64_t col = 0; col < width; ++col) row[col] += gradient[col];
  }
  return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_embedding_vjp, embedding_vjp,
    ffi::Ffi::Bind().Arg<Tokens>().Arg<Cotangent>().Ret<Table>());
