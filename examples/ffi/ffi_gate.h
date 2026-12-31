#pragma once

#include <cstdint>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;
using Scalar = ffi::BufferR0<ffi::F32>;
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
