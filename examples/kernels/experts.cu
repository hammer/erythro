// Sorted-row grouped GEMM and its pullback. The row labels stay on the
// execution stream. No host read of a histogram, capacities or atomics.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline_primitives.h>
#include <mma.h>

#include <cstdint>
#include <type_traits>

#include "xla/ffi/api/ffi.h"

#ifdef ERYTHRO_CUTLASS
#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#endif

namespace {
namespace ffi = xla::ffi;
namespace wmma = nvcuda::wmma;
using B = __nv_bfloat16;
using Buffer = ffi::AnyBuffer;
using Labels = ffi::BufferR1<ffi::S32>;
using Result = ffi::Result<Buffer>;
using Stream = ffi::PlatformStream<cudaStream_t>;

constexpr int tile = 32;
constexpr int step = 16;
constexpr int threads = 128;
enum class Product { Forward, InputGrad, WeightGrad };

// Copy in 16-byte vectors, padding the unused part of a group with zeros
// on BOTH operands. A short final reduction cannot borrow another group.
template <int width, class T>
__device__ void load(T* dst, const T* src, int stride, int rows, int cols) {
  constexpr int v = 16 / sizeof(T);
  constexpr int vectors_per_row = width / v;
  const int index = threadIdx.x % (step * tile / v);
  const int row = index / vectors_per_row, col = index % vectors_per_row * v;
  if (stride % v != 0 || cols % v != 0) {
    #pragma unroll
    for (int i = 0; i < v; ++i) {
      dst[row * (width + v) + col + i] =
          (row < rows && col + i < cols) ? src[row * stride + col + i] : T(0.0f);
    }
    return;
  }
  const auto values = row < rows && col < cols
                          ? *reinterpret_cast<const int4*>(src + row * stride + col)
                          : make_int4(0, 0, 0, 0);
  *reinterpret_cast<int4*>(dst + row * (width + v) + col) = values;
}

__device__ int boundary(const int32_t* labels, int m, int group) {
  int lo = 0, hi = m;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (labels[mid] < group) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Forward: X @ W^T. Input gradient: dY @ W. Weight gradient: dY^T @ X.
// A block owns a 32x32 output tile. If it crosses a label boundary, do
// the next group separately. Each weight tile has a single writer even
// when the group spans many row tiles. Empty groups write exact zeros.
template <class T, Product op>
__global__ void grouped(const T* left, const T* right, const int32_t* labels,
                        T* dest, int m, int e, int n, int d) {
  constexpr bool outer = op == Product::WeightGrad;
  constexpr bool transpose_b = op == Product::Forward;
  constexpr int wa = outer ? tile : step, wb = transpose_b ? step : tile;
  constexpr int sa = wa + 16 / sizeof(T), sb = wb + 16 / sizeof(T);
  __shared__ __align__(32) T a[(tile * step / wa) * sa];
  __shared__ __align__(32) T b[(tile * step / wb) * sb];
  __shared__ __align__(32) float reduced[tile][tile];

  const int row = blockIdx.y * tile, col = blockIdx.x * tile;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int rows = outer ? n : m;
  const int cols = outer ? d : n;
  const int valid_cols = min(tile, cols - col);
  for (int offset = 0; offset < min(tile, rows - row);) {
    const int first = row + offset;
    const int group = outer ? int(blockIdx.z) : labels[first];
    int live = min(tile - offset, rows - first);
    if (!outer) {
      const auto match = __ballot_sync(0xffffffffu,
          lane < live && labels[first + lane] == group);
      live = __ffs(~match) ? __ffs(~match) - 1 : tile;
    }
    // Rebasing a globally sorted list gives each rank a negative
    // prefix and a suffix above the local bank. Both contribute zero.
    if (group < 0 || group >= e) {
      for (int i = warp; i < live && lane < valid_cols; i += 4)
        dest[int64_t(first + i) * cols + col + lane] = T(0.0f);
      offset += live;
      continue;
    }
    const int lo = outer ? boundary(labels, m, group) : 0;
    const int hi = outer ? boundary(labels, m, group + 1) : d;
    const int64_t bank = int64_t(group) * n * d;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    float sums[8] = {};
    if constexpr (std::is_same_v<T, B>) wmma::fill_fragment(acc, 0.0f);
    for (int k = lo; k < hi; k += step) {
      const T* lhs = outer ? left + int64_t(k) * n + first
                           : left + int64_t(first) * d + k;
      const T* rhs = outer ? right + int64_t(k) * d + col
                      : transpose_b ? right + bank + int64_t(col) * d + k
                                    : right + bank + int64_t(k) * n + col;
      const int depth = min(step, hi - k);
      if (sizeof(T) == 4 || threadIdx.x < 64)
        load<wa>(a, lhs, outer ? n : d, outer ? depth : live, outer ? live : depth);
      if (sizeof(T) == 4 || threadIdx.x >= 64)
        load<wb>(b, rhs, (outer || transpose_b) ? d : n,
                 transpose_b ? valid_cols : depth, transpose_b ? depth : valid_cols);
      __syncthreads();
      if constexpr (std::is_same_v<T, B>) {
        using ALayout = std::conditional_t<outer, wmma::col_major, wmma::row_major>;
        using BLayout = std::conditional_t<transpose_b, wmma::col_major, wmma::row_major>;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, B, ALayout> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, B, BLayout> bf;
        wmma::load_matrix_sync(af, a + (warp / 2) * 16 * (outer ? 1 : sa), sa);
        wmma::load_matrix_sync(bf, b + (warp % 2) * 16 * (transpose_b ? sb : 1), sb);
        wmma::mma_sync(acc, af, bf, acc);
      } else {
        // Preserve full FP32 precision for FP32 recipes.
        #pragma unroll
        for (int i = 0; i < step; ++i) {
          float v = b[transpose_b ? lane * sb + i : i * sb + lane];
          #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int r = warp + 4 * j;
            sums[j] = fmaf(a[outer ? i * sa + r : r * sa + i], v, sums[j]);
          }
        }
      }
      __syncthreads();
    }
    if constexpr (std::is_same_v<T, B>) {
      wmma::store_matrix_sync(&reduced[(warp / 2) * 16][(warp % 2) * 16],
                              acc, tile, wmma::mem_row_major);
      __syncthreads();
    }
    for (int i = warp; i < live && lane < valid_cols; i += 4) {
      const int64_t idx = (outer ? bank : 0) + int64_t(first + i) * cols + col + lane;
      if constexpr (std::is_same_v<T, B>)
        dest[idx] = __float2bfloat16(reduced[i][lane]);
      else
        dest[idx] = sums[i / 4];
    }
    __syncthreads();
    offset += live;
  }
}

// For sorted labels, each lane tests the last element of one of 32
// adjacent ranges. Repeat the search inside the first unfinished range.
__device__ int warp_boundary(const int32_t* labels, int m, int group) {
  int lo = 0, hi = m;
  const int lane = threadIdx.x % 32;
  while (lo < hi) {
    const int span = (hi - lo + 31) / 32;
    const int edge = min(hi, lo + (lane + 1) * span);
    int before = __popc(__ballot_sync(0xffffffffu, labels[edge - 1] < group));
    lo = min(hi, lo + before * span);
    if (span == 1) break;
    hi = min(hi, lo + span);
  }
  return lo;
}

// Wide BF16 projections reuse each fragment across two output fragments
// and overlap the next global read with the current tensor-core operations.
// Every thread copies one 16-byte vector per operand. Widths divisible by
// 64 guarantee alignment even when the first token of a group is ragged.
constexpr int wide = 64;

template <int width>
__device__ void prefetch(B* dst, const B* src, int stride, int live) {
  const int i = threadIdx.x / (width / 8), j = (threadIdx.x * 8) % width;
  __pipeline_memcpy_async(dst + i * (width + 8) + j,
                          i < live ? src + i * stride + j : src,
                          16, i < live ? 0 : 16);
}

template <Product op>
__global__ void grouped_wide(const B* left, const B* right, const int32_t* labels,
                             B* dest, int m, int e, int n, int d) {
  constexpr bool outer = op == Product::WeightGrad;
  constexpr bool transposed = op == Product::Forward;
  constexpr int wa = outer ? wide : step, wb = transposed ? step : wide;
  constexpr int sa = wa + 8, sb = wb + 8;
  using ALayout = std::conditional_t<outer, wmma::col_major, wmma::row_major>;
  using BLayout = std::conditional_t<transposed, wmma::col_major, wmma::row_major>;
  constexpr int stages = 4;
  struct Inputs {
    B a[stages][wide * step / wa * sa];
    B b[stages][wide * step / wb * sb];
  };
  __shared__ __align__(32) union {
    Inputs data;
    float reduced[wide][wide];
  } scratch;

  const int row = blockIdx.y * wide, col = blockIdx.x * wide;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int wi = (warp / 2) * 32, wj = (warp % 2) * 32;
  const int cols = outer ? d : n;
  const int last = min(outer ? n : m, row + wide);
  for (int first = row; first < last;) {
    const int group = outer ? int(blockIdx.z) : labels[first];
    int live = last - first;
    if (!outer && labels[last - 1] != group)
      live = warp_boundary(labels + first, last - first, group + 1);
    if (group < 0 || group >= e) {
      for (int i = warp; i < live; i += 4) {
        B* out = dest + int64_t(first + i) * cols + col;
        reinterpret_cast<__nv_bfloat162*>(out)[lane] = __float2bfloat162_rn(0.0f);
      }
      first += live;
      continue;
    }

    const int lo = outer ? warp_boundary(labels, m, group) : 0;
    const int hi = outer ? warp_boundary(labels, m, group + 1) : d;
    const int64_t bank = int64_t(group) * n * d;
    auto issue = [&](int k, int buf) {
      const B* lhs = outer ? left + int64_t(k) * n + first
                           : left + int64_t(first) * d + k;
      const B* rhs = outer ? right + int64_t(k) * d + col
                      : transposed ? right + bank + int64_t(col) * d + k
                                   : right + bank + int64_t(k) * n + col;
      prefetch<wa>(scratch.data.a[buf], lhs, outer ? n : d, outer ? hi - k : live);
      prefetch<wb>(scratch.data.b[buf], rhs, transposed || outer ? d : n, transposed ? wide : hi - k);
      __pipeline_commit();
    };

    #pragma unroll
    for (int buf = 0; buf < stages - 1; ++buf) {
      int k = lo + step * buf;
      if (k < hi) issue(k, buf);
      else __pipeline_commit();
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    for (int k = lo, buf = 0; k < hi; k += step, buf = (buf + 1) % stages) {
      __pipeline_wait_prior(stages - 2);
      __syncthreads();
      const int next = k + step * (stages - 1);
      if (next < hi) issue(next, (buf + stages - 1) % stages);
      else __pipeline_commit();
      wmma::fragment<wmma::matrix_a, 16, 16, 16, B, ALayout> af[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, B, BLayout> bf[2];
      #pragma unroll
      for (int i = 0; i < 2; ++i) {
        wmma::load_matrix_sync(af[i], scratch.data.a[buf] + (wi + i * 16) * (outer ? 1 : sa), sa);
        wmma::load_matrix_sync(bf[i], scratch.data.b[buf] + (wj + i * 16) * (transposed ? sb : 1), sb);
      }
      #pragma unroll
      for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        wmma::store_matrix_sync(&scratch.reduced[wi + 16 * i][wj + 16 * j], acc[i][j],
                                wide, wmma::mem_row_major);
    __syncthreads();
    for (int i = warp; i < live; i += 4) {
      B* out = dest + (outer ? bank : 0) + int64_t(first + i) * cols + col;
      reinterpret_cast<__nv_bfloat162*>(out)[lane] =
          __floats2bfloat162_rn(scratch.reduced[i][2 * lane], scratch.reduced[i][2 * lane + 1]);
    }
    __syncthreads();
    first += live;
  }
}

bool same(Buffer a, Buffer b) {
  auto x = a.dimensions(), y = b.dimensions();
  if (a.element_type() != b.element_type() || x.size() != y.size()) return false;
  for (size_t i = 0; i < x.size(); ++i) if (x[i] != y[i]) return false;
  return true;
}

bool compatible(Buffer x, Buffer w, Labels labels, Buffer y) {
  auto a = x.dimensions(), b = w.dimensions(), c = y.dimensions();
  auto dtype = x.element_type();
  return (dtype == ffi::F32 || dtype == ffi::BF16) &&
         w.element_type() == dtype && y.element_type() == dtype &&
         a.size() == 2 && b.size() == 3 && c.size() == 2 &&
         a[0] == c[0] && a[0] == labels.dimensions()[0] &&
         a[1] == b[2] && b[1] == c[1] && b[0] > 0 && b[0] <= 65535 &&
         a[0] > 0 && a[0] <= 65535 * tile &&
         b[1] > 0 && b[1] <= 65535 * tile &&
         b[2] > 0 && b[2] <= 65535 * tile;
}

template <Product op, class T>
void launch(cudaStream_t stream, Buffer a, Buffer b, Labels ids, Buffer out) {
  constexpr bool outer = op == Product::WeightGrad;
  int m = ids.dimensions()[0];
  int e = outer ? out.dimensions()[0] : b.dimensions()[0];
  int n = out.dimensions()[1];
  int d = outer ? out.dimensions()[2] : a.dimensions()[1];
  if constexpr (std::is_same_v<T, B>) {
    if (n % wide == 0 && d % wide == 0 && n >= 128 && d >= 128) {
      dim3 dims((outer ? d : n) / wide, ((outer ? n : m) + wide - 1) / wide, outer ? e : 1);
      grouped_wide<op><<<dims, threads, 0, stream>>>(
          static_cast<const B*>(a.untyped_data()), static_cast<const B*>(b.untyped_data()),
          ids.typed_data(), static_cast<B*>(out.untyped_data()), m, e, n, d);
      return;
    }
  }
  dim3 grid(((outer ? d : n) + tile - 1) / tile,
            ((outer ? n : m) + tile - 1) / tile, outer ? e : 1);
  grouped<T, op><<<grid, threads, 0, stream>>>(
      static_cast<const T*>(a.untyped_data()), static_cast<const T*>(b.untyped_data()),
      ids.typed_data(), static_cast<T*>(out.untyped_data()), m, e, n, d);
}

#ifdef ERYTHRO_CUTLASS
// Optional Hopper path. One thread per expert builds device-only metadata.
// Forward uses X W^T, dX uses dY W and dW uses dY^T X. No host code sees
// token counts, including during the switch between these layouts.
using Element = cutlass::bfloat16_t;
using Dim = cute::Shape<int, int, int>;
using Problems = cutlass::gemm::GroupProblemShape<Dim>;
using R = cutlass::layout::RowMajor;
using C = cutlass::layout::ColumnMajor;

template<Product op>
struct Hopper {
  using A = std::conditional_t<op == Product::WeightGrad, C, R>;
  using BMat = std::conditional_t<op == Product::Forward, C, R>;
  using Arch = cutlass::arch::Sm90;
  using Core = cutlass::arch::OpClassTensorOp;
  using Tile = cute::Shape<cute::_128, cute::_128, cute::_64>;
  using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
  using Finish = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Core, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, Element, R*, 8, Element, R*, 8,
    cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
  using Loop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Core, Element, A*, 8, Element, BMat*, 8, float, Tile, Cluster,
    cutlass::gemm::collective::StageCountAutoCarveout<int(sizeof(typename Finish::SharedStorage))>,
    cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Problems, Loop, Finish>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using SA = typename Kernel::InternalStrideA;
  using SB = typename Kernel::InternalStrideB;
  using SD = typename Kernel::InternalStrideD;
  static constexpr int max_groups = 256;
  struct alignas(128) Directory {
    Dim shapes[max_groups];
    const Element* a[max_groups];
    const Element* b[max_groups];
    const Element* src[max_groups];
    Element* out[max_groups];
    SA sa[max_groups];
    SB sb[max_groups];
    SD sd[max_groups];
  };
};

template<Product op>
__global__ void index_groups(typename Hopper<op>::Directory* table,
                             const Element* left, const Element* right, const int32_t* ids,
                             Element* out, int m, int e, int n, int d) {
  int g = threadIdx.x;
  if (g >= e) return;
  int lo = boundary(ids, m, g);
  int hi = boundary(ids, m, g + 1);
  constexpr bool outer = op == Product::WeightGrad;
  int64_t matrix = int64_t(g) * n * d;
  // No work tiles for an empty expert, even for dW where the ragged
  // dimension is K. The scheduler receives a positive reduction size.
  const int M = outer ? (hi == lo ? 0 : n) : hi - lo;
  const int N = outer ? d : n;
  const int K = outer ? max(1, hi - lo) : d;
  table->shapes[g] = {M, N, K};
  table->a[g] = left + int64_t(lo) * (outer ? n : d);
  table->b[g] = right + (outer ? int64_t(lo) * d : matrix);
  table->out[g] = out + (outer ? matrix : int64_t(lo) * n);
  table->src[g] = table->out[g];
  table->sa[g] = cutlass::make_cute_packed_stride(typename Hopper<op>::SA{}, {M, K, 1});
  table->sb[g] = cutlass::make_cute_packed_stride(typename Hopper<op>::SB{}, {N, K, 1});
  table->sd[g] = cutlass::make_cute_packed_stride(typename Hopper<op>::SD{}, {M, N, 1});
}

// CUTLASS emits no stores for empty groups or rows owned by a peer. Clear
// exactly those ranges. In the balanced case this avoids a full dW write.
template<Product op>
__global__ void clear_inactive(const typename Hopper<op>::Directory* table,
                               const int32_t* ids, int e, int64_t wide8, int4* out) {
  constexpr bool outer = op == Product::WeightGrad;
  int group = blockIdx.z;
  int row = blockIdx.y;
  if (outer ? cute::get<0>(table->shapes[group]) != 0
            : ids[row] >= 0 && ids[row] < e) return;
  int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < wide8)
    out[(int64_t(group) * gridDim.y + row) * wide8 + i] = make_int4(0, 0, 0, 0);
}

// XLA's PJRT client can omit the scratch allocator for typed custom
// calls. Keep ownership on the same CUDA stream as the matrix products.
struct Temporary {
  cudaStream_t stream;
  void* ptr = nullptr;
  cudaError_t release() {
    if (!ptr) return cudaSuccess;
    auto status = cudaFreeAsync(ptr, stream);
    if (status == cudaSuccess) ptr = nullptr;
    return status;
  }
  ~Temporary() { release(); }
};

template<Product op>
ffi::Error hopper(cudaStream_t stream,
                  Buffer a, Buffer b, Labels ids, Buffer out) {
  using Traits = Hopper<op>;
  using Gemm = typename Traits::Gemm;
  constexpr bool outer = op == Product::WeightGrad;
  int m = ids.dimensions()[0];
  int e = outer ? out.dimensions()[0] : b.dimensions()[0];
  int n = out.dimensions()[1];
  int d = outer ? out.dimensions()[2] : a.dimensions()[1];
  Temporary storage{stream};
  auto status = cudaMallocAsync(&storage.ptr, sizeof(typename Traits::Directory), stream);
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  auto table = static_cast<typename Traits::Directory*>(storage.ptr);
  auto dest = static_cast<Element*>(out.untyped_data());
  index_groups<op><<<1, Traits::max_groups, 0, stream>>>(table,
        static_cast<const Element*>(a.untyped_data()), static_cast<const Element*>(b.untyped_data()),
        ids.typed_data(), dest, m, e, n, d);
  status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  const int wide8 = (outer ? d : n) / 8;
  dim3 grid((wide8 + 255) / 256, outer ? n : m, outer ? e : 1);
  clear_inactive<op><<<grid, 256, 0, stream>>>(table, ids.typed_data(), e, wide8,
                                                reinterpret_cast<int4*>(dest));
  status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  int gpu;
  status = cudaGetDevice(&gpu);
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  cutlass::KernelHardwareInfo info{};
  info.device_id = gpu;
  status = cudaDeviceGetAttribute(&info.sm_count, cudaDevAttrMultiProcessorCount, gpu);
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));

  typename Gemm::Arguments args{
    cutlass::gemm::GemmUniversalMode::kGrouped,
    {e, table->shapes, nullptr},
    {table->a, table->sa, table->b, table->sb},
    {{1.0f, 0.0f}, table->src, table->sd, table->out, table->sd},
    info};
  Temporary workspace{stream};
  status = cudaMallocAsync(&workspace.ptr, Gemm::get_workspace_size(args), stream);
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  Gemm call;
  auto s = call.can_implement(args);
  if (s == cutlass::Status::kSuccess) s = call.initialize(args, workspace.ptr, stream);
  if (s == cutlass::Status::kSuccess) s = call.run(stream);
  if (s != cutlass::Status::kSuccess) return ffi::Error::Internal(cutlassGetStatusString(s));
  status = workspace.release();
  if (status == cudaSuccess) status = storage.release();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}
#endif

template <Product op>
ffi::Error project(cudaStream_t stream, Buffer a, Buffer b, Labels ids, Buffer out) {
#ifdef ERYTHRO_CUTLASS
  int e = op == Product::WeightGrad ? out.dimensions()[0] : b.dimensions()[0];
  if (a.element_type() == ffi::BF16 && e <= Hopper<op>::max_groups &&
      ids.dimensions()[0] <= 65535 && out.dimensions()[1] <= 65535 &&
      a.dimensions()[1] % 8 == 0 && out.dimensions()[1] % 8 == 0 &&
      (op != Product::WeightGrad || out.dimensions()[2] % 8 == 0))
    return hopper<op>(stream, a, b, ids, out);
#endif
  if (a.element_type() == ffi::BF16) launch<op, B>(stream, a, b, ids, out);
  else launch<op, float>(stream, a, b, ids, out);
  const auto status = cudaGetLastError();
  if (status != cudaSuccess) return ffi::Error::Internal(cudaGetErrorString(status));
  return ffi::Error::Success();
}

ffi::Error forward(cudaStream_t stream, Buffer x, Buffer w, Labels ids, Result y) {
  if (!compatible(x, w, ids, *y)) return ffi::Error::InvalidArgument("invalid expert shapes");
  return project<Product::Forward>(stream, x, w, ids, *y);
}

ffi::Error backward(cudaStream_t stream, Buffer x, Buffer w, Labels ids,
                    Buffer dy, Result dx, Result dw) {
  if (!compatible(x, w, ids, dy) || !same(x, *dx) || !same(w, *dw))
    return ffi::Error::InvalidArgument("invalid expert gradient shapes");
  auto status = project<Product::InputGrad>(stream, dy, w, ids, *dx);
  if (status.failure()) return status;
  return project<Product::WeightGrad>(stream, dy, x, ids, *dw);
}
}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_group, forward,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Buffer>().Arg<Buffer>().Arg<Labels>()
        .Ret<Buffer>());

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    erythro_group_vjp, backward,
    ffi::Ffi::Bind().Ctx<Stream>().Arg<Buffer>().Arg<Buffer>().Arg<Labels>()
        .Arg<Buffer>().Ret<Buffer>().Ret<Buffer>());
