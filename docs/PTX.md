# Pure-Blood PTX kernels and CUDA Driver runtime

Hemax can generate NVIDIA PTX directly in Blood, launch kernels through the CUDA Driver API via lazy `dlopen("libcuda.so.1")`, and register Blood-generated PTX directly with XLA/PJRT — with no `nvcc`, no C++ compiler, no `xla/ffi/api/ffi.h` headers, and no external `.so` shared libraries.

CPU-only builds link no CUDA library and need no CUDA toolkit installed.

## Packages

| Package | Role | Capabilities |
| --- | --- | --- |
| [`ptx/`](../ptx/) (`hemax_ptx`) | Pure-Blood PTX text emitters: `Target` (`sm_80`..`sm_121a`), `map_f32`, `map_bf16`, `row_sum_f32`, `warp_sum`, `warp_max`, `load4`, BF16 conversion helpers, and built-in XLA kernels (`embedding_vjp`, `embedding_bf16_vjp`, `gate`, `gate_vjp`, `norm2`, `norm2_vjp`). | Pure Blood, zero FFI |
| [`cuda/`](../cuda/) (`hemax_cuda`) | Lazy `dlopen("libcuda.so.1")` CUDA Driver API wrapper with linear `Context`, `Module`, `Buffer` handles, `cuModuleLoadDataEx` JIT error log capture, `cuFuncGetParamInfo` width validation, and `CU_LAUNCH_PARAM_BUFFER_POINTER` launches. | `cuda.DriverLib` (`libdl` only) |
| [`pjrt/ptx_ffi.c`](../pjrt/ptx_ffi.c) & [`pjrt/ptx_ffi.blood`](../pjrt/ptx_ffi.blood) | In-process C11 XLA FFI trampoline (`0.4` ABI) that dispatches registered Blood-PTX kernels on XLA's `CUstream` with per-`CUcontext` `CUmodule` caching and runtime shape/dtype/alias checks. | `hemax.PtxFfiLib` (lazy `dlopen`) |

## Audit generated PTX

Run `./hemax probe audit-ptx sm_80 all` on CPU to inspect the built-in kernels. The [static audit](../ptx/audit.blood) checks parameter loads, returns, bounds checks or thread-count contracts and BF16 instruction portability. Inspect `passed` and each entry's `issues`. [The course exercise](learn/scale.md#inspect-a-gpu-kernel-from-your-cpu) shows how to read the report. Check numerical results and performance separately on hardware.

## Emit PTX offline (CPU or GPU)

```sh
./hemax emit ptx sm_90 demo
./hemax emit ptx sm_90 gate
./hemax emit ptx sm_90 embedding
./hemax emit ptx sm_90 embedding-bf16
./hemax emit ptx sm_90 all
```

Supported targets are `sm_80`, `sm_89`, `sm_90`, `sm_90a`, `sm_100a`, `sm_120a`, and `sm_121a`. Each target selects the lowest PTX ISA version (`8.0` for `sm_80`..`sm_90a`, `8.6` for `sm_100a`, `8.7` for `sm_120a`, `8.8` for `sm_121a`) so CUDA 12.x and 13.x drivers JIT-compile cleanly.

## Register-spill check (`ptxas -v`, no `nvcc` required)

On any machine with `ptxas` installed, verify zero stack frames and zero register spills across all Blood-emitted kernels without `nvcc` or XLA headers:

```sh
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_80
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_89
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_90
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_100a
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_120a
```

## Run standalone CUDA Driver and XLA/PJRT probes on GPU

With an NVIDIA GPU and installed [CUDA PJRT plugin](PLUGINS.md#nvidia):

```sh
# 1. Standalone CUDA Driver API probe (saxpy, square, row_sum, scale_bf16; no PJRT)
CUDA_VISIBLE_DEVICES=0 ./hemax probe ptx-cuda
CUDA_VISIBLE_DEVICES=0 compute-sanitizer --tool memcheck ./hemax probe ptx-cuda

# 2. In-process XLA/PJRT PTX probe (gate + norm2 remat/alias + FP32/BF16 embedding_vjp training parity)
CUDA_VISIBLE_DEVICES=0 ./hemax probe native-ptx-cuda .pjrt
```

## Use a PTX kernel binding in training recipes

Built-in Blood-PTX kernels require no `--allow-ffi` flag and keep PJRT executable caching (`HEMAX_PJRT_CACHE_DIR`) enabled because the exact PTX source, entry symbol, grid/block configuration, and parameter bindings are hashed into Hemax's graph identity and checkpoint fingerprint.

```sh
model='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ptx":{"builtin":"embedding_vjp"}}]}'
./hemax plan "{\"training\":$model}"
CUDA_VISIBLE_DEVICES=0 ./hemax train-cuda .pjrt "{\"training\":$model}"
```

Available `builtin` names: `embedding_vjp` (FP32), `embedding_bf16_vjp` (BF16), `gate`, `gate_vjp`, `norm2`, `norm2_vjp`.

Custom PTX loaded from a file (`"file": "path/to/kernel.ptx"`) or inline string (`"source": "..."`) requires `--allow-ffi` and a declarative `entry`, `block`, `grid`, and `params` specification:

```json
{
  "symbol": "embedding_vjp",
  "ptx": {
    "file": "custom_embedding.ptx",
    "entry": "hemax_embedding_vjp",
    "block": 256,
    "grid": { "kind": "cover_ret_elems", "buffer": 0, "divisor": 256 },
    "params": [
      { "kind": "arg_ptr", "index": 0 },
      { "kind": "arg_ptr", "index": 1 },
      { "kind": "ret_ptr", "index": 0 },
      { "kind": "arg_elems_i64", "index": 0 },
      { "kind": "arg_dim_i64", "index": 1, "axis": 2 },
      { "kind": "ret_elems_i64", "index": 0 }
    ]
  }
}
```

### Grid kinds and parameter bindings

- `grid.kind`: `fixed` (`divisor` = grid_x), `cover_arg_elems`, `cover_ret_elems`, `cover_arg_dim`, `cover_ret_dim`, `arg_dim`, `ret_dim`.
- `params[].kind`: `arg_ptr`, `ret_ptr`, `arg_dim_i64`, `arg_dim_u32`, `arg_elems_i64`, `arg_elems_u32`, `ret_dim_i64`, `ret_dim_u32`, `ret_elems_i64`, `ret_elems_u32`, `attr_f32`, `attr_i64`, `const_u64`, `const_u32`, `const_f32`.

## Design notes

- **PJRT executable cache preservation:** External `.so` FFI handlers set `external_ffi = true` and disable the PJRT executable cache because opaque shared libraries can change out-of-band. Blood-owned PTX handlers keep PJRT executable caching enabled because their entire PTX source and launch descriptor are part of the hashed graph artifact.
- **No `cuInit` / `cuCtxSynchronize` inside XLA FFI:** The XLA FFI trampoline uses XLA's active `CUcontext` (`cuCtxGetCurrent`) and `CUstream` (`XLA_FFI_Stream_Get`), caching `CUmodule`/`CUfunction` per `(slot, CUcontext)` without synchronizing the device.
- **Thread safety:** XLA invokes FFI handlers from internal C++ worker threads, so handler dispatch stays in self-contained C11 + `pthread_mutex_t` without re-entering the Blood runtime.
