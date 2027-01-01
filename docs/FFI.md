# Call a custom kernel from Blood

Build a custom kernel when you want XLA to call an operation from your own library. Ordinary Hemax builds skip this step. See the [CPU gate](../examples/ffi/ffi_gate.cc), [CUDA gate](../examples/ffi/ffi_gate_cuda.cu) and [Blood caller](../cli/native_ffi.blood). For zero-`nvcc` NVIDIA kernels generated directly in Blood, see [pure-Blood PTX kernels](PTX.md).

To substitute a kernel in an existing training recipe, use the [native linker](../examples/kernels/README.md). The examples below show how to define a new operation and its gradient in the Blood trace.

## Register a kernel through PJRT

Start with [the native setup](PJRT.md#build-and-run-on-linux-x86-64). Set `include` to a header directory containing `xla/ffi/api/ffi.h` compatible with your plugin. One source is the optional [JAX installation](../integrations/levanter/VALIDATION.md#install-the-jax-cpu-environment), with `include=$(.venv/bin/python -c 'import jax.ffi; print(jax.ffi.include_dir())')`. Only the example kernel needs those headers and a C++17 compiler.

```sh
g++ -std=c++17 -shared -fPIC -isystem "$include" examples/ffi/ffi_gate.cc -o .pjrt/libgate.so
./hemax probe native-ffi .pjrt "$PWD/.pjrt/libgate.so"
```

For an H100, activate the [CUDA runtime](TRAINING.md#measure-gpu-performance) and use the CUDA toolkit compiler.

```sh
/usr/local/cuda/bin/nvcc -O2 -std=c++17 --expt-relaxed-constexpr -arch=sm_90 \
  --shared -Xcompiler=-fPIC -I"$include" examples/ffi/ffi_gate_cuda.cu -o .pjrt/libgate_cuda.so
./scripts/checks/check_kernels.sh --check-spills "$include" ffi-gate
CUDA_VISIBLE_DEVICES=0 ./hemax probe native-ffi-cuda .pjrt "$PWD/.pjrt/libgate_cuda.so"
```

Both commands register the functions through the [PJRT FFI extension](../pjrt/pjrt.blood) and verify values and gradients with and without rematerialization across 16 repeated iterations, asserting zero leaked PJRT buffer handles via `Pjrt.live_buffers()` (and flat device peak memory on CUDA). Each command also links the same gate from a file binding and checks a mixed mask, distinct column weights, aliased output and both gradients. The [binding example](../examples/kernels/README.md#try-a-typed-cpu-handler) lists the explicit layouts and attributes. The CUDA kernels use the stream supplied by XLA. This small gate and serial reduction are correctness examples. Pass `--check-spills` to `scripts/checks/check_kernels.sh` to compile with `nvcc --ptxas-options=-v` (or `--check-spills --ptx` to assemble Blood-emitted PTX directly with `ptxas -v`) and fail on any nonzero stack frame or register spill stores/loads.

To run the same CUDA gate, norm2 and embedding pullbacks without `nvcc`, XLA headers or an external `.so` — and while keeping `HEMAX_PJRT_CACHE_DIR` executable caching enabled — use `Pjrt.register_ptx` and `hemax probe native-ptx-cuda .pjrt` ([PTX guide](PTX.md)).

## Bind a handler

1. Export typed forward and backward handlers with ASCII names. Check dimensions before reading or writing any buffer.
2. Call `p.register_ffi(library, name, target)?` for each symbol before compiling. Use a trusted library. XLA retains the handlers for the process lifetime.
3. Provide the two target names and result type in [the trace](../core/ffi.blood).

```blood
let norm = FfiCall { target: "hemax_norm2", backward: "hemax_norm2_vjp" }
let loss = norm.apply([x], [], .F32)
let dx = grad(loss, [x])[0]
```

The pullback receives the original inputs followed by the result cotangent. It returns one gradient per floating input in order. Both handlers receive the same F32 or I64 attributes. The lowering emits StableHLO `api_version = 4` with a dictionary `backend_config`. Use pure calls, one result and first derivatives. Batching via `vmap` is unsupported.

The optional `layouts` field gives one minor-to-major permutation per input and one for the output. Omit it for row-major order. The backward pass uses the same orders. An optional `alias: .Some(i)` asks XLA to reuse operand `i` for the result, which requires identical shape, dtype and layout. XLA can copy a still-live input to preserve it for reverse mode. Entry-point donation is separate.

## Independent checks

[The optional JAX test](../integrations/levanter/test_ffi.py) compares the residual output, scalar loss and both gradients against independent expressions with mixed, disabled and fully enabled masks. The gate checks input aliasing. Run with the [reference environment](../integrations/levanter/README.md) installed and use matching headers.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s integrations/levanter -p test_ffi.py
# On a CUDA host with the library built above
JAX_PLATFORMS=cuda,cpu .venv/bin/python integrations/levanter/test_ffi.py --cuda-library "$PWD/.pjrt/libgate_cuda.so"
```
