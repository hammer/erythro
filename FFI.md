# Call a native kernel from a Blood trace

Use [the CPU setup](VALIDATION.md#install-the-jax-cpu-environment) and a C++17 compiler with its standard library headers. The test builds a temporary shared library against the installed jaxlib headers. It runs on one CPU device.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m unittest test_ffi
./erythro ffi-remat | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
```

[The CPU example](ffi_gate.cc) implements a masked squared ReLU gate and a squared norm. [The test](test_ffi.py) compares the residual output, scalar loss, input gradient and weight gradient against independent JAX expressions with mixed, disabled and fully enabled masks. It repeats each calculation with activation checkpointing. The gate checks that XLA actually supplies the same buffer for its first input and output.

## Run the same check on one H100

Use [the GPU environment](BELAY.md#set-up-one-h100-host) with the CUDA toolkit on the host. Build against the headers from the Python environment that will load the library.

```sh
include=$(.venv/bin/python -c 'import jax; print(jax.ffi.include_dir())')
build=$(mktemp -d)
/usr/local/cuda/bin/nvcc -O2 -std=c++17 --expt-relaxed-constexpr -arch=sm_90 \
  --shared -Xcompiler=-fPIC -I"$include" ffi_gate_cuda.cu -o "$build/libgate_cuda.so"
JAX_PLATFORMS=cuda,cpu .venv/bin/python test_ffi.py --cuda-library "$build/libgate_cuda.so"
```

[The CUDA implementation](ffi_gate_cuda.cu) launches the gate, squared norm and both pullbacks on the stream supplied by XLA. The test reports maximum absolute errors over all six combinations of mask and checkpoint policy. The 7 × 5 example uses one thread per gate column and a serial norm reduction. It tests native calls and gradients. Use the [Belay harness](BELAY.md) for performance measurements.

## Register a kernel through PJRT

Build the [native runtime](PJRT.md) and `blood build --release` first. The following example uses XLA headers from the build environment. The Blood process registers the compiled handlers through the [PJRT FFI extension](core/pjrt.blood) and runs without JAX or Python.

```sh
include=$(.venv/bin/python -c 'import jax.ffi; print(jax.ffi.include_dir())')
g++ -std=c++17 -shared -fPIC -isystem "$include" ffi_gate.cc -o .pjrt/libgate.so
./erythro native-ffi .pjrt "$PWD/.pjrt/libgate.so"
```

For the H100 build above, activate the [CUDA runtime](rill/README.md#measure-gpu-performance) and run `CUDA_VISIBLE_DEVICES=0 ./erythro native-ffi-cuda .pjrt "$build/libgate_cuda.so"`. Both commands check forward values and gradients with and without rematerialization. See [the native example](native_ffi.blood) for registration before compilation. Each call to `p.register_ffi(library, name, target)?` maps one exported symbol to a target.

## Bind a handler

1. Export the two typed XLA FFI handler symbols from a trusted shared library. Handler names must be ASCII identifiers. Check dimensions before reading or writing any buffer.
2. In a [Blood trace](core/ffi.blood), supply one result shape and dtype. The pullback receives all the original inputs, then the result cotangent. It returns one gradient per floating input in order. Both handlers receive the same scalar attributes.
3. For the JAX host, explicitly register both symbols on each process before compiling. The host retains the library for the lifetime of the process. Start a new process after rebuilding it.

```blood
let norm = FfiCall { target: "erythro_norm2", backward: "erythro_norm2_vjp" }
let loss = norm.apply([x], [], .F32)
let dx = grad(loss, [x])[0]
```

```python
from pathlib import Path

from host import register_ffi_target

library = Path("./libgate.so")
register_ffi_target(library, "erythro_norm2")
register_ffi_target(library, "erythro_norm2_vjp")
```

The optional `layouts` field gives one minor-to-major permutation per input and one for the output. Omit it for row-major order. The backward pass uses the same orders. An optional `alias: .Some(i)` asks XLA to reuse operand `i` for the result, which requires identical shape, dtype and layout. XLA can copy a still-live input to preserve it for reverse mode. Entry-point donation is separate.

The [host](host.py) uses JAX's typed registration API version 1. [The lowering](core/ffi.blood) emits StableHLO `api_version = 4` with a dictionary `backend_config` for F32 and I64 attributes. This interface supports pure calls and first derivatives. It excludes batching via `vmap`, higher derivatives, side effects and multiple forward results. Existing [linked Grug kernels](packed.py) continue to use JAX lowering. See [issue #6](https://github.com/hammer/erythro/issues/6) for the remaining work.
