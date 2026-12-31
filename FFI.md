# Call a native kernel from a Blood trace

Use [the CPU setup](README.md#try-it-on-cpu) and a C++17 compiler with its standard library headers. The test builds a temporary shared library against the installed jaxlib headers. It runs on one CPU device.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m unittest test_ffi
./erythro ffi-remat | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
```

[The CPU example](ffi_gate.cc) implements a masked squared ReLU gate and a squared norm. [The test](test_ffi.py) compares the residual output, scalar loss, input gradient and weight gradient against independent JAX expressions with mixed, disabled and fully enabled masks. It repeats each calculation with activation checkpointing. The gate checks that XLA actually supplies the same buffer for its first input and output.

## Bind a handler

1. Export the two typed XLA FFI handler symbols from a trusted shared library. Handler names must be ASCII identifiers. Check dimensions before reading or writing any buffer.
2. In a [Blood trace](ffi.blood), supply one result shape and dtype. The pullback receives all the original inputs, then the result cotangent. It returns one gradient per floating input in order. Both handlers receive the same scalar attributes.
3. In Python, explicitly register both symbols on each process before compiling. The host retains the library for the lifetime of the process. Start a new process after rebuilding it.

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

The [host](host.py) uses JAX's typed registration API version 1. [The lowering](ffi.blood) emits StableHLO `api_version = 4` with a dictionary `backend_config` for F32 and I64 attributes. This interface supports pure calls and first derivatives. It excludes batching via `vmap`, higher derivatives, side effects and multiple forward results. A CUDA implementation needs compatible XLA FFI handlers, stream handling and separate tests. Existing [linked Grug kernels](packed.py) continue to use JAX lowering. See [issue #6](https://github.com/hammer/erythro/issues/6) for the remaining work.
