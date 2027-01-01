# Replace a training kernel

The [Blood linker](../../core/linker.blood) swaps a training operation while keeping the held-out scorer fixed. [Build Hemax](../../docs/PJRT.md#build-and-run-on-linux-x86-64) first. Paths resolve from the working directory. Run from the repository root with trusted inputs.

## Compare a StableHLO function with the built-in gradient

When a token appears twice, both occurrences must contribute to its embedding gradient. [embedding.mlir](embedding.mlir) adds those contributions with a scatter. The [paired recipe](../recipes/kernels.json) runs the built-in and linked versions on identical inputs for six updates per seed.

```sh
./hemax emit kernels '{"compute":"fp32","linked_embedding":true}'
./hemax compare .pjrt examples/recipes/kernels.json
./scripts/checks/check_kernels.sh .pjrt
```

Expect two ties on CPU. The [check](../../scripts/checks/check_kernels.sh) then substitutes [a deliberately wrong gradient](zero.mlir) at the same path. This must change the result and invalidate an earlier checkpoint.

For a single FP32 run, put the binding in the training object. For Hemax’s default BF16 setting use [embedding_bf16.mlir](embedding_bf16.mlir) instead. It adds repeated rows in FP32 and rounds once at the end.

```sh
model='{"compute":"fp32","linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding.mlir"}]}'
./hemax plan "{\"training\":$model}"
./hemax probe native .pjrt "$model" '{"steps":6,"seeds":[31]}'
```

## Choose the signature

`./hemax emit kernels` prints the signatures for your exact model, microbatch and compute type. Supply one binding per declared symbol in `kernels`, each with a `stablehlo` file, an `ffi` object, or a [`ptx`](../../docs/PTX.md) object. Omit flags and bindings for built-in operations.

| Training flag | Required functions |
| --- | --- |
| `linked_embedding` | `embedding_vjp` takes token IDs and output gradients and returns the table gradient. |
| `linked_attention` | `packed` computes attention. `packed_vjp` returns query, key and value gradients. Bind the matching `packed_window_N` and `packed_window_N_vjp` for each requested local window. |
| `linked_loss` | `objective` returns the scalar loss and gradients for the hidden states and output projection. |

Each StableHLO file defines one entry named `@main` or the requested symbol. Inside `module { ... }`, add `func.func private` helpers with static tensor signatures and use `func.call` or `call` between them. [This BF16 example](embedding_helpers.mlir) calls a private scatter function that accumulates in FP32. The two-device check in `./scripts/checks/check_kernels.sh` compares its held-out loss with the built-in gradient.

The [importer](../../core/kernel_text.blood) checks the entry signature and gives each helper a binding-specific name. Use simple ASCII identifiers. Calls may refer to later definitions. Duplicate names, recursion, external references, sharding directives and custom calls fail at import. The caller owns the mesh. XLA verifies the operations and types at each call site at compile time. With `check_finite`, a nonfinite kernel output is reported at the call boundary. Verify each function separately to locate errors inside it.

## Try a typed CPU handler

[embedding.cc](embedding.cc) implements the same pullback in a shared library. Set `include` to the [XLA FFI header directory](../../docs/FFI.md#register-a-kernel-through-pjrt) and compile the example with a C++17 compiler.

```sh
g++ -std=c++17 -shared -fPIC -isystem "$include" examples/kernels/embedding.cc -o .pjrt/embedding.so
model='{"compute":"fp32","linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ffi":{"platform":"cpu","library":"./.pjrt/embedding.so","handler":"hemax_embedding_vjp"}}]}'
./hemax train .pjrt "{\"training\":$model}" --allow-ffi
./scripts/checks/check_kernels.sh .pjrt .pjrt/embedding.so
```

Review the library before passing `--allow-ffi`. Loading it executes native code. Put this flag last for training or comparisons, or after the trial argument for `./hemax probe native`. `hemax plan` reads the library for the graph fingerprint without loading it.

Use a matching platform. The gate accepts a single device. See the sharding rules below for embeddings and expert projections. Handlers must validate shapes and dtypes. Buffers default to compact row-major order. For explicit layouts, attributes or aliasing, set `options` inside `ffi`. For instance, the [gate](../../cli/native_ffi.blood) takes a column-major matrix, a weight vector and a mask. The handler checks that the result reuses the first input buffer.

```json
{
  "layouts": [[0, 1], [0], [0], [0, 1]],
  "attributes": [
    {"Float": {"key": "scale", "value": 0.75}},
    {"Integer": {"key": "enabled", "value": 2}}
  ],
  "alias": 0
}
```

List minor-to-major permutations for each input and then each result. Attributes use F32 and I64. An alias requires one result of the same shape, dtype and layout as the specified input. Declare the backward handler separately. For this gate the pullback uses the same attributes, layouts `[[0,1],[0],[0],[0,1],[0,1],[0]]` and no alias. It takes the three original inputs and a matrix cotangent, then returns the matrix and weight gradients. Run [the FFI checks](../../docs/FFI.md#register-a-kernel-through-pjrt) to exercise the gate through both call paths.

## Try a zero-`nvcc` Blood-PTX kernel

On NVIDIA GPUs, Hemax can also emit PTX directly in Blood and register it in-process without `nvcc`, XLA headers or an external `.so` ([PTX guide](../../docs/PTX.md)). Built-in PTX bindings need no `--allow-ffi` flag and keep `HEMAX_PJRT_CACHE_DIR` executable caching enabled:

```sh
./scripts/checks/check_kernels.sh --check-spills --ptx all --arch sm_90
model='{"compute":"fp32","donate":true,"linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ptx":{"builtin":"embedding_vjp"}}]}'
CUDA_VISIBLE_DEVICES=0 ./hemax train-cuda .pjrt "{\"training\":$model}"
```

Custom PTX loaded from `"file"` or `"source"` requires `--allow-ffi` plus a declarative `entry`, `block`, `grid` and `params` spec.

## Reuse after a rebuild

For a dynamically linked handler, list each dependency that can change the calculation. Use the actual file paths the loader resolves on this host. For example, this binding fingerprints a wrapper and its embedding implementation.

```json
{
  "symbol": "embedding_vjp",
  "ffi": {
    "platform": "cpu",
    "library": "./wrapper.so",
    "handler": "dispatch",
    "dependencies": ["./libtable.so"]
  }
}
```

`plan` reads the handler and listed files without loading them. Changing their bytes changes the graph identity and invalidates earlier checkpoints. Before registration the client rechecks those files and rejects a different fingerprint at an already used path. The fingerprint detects changes in trusted inputs. It cannot verify provenance or discover dependencies. List transitive dependencies as well. An unlisted library can silently change an update without changing the graph. Keep files immutable during execution, pin the loader environment and restart the process after each rebuild. XLA retains registered handlers until process exit.

To measure restart costs on CPU, build Hemax, then run the following with the same XLA headers used for the example handler.

```sh
./scripts/checks/check_linker.sh .pjrt "$include"
```

This check resumes a six-update run from step three in three fresh processes per binding. It prints wall time and Hemax’s combined trace and compile time in milliseconds. Linked StableHLO and Blood-owned [PTX bindings](../../docs/PTX.md) can reuse the executable cache. Registering an external shared-library FFI handler disables executable caching for the whole client. Compare end-to-end restart time when choosing a kernel for short trials. The check also replaces just the dependency at the same path, verifies that training changes and the old checkpoint fails, then restores the original file and verifies an identical final checkpoint.

## Use the linker from Blood

To introduce a new operation, name its forward function and first-order pullback in a trace.

```blood
let op = LinkedCall { target: "product", backward: "product_vjp" }
let y = op.apply([x, w], x.shape(), .F32)
let g = grad(y.total().scale(3.0), [x, w])
let caller = freeze([y.named("y"), g[0].named("dx"), g[1].named("dw")]).lower()
```

Here `product` takes `x` and `w` and returns one tensor. The pullback receives `x`, `w` and the output cotangent. It returns one gradient per floating input in order. Each name has one static signature per program. Only functions used by the trace require bindings. See [the runnable product check](../../cli/native.blood) and [packed attention](../../core/packed.blood). For a custom derivative of an existing operation use `Tensor.custom_vjp`.

For in-memory code, `link_artifact` takes an artifact and a list of `Kernel.StableHlo(symbol, source)` or `Kernel.Ffi(symbol, target, FfiOptions {})` values. Register any FFI targets before preparing the graph. The [training check](../../cli/link_probe.blood) builds attention, its pullback and the loss as separate Blood programs and compares every update output. For file bindings, [`link_files` and `Pjrt.prepare_linked`](../../pjrt/kernel_files.blood) handle linking and registration.

## Compare embedding implementations on H100

Build Hemax in release mode, install the [CUDA plugin](../../docs/PJRT.md) in `.pjrt` and set `include` to the XLA FFI header directory. The driver needs Python and NumPy. All updates run in native Blood processes.

~~~sh
./scripts/checks/check_kernels.sh --check-spills "$include" all
nvcc -std=c++17 -O3 -arch=sm_90 -Xcompiler -fPIC -shared -I"$include" \
  examples/kernels/embedding_cuda.cu -o .pjrt/embedding_cuda.so
python scripts/train/bench_linker.py --cuda --pjrt-dir .pjrt --ffi .pjrt/embedding_cuda.so --devices 1 2 8 --timing
python scripts/train/bench_linker.py --cuda --pjrt-dir .pjrt --ffi .pjrt/embedding_cuda.so --devices 1 --profile-dir /tmp/embedding-hlo
~~~

The timing command starts with the paired recipe, tests the MoE mesh and forces repeated IDs on each shard. It compares the entire optimizer state, including the first moment which contains the embedding gradient, and all expert counts. It then runs three alternating pairs of cold and fresh-process restart trials for each implementation. Each trial has ten warmup steps and 100 synchronized measurements. Cold means an empty Hemax executable cache. Driver and operating-system caches may persist across trials. Use an unused directory for the separate profile command. It reports static optimized HLO instruction counts in the larger of the two compiled modules. A static count does not measure the time spent in a kernel.

| Operation | Supported layout | Limits |
|---|---|---|
| Built-in or linked StableHLO embedding | One device or a data mesh | Specialize to global microbatch shapes. |
| Built-in Blood-PTX embedding / gate ([PTX guide](../../docs/PTX.md)) | One CUDA device with FP32 or BF16 | Zero `nvcc` or external `.so`; no `--allow-ffi` required for built-ins; preserves PJRT executable caching. |
| Example CUDA embedding FFI | One device with FP32 or BF16, data mesh with FP32 | The CPU example accepts FP32. No explicit layouts, aliases or attributes on the mesh. |
| Linked gate and pullback | One device | Explicit layouts and attributes, forward alias. |
| [Linked expert projections](../../docs/MOE.md) | Local or two owners per DeepSeek stage | Use the matching expert library. Ordinary replicated training binds the library on one device. |

With P data partitions, a microbatch of B sequences of length L and hidden width W gives the FFI handler local IDs [B/P,L] and cotangents [B/P,L,W]. Each rank sums repeated rows into a complete FP32 table. The caller sums the partial tables across ranks before the optimizer update. The [CUDA example](embedding_cuda.cu) scans all token positions for each table entry. Use it for small-vocabulary validation. Its cost grows with vocabulary size even when a batch touches very few rows.
