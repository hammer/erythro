# Replace a training kernel

The [Blood linker](../../core/linker.blood) swaps a training operation while keeping the held-out scorer fixed. [Build Erythro](../../PJRT.md#build-and-run-on-linux-x86-64) and [Rill](../../rill/README.md#first-run) first. Paths resolve from the working directory. Run from the repository root with trusted inputs.

## Compare a StableHLO function with the built-in gradient

When a token appears twice, both occurrences must contribute to its embedding gradient. [embedding.mlir](embedding.mlir) adds those contributions with a scatter. The [paired recipe](../../rill/examples/kernels.json) runs the built-in and linked versions on identical inputs for six updates per seed.

```sh
./erythro kernels '{"compute":"fp32","linked_embedding":true}'
./rill/run compare .pjrt rill/examples/kernels.json
./check_kernels.sh .pjrt
```

Expect two ties on CPU. The [check](../../check_kernels.sh) then substitutes [a deliberately wrong gradient](zero.mlir) at the same path. This must change the result and invalidate an earlier checkpoint.

For a single FP32 run, put the binding in the training object. For Erythro’s default BF16 setting use [embedding_bf16.mlir](embedding_bf16.mlir) instead. It adds repeated rows in FP32 and rounds once at the end.

```sh
model='{"compute":"fp32","linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","stablehlo":"examples/kernels/embedding.mlir"}]}'
./rill/run plan "{\"training\":$model}"
./erythro native .pjrt "$model" '{"steps":6,"seeds":[31]}'
```

## Choose the signature

`./erythro kernels` prints the signatures for your exact model, microbatch and compute type. Supply one binding per declared symbol in `kernels`, each with a `stablehlo` file or an `ffi` object. Omit flags and bindings for built-in operations.

| Training flag | Required functions |
| --- | --- |
| `linked_embedding` | `embedding_vjp` takes token IDs and output gradients and returns the table gradient. |
| `linked_attention` | `packed` computes attention. `packed_vjp` returns query, key and value gradients. Bind the matching `packed_window_N` and `packed_window_N_vjp` for each requested local window. |
| `linked_loss` | `objective` returns the scalar loss and gradients for the hidden states and output projection. |

Each StableHLO file defines one entry named `@main` or the requested symbol. Inside `module { ... }`, add `func.func private` helpers with static tensor signatures and use `func.call` or `call` between them. [This BF16 example](embedding_helpers.mlir) calls a private scatter function that accumulates in FP32. The two-device check in `./check_kernels.sh` compares its held-out loss with the built-in gradient.

The [importer](../../core/kernel_text.blood) checks the entry signature and gives each helper a binding-specific name. Use simple ASCII identifiers. Calls may refer to later definitions. Duplicate names, recursion, external references, sharding directives and custom calls fail at import. The caller owns the mesh. XLA verifies the operations and types at each call site at compile time. With Rill’s `check_finite`, a nonfinite kernel output is reported at the call boundary. Verify each function separately to locate errors inside it.

## Try a typed CPU handler

[embedding.cc](embedding.cc) implements the same pullback in a shared library. Set `include` to the [XLA FFI header directory](../../FFI.md#register-a-kernel-through-pjrt) and compile the example with a C++17 compiler.

```sh
g++ -std=c++17 -shared -fPIC -isystem "$include" examples/kernels/embedding.cc -o .pjrt/embedding.so
model='{"compute":"fp32","linked_embedding":true,"kernels":[{"symbol":"embedding_vjp","ffi":{"platform":"cpu","library":"./.pjrt/embedding.so","handler":"erythro_embedding_vjp"}}]}'
./rill/run train .pjrt "{\"training\":$model}" --allow-ffi
./check_kernels.sh .pjrt .pjrt/embedding.so
```

Review the library before passing `--allow-ffi`. Loading it executes native code. Put this flag last for Rill training or comparisons, or after the trial argument for `./erythro native`. Rill’s `plan` reads the library for the graph fingerprint without loading it.

Use one device and a matching platform. Handlers must validate shapes and dtypes. Buffers default to compact row-major order. For explicit layouts, attributes or aliasing, set `options` inside `ffi`. For instance, the [gate](../../native_ffi.blood) takes a column-major matrix, a weight vector and a mask. The handler checks that the result reuses the first input buffer.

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

List minor-to-major permutations for each input and then each result. Attributes use F32 and I64. An alias requires one result of the same shape, dtype and layout as the specified input. Declare the backward handler separately. For this gate the pullback uses the same attributes, layouts `[[0,1],[0],[0],[0,1],[0,1],[0]]` and no alias. It takes the three original inputs and a matrix cotangent, then returns the matrix and weight gradients. Run [the FFI checks](../../FFI.md#register-a-kernel-through-pjrt) to exercise the gate through both call paths.

Changes to library bytes affect the graph fingerprint. Keep libraries immutable during a run and start a fresh process after rebuilding. The fingerprint covers the file itself and excludes its transitive dependencies. Registering a handler disables executable caching for that client.

## Use the linker from Blood

To introduce a new operation, name its forward function and first-order pullback in a trace.

```blood
let op = LinkedCall { target: "product", backward: "product_vjp" }
let y = op.apply([x, w], x.shape(), .F32)
let g = grad(y.total().scale(3.0), [x, w])
let caller = freeze([y.named("y"), g[0].named("dx"), g[1].named("dw")]).lower()
```

Here `product` takes `x` and `w` and returns one tensor. The pullback receives `x`, `w` and the output cotangent. It returns one gradient per floating input in order. Each name has one static signature per program. Only functions used by the trace require bindings. See [the runnable product check](../../native.blood) and [packed attention](../../core/packed.blood). For a custom derivative of an existing operation use `Tensor.custom_vjp`.

For in-memory code, `link_artifact` takes an artifact and a list of `Kernel.StableHlo(symbol, source)` or `Kernel.Ffi(symbol, target, FfiOptions {})` values. Register any FFI targets before preparing the graph. The [training check](../../rill/model/link_probe.blood) builds attention, its pullback and the loss as separate Blood programs and compares every update output. For file bindings, [`link_files` and `Pjrt.prepare_linked`](../../core/kernel_files.blood) handle linking and registration.
