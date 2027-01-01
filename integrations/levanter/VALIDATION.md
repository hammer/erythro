# Validate a decoder edit

For a trial without Python, use [the Blood FFI runner](../../docs/PJRT.md). The optional [Python PJRT host](README.md#optional-python-host-without-jax) also works without JAX. The examples below use Blood for the model, derivatives and optimizer. Python provides inputs and calls JAX and XLA to execute the program. You can run the whole CPU path without Grug or a Marin checkout.

## Install the JAX CPU environment

Use Linux x86-64, [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library, Clang 18, Python 3.12 and uv. The full test suite also needs a C++17 compiler and standard library headers for the [FFI example](../../examples/ffi/ffi_gate.cc). Run these commands from the repository root. The core example needs no Marin checkout, pretrained weights, GPU or cloud account.

```sh
blood check && blood lint
blood test && blood test --engine native
blood build hemax.main --release -o hemax
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r integrations/levanter/requirements.txt
source .venv/bin/activate
python integrations/levanter/verify.py --config '{"compute":"fp32","model":{"variants":{"layer_scale":true}}}'
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 python -m unittest discover -s integrations/levanter
python -m unittest discover -s tools
```

The [validation command](verify.py) reports each stage as JSON. Look for the initial and final held-out loss in the last record. The integration suite uses eight logical CPU devices on one machine to exercise partitioning. The final command tests [the graph query tool](../../tools/query.py) separately.

## Does the edit reach the graph?

Try a trainable per-channel scale on each attention and MLP branch. [The decoder](../../model/llama.blood) adds one to each scale parameter before multiplication. Initializing those parameters to zero preserves the first forward pass.

```sh
base='{"compute":"fp32"}'
edit='{"compute":"fp32","model":{"variants":{"layer_scale":true}}}'
python integrations/levanter/verify.py --through graph --config "$edit"
python tools/query.py --config "$base"
```

The default two-layer model has 4,960 parameters. This change adds 64, one per channel per branch per layer. Check the edited fields and parameter count. The graph ID fingerprints emitted MLIR. A different ID alone cannot establish that an edit changes predictions.

[verify.py](verify.py) prints one JSON object per stage with elapsed seconds and exits on the first failure. Stop at `check` for Blood’s static checks, `properties` for native Blood tests or `graph` to include a release rebuild, recipe checks and tracing. These stages require no accelerator. A static check alone never reads the candidate JSON. After a source edit, rebuild before calling `python tools/query.py --config`, `python integrations/levanter/standalone.py` or the binary directly.

- `./hemax emit config "$edit"` shows every resolved field. Passing an explicit `{}` selects Blood defaults, including BF16. Omitting `--config` in the validation or standalone runner selects FP32.
- `python tools/query.py --symbol Tensor.along --callers 3` gives the signature, caller count and three call sites. Use `blood show Tensor.along` to read the implementation.
- `python integrations/levanter/test_properties.py --seed 17 --cases 4` runs four generated cases against NumPy. Replay a reported failing seed with `--cases 1`. The tag list describes the traces exercised. Many distinct operations can share a tag. With the core JAX environment, add `--boundaries` and set `JAX_NUM_CPU_DEVICES=8` to run the separate numerical checks for tags omitted by the generated probe.

## Can the model train and score?

```sh
python integrations/levanter/verify.py --config "$edit"
python integrations/levanter/verify.py --through sweep --control "$base" --config "$edit"
```

The default CPU run checks selected numerical properties, the optimizer schedule and held-out scoring, then trains the candidate for eight updates. Use `--files TRAIN VALIDATION --steps 24` on either command to compare the same bytes with a vocabulary of at least 256. The sweep runs both designs with initialization seeds 31, 17 and 37. It rejects identical training graphs and mismatched compute types or data shapes, then checks the hashes of both input splits. Negative loss changes favor the candidate. A passing comparison means the experiment completed with matched inputs. The synthetic sequences count up from different starting tokens, so even a consistent win on this task is weak evidence for a research decision.

To use actual bytes, give [standalone.py](standalone.py) two separate files. This example consumes the first 3,072 training bytes and 128 validation bytes. Use different documents and check for near-duplicates yourself. The runner rejects identical files and exact matches between aligned training and validation rows. Shifted copies can still slip through.

```sh
python integrations/levanter/standalone.py \
  --config '{"model":{"vocab":256,"length":32,"batch":4,"variants":{"layer_scale":true}},"compute":"fp32","donate":true}' \
  --steps 24 --seed 31 --seed 17 --seed 37 --files model/llama.blood core/trace.blood
```

Shared weights are initialized by name and seed. Optimizer state comes from the training graph’s input ports. Each candidate reuses its compiled programs across seeds. The unrolled, forward-only scorer reports plain next-token cross-entropy, omitting the training z-loss and the final position of each row. Inspect `initial_loss` and `loss` on the same validation rows. Save the commit, resolved config, seeds and data hashes with results. Repeated tuning against these rows turns them into development data. Keep a separate test set for confirmation.

## When to use more compute

- For all Levanter integration tests, run `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 python -m unittest discover -s integrations/levanter`. Measure first builds, unchanged reruns and actual source edits separately. The stage timers include child process startup. The runner's outer startup and environment installation are extra.
- With GPU-enabled JAX and an available device, `python integrations/levanter/verify.py --through gpu --config "$edit"` adds one single-device trial after CPU validation. Remove any CPU-only JAX platform override first. The standalone runner requires fixed query scaling and no device mesh. JAX trials can opt into [the reference implementations](reference_kernels.py) with `linked_attention`, `linked_loss` and `linked_embedding`. For the Python PJRT worker, use built-in kernels or specify [native StableHLO bindings](../../examples/kernels/README.md). Use `hemax train ... --allow-ffi` for shared-library bindings. These checks never provision hardware.
- For an independent JAX kernel, use [the Python linker](linker.py). [This test](test_linker.py) binds a JAX embedding derivative without Grug and checks repeated indices against NumPy. Use [pooled transport](EXPERTS.md) to test sharded expert routing without Grug. Grug remains available for the [fused adapters](packed.py) and [comparison transport](grug_experts.py).
- For designs implemented in both trainers, run a [matched comparison](SEARCH.md). For the fixed vanilla-d512 recipe only, use the [Belay setup](BELAY.md) and `python integrations/levanter/verify.py --through belay --release-caches paths.json`. The file must contain a `train_cache` path and an `eval_cache` mapping from all 16 Paloma tags to their cache paths. This runs the GPU smoke test and then the 720-step paired baseline. It rejects candidate overrides. A new Blood-only design needs its own confirmation experiment.

Use the [paired agent benchmark](AGENTBENCH.md) to measure the effort required to produce a correct edit. A fast graph check tells you only one part of that cost.

## Where to test a change

Start with the earliest point where the bug becomes observable. Run the compiler tests with Blood alone, even on a machine with no Python environment.

```sh
blood check
blood test --engine native
blood test --engine native --seeds 128
```

The last command runs only seeded tests. It complements the ordinary suite. Use `blood test` for the VM engine and its replay and shrinking support.

| Question | Test |
| --- | --- |
| Is the model configuration valid? | [Blood recipe checks](../../model/contracts_tests.blood) and [MoE constraints](../../model/moe_tests.blood) |
| Did the compiler keep the right dtype, shape and layout through differentiation? | [Seeded Blood traces](../../core/trace_tests.blood), [mapped derivatives](../../core/properties_tests.blood) and [MoE gradient and placement tests](../../model/moe_tests.blood) |
| Does the Blood host generate the intended inputs? | [Native initializer, byte split and synthetic batch tests](../../model/native_inputs_tests.blood) |
| Does the compiled program return known values on a CPU? | [Blood checks](../../cli/native.blood) via `./hemax probe native-check .pjrt` after the [native build](../../docs/PJRT.md) |
| Does the resulting program compute the right derivatives? | [NumPy lane calculations](test_properties.py) and [an exhaustive MoE model with finite differences](test_moe.py) |
| Do the plugin, JAX and device collectives execute the same update? | [Blood trials against jaxlib](check_native.py), [all Python PJRT outputs](check_direct.py) and [sharded block comparison](test_expert_parallel.py) |

For example, a Blood test traces repeated expert selection and inspects the accumulation precision of the gradient. Checking the values also requires executing the program. The independent calculation evaluates every expert and compares individual gradients, avoiding reuse of the compiler’s derivative rules.

## Use Hemax without the decoder

For a new model, depend on [`hemax_core`](../../core/package.blood). It contains the tensor operations, automatic differentiation and StableHLO lowering with no FFI capability. Add [`hemax_pjrt`](../../pjrt/package.blood) (along with its pure-Blood dependency [`hemax_ptx`](../../ptx/package.blood)) to compile and run through PJRT, and [`hemax_model`](../../model/package.blood) to reuse the pure decoder and optimizer. The `core/`, `pjrt/` and `model/` packages use the `hemax` namespace; `ptx/` uses `ptx` (and optional [`hemax_cuda`](../../cuda/package.blood) uses `cuda`). Blood requires a direct dependency on each package you call.

After [installing PJRT](../../docs/PJRT.md), run `./scripts/checks/check_core.sh .pjrt`. The [script](../../scripts/checks/check_core.sh) creates a separate workspace containing `core/`, `ptx/` and `pjrt/` (including `pjrt/ptx_ffi.c`), checks pure tracing without FFI, then differentiates the sum of squares, compiles the gradient on CPU and checks that the input `[3, -2]` produces `[6, -4]`.

## Inspect derivatives and loops

To try [the differentiation example](../../cli/workloads.blood), run the following from the checkout.

```sh
PYTHONPATH=integrations/levanter JAX_PLATFORMS=cpu .venv/bin/python - <<'PY'
import numpy as np
from host import jit

f = jit("diff")
x = np.full((2, 3, 4), 0.25, dtype=np.float32)
out = f({"x": x, "v": np.ones_like(x)})
print({name: value.shape for name, value in out.items()})
PY
```

Expect two scalar losses, two gradients and two Hessian–vector products. The shapes are `(2,)`, `(2, 3, 4)` and `(2, 3, 4)`. Change the values and call `f` again to reuse the executable. The command below prints the training graph before XLA compilation.

```sh
./hemax emit train '{"scan_layers":true,"runtime_scale":true}' \
  | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
```

Look for two `stablehlo.while` operations. The first walks the layers forward, saving each layer’s input. The other walks them backward and recomputes each layer before applying its gradient rule.

## How a training step reaches XLA

```mermaid
flowchart TD
  A["Blood model and optimizer"] --> B["Typed equations and derivatives"]
  B --> C["StableHLO with mesh layouts"]
  C -->|Blood FFI| P["PJRT C API on a local CPU or CUDA mesh"]
  P --> D["XLA compilation"]
  C -->|Python host| H["PJRT C API or JAX runtime"]
  H --> D
  C -->|Linked kernels| E["MLIR linker"]
  F["Independent or Grug kernels via JAX"] --> E
  E --> D
  D --> G["Reusable executable on CPU or GPU"]
```

| Start here | What to read |
| --- | --- |
| [Tracing](../../core/trace.blood) and [differentiation](../../core/autodiff.blood) | Tensor handles refer to equations in a scoped tape. Reverse mode sums contributions where values are reused. Forward mode transposes the pullback again. |
| [Batching](../../core/program.blood), [layer scan](../../core/layer_scan.blood) and [update loop](../../core/scan.blood) | Map the same leading axis over operands, differentiate a uniform layer stack, or repeat an already differentiated optimizer step over batches. |
| [Decoder](../../model/llama.blood) and [training](../../model/training.blood) with [AdamW](../../model/optimizer.blood) | Packed examples, rotary positions, grouped queries, weighted cross-entropy, gradient accumulation, clipping and scheduled AdamW. |
| [Lowering](../../core/stablehlo.blood), [sharding](../../core/sharding.blood), [Blood FFI](../../pjrt/pjrt.blood), [Python PJRT](direct.py) and [JAX runtime](host.py) | Build the module, describe layouts, check buffers and hand the program to the selected runtime. Donated state buffers must be replaced with returned buffers. |
| [Kernel calls](../../core/packed.blood), [linker](linker.py), [Grug adapters](packed.py) and [independent check](check_attention.py) | Link the selected Grug forward and backward functions, then check outputs and all three gradients against NumPy. |

For smaller workloads, see [Snowball expert routing](../../model/snowball.blood), [Mochi policy loss and Muon](../../cli/workloads.blood), and the [original Levanter CPU results](RESULTS.md).

## Scope

The examples use static shapes and trusted inputs. The paired Belay trainer runs in one process. The [distributed runtime](ARRAYS.md) has exercised a donated update, embedding gradients and a small decoder across two hosts. Use valid token IDs and contiguous documents with distinct segment IDs for linked FA4. The first-order layer loop is specific to a uniform decoder stack. General Python tracing, arbitrary loop differentiation, multi-host Belay training, distributed checkpoints and a full MoE Belay run remain open.

Blood is pre-alpha. The generated Blood interface pins the OpenXLA C API. The JAX runtime and Python linker use version-sensitive JAX and MLIR interfaces. Use [the pinned setup](BELAY.md) for comparisons. [Issue #1](https://github.com/hammer/hemax/issues/1) tracks training and validation on the actual Belay data.
