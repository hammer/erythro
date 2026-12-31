# Erythro

**Can a faster graph compiler shorten the time between a model edit and its first useful result?**

Erythro is an experimental array compiler written in [Blood](https://blood-lang.org/). It builds a model, differentiates it, and sends a [StableHLO](https://openxla.org/stablehlo/spec) program to XLA. On CPU it trains a two-layer decoder ported from [Levanter](https://github.com/marin-community/marin/tree/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter). On eight H100s it runs the dense [Marin Belay vanilla-d512](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_tracks.py#L33-L69) training step. [blax](https://github.com/esshka/blax) inspired the project. Erythro was written from scratch.

[Run a first example](#try-it-on-cpu) · [Reproduce Belay](BELAY.md) · [Read the experiment log](https://github.com/hammer/erythro/issues/2) · [Follow the Marin port](https://github.com/marin-community/marin-logbooks/issues/230)

## What got faster?

The biggest GPU gain came from **reusing Marin’s attention kernel**. In a [four-way test](https://github.com/hammer/erythro/issues/2#issuecomment-8238773044), linking Grug’s FlashAttention-4 (FA4) into Erythro more than halved the time per step. Grug is Marin’s JAX implementation of the training recipe. Both paths still use JAX’s device runtime and the same XLA compiler.

| Eight H100s, one [720-step synthetic run](https://github.com/hammer/erythro/issues/2#issuecomment-8238836665) | Erythro with linked FA4 | Grug with FA4 |
| --- | ---: | ---: |
| Median step after five warmups | **61.39 ms** | 65.57 ms |
| Token positions per second at that median | **8.54 million** | 8.00 million |
| Estimated memory per GPU | 16.39 GiB | **3.82 GiB** |

The run used 35.7 million parameters, BF16 compute, batch 128 and sequence length 4,096. Each update synchronized before the next. The timings exclude compilation, input preparation and validation. Memory is XLA’s estimate. The two implementations received identical random tokens and started from identical weights.

**Keep JAX for production.** In that run the distance between the final weights was 69% of the Grug weight norm. [Matched replays](https://github.com/hammer/erythro/issues/2#issuecomment-8239078859) also found differences larger than Grug’s own repeat variation on individual updates. Matching training loss alone would miss them. The release training stream and all 16 Paloma validation splits are still untested.

## Choose the experiment that matches your edit

| What changes? | What to try | Measured result |
| --- | --- | --- |
| Query scaling | `--runtime-scale --edit 1.125 --edit 0.875` | After the first compile, [two GPU updates](https://github.com/hammer/erythro/issues/2#issuecomment-8238976977) took 121 ms for Erythro and 131 ms for Grug. Both skip compilation. |
| A short trial requiring recompilation | `--attention gpu_fa4_cute --link-attention --scan-layers` | Across [eight warm static edits](https://github.com/hammer/erythro/issues/2#issuecomment-8239140287), Erythro reached two updates in 2.08 s versus Grug’s 2.44 s. The edits forced recompilation at fixed shape. |
| A full-length training run | `--attention gpu_fa4_cute --link-attention` | Fastest sustained step tested. Adding `--scan-layers` cut estimated memory to 9.72 GiB but increased the median step to 71.8 ms in the short run. |
| Optimizer source | `.venv/bin/python edit_workflow.py` | [Two tiny CPU source edits](https://github.com/hammer/erythro/issues/2#issuecomment-8238559526) favored Grug after charging for Blood rebuilds. The two depth changes favored Erythro. |

The loop matters most when XLA must compile a new graph. For the same eight static edits with the layers unrolled, Erythro took [3.56 s through two updates](https://github.com/hammer/erythro/issues/2#issuecomment-8238976977) against Grug’s 2.50 s. The loop brought Erythro down to 2.08 s.

At 24 layers, [a CPU probe](https://github.com/hammer/erythro/issues/2#issuecomment-8238417436) found that the loop cut graph construction through parsing from 134 to 11 ms. Converting that text to MLIR bytecode added more time than it saved, so direct compilation still takes text. A small graph can still be expensive to run. With the original materialized attention, switching on the loop at full length slowed Erythro from 142 to 709 ms per step. Keep this combination for diagnosis.

Follow the [Belay guide](BELAY.md) for the pinned Marin checkout, extra packages, runnable comparisons and measurement definitions. The edit timers include lowering, compilation when needed, and synchronized updates. They exclude shared state initialization and data transfer. The [CPU gradient check](test_runtime.py), [edit check](check_edits.py) and [restart check](check_belay.py) need no GPU.

## Try it on CPU

Use Linux x86-64, [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library, Clang 18, Python 3.12 and uv. The core example needs no Marin checkout, pretrained weights, GPU or cloud account.

```sh
git clone https://github.com/hammer/erythro.git
cd erythro
blood check && blood lint
blood test && blood test --engine native
blood build --release
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python -m unittest test_core test_runtime
```

The eight logical CPU devices exercise partitioning. They share one machine. To try [the differentiation example](workloads.blood), run the following from the checkout.

```sh
JAX_PLATFORMS=cpu .venv/bin/python - <<'PY'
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
./erythro train '{"scan_layers":true,"runtime_scale":true}' \
  | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["mlir"])'
```

Look for two `stablehlo.while` operations. The first walks the layers forward, saving each layer’s input. The other walks them backward and recomputes each layer before applying its gradient rule.

## How a training step reaches the GPU

```mermaid
flowchart TD
  A["Blood model and optimizer"] --> B["Typed equations and derivatives"]
  B --> C["StableHLO with mesh layouts"]
  C -->|Built-in attention| D["XLA compilation"]
  C -->|Linked attention| E["MLIR linker"]
  F["Grug attention and backward pass via JAX"] --> E
  E --> D
  D --> G["Reusable executable on CPU or GPU"]
```

| Start here | What to read |
| --- | --- |
| [Tracing](trace.blood) and [differentiation](autodiff.blood) | Tensor handles refer to equations in a scoped tape. Reverse mode sums contributions where values are reused. Forward mode transposes the pullback again. |
| [Batching](program.blood), [layer scan](layer_scan.blood) and [update loop](scan.blood) | Map the same leading axis over operands, differentiate a uniform layer stack, or repeat an already differentiated optimizer step over batches. |
| [Decoder](llama.blood) and [training](training.blood) | Packed examples, rotary positions, grouped queries, weighted cross-entropy, gradient accumulation, clipping and scheduled AdamW. |
| [Lowering](stablehlo.blood), [sharding](sharding.blood) and [runtime](host.py) | Build the module, describe layouts, check buffers and hand the program to jaxlib. Donated state buffers must be replaced with returned buffers. |
| [Kernel calls](packed.blood), [linker](packed.py) and [independent check](check_attention.py) | Link the selected Grug forward and backward functions, then check outputs and all three gradients against NumPy. |

For smaller workloads, see [Snowball expert routing](snowball.blood), [Mochi policy loss and Muon](workloads.blood), and the [original Levanter CPU results](RESULTS.md) with their [own pinned checkout](REPRODUCE.md).

## Scope

The examples use static shapes, trusted inputs and one local process. Use valid token IDs and contiguous documents with distinct segment IDs for linked FA4. The first-order layer loop is specific to a uniform decoder stack. General Python tracing, arbitrary loop differentiation, multi-host training, distributed checkpoints and a full MoE Belay run remain open.

Blood is pre-alpha. The runtime and linker use version-sensitive JAX and MLIR interfaces. Use [the pinned setup](BELAY.md) for comparisons. [Issue #1](https://github.com/hammer/erythro/issues/1) tracks training and validation on the actual Belay data.
