# Erythro

**Can a faster graph compiler shorten the time between a model edit and its first useful result?**

Erythro is an experimental array compiler written in [Blood](https://blood-lang.org/). It builds a model, differentiates it, and sends a [StableHLO](https://openxla.org/stablehlo/spec) program to XLA. You can define a dense or mixture-of-experts (MoE) decoder in Blood, train it and score held-out examples on CPU without installing Python, JAX, Marin or Grug. The two-layer decoder comes from [Levanter](https://github.com/marin-community/marin/tree/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter). On eight H100s it runs the dense [Marin Belay vanilla-d512](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_tracks.py#L33-L69) training step. [blax](https://github.com/esshka/blax) inspired the project. Erythro was written from scratch.

[Run without Python](PJRT.md) · [Try an MoE](MOE.md) · [Use JAX on CPU](#try-it-on-cpu) · [Validate an edit](VALIDATION.md) · [Measure agent effort](AGENTBENCH.md) · [Reproduce Belay](BELAY.md) · [Compare architectures](SEARCH.md) · [Read the experiment log](https://github.com/hammer/erythro/issues/9) · [Follow the Marin port](https://github.com/marin-community/marin-logbooks/issues/230)

## Train and resume a mixture of experts

The [training guide](rill/README.md#follow-an-update) maps each stage of a run to its source. [Compare agent effort and execution separately](https://github.com/hammer/erythro/issues/11).

[Rill](rill/README.md) is the training library in this workspace. It uses Erythro as its compiler and PJRT runtime. Start with a [small MoE recipe](rill/examples/moe.json) to inspect the graph, collect per-step metrics, save training routes and resume from a checkpoint.

## Choose the smallest experiment that answers your question

| Goal | Entry point | Required runtime |
| --- | --- | --- |
| Inspect a proposed edit and count expert parameters | [Query the graph](VALIDATION.md) | Blood and Python |
| Train and score a single-device dense or sparse decoder | [Direct PJRT](PJRT.md) · [MoE recipes](MOE.md) | Blood, the C++ adapter and a CPU PJRT plugin |
| Change how devices exchange tokens, measure drops or substitute a kernel | [Expert dispatch](EXPERTS.md) · [Reference kernels](reference_kernels.py) | Core JAX environment |
| Confirm a candidate against Marin or reproduce the H100 comparison | [Paired search](SEARCH.md) · [Belay](BELAY.md) | JAX and the pinned Grug checkout |

The standalone decoder gathers selected expert weights. The sharded block sends activations to expert owners. They are separate experiments. The [implementation log](https://github.com/hammer/erythro/issues/10) tracks how much time each path saves.

## Train from Blood on CPU

With [Blood and the Linux build tools](PJRT.md#build-and-run-on-linux-x86-64) installed, run

```sh
blood check && blood build --release
./build_native.sh .pjrt
./erythro native-check .pjrt
./erythro native .pjrt '{"compute":"fp32","donate":true}' '{"steps":8,"seeds":[31,17,37]}'
```

For GPU experiments with the native runtime see [Rill on one NVIDIA GPU](rill/README.md#one-nvidia-gpu). The [CPU runner](native_trial.blood) compiles once per graph and reports the initial and final held-out losses for each seed. Start with these synthetic sequences to check an edit. Then [train an MoE on local bytes](PJRT.md#train-a-mixture-of-experts-on-two-files) or [call the binding from Blood](PJRT.md#use-pjrt-in-a-blood-workload).

## Can it pick the right architecture sooner?

**Keep Grug as the deciding trainer.** Grug is Marin’s JAX implementation. Use standalone Erythro to screen variants and compare individual updates. The paired experiments below use JAX’s device runtime and XLA. Several of the fastest GPU configurations also import Grug’s kernels.

The [architecture experiment](SEARCH.md) trains six small models on Levanter source code. It scores each on held-out test files. In the [first sweep](https://github.com/hammer/erythro/issues/9#issuecomment-8239667783) Erythro and Grug agreed on all 15 pairwise choices. With [a different seed](https://github.com/hammer/erythro/issues/9#issuecomment-8239881206) they agreed on nine. Grug preferred the attention output gate. Erythro narrowly preferred the base model. The two sweeps each took about 56 seconds per trainer on eight H100s. Repeating Grug changed two rankings even at fixed seed. Carry several finalists into confirmation runs.

**Replicate before ranking.** [Reusing one executable across five initializations](https://github.com/hammer/erythro/issues/2#issuecomment-8240231686) let both trainers test six designs, 30 trials in all, in about 39 seconds each. The extra initializations added less than four seconds because each run used only 24 updates. Both trainers put the gate first on mean loss. Use [batch shuffling](SEARCH.md#repeat-initialization-without-paying-for-compilation-again) to vary training order while keeping the same examples and initial weights.

[The AdamW bridge](SEARCH.md#hand-a-trained-state-back-to-grug) also lets Grug continue an Erythro trajectory. An independent Grug run is still needed to assess the effect of changing trainers.

## Where does Erythro save time or memory?

The [matched systems test](https://github.com/hammer/erythro/issues/6#issuecomment-8239627516) holds FlashAttention-4 (FA4) fixed. All rows use fresh synthetic tokens, BF16, batch 128 and length 4,096 on eight H100s. The median covers 32 synchronized updates after five warmups. Each row had its own Grug control.

| Erythro configuration | Step | Grug step | Estimated GiB per GPU | Grug GiB |
| --- | ---: | ---: | ---: | ---: |
| Unrolled, linked attention | 61.00 ms | 65.59 ms | 16.39 | 3.82 |
| Also link loss and embedding gradient | **52.57 ms** | 64.94 ms | 10.56 | 3.82 |
| Also loop over layers | 65.18 ms | 64.61 ms | 3.83 | 3.82 |
| Also reduce the loss tile to 2,048 | 65.81 ms | 64.32 ms | **2.56** | 3.82 |

The speedup persisted for [720 updates](https://github.com/hammer/erythro/issues/6#issuecomment-8240338219). With the unrolled decoder and three linked kernels, the median was **53.40 ms versus 65.76 ms** for Grug. That saved 18.8% in step time and used 2.76 times the estimated memory. The distance between the final weights reached 74.3% of the Grug weight norm despite nearly equal losses on random data.

For a smaller footprint, a follow-up with the layer loop and a 4,096-column tile used **2.56 GiB** at 65.07 ms versus 64.30 ms for Grug over 60 timed updates. Grug kept its release loss tile throughout. Compilation, input preparation and validation are outside these timers.

[Two-way replay](https://github.com/hammer/erythro/issues/2#issuecomment-8239801932) found that even from identical weights and moments, individual updates can differ substantially. Disabling XLA excess precision on both trainers shrank some discrepancies and also moved the Grug control. Track gradient drift and rankings alongside speed. The [release data test](BELAY.md#what-would-qualify-as-a-belay-comparison) remains open.

## Choose the experiment that matches your edit

| What changes? | What to try |
| --- | --- |
| New Blood-only idea | [Check the graph, train and score on CPU](VALIDATION.md). Try the per-channel residual scale. |
| Architecture or optimizer | [Run a candidate sweep](SEARCH.md). Try [attention variants, packed convolution and grouped MuonH](VARIANTS.md). |
| Query scaling | `--runtime-scale --edit 1.125 --edit 0.875`. Both trainers [reuse compiled executables](https://github.com/hammer/erythro/issues/2#issuecomment-8238976977). |
| Layer stack | `--scan-layers` shrinks a uniform graph. On [eight warm static edits](https://github.com/hammer/erythro/issues/2#issuecomment-8239140287) at fixed shape, Erythro reached two updates in 2.08 s versus 2.44 s for Grug. |
| Optimizer source | `.venv/bin/python edit_workflow.py` includes the Blood rebuild. [Two CPU source changes](https://github.com/hammer/erythro/issues/2#issuecomment-8238559526) favored Grug. |
| Arrays and gradients | [Check custom derivatives, loops, rematerialization, distributed shards and Block AttnRes](ARRAYS.md). |
| GPU kernels | [Bind a CPU or CUDA function and its pullback](FFI.md). |
| Expert parallelism | [Compare routing, capacity drops, gradients and optimizer state](EXPERTS.md). Check [MXFP8 encoding and simulated products](MXFP8.md) separately. |

## Try it on CPU

For the JAX-free setup, follow [the direct PJRT guide](PJRT.md). For the core JAX environment, use Linux x86-64, [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28) with its standard library, Clang 18, Python 3.12 and uv. The core example needs no Marin checkout, pretrained weights, GPU or cloud account.

```sh
git clone https://github.com/hammer/erythro.git
cd erythro
blood check && blood lint
blood test && blood test --engine native
blood build --release
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
source .venv/bin/activate
python verify.py --config '{"compute":"fp32","model":{"variants":{"layer_scale":true}}}'
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 python -m unittest discover
```

The [validation command](VALIDATION.md) reports each stage as JSON. Look for the initial and final held-out loss in the last record. The test suite uses eight logical CPU devices to exercise partitioning. They share one machine. To try [the differentiation example](workloads.blood), run the following from the checkout.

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

## How a training step reaches XLA

```mermaid
flowchart TD
  A["Blood model and optimizer"] --> B["Typed equations and derivatives"]
  B --> C["StableHLO with mesh layouts"]
  C -->|Blood FFI| P["PJRT C API on CPU or a single GPU"]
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
| [Tracing](trace.blood) and [differentiation](autodiff.blood) | Tensor handles refer to equations in a scoped tape. Reverse mode sums contributions where values are reused. Forward mode transposes the pullback again. |
| [Batching](program.blood), [layer scan](layer_scan.blood) and [update loop](scan.blood) | Map the same leading axis over operands, differentiate a uniform layer stack, or repeat an already differentiated optimizer step over batches. |
| [Decoder](llama.blood) and [training](training.blood) with [AdamW](optimizer.blood) | Packed examples, rotary positions, grouped queries, weighted cross-entropy, gradient accumulation, clipping and scheduled AdamW. |
| [Lowering](stablehlo.blood), [sharding](sharding.blood), [Blood FFI](pjrt.blood), [Python PJRT](direct.py) and [JAX runtime](host.py) | Build the module, describe layouts, check buffers and hand the program to the selected runtime. Donated state buffers must be replaced with returned buffers. |
| [Kernel calls](packed.blood), [linker](linker.py), [Grug adapters](packed.py) and [independent check](check_attention.py) | Link the selected Grug forward and backward functions, then check outputs and all three gradients against NumPy. |

For smaller workloads, see [Snowball expert routing](snowball.blood), [Mochi policy loss and Muon](workloads.blood), and the [original Levanter CPU results](RESULTS.md) with their [own pinned checkout](REPRODUCE.md).

## Scope

The examples use static shapes and trusted inputs. The paired Belay trainer runs in one process. The [distributed runtime](ARRAYS.md) has exercised a donated update, embedding gradients and a small decoder across two hosts. Use valid token IDs and contiguous documents with distinct segment IDs for linked FA4. The first-order layer loop is specific to a uniform decoder stack. General Python tracing, arbitrary loop differentiation, multi-host Belay training, distributed checkpoints and a full MoE Belay run remain open.

Blood is pre-alpha. The direct adapter pins the OpenXLA C API. The JAX runtime and kernel linker use version-sensitive JAX and MLIR interfaces. Use [the pinned setup](BELAY.md) for comparisons. [Issue #1](https://github.com/hammer/erythro/issues/1) tracks training and validation on the actual Belay data.
