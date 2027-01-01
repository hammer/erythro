# Hemax

**[Hemax](core/)** is a differentiable array compiler and language model trainer written in [Blood](https://blood-lang.org/) for dense and mixture-of-experts models on XLA.

Our goal is to reduce the time and compute it takes to find out whether a change to a language model helps. We want researchers and coding agents to be able to understand the training code, implement an idea and check the math before committing GPUs to a long run.

## Why build a compiler and a trainer together?

A model can produce the expected loss even when the next weight update is wrong. The problem might be in a generated gradient, the way work is split across devices or the optimizer state loaded from a checkpoint.

With Hemax, you can follow one update from the model definition to the program XLA executes. You can find the first tensor where two implementations disagree, test a fix on small inputs and check that it holds across GPUs. Hemax then lets you compare designs on the same examples and random seeds.

## What’s in the repository

Hemax traces tensor operations in Blood, differentiates the graph, lowers it to [StableHLO](https://openxla.org/stablehlo/spec) and compiles both the training update and held-out scorer. It calls XLA through the [PJRT C API](docs/PJRT.md) directly from Blood. **The native training path runs on CPUs and NVIDIA GPUs without Python or JAX.**

| Component | What you’ll find |
| --- | --- |
| [Hemax core](core/) | [Array operations and gradients](docs/ARRAYS.md), graph transformations, sharding and StableHLO lowering with no FFI capability. You can [use it without the decoder](docs/VALIDATION.md#use-hemax-without-the-decoder). |
| [Hemax PTX & CUDA](ptx/) | [Pure-Blood PTX kernel emitters](docs/PTX.md) (`ptx/`, zero FFI) and lazy `dlopen("libcuda.so.1")` [CUDA Driver runtime](cuda/) (`cuda/`) with an in-process XLA FFI PTX bridge that needs no `nvcc` or external `.so` libraries. |
| [Hemax PJRT](pjrt/) | [PJRT C API bindings and runtime](docs/PJRT.md), device groups, executable cache (`HEMAX_PJRT_CACHE_DIR`), live-buffer leak checks and FFI/PTX handler registration. |
| [Hemax models](model/) | [Dense and mixture-of-experts decoders](docs/MOE.md), attention, routing, objectives, KV-cache prefill/decode graphs and optimizers with no FFI capability. [Follow one update through the source](docs/TRAINING.md#follow-an-update). |
| [Hemax tokenizer](tokenizer/) | Standalone pure-Blood Hugging Face BPE and WordLevel tokenizer with Unicode General Category/NFC tables, normalizers, pre-tokenizers and bounded per-worker piece caches (no FFI). |
| [Hemax corpus](corpus/) | Standalone pure-Blood streaming corpus packer and NPY token reader supporting `.txt`, `.jsonl`, `.jsonl.zst`, `.jsonl.gz` and native `.parquet` with document deduplication, deterministic Feistel shuffling and document packing (no FFI). |
| [Hemax trainer](train/) | [Training guide](docs/TRAINING.md): corpus preparation, run planning, [paired comparisons](docs/TRAINING.md#compare-two-training-recipes), [routing traces](docs/TRAINING.md#observe-expert-routing), [checkpoint recovery](docs/TRAINING.md#a-reproducible-edit), HF Llama export and KV-cached text generation. |
| [Hemax CLI](cli/main.blood) | Single `hemax` binary combining training and data commands (`plan`, `resolve`, `tokenize`, `prepare`, `train`, `compare`, `pipeline`, `sample`, `generate`), `doctor` plugin diagnostics, `emit` graph/PTX commands and `probe` CPU/CUDA device checks. |
| [Kernel examples](examples/kernels/README.md) | How to replace a training operation and its backward pass with StableHLO functions, [pure-Blood PTX kernels](docs/PTX.md) or [typed native handlers](docs/FFI.md), plus `ptxas` register-spill gating. |
| [Validation tools](docs/VALIDATION.md) | Tools to [locate the first differing tensor](docs/TRAINING.md#locate-a-divergence-on-cpu) or [compare two builds across four updates and a restart](docs/TRAINING.md#compare-two-builds-across-four-updates). |
| [Benchmarks](benchmarks/) | Experiments on [expert load balancing](benchmarks/balance/README.md) and [coding agent effort](benchmarks/ate/SUITE.md). |
| [Marin comparisons](integrations/levanter/README.md) | Optional Python comparisons with NumPy, JAX, Levanter and Grug, including [Belay architecture experiments](integrations/levanter/BELAY.md). |

Hemax supports two ways to train across devices. [Data parallelism](docs/TRAINING.md#local-data-parallelism) splits the batch across GPUs on one host or [multiple hosts](docs/TRAINING.md#multi-host-data-parallelism) and keeps a full copy of the model on each device. For models that exceed one GPU’s memory, the [DeepSeek pipeline](docs/PIPELINE.md) splits layers across stages on one host. Two GPUs in a stage can divide its routed experts between them. The last pair can also [split the output vocabulary](docs/PIPELINE.md#split-the-output-vocabulary).

## What we’re investigating

**Lower-precision training.** In [a Marin experiment](https://github.com/marin-community/marin/issues/13695#issuecomment-7892293451), the forward pass used four-bit activations and weights. The backward pass rounded the original values to eight bits. Hemax’s [NVFP4 and MXFP8 replay](integrations/levanter/NVFP4.md) checks which values produced each gradient and follows it through the first nonzero weight update. On a B200, all 90 matrix products in the [reduced optimizer test](integrations/levanter/NVFP4.md#measurements) matched the Blood reference. A separate test found a rounding difference of one FP32 unit in the last place. The optimizer ran on CPU. [The proposed GB200 experiment](https://github.com/marin-community/marin/issues/13695#issuecomment-8261833682) asks whether this check can catch an incorrect input to the backward pass with less GPU time than Marin’s trainer needs.

**Training across GPUs.** Hemax ran [seven updates on eight H100s](https://github.com/hammer/hemax/issues/17#issuecomment-8261147170) starting from the released 15.7B-parameter [DeepSeek-V2-Lite](docs/DEEPSEEK.md) weights. Each update used 1,024 sequences of 2,048 tokens from DCLM. In a [separate four-update run](https://github.com/hammer/hemax/issues/17#issuecomment-8260385200), recording expert routes left the final weights, Adam state and step counters unchanged.

**Zero-`nvcc` pure-Blood GPU kernels.** Hemax generates PTX directly in Blood ([`ptx/`](ptx/)), runs standalone kernels through a lazy `dlopen("libcuda.so.1")` CUDA Driver wrapper ([`cuda/`](cuda/)), and registers Blood-generated PTX directly with XLA/PJRT ([`docs/PTX.md`](docs/PTX.md)) with no `nvcc`, no C++ compiler, and no external `.so` libraries. On an H100 ([#28](https://github.com/hammer/hemax/issues/28#issuecomment-8268554238)), all ten emitted kernels assembled with zero register spills across `sm_80`–`sm_120a`, passed `compute-sanitizer --tool memcheck` with zero errors, matched FP32 and BF16 `embedding_vjp` training with zero loss delta, and preserved `HEMAX_PJRT_CACHE_DIR` executable caching across checkpoint restarts.

**Coding agent productivity.** The [ATE-Bench study](benchmarks/ate/SUITE.md) asks whether agents can complete correct experiments faster with Hemax or [PithTrain](https://arxiv.org/abs/2605.31463). [Nine Hemax edits](https://github.com/hammer/hemax/issues/17#issuecomment-8261176869) passed independent CPU replay. The [full comparison](https://github.com/hammer/hemax/issues/17#issuecomment-8261286562) remains open.

## Try it on CPU

On Linux x86-64, install [Blood 0.0.28, Clang 18 and the build tools](docs/PJRT.md#build-and-run-on-linux-x86-64). You can inspect the full DeepSeek recipe without downloading weights or installing a device plugin.

```sh
git clone https://github.com/hammer/hemax.git
cd hemax
blood build hemax.main --release -o hemax
./hemax plan examples/recipes/deepseek-v2-lite.json
```

The plan reports 15,706,484,224 parameters. The FP32 weights and Adam state alone need 175.5 GiB per replica.

To try training, run the same small model with and without a penalty for uneven expert use. The first command downloads and verifies the CPU plugin. The second uses two source files from this repository as training and validation data.

```sh
./scripts/pjrt/build_native.sh .pjrt
./hemax compare .pjrt benchmarks/balance/code.json
```

The [walkthrough](benchmarks/balance/README.md) explains how to read the expert counts and held-out loss.

[Standalone tensor program](scripts/checks/check_core.sh) · [Train on your own files](docs/PJRT.md#train-a-mixture-of-experts-on-two-files) · [Pure-Blood PTX kernels](docs/PTX.md) · [Run on NVIDIA GPUs](docs/PLUGINS.md#nvidia)

## Origins

The project grew out of [Marin’s Levanter experiments](https://github.com/marin-community/marin-logbooks/issues/230). [blax](https://github.com/esshka/blax) inspired Hemax’s compiler design, [blood-kernels](https://github.com/atbender/blood-kernels) inspired its pure-Blood PTX emitter and dynamic CUDA Driver runtime, and PithTrain inspired its focus on the effort it takes to change a trainer.
