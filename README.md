# Erythro and Rill

**[Erythro](core/)** is a differentiable array compiler written in [Blood](https://blood-lang.org/). **[Rill](rill/README.md)** is a language model trainer built on Erythro. Together they let you train and inspect dense and mixture-of-experts models on XLA.

Our goal is to reduce the time and compute it takes to find out whether a change to a language model helps. We want researchers and coding agents to be able to understand the training code, implement an idea and check the math before committing GPUs to a long run.

## Why build a compiler and a trainer together?

A model can produce the expected loss even when the next weight update is wrong. The problem might be in a generated gradient, the way work is split across devices or the optimizer state loaded from a checkpoint.

With Erythro and Rill, you can follow one update from the model definition to the program XLA executes. You can find the first tensor where two implementations disagree, test a fix on small inputs and check that it holds across GPUs. Rill then lets you compare designs on the same examples and random seeds.

## What’s in the repository

Erythro traces tensor operations in Blood, differentiates the graph and lowers it to [StableHLO](https://openxla.org/stablehlo/spec). Rill uses Erythro to compile the training update and the held-out scorer. Both call XLA through the [PJRT C API](docs/PJRT.md) directly from Blood. **The native training path runs on CPUs and NVIDIA GPUs without Python or JAX.**

| Component | What you’ll find |
| --- | --- |
| [Erythro core](core/) | [Array operations and gradients](docs/ARRAYS.md), graph transformations, sharding and StableHLO lowering with no FFI capability. You can [use it without Rill](docs/VALIDATION.md#use-erythro-without-the-decoder). |
| [Erythro PJRT](pjrt/) | [PJRT C API bindings and runtime](docs/PJRT.md), device groups, executable cache and FFI handler registration. |
| [Erythro CLI](cli/main.blood) | Commands to inspect graphs, check numerical results and probe devices. |
| [Erythro models](model/) | [Dense and mixture-of-experts decoders](docs/MOE.md), attention, routing, objectives and optimizers with no FFI capability. [Follow one update through the source](rill/README.md#follow-an-update). |
| [Erythro tokenizer](tokenizer/) | Standalone pure-Blood Hugging Face BPE and WordLevel tokenizer with Unicode General Category/NFC tables, normalizers, pre-tokenizers and bounded per-worker piece caches (no FFI). |
| [Erythro corpus](corpus/) | Standalone pure-Blood streaming corpus packer and NPY token reader supporting `.txt`, `.jsonl`, `.jsonl.zst`, `.jsonl.gz` and native `.parquet` with document deduplication, deterministic Feistel shuffling and document packing (no FFI). |
| [Rill trainer](rill/README.md) | Corpus preparation, run planning, [paired comparisons](rill/README.md#compare-two-training-recipes), [routing traces](rill/README.md#observe-expert-routing), [checkpoint recovery](rill/README.md#a-reproducible-edit), HF Llama export and text generation. |
| [Kernel examples](examples/kernels/README.md) | How to replace a training operation and its backward pass with StableHLO functions or [typed native handlers](docs/FFI.md). |
| [Validation tools](docs/VALIDATION.md) | Tools to [locate the first differing tensor](rill/README.md#locate-a-divergence-on-cpu) or [compare two builds across four updates and a restart](rill/README.md#compare-two-builds-across-four-updates). |
| [Benchmarks](benchmarks/) | Experiments on [expert load balancing](benchmarks/balance/README.md) and [coding agent effort](benchmarks/ate/SUITE.md). |
| [Marin comparisons](integrations/levanter/README.md) | Optional Python comparisons with NumPy, JAX, Levanter and Grug, including [Belay architecture experiments](integrations/levanter/BELAY.md). |

Rill supports two ways to train across devices on one host. [Data parallelism](rill/README.md#local-data-parallelism) splits the batch and keeps a full copy of the model on each device. For models that exceed one GPU’s memory, the [DeepSeek pipeline](rill/PIPELINE.md) splits layers across stages. Two GPUs in a stage can divide its routed experts between them. The last pair can also [split the output vocabulary](rill/PIPELINE.md#split-the-output-vocabulary).

## What we’re investigating

**Lower-precision training.** In [a Marin experiment](https://github.com/marin-community/marin/issues/13695#issuecomment-7892293451), the forward pass used four-bit activations and weights. The backward pass rounded the original values to eight bits. Erythro’s [NVFP4 and MXFP8 replay](integrations/levanter/NVFP4.md) checks which values produced each gradient and follows it through the first nonzero weight update. On a B200, all 90 matrix products in the [reduced optimizer test](integrations/levanter/NVFP4.md#measurements) matched the Blood reference. A separate test found a rounding difference of one FP32 unit in the last place. The optimizer ran on CPU. [The proposed GB200 experiment](https://github.com/marin-community/marin/issues/13695#issuecomment-8261833682) asks whether this check can catch an incorrect input to the backward pass with less GPU time than Marin’s trainer needs.

**Training across GPUs.** Rill ran [seven updates on eight H100s](https://github.com/hammer/erythro/issues/17#issuecomment-8261147170) starting from the released 15.7B-parameter [DeepSeek-V2-Lite](rill/DEEPSEEK.md) weights. Each update used 1,024 sequences of 2,048 tokens from DCLM. In a [separate four-update run](https://github.com/hammer/erythro/issues/17#issuecomment-8260385200), recording expert routes left the final weights, Adam state and step counters unchanged.

**Coding agent productivity.** The [ATE-Bench study](benchmarks/ate/SUITE.md) asks whether agents can complete correct experiments faster with Rill or [PithTrain](https://arxiv.org/abs/2605.31463). [Nine Rill edits](https://github.com/hammer/erythro/issues/17#issuecomment-8261176869) passed independent CPU replay. The [full comparison](https://github.com/hammer/erythro/issues/17#issuecomment-8261286562) remains open.

## Try it on CPU

On Linux x86-64, install [Blood 0.0.28, Clang 18 and the build tools](docs/PJRT.md#build-and-run-on-linux-x86-64). You can inspect the full DeepSeek recipe without downloading weights or installing a device plugin.

```sh
git clone https://github.com/hammer/erythro.git
cd erythro
blood build rill.main --release -o rill/run
./rill/run plan rill/examples/deepseek-v2-lite.json
```

The plan reports 15,706,484,224 parameters. The FP32 weights and Adam state alone need 175.5 GiB per replica.

To try training, run the same small model with and without a penalty for uneven expert use. The first command downloads and verifies the CPU plugin. The second uses two source files from this repository as training and validation data.

```sh
./scripts/pjrt/build_native.sh .pjrt
./rill/run compare .pjrt benchmarks/balance/code.json
```

The [walkthrough](benchmarks/balance/README.md) explains how to read the expert counts and held-out loss.

[Standalone tensor program](scripts/checks/check_core.sh) · [Train on your own files](docs/PJRT.md#train-a-mixture-of-experts-on-two-files) · [Run on NVIDIA GPUs](docs/PLUGINS.md#nvidia)

## Origins

The project grew out of [Marin’s Levanter experiments](https://github.com/marin-community/marin-logbooks/issues/230). [blax](https://github.com/esshka/blax) inspired Erythro’s design. PithTrain inspired Rill’s focus on the effort it takes to change a trainer.
