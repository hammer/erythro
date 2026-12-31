# Erythro and Rill

**Erythro** is an experimental machine learning compiler. **[Rill](rill/README.md)** is a training library built on top of it. Both are written in [Blood](https://blood-lang.org/) to help researchers and coding agents test language model ideas on a small budget.

## Why build them?

Which model designs deserve a long training run? One way to find out is to try many ideas on tiny models first. When training takes only seconds, building the computation graph and checking that an edit did what you intended can take most of the time.

**Erythro aims to make each new training graph cheap to build.** It takes over work that [JAX](https://github.com/jax-ml/jax) usually does in Marin’s training stack. It traces the [model](rill/model/llama.blood) and [optimizer](rill/model/optimizer.blood), computes derivatives, and emits [StableHLO](https://openxla.org/stablehlo/spec) for XLA to compile. You can check the Blood code and inspect the graph on CPU, then reuse the compiled training step across batches and seeds.

**Rill makes it easier to tell whether the change helped.** Say you change how a mixture-of-experts (MoE) model assigns tokens to experts. Did the work spread out more evenly? Did predictions improve? Rill trains both versions on the same examples and seeds so you can answer those questions separately. You can also [trace each token’s route](rill/README.md#observe-expert-routing) and [resume a run](rill/README.md#a-reproducible-edit).

## Try it on CPU

The [example](benchmarks/balance/code.json) trains a small MoE model on source code from this repository, once with a penalty for uneven expert use and once without it. You can run it on Linux x86-64 with [Blood 0.0.28 and the build tools](PJRT.md#build-and-run-on-linux-x86-64). You won’t need Python, JAX, a GPU, or a separate dataset.

```sh
git clone https://github.com/hammer/erythro.git
cd erythro
blood build rill.main --release -o rill/run
./build_native.sh .pjrt
./rill/run compare .pjrt benchmarks/balance/code.json
```

The command prints a JSON report. For each seed, check two fields.

- In `expert_counts`, compare the busiest expert’s count with the average in its layer. A ratio near 1 means the experts shared the work evenly.
- A negative `loss_delta` means the model with the penalty predicted the held-out text better.

In [our experiment](https://github.com/hammer/erythro/issues/11#issuecomment-8242630809), the ratio fell from **1.61 to 1.41** on average across layers and seeds. Predictions improved for **two of four seeds**. With only 252 scored tokens per seed, we’d want more evidence before choosing a penalty for a large run.

Try changing `candidate.balance` in `benchmarks/balance/code.json` from `0.01` to `0.02` and rerun the last command. Does the extra penalty help on both measures?

## Where the work stands

The project grew out of [Marin’s experiments with Levanter](https://github.com/marin-community/marin-logbooks/issues/230). [blax](https://github.com/esshka/blax) inspired Erythro, which was written from scratch. [PithTrain](https://arxiv.org/abs/2605.31463) inspired Rill’s focus on measuring the effort a coding agent spends understanding and changing a trainer.

Rill runs on CPU and [NVIDIA GPUs](rill/README.md#one-nvidia-gpu). We’ve checked [data-parallel MoE training](rill/README.md#local-data-parallelism) on one, two and eight H100s. For longer sequences, try [cuDNN FlashAttention](rill/README.md#measure-gpu-performance). For repeated trials, [reuse compiled programs](PJRT.md#reuse-compiled-programs). Erythro’s separate [multi-GPU experiments](BELAY.md) use JAX and kernels from Grug, Marin’s reference trainer. For Marin research, use small runs to narrow the choices and confirm promising designs in Grug. [The two trainers sometimes rank the same designs differently](SEARCH.md#how-stable-are-the-rankings).

## Explore the project

| I want to… | Start here |
| --- | --- |
| Train on my own data | [Rill guide](rill/README.md) · [MoE recipes](MOE.md) |
| Change a model or optimizer | [Follow an update](rill/README.md#follow-an-update) · [Validate an edit with JAX](VALIDATION.md) · [Architecture variants](VARIANTS.md) |
| Use Erythro without the decoder | [Standalone core](VALIDATION.md#use-erythro-without-the-decoder) · [Small example](check_core.sh) |
| Understand the compiler | [Arrays and gradients](ARRAYS.md) · [How a step reaches XLA](VALIDATION.md#how-a-training-step-reaches-xla) · [Native runtime](PJRT.md) |
| Compare research workflows | [Architecture search](SEARCH.md) · [Agent benchmarks](benchmarks/ate/README.md) · [Edit tasks](AGENTBENCH.md) · [Results and limitations](https://github.com/hammer/erythro/issues/11) |
| Study GPU performance | [Belay timings and memory](BELAY.md#where-does-erythro-save-time-or-memory) · [Custom kernels](FFI.md) · [Expert parallelism](EXPERTS.md) |
