# Erythro and Rill

**Test a language model idea on a small budget.** [Erythro](core/) turns tensor operations written in [Blood](https://blood-lang.org/) into a differentiable program. [Rill](rill/README.md) trains it, compares two designs on the same examples and lets you inspect what changed.

Both run directly through the [OpenXLA PJRT API](PJRT.md) on CPU and NVIDIA GPUs. **No Python, JAX or separate C++ adapter is required to train.** You can also inspect a model before installing a device plugin.

## Try it on CPU

Does a penalty for uneven expert use help a mixture-of-experts model predict the next token? Try it on two source files from this repository. The experiment trains with and without the penalty for four paired seeds.

On Linux x86-64, install [Blood 0.0.28 and the build tools](PJRT.md#build-and-run-on-linux-x86-64). The installer below downloads and verifies a CPU plugin containing XLA.

```sh
git clone https://github.com/hammer/erythro.git
cd erythro
blood build rill.main --release -o rill/run
./build_native.sh .pjrt
./rill/run compare .pjrt benchmarks/balance/code.json
```

Read two fields in each pair of the JSON report.

- **Did work spread out?** In `expert_counts`, divide the busiest expert’s count by the average count in that layer. A ratio near 1 means the experts shared the work evenly.
- **Did predictions improve?** A negative `loss_delta` means the model with the penalty predicted the held-out text better.

In the [original experiment](https://github.com/hammer/erythro/issues/11#issuecomment-8242630809), the average ratio fell from **1.61 to 1.41**. Predictions improved on **two of four seeds**. With only 252 scored tokens per seed, that leaves the effect on prediction uncertain. Try changing `candidate.balance` in [the recipe](benchmarks/balance/code.json) from `0.01` to `0.02` and repeat the comparison.

## Why two libraries?

When a trial lasts seconds, building the graph and checking an edit can take much of the research budget. Erythro lets you trace a new graph, compute its derivatives and inspect the resulting [StableHLO](https://openxla.org/stablehlo/spec) before committing GPU time. You can use [just the compiler and runtime](VALIDATION.md#use-erythro-without-the-decoder) for your own tensor program.

Rill handles the experimental controls. It initializes parameters, shares examples between candidates, alternates run order and reports a result for each seed. You can [trace a token’s route](rill/README.md#observe-expert-routing), check a gradient, or [resume from the same optimizer state](rill/README.md#a-reproducible-edit).

## Pick a starting point

| Goal | Guide |
| --- | --- |
| Train on local data | [Rill](rill/README.md) · [Dense versus sparse](MOE.md) |
| Split a model across GPUs | [DeepSeek-V2-Lite](rill/DEEPSEEK.md) · [Pipeline stages and expert ownership](rill/PIPELINE.md) |
| Change a layer or optimizer | [Follow an update](rill/README.md#follow-an-update) · [Validate an edit](VALIDATION.md) |
| Write a tensor program | [Arrays and gradients](ARRAYS.md) · [Run a graph](PJRT.md#use-pjrt-in-a-blood-workload) |
| Replace a training kernel | [StableHLO and typed handlers](examples/kernels/README.md) · [Custom calls](FFI.md) · [H100 measurements](https://github.com/hammer/erythro/issues/16#issuecomment-8258507978) |
| Run on GPUs | [Install a plugin](PLUGINS.md) · [Local data parallelism](rill/README.md#local-data-parallelism) · [cuDNN attention](rill/README.md#measure-gpu-performance) |
| Measure iteration cost | [Reuse compiled programs](PJRT.md#reuse-compiled-programs) · [Compare coding agents](benchmarks/ate/SUITE.md) |

Rill has two ways to use eight GPUs on one host. The [data-parallel example](https://github.com/hammer/erythro/issues/15#issuecomment-8244574473) gives every GPU a copy of the model and optimizer. For [DeepSeek-V2-Lite](https://github.com/hammer/erythro/issues/17#issuecomment-8258654162), each pair of GPUs trains a different group of layers and splits that group’s experts. This let Rill update the released 15.7-billion-parameter model on eight H100s. Try the [CPU comparison](rill/PIPELINE.md) first to check that your change survives a stage boundary and a restart.

## Origins and independent comparisons

[blax](https://github.com/esshka/blax) inspired Erythro’s from-scratch implementation. [PithTrain](https://arxiv.org/abs/2605.31463) inspired Rill’s focus on the effort an agent spends understanding and changing a trainer. The project grew out of [Marin’s Levanter experiments](https://github.com/marin-community/marin-logbooks/issues/230).

[Optional Levanter and Belay research](integrations/levanter/README.md) includes the Python reference hosts, JAX checks, Grug comparisons, historical results and reproduction instructions. Start there to investigate whether a result transfers to Marin’s trainer. [Architecture rankings can differ](integrations/levanter/SEARCH.md#how-stable-are-the-rankings).
