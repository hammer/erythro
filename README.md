# Hemax

Hemax is a language model trainer and differentiable array compiler written in [Blood](https://blood-lang.org/). Train dense and mixture-of-experts (MoE) models through pretraining, long-context extension (LCE) and supervised fine-tuning (SFT). Continue with **reinforcement learning (RL)** from sampled answers or train on preference pairs. Both paths support dense and routed Llama decoders with optional fully sharded data parallelism (FSDP).

Hemax grew out of [Marin’s Levanter experiments](https://github.com/marin-community/marin-logbooks/issues/230). The goal is to catch mistakes before a large training run. A lower loss on assistant responses can hide a drop in recall. An RL run can generate thousands of answers yet learn little if every answer to each prompt gets the same reward.

With Hemax you can inspect the labels, gradients and optimizer state for one update, compare two recipes on the same data, and repeat the check across GPU hosts. The native trainer runs on CPUs and NVIDIA GPUs through [OpenXLA’s PJRT C API](docs/PJRT.md) without Python or JAX.

**[Learn model training with Hemax](docs/learn/README.md)** · Start with one weight, then teach a transformer and a mixture of experts to remember the first word in a prompt. Eight hands-on chapters and an optional lesson on rewards and preferences run on CPU.

## What’s in the repository

| Component | What you can do |
| --- | --- |
| [Models](model/) and [training](train/) | Train Llama and [DeepSeek-V2-Lite](docs/DEEPSEEK.md) decoders. Compare attention variants and [optimizers](model/optimizer.blood) such as AdamW and Hyperball. Trace [which experts receive each token](docs/MOE.md). |
| [Tokenizer](tokenizer/) and [corpus preparation](corpus/) | Inspect Hugging Face BPE or WordLevel tokenization with `tokenize`. Run `prepare` to pack text, JSONL and Parquet into [token shards](docs/TRAINING.md#train-on-a-real-text-corpus) with document boundaries. |
| [Array compiler](core/) | Differentiate tensor programs, apply `vmap`, scans and activation checkpointing, then lower the graph to [StableHLO](https://openxla.org/stablehlo/spec) with [Shardy](https://openxla.org/shardy) placement constraints. See [arrays and autodiff](docs/ARRAYS.md). |
| [PTX emitter](ptx/) and [CUDA runtime](cuda/) | Generate and run [NVIDIA kernels](docs/PTX.md) directly from Blood without `nvcc`. Replace forward or backward operations with [StableHLO, PTX or typed FFI kernels](examples/kernels/README.md). |
| [Distributed runtime](pjrt/) | Use [data parallelism, fully sharded data parallelism (FSDP) and expert meshes](docs/TRAINING.md#data-fsdp-and-2d-expert-meshes) across GPUs and hosts. Split a large DeepSeek model into [pipeline stages](docs/PIPELINE.md). |
| [Command line](cli/), [tools](tools/) and [Marin integrations](integrations/levanter/README.md) | Plan runs, audit datasets and exports, locate numerical differences, and cross-check computations against NumPy, JAX, Levanter or Grug. |

## Train through all four stages

Use a separate [training recipe](docs/TRAINING.md#extend-context-and-fine-tune) for each stage. Run each one with `hemax train` on CPU or `hemax train-cuda` on NVIDIA GPUs.

1. **Pretrain** on a token stream and save a native checkpoint. Track held-out loss and, for MoE models, [expert assignments](docs/TRAINING.md#observe-expert-routing).
2. **Extend context** by loading the pretrained weights with `warm_start`, increasing sequence length and adjusting the Llama rotary base if needed. Reduce the batch size to keep input tokens per update fixed. Check recall at both the original and extended lengths.
3. **Fine-tune** on [tokenized conversations](docs/TRAINING.md#supervise-selected-tokens). Select targets with a binary `loss_mask` or supply `labels` with `-100` for ignored tokens. Prompts stay visible to attention. Hemax reports target counts and divides the loss by the total number of selected targets across devices.
4. **Learn from rewards** with [group relative policy optimization (GRPO)](docs/TRAINING.md#learn-from-rewards). Sample several answers per prompt, score them and track how many actions carry a learning signal. Replay scored groups with their original log probabilities to test how policy lag affects the update. With labeled answer pairs, use [direct preference optimization (DPO)](docs/learn/preferences.md#supply-a-preference-pair).

[`warm_start`](docs/TRAINING.md#transfer-a-checkpoint) transfers weights and starts a fresh optimizer and schedule. Use `resume` to recover the optimizer state and step after an interruption. On [multiple hosts](docs/TRAINING.md#multi-host-training), rank 0 can distribute checkpoints to peers without a shared filesystem.

SFT currently uses one conversation per row and one global microbatch, which can span devices. Set `trial.replay_file` to measure base-task loss during fine-tuning. To train on a mix, include base examples in the training data.

## Quickstart

**Build from `main` for the full training sequence.** The [v0.2.0 release](https://github.com/hammer/hemax/releases/tag/v0.2.0) includes SFT data auditing and predates the staged training workflow.

On Linux x86-64, install [Blood 0.0.28, Clang 18 and the build tools](docs/PJRT.md#build-and-run-on-linux-x86-64). You can inspect [training recipes](examples/recipes/) offline before installing a device plugin or downloading model weights.

```sh
git clone https://github.com/hammer/hemax.git
cd hemax
blood build hemax.main --release -o hemax
./hemax plan examples/recipes/deepseek-v2-lite.json
```

For this 15.7B-parameter model, `plan` reports 175.5 GiB per replica for FP32 weights and Adam state. Allow additional memory for activations, gradients and compilation.

Install the CPU plugin and run a [paired routing experiment](benchmarks/balance/README.md). It changes the MoE load-balancing penalty while holding the examples and seeds fixed.

```sh
./scripts/pjrt/build_native.sh .pjrt
./hemax doctor .pjrt
./hemax compare .pjrt benchmarks/balance/code.json
```

Next, [run pretraining, LCE, SFT and RL](docs/TRAINING.md#extend-context-and-fine-tune). The example compares two ways to fine-tune the same extended model and trains one branch further with exact-match rewards. Pass `--short-cues` to [the data generator](examples/stages/prepare.py) to vary the recall distance during extension. Only the generator and [recall probe](examples/stages/probe.py) need Python and NumPy.

For GPU training, see the [CUDA setup](docs/PLUGINS.md#nvidia) and [multi-host launch guide](docs/TRAINING.md#multi-host-training).

### Install a released binary

On Linux x86-64 or arm64, the [installer](scripts/install_hemax.sh) checks the release archive’s SHA-256 digest and installs `hemax` in `~/.local/bin`. You can use the released tools without a Blood compiler.

```sh
curl -fsSL https://raw.githubusercontent.com/hammer/hemax/main/scripts/install_hemax.sh | bash
```

## Verify a training change

| Question | Where to start |
| --- | --- |
| What will the trainer execute? | `resolve` expands recipe defaults. [`plan RECIPE --explain`](docs/TRAINING.md#inspect-a-recipe-before-renting-a-gpu) shows tensor placements. `emit` exposes [compiler output](docs/VALIDATION.md#check-the-graph). |
| Which tokens contribute to loss? | `audit-sft` detects duplicate special tokens, supervision after end-of-turn markers and fully masked rows. Inspect `supervised_targets` in the [training report](docs/TRAINING.md#read-the-result). |
| Does the candidate meet a quality threshold? | [Set a gate on a paired comparison](docs/learn/scale.md#check-a-paired-comparison) or [stream step metrics](docs/learn/training.md#watch-the-run-and-set-a-pass-condition) during training. |
| Does decoding agree with and without caching? | [Compare generated IDs](docs/learn/routing.md#can-the-decoder-reuse-its-work) for a list of prompts with `generate --same-output`. |
| Where did two runs diverge? | `sample` captures an [instrumented CPU step](docs/TRAINING.md#locate-a-divergence-on-cpu). `diff` finds the first differing tensor and largest error in safetensors or NumPy files. |
| Does the export preserve the chat format? | `export-check` audits weights, rotary settings, chat templates and stop IDs. Use `generate` for KV-cached decoding from a checkpoint or Hugging Face export. |

The [optional `hemax-marin` Python adapters](integrations/levanter/README.md#zero-clone-uvx-packaging-and-direct-marinjax-audits) read Marin, Levanter and Grug configurations, check optimizer state placement and MoE routing, and inspect remote export headers. Use [`hemax-replay-nvfp4`](integrations/levanter/replay_nvfp4.py) to [replay captured NVFP4 and MXFP8 expert computations](integrations/levanter/NVFP4.md) against a reference. See the [validation guide](docs/VALIDATION.md) for commands and independent numerical checks.

## Selected experiments

In a [two-host H100 experiment](https://github.com/hammer/hemax/issues/34#issuecomment-8288106825), a small decoder learned to recall the first token after its context grew from 16 to 64 tokens. Recall on long prompts rose from **8/64 to 64/64**, while recall on short prompts fell from **251/256 to 160/256**.

Moving the cue earlier in one of every eight LCE training rows restored short recall to 256/256. Mixing base examples into SFT then preserved both scores. With SFT alone, the model achieved lower assistant loss but recalled the first token on only 49 of 64 long prompts. This [single-seed synthetic example](examples/stages/) shows why we measure retention alongside assistant loss.

| Test | Finding |
| --- | --- |
| [Checkpoint recovery on H100s](https://github.com/hammer/hemax/issues/34#issuecomment-8288106825) | In an FP32 test with eight updates per stage, two GPUs produced byte-identical checkpoints whether they shared a host or ran on separate hosts. In a BF16 run extending 512 to 2,048 tokens, all three stages resumed exactly. |
| [64M MoE on eight H100s](https://github.com/hammer/hemax/issues/27#issuecomment-8271775100) | Sharding model and optimizer state reduced peak memory from 8.72 to 2.65 GiB per GPU at the same batch size. |
| [15.7B DeepSeek-V2-Lite on eight H100s](https://github.com/hammer/hemax/issues/30#issuecomment-8275032748) | With a sharded output head, the fused `ragged_dot` path reached 34.2k tokens/s versus 27.8k for the CUDA FFI implementation in a four-step comparison. |
| [PTX kernels on H100](https://github.com/hammer/hemax/issues/28#issuecomment-8268554238) | Blood-generated embedding gradients in FP32 and BF16 produced the same held-out loss as the reference in paired runs. |
| [Mixed-precision replay on B200](integrations/levanter/NVFP4.md#measurements) | All 90 matrix products in the reduced optimizer test matched the reference exactly. The optimizer updates ran on CPU. |

## Origins

[blax](https://github.com/esshka/blax) inspired the compiler design, [blood-kernels](https://github.com/atbender/blood-kernels) inspired the PTX emitter and CUDA runtime, and [PithTrain](https://arxiv.org/abs/2605.31463) inspired the [benchmarks for modifying and verifying a trainer](benchmarks/ate/SUITE.md).
