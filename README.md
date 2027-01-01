# Hemax

Hemax is an end-to-end differentiable array compiler, GPU kernel stack, and language model trainer written in [Blood](https://blood-lang.org/). It compiles dense and mixture-of-experts (MoE) models to [StableHLO](https://openxla.org/stablehlo/spec) and [Shardy](https://openxla.org/shardy), emits NVIDIA PTX directly from Blood, and executes natively on CPUs and NVIDIA GPUs through OpenXLA's [PJRT C API](docs/PJRT.md) with **no Python or JAX on the native path**.

Hemax exists to shorten the loop between editing a model or kernel and knowing whether the math holds on hardware. A model can report the expected loss while applying the wrong weight update because of a gradient bug, a sharding mismatch, or broken checkpoint restoration. With Hemax, researchers and coding agents can inspect a complete training step from Blood source to XLA executable, isolate the first diverging tensor on CPU before renting GPUs, and run controlled single-node or multi-host GPU trials from a single `hemax` binary.

## Quickstart

On Linux `x86_64` or `arm64`, install a SHA-256-verified prebuilt `hemax` binary (dynamically linked only against `libc.so.6`, no Blood toolchain required):

```sh
curl -fsSL https://raw.githubusercontent.com/hammer/hemax/main/scripts/install_hemax.sh | bash
```

Or build from source on Linux with [Blood 0.0.28, Clang 18, and the native build tools](docs/PJRT.md#build-and-run-on-linux-x86-64):

```sh
git clone https://github.com/hammer/hemax.git
cd hemax
blood build hemax.main --release -o hemax

# Inspect the full 15.7B DeepSeek-V2-Lite graph offline (no weights or plugin needed)
./hemax plan examples/recipes/deepseek-v2-lite.json

# Install the SHA-256-verified CPU PJRT plugin and check the local setup
./scripts/pjrt/build_native.sh .pjrt
./hemax doctor .pjrt

# Run a paired MoE load-balancing comparison on repository source files
./hemax compare .pjrt benchmarks/balance/code.json
```

`plan` traces the training graph without allocating device buffers (for DeepSeek-V2-Lite: 15,706,484,224 parameters and 175.5 GiB of resident FP32 weights and Adam state per replica). `compare` runs both arms across the same examples and seeds and reports held-out `loss_delta` and per-layer expert histograms (see [the routing walkthrough](benchmarks/balance/README.md)).

## What Hemax Includes

### Differentiable Array Compiler and Models (`core/`, `model/`)
- **Pure-Blood autodiff and transforms**: reverse-mode automatic differentiation, `vmap`, differentiable scans and recurrences, activation checkpointing (`remat`), Shardy SPMD sharding, and StableHLO lowering with no FFI capability ([arrays guide](docs/ARRAYS.md)).
- **Dense and MoE decoders**: Llama and [DeepSeek-V2-Lite](docs/DEEPSEEK.md) architectures, routed top-k MoE with shared experts, zero-FFI `chlo.ragged_dot` (`training.ragged_experts`), auxiliary load balancing, per-step route tracing, GQA, MLA with YaRN, sliding-window local/global attention, half-RoPE/NoPE, QK-norm, gated norms, short convolutions, Block AttnRes, cuDNN FlashAttention, AdamW, Hyperball/Muon optimizers, and KV-cache prefill/decode graphs ([MoE guide](docs/MOE.md)).
- **Pluggable kernels**: replace forward and backward operations with StableHLO functions, built-in or custom PTX kernels, or typed C++/CUDA XLA FFI libraries ([kernel examples](examples/kernels/README.md)).

### Zero-`nvcc` Pure-Blood PTX Kernels and CUDA Runtime (`ptx/`, `cuda/`)
- **Direct PTX emission**: `hemax_ptx` generates NVIDIA PTX for `sm_80` through `sm_121a` in pure Blood with zero FFI, including built-in FP32/BF16 `embedding_vjp`, `gate`, and `norm2` kernels ([PTX guide](docs/PTX.md)).
- **Dynamic CUDA Driver wrapper**: `hemax_cuda` loads `libcuda.so.1` lazily via `dlopen` with linear `Context`, `Module`, and `Buffer` handles; CPU-only builds link no CUDA library.
- **In-process XLA FFI PTX bridge**: `pjrt/ptx_ffi.c` registers Blood-emitted PTX directly on XLA's `CUstream` with no `nvcc`, no C++ compiler, and no external `.so` libraries, while keeping `HEMAX_PJRT_CACHE_DIR` executable caching active.

### Single-Host and Multi-Host Execution (`pjrt/`, `train/`)
- **Direct PJRT C API runtime**: runs on CPU (`pjrt_cpu.so`), NVIDIA CUDA 13 (`pjrt_cuda.so`, with optional self-contained bundled runtime), and experimental ROCm and TPU plugins ([backend guide](docs/PLUGINS.md)). Includes executable caching, live-buffer leak checks, and non-preallocating `hemax doctor`.
- **Single-node and multi-host DP, FSDP, and 2D `(data, expert)` meshes**: splits batches, weights/optimizer state (`fsdp: true`), and routed experts across local GPUs or multiple physical servers using Hemax's embedded POSIX C11 TCP key-value coordinator (`pjrt/kv_store.c`). Includes overlapped microbatch gradient all-reduce, per-rank sharded host data loading, automatic rank-0 to peer KV checkpoint distribution, multi-host `trace_routes`, `--coordinator`/`--node-id`/`--num-nodes`/`--out` flags, and optional `training.autotune` ([multi-host guide](docs/TRAINING.md#multi-host-training)).
- **Single-host and multi-host expert-parallel pipelines**: `hemax pipeline` / `pipeline-cuda` splits layers across stages on one or multiple hosts (transferring cross-host boundary activations in native compute dtype over the embedded TCP KV coordinator), divides routed experts across two owners per stage, and optionally shards the output vocabulary (`shard_head`) ([pipeline guide](docs/PIPELINE.md)).

### Pure-Blood Data, Checkpoints, Export, and Generation (`tokenizer/`, `corpus/`, `train/`)
- **Tokenization and corpus packing**: standalone Hugging Face BPE and WordLevel tokenizer (`tokenizer/`) and streaming corpus packer (`hemax prepare`) supporting `.txt`, `.jsonl`, `.jsonl.zst`, `.jsonl.gz`, and native `.parquet` (with row-group statistics pruning, exact document deduplication, deterministic Feistel shuffling, and document packing).
- **[Long-context extension and supervised fine-tuning](docs/TRAINING.md#extend-context-and-fine-tune)** use native checkpoints, configurable Llama rotary embeddings, token-level supervision and a held-out replay batch to track retention.
- **Checkpoints, HF export, and KV-cached generation**: CRC-verified atomic checkpoints with graph-fingerprint validation, standard Hugging Face `LlamaForCausalLM` safetensors export, and autoregressive KV-cached generation (`hemax generate` / `generate-cuda`) from either exported weights or Hemax checkpoints ([training guide](docs/TRAINING.md#train-on-a-real-text-corpus)).

### Verification and Differential Debugging (`cli/`, `tools/`, `integrations/levanter/`)
- **Exact divergence localization**: `hemax diff` streams `.safetensors` files, sharded HF directories, and `.npy` dumps in 2 MiB chunks to pinpoint the `first_diverging` tensor (natural layer order), `worst_tensor`, and worst element coordinate (`--rtol`, `--atol`, `--strict-dtype`, `--fail-on-diff`). `hemax sample` and `tools/diagnose.py` capture and compare single-step observations; `scripts/train/check_regression.py` checks four updates and restart parity ([validation guide](docs/VALIDATION.md)).
- **Pre-launch verification, SFT auditing, and HF export auditing**: `hemax export-check` audits sharded Hugging Face exports offline in pure Blood (dual-schema RoPE, `chat_template.jinja` parity, `generation_config.json` turn-end stop IDs, FP32 MoE router bias enforcement, `--headers-only` range-read header verification, `--marin-upload` OpenMDW `LICENSE`/`README.md`/sampling checks, streaming safetensors finiteness/non-zero checks, SHA-256 manifests). `hemax audit-sft` streams `.json`, `.jsonl`/`.jsonl.gz`/`.jsonl.zst`, `.parquet`, and `.txt` shards in pure Blood to catch duplicate BOS, double turn-end markers, supervised post-EOT tokens/newlines, all-masked rows, OOB token IDs, and missing stop IDs. The `pyproject.toml`-packaged Python adapters (`uvx --from git+https://github.com/hammer/hemax hemax-marin`, `integrations/levanter/marin_adapter.py`, `jax_audits.py`, `preflight.py`, `sft_rl_audit.py`, `replay_nvfp4.py`, and `check_kernel_contracts.py`) ingest live Marin/Levanter/Grug YAML or Python configs, run zero-allocation `jax.eval_shape` optimizer-slot audits, verify remote `gs://`/`s3://` HF headers via range reads, test JAX MoE `remat` route preservation, and replay live NVFP4/MXFP8/Belay captures before large runs.

## CLI Overview

The unified `hemax` binary (`cli/main.blood`) exposes training, data, inspection, and hardware diagnostic subcommands:

| Command | Purpose |
| --- | --- |
| `hemax resolve` / `hemax plan` | Validate a recipe, print defaults, count parameters/memory, and explain per-device tensor placements (`--explain`). |
| `hemax tokenize` / `hemax prepare` | Inspect tokenization or pack raw `.txt`/`.jsonl`/`.parquet` corpora into NPY token shards and `manifest.json`. |
| `hemax export-check` | Offline pure-Blood Hugging Face export auditor: validates `config.json` (dual-schema RoPE, `torch_dtype`, serving params), `tokenizer.json` + `chat_template.jinja` + `generation_config.json` stop IDs, FP32 MoE router biases, streaming or `--headers-only` `.safetensors` checks, `--marin-upload` checks, and optional SHA-256 manifests. |
| `hemax audit-sft` | Offline pure-Blood SFT data auditor: streams `.json`, `.jsonl`/`.jsonl.gz`/`.jsonl.zst`, `.parquet`, and `.txt` shards to catch duplicate BOS, double EOT, supervised post-EOT tokens/newlines, all-masked rows, OOB token IDs, and missing stop IDs. |
| `hemax diff` | Offline pure-Blood tensor diff: streams `.safetensors` files, sharded HF directories, and `.npy` dumps in 2 MiB chunks to report `first_diverging` (natural layer order), `worst_tensor`, and worst element coordinate. |
| `hemax train` / `train-cuda` | Run single-device, local, or multi-host (`--coordinator`, `--node-id`, `--num-nodes`) DP, FSDP, or 2D `(data, expert)` training with checkpoints, route traces, and HF export. |
| `hemax compare` / `compare-cuda` | Run paired baseline-vs-candidate trials over identical data and seeds. |
| `hemax pipeline` / `pipeline-cuda` | Run single-host or multi-host staged DeepSeek layer and expert-parallel training. |
| `hemax generate` / `generate-cuda` | Run KV-cached text generation from an HF weights directory or a Hemax checkpoint. |
| `hemax sample` | Execute one instrumented CPU step and dump named observations, gradients, and restored state. |
| `hemax doctor` | Check PJRT plugins, ABI/FFI/DMA capabilities, cache permissions, and transfer settings (`--json`) without reserving GPU VRAM. |
| `hemax emit <target>` | Emit StableHLO MLIR graphs (`train`, `score`, `stage`, `prefill`, `decode-step`, `kernels`) or PTX (`ptx <arch> <kernel>`). |
| `hemax probe <target>` | Run device checks (`native-check`, `fmha-check-cuda`, `expert-bench-cuda`, `native-ffi-cuda`, `ptx-cuda`, `native-ptx-cuda`). |

## Workspace Layout

The [Blood workspace](workspace.blood) contains nine packages arranged by capability boundary (pure packages have zero FFI):

| Path | Package / Role | FFI |
| --- | --- | --- |
| [core/](core/) | `hemax_core`: traced tensors, autodiff, transforms, Shardy sharding, StableHLO lowering, kernel linker. | None |
| [ptx/](ptx/) | `hemax_ptx`: pure-Blood NVIDIA PTX emitters (`sm_80`..`sm_121a`) and built-in XLA kernels. | None |
| [cuda/](cuda/) | `hemax_cuda`: lazy `dlopen("libcuda.so.1")` CUDA Driver API runtime with linear resource handles. | `libdl` |
| [pjrt/](pjrt/) | `hemax_pjrt`: generated PJRT C API bindings, multi-host TCP KV coordinator (`kv_store.c`), in-process PTX FFI bridge (`ptx_ffi.c`), executable cache, `doctor`. | `libdl`, C11 |
| [model/](model/) | `hemax_model`: Llama and DeepSeek decoders, MoE routing, KV-cache graphs, optimizers, contract checks. | None |
| [tokenizer/](tokenizer/) | `tokenizer`: standalone Hugging Face BPE and WordLevel tokenizer with Unicode NFC/category tables. | None |
| [corpus/](corpus/) | `corpus`: standalone streaming corpus packer and NPY/Parquet token reader. | None |
| [train/](train/) | `hemax_train`: training engine, paired comparisons, staged pipelines, checkpoints, HF export, generation. | Via `pjrt` |
| [cli/](cli/) | `hemax`: unified CLI binary combining training, data, diagnostics, emitters, and probes. | Via `pjrt`/`cuda` |
| [examples/](examples/) | Training recipes and StableHLO, CUDA (`experts.cu`), and FFI kernel examples. | - |
| [benchmarks/](benchmarks/) | MoE load-balancing, expert kernel throughput, and [ATE-Bench](benchmarks/ate/SUITE.md) coding-agent studies. | - |
| [tools/](tools/) | Standalone PJRT binding generator (`generate_pjrt.py`), graph queries (`query.py`), and divergence diagnosis (`diagnose.py`). | - |
| [integrations/levanter/](integrations/levanter/) | Optional Python parity tests against NumPy, JAX, Levanter, Grug, NVFP4/MXFP8 replay, and Belay experiments. | - |

## Verified Hardware Results

- **Multi-server and 8xH100 NVLink MoE training ([#27](https://github.com/hammer/hemax/issues/27))**: Trained 64M and 212M BF16 MoE models across 1, 2, and 4 physical H100 SXM servers (VPC TCP Ethernet) and an 8xH100 SXM NVLink node. Reached **5.21M tok/s** on 8xH100 NVLink (6.46x over 1xH100), **4.30M tok/s** on both single-process 8xH100 and 2-process x 4xH100 multi-host PJRT (0% multi-host runtime overhead at 60.94 ms/step), and **1.53M tok/s** across 4 physical servers over TCP Ethernet. With zero-FFI `ragged_experts` (`chlo.ragged_dot`), 1xH100 MoE runs **37.5x faster** than the sequential `grouped_dot` loop (41.01 ms vs 1535.80 ms at the same 5.35 GiB peak); on 8xH100 NVLink, native `fsdp: true` cuts peak memory **3.29x** (8.72 GiB to 2.65 GiB at 27.18 ms/step / 2.41M tok/s), overlapped `microbatches: 2` eliminates in-loop all-reduces (29.12 ms vs 28.47 ms for `mb=1`), and 2-host x 4xH100 2D `(data=4, expert=2)` FSDP + `trace_routes` + automatic 579 MB KV checkpoint sync and 2-host x 4xH100 `pipeline-cuda` (4 stages x 2 EP) both match single-process 8xH100 bit-for-bit.
- **15.7B DeepSeek-V2-Lite on 8xH100 ([#17](https://github.com/hammer/hemax/issues/17), [#30](https://github.com/hammer/hemax/issues/30))**: Ran 7 updates from released DeepSeek-V2-Lite weights (1,024 sequences x 2,048 tokens per step from DCLM) using 4 stages x 2 expert owners, and confirmed that recording per-step route traces leaves weights, Adam moments, and step counters unchanged. In paired 8xH100 placement runs (`batch=64, microbatches=32, length=2048, cudnn_attention=true, autotune=true`), zero-FFI `ragged_experts: true` with `shard_head: true` (using EP row compaction + XLA Triton/cuDNN `chlo.ragged_dot` fusion) reached **3.83 s/step** (**34.2k tok/s**) and **37.48 GiB** Stage-4 peak (`4.03 s/step` / `41.16 GiB` replicated head), outperforming hand-written `experts.cu` FFI + `shard_head: true` (**4.72 s/step** / `27.8k tok/s`, **38.64 GiB** Stage-4 peak) by **23.3%** with `1.16 GiB` lower Stage-4 peak and `0.00000` step-0 loss diff (`8.31x` faster than the pre-fix dense `RaggedToDense` fallback at `31.84 s/step` / `49.51 GiB`). Shuffled `row_order` pre-clip gradient norm parity matched within `4.0e-8` across replicated vs sharded head. A 25-step 15.7B run (`4.72 s/step`) exported a full 62.83 GB (5,291-tensor) Hugging Face checkpoint audited in **32.7 s** by pure-Blood `hemax export-check` (~1.92 GB/s streaming), reloaded in `transformers` BF16 with zero missing/unexpected keys, and scored 100 HellaSwag items with all finite logits.
- **1-GPU kernel contracts and H100 BF16 divergence localization ([#6](https://github.com/hammer/hemax/issues/6), [#2](https://github.com/hammer/hemax/issues/2))**: `check_kernel_contracts.py --cuda` passed on H100 in 18.6 s (`0 B` PTX spills on `sm_90`, cuDNN FMHA 64/128 and MLA 192/128 within `3.1e-3` rel L2, leading-pad + sliding-window + NaN recovery exact, non-aligned expert loads with exact zero idle-expert `dW`, and `experts.cu` FFI `normal/skew/starve`). `audit.localize_bf16_divergence` ran 30 steps of `vanilla-d512` on H100, confirming `0.0` repeat L2 under strict mode while separating TensorCore precision (`DEFAULT` vs `HIGHEST`, `L2 = 0.0193`) from autotune/nondeterministic selection (`autotune=true` vs `false`, `L2 = 0.0198`), both concentrated (>96% L2) in `model.embed_tokens.weight`.
- **Zero-`nvcc` pure-Blood PTX kernels on H100 ([#28](https://github.com/hammer/hemax/issues/28#issuecomment-8268554238))**: All 10 Blood-emitted kernels assembled with 0B register spills across `sm_80` through `sm_120a`, passed `compute-sanitizer --tool memcheck` with zero errors, matched FP32 and BF16 `embedding_vjp` training with zero loss delta, and preserved `HEMAX_PJRT_CACHE_DIR` executable caching across checkpoint restarts.
- **NVFP4 and MXFP8 replay on B200 ([NVFP4 guide](integrations/levanter/NVFP4.md))**: Matched all 90 matrix products in the reduced optimizer replay against the Blood reference on B200.

## Documentation

- [Training guide](docs/TRAINING.md): first run, NVIDIA GPUs, local and multi-host data parallelism, real text corpora, checkpoints, HF export, generation, and divergence diagnosis.
- [PJRT runtime](docs/PJRT.md): Linux build setup, executable caching, binding generation, and embedding PJRT in Blood programs.
- [Backends and plugins](docs/PLUGINS.md): CPU, NVIDIA CUDA 13 (system or bundled runtime), experimental ROCm/TPU setup, and offline verification.
- [Mixture of experts](docs/MOE.md): routing policy, load balancing, `experts.cu` / Hopper grouped GEMM, and expert-parallel benchmarks.
- [Pure-Blood PTX kernels](docs/PTX.md): offline PTX emission, `ptxas` spill checks, standalone CUDA Driver probes, and XLA FFI PTX bindings.
- [Custom FFI kernels](docs/FFI.md): writing and registering typed C++/CUDA XLA FFI handlers.
- [DeepSeek-V2-Lite](docs/DEEPSEEK.md) and [staged pipelines](docs/PIPELINE.md): full 15.7B recipe, DCLM packing, layer/expert pipelining, and `shard_head`.
- [Arrays and autodiff](docs/ARRAYS.md) and [native validation](docs/VALIDATION.md): core tensor primitives, `remat`, scans, standalone `hemax_core` usage, and testing workflow.

## Origins

Hemax grew out of [Marin's Levanter experiments](https://github.com/marin-community/marin-logbooks/issues/230). [blax](https://github.com/esshka/blax) inspired its compiler design, [blood-kernels](https://github.com/atbender/blood-kernels) inspired its pure-Blood PTX emitter and dynamic CUDA Driver runtime, and [PithTrain](https://arxiv.org/abs/2605.31463) inspired its focus on the effort required to modify and verify a trainer.
