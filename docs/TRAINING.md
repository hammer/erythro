# Train language models with Hemax

The `hemax_train` package (`train/`) and the unified `hemax` CLI train dense and mixture-of-experts language models directly through PJRT. Use it to test a model edit, inspect the actual expert choices for a training batch, and resume with the same optimizer state on top of [Hemax](../README.md) graphs.

## First run

On Linux x86-64, follow the [Blood 0.0.28 setup](PJRT.md) and run these commands from the workspace root. You can build Hemax, resolve recipes and plan experiments before installing a plugin. Training loads PJRT directly from Blood and runs without Python or JAX.

```sh
blood check && blood test
blood build hemax.main --release -o hemax
./hemax resolve examples/recipes/moe.json
./hemax plan examples/recipes/moe.json
./scripts/pjrt/build_native.sh .pjrt
./hemax train .pjrt examples/recipes/moe.json
```

`resolve` validates and prints a complete recipe, including defaults. Save this JSON to repeat a run after defaults change. It contains any local paths in the input.

`plan` traces a training graph without compiling it on a device. It counts actual master parameters, expert parameters, bytes for persistent parameters and optimizer state, and routing payload per step. Temporary buffers, activations, compiler memory and archive headers are extra. The graph fingerprint is for comparisons within a compiler build.

`train` accepts a JSON file or an inline object. One invocation compiles the update and scorer once. The [example](../examples/recipes/moe.json) pairs three initializations on the same examples. Inspect the held-out `initial_loss` and `loss` for each seed, then inspect per-step training loss, learning rate, gradient norm when clipping is enabled and optional validation. Training can include z-loss and a microbatch expert balancing term. Validation always uses ordinary next-token cross-entropy.

## One NVIDIA GPU

For a host with an NVIDIA driver and no CUDA toolkit, follow [the plugin guide](PLUGINS.md#nvidia) to install the runtime locally with `./scripts/pjrt/install_cuda.sh --with-runtime .pjrt` and launch via `./scripts/pjrt/pjrt.sh`.

The system CUDA path uses the same binary and a separate, pinned PJRT plugin. Use a Linux x86-64 host with an NVIDIA driver compatible with CUDA 13, the toolkit, NCCL, cuDNN 9 and `unzip`. The installation check uses Git, Blood and `cmp` (diffutils). Set the library search path if those libraries are outside the system directories. The installer extracts the native shared object from a verified wheel. The trainer runs without importing Python or JAX.

```sh
./scripts/pjrt/install_cuda.sh .pjrt
export CUDA_VISIBLE_DEVICES=0
export PATH="/usr/local/cuda/bin:$PATH"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=/usr/local/cuda"
./scripts/pjrt/install_cuda.sh --check .pjrt
./hemax train-cuda .pjrt examples/recipes/moe.json
```

The check verifies the wheel and extracted plugin, probes the driver and shared libraries, and looks for `ptxas` and `libdevice`. Run it on the training host. See [installation and caching](PJRT.md#build-and-run-on-linux-x86-64) for offline use.

The default recipe requires one visible GPU. By default (`training.autotune: false`), Blood requests deterministic operations and disables GPU autotuning for reproducible research trials. Set `training.autotune: true` to enable XLA GPU autotuning and nondeterministic cuDNN FlashAttention kernels when measuring peak GPU throughput. The CUDA runtime can reserve most of the GPU's memory, so use a dedicated device. For cross-device FP32 checks set `training.precision` to `"HIGHEST"`. Tiny arithmetic differences can change hard top-k decisions. A local checkpoint is intended for the same backend, compiler and hardware.

## Data, FSDP, and 2D expert meshes

To split a single training batch across eight logical CPU devices, run

```sh
./hemax plan examples/recipes/mesh.json
./hemax train .pjrt examples/recipes/mesh.json
```

The [recipe](../examples/recipes/mesh.json) trains an MoE on 16 sequences per update. Two microbatches of eight sequences give each partition one sequence at a time. Remove `training.axes` for a one-device control with the same data, seeds and schedule.

- **Data parallelism**: set `training.axes` to `[{"name":"data","size":8}]` for eight batch partitions. The global batch must divide evenly by `microbatches × data_size`. Both arms of a comparison must use the same partition count.
- **FSDP (`training.fsdp: true`)**: shards weights, gradients, and Adam optimizer state across `batch_axis` (`"data"` by default). Sharded checkpoints and `export_hf` gather full parameters automatically across local and remote devices. On 8×H100 NVLink (64M BF16 MoE, batch 64, length 1024, `ragged_experts: true`), enabling `fsdp: true` lowers peak memory from 8.72 GiB to 2.65 GiB (3.29× reduction) while improving step time from 28.47 ms to 27.18 ms (2.41M tok/s).
- **2D `(data, expert)` meshes**: set `training.axes` to `[{"name":"data","size":4},{"name":"expert","size":2}]` (optionally with `fsdp: true`) to shard routed expert banks along `"expert"` while splitting the batch along `"data"`. The expert count must divide evenly by the `"expert"` axis size.
- **Overlapped microbatch all-reduce**: when `microbatches > 1` on a mesh with a batch axis, Hemax accumulates microbatches `0..M-2` locally inside `sdy.manual_computation` with zero in-loop gradient collectives, then peels the final microbatch and emits per-parameter `stablehlo.all_reduce` at each gradient producer so XLA schedules async `all-reduce-start`/`all-reduce-done` collectives alongside earlier layers' backward compute. On 8×H100 NVLink, `microbatches: 2` runs at 29.12 ms/step versus 28.47 ms/step for `microbatches: 1` (2.3% overhead).
- Validation executes on the partitioned mesh and reports the global held-out loss. Route archives preserve the original global batch order. Resume with the same topology.

We checked the same MoE workload on one, two and eight H100s. The [results](https://github.com/hammer/hemax/issues/13) include expert choices and checkpoint restart. This small batch tests correctness. To train on a dedicated host, expose exactly as many GPUs as partitions with `CUDA_VISIBLE_DEVICES`, rerun the installation check and use `train-cuda`.

### Multi-host training

`train-cuda`, `compare-cuda`, and `pipeline-cuda` run across multiple physical servers using OpenXLA's distributed PJRT client and Hemax's embedded TCP key-value coordinator ([`pjrt/kv_store.c`](../pjrt/kv_store.c)). Pass `--coordinator HOST:PORT --node-id N --num-nodes M` on each host (or set `HEMAX_COORDINATOR`, `HEMAX_NODE_ID` and `HEMAX_NUM_NODES`) with `training.axes` set to the total global GPU mesh (1D DP, 1D FSDP, or 2D `(data, expert)` with or without FSDP):

```sh
# On rank 0 (binds the embedded TCP coordinator on 0.0.0.0:29500)
./hemax train-cuda .pjrt recipe.json --out rank0.json \
  --coordinator 10.0.0.37:29500 --node-id 0 --num-nodes 4

# On ranks 1..3 (connect to rank 0)
./hemax train-cuda .pjrt recipe.json --out rank1.json \
  --coordinator 10.0.0.37:29500 --node-id 1 --num-nodes 4
```

- Match GPU models, visible device counts and driver versions across hosts. XLA checks each host’s topology before training. For example, [one H100 and one H200 failed that check](https://github.com/hammer/hemax/issues/34#issuecomment-8287907755) even with the same driver. Run a short update on all hosts before scheduling the full sequence.
- Use `--out PATH` to write the JSON report to disk so NCCL diagnostics on stdout do not mix with the report.
- Prefix the coordinator address with `external://HOST:PORT` to connect all ranks to an already running KV coordinator instead of binding one on rank 0.
- **Per-rank sharded host data loading**: each host reads, validates, and uploads only its unique local batch shard rows from `TokenStream`, byte, or synthetic sources rather than staging the full global batch on every node.
- For SFT, each host indexes the scheduled JSONL rows and checks them against the validation set. Keep the same input files on each host. Each update reads its local training rows from that index. The `warm_start` checkpoint only needs to exist on rank 0.
- **Automatic checkpoint distribution**: rank 0 gathers sharded parameters and optimizer state and writes checkpoints and exported HF weights. On `resume`, peers load the checkpoint locally when it exists on shared storage; otherwise rank 0 streams the verified checkpoint bytes to peers in 16 MiB chunks over the KV coordinator and deletes the temporary keys after peer acknowledgment (no `scp` or shared filesystem required).
- **Multi-host route tracing**: when `trace_routes: true` is set, peers gather their local batch slices onto rank 0 through the KV coordinator (deduplicating expert-parallel replicas) so rank 0 writes the same global-batch `step-XXXXXXXX.npz` archive as a single-host run.
- On cloud VPC clusters without InfiniBand, set `NCCL_SOCKET_IFNAME` to the private interface (for example `eth0`) and tune multi-socket transfer (`NCCL_NSOCKS_PERTHREAD=4 NCCL_SOCKET_NTHREADS=4`).
- The pinned CPU PJRT plugin supports logical devices in one process and rejects distributed `num_nodes`. `sample` remains single-host CPU only. See [multi-host pipelines](PIPELINE.md#multi-host-pipelines) for multi-node staged DeepSeek runs.

## Measure GPU performance

Set `training.cudnn_attention` to `true` for [cuDNN FlashAttention](../core/fmha.blood) on CUDA. Both the forward and backward passes use native calls. Give each row one independent causal sequence. Use BF16, head widths divisible by 8 and at most 128, and a mesh containing at most the batch axis and an optional `expert` axis (with or without `fsdp: true`). DeepSeek MLA on Hopper also accepts [192 query/key channels and 128 value channels](https://docs.nvidia.com/cudnn/operations/Attention/). Run `./hemax probe fmha-check-cuda .pjrt 192 128` on the target host first. It compares the forward output and all three gradients to materialized FP32 causal attention, using the query/key width for scaling. Grouped-query attention expands the key and value heads and sums their gradients. Packed segments, sliding windows, and linked attention are unsupported.

The following checks require a dedicated host. The optional Python drivers use the standard library, select GPUs from index zero and start a fresh Blood process per run. The first two checks need one H100. The last checks one, two and eight GPUs, including a restart on each topology.

```sh
blood build hemax.main --release -o hemax
# When using the optional bundled runtime, activate it once in this shell.
source ./scripts/pjrt/cuda_runtime.sh
activate_cuda_runtime "$PWD/.pjrt"
export HEMAX_PJRT_CACHE_DIR="$PWD/.pjrt/compiled"
CUDA_VISIBLE_DEVICES=0 ./hemax probe fmha-check-cuda .pjrt
python scripts/train/bench_attention.py --pjrt-dir .pjrt --length 4096 --steps 20 --warmup 4 --repeats 3
python scripts/train/check_mesh.py --pjrt-dir .pjrt --cuda --prefetch
```

The [benchmark](../scripts/train/bench_attention.py) alternates execution order. Check accuracy, synchronized update times and allocator peaks together. A top-level `"profile_memory": true` requests the peak bytes reported by PJRT for each device over the client lifetime. A tool such as `nvidia-smi` also sees the runtime’s reserved memory. Plugins without memory statistics reject this option.

For transfer experiments, use `python scripts/train/bench_attention.py --pjrt-dir .pjrt --transfers --repeats 3`. A top-level `"prefetch": true` submits the next batch during the current update and reuses the fixed weights and segment IDs. The loop skips prefetch before validation and at the end of training. Set `HEMAX_PJRT_TRANSFER=pinned` to reuse a DMA-mapped host buffer for batch and checkpoint transfers on supported plugins. Data still passes through a host copy. Both options default to off because they increased step times on a short H100 workload. Use [executable caching](PJRT.md#reuse-compiled-programs) to measure repeated trials independently of cold compilation.

## Find a nonfinite value

Set `check_finite` at the top level of a training recipe when a run diverges. Start small because checking intermediate values increases compilation and execution time.

```sh
./hemax train .pjrt '{"check_finite":true,"training":{"compute":"fp32"},"trial":{"steps":2}}'
```

Hemax checks floating-point inputs and arithmetic during training and validation. On NaN or infinity it reports the first failing check in graph order, including the phase, equation and tensor type. An optimizer overflow can fail the step even when the loss is finite. Hemax stops before writing that step to the checkpoint. Intentional masks used to select experts are excluded.

Use `train` or `train-cuda` with one device, no mesh, unrolled layers and one microbatch. Start a new trial with the same seed. The [instrumentation](../core/finite.blood) changes the graph fingerprint, so an ordinary checkpoint cannot resume into a checked graph.

## A reproducible edit

```sh
./hemax train .pjrt '{"training":{"compute":"fp32"},"trial":{"steps":5,"seeds":[17]},"stop_after":2,"checkpoint":"trial.bin"}'
./hemax train .pjrt '{"training":{"compute":"fp32"},"trial":{"steps":5,"seeds":[17]},"resume":"trial.bin","checkpoint":"trial.bin"}'
```

Keep the full trial horizon and schedule fixed. Use `stop_after` to interrupt it. The second call resumes at step three and scores the restored state before continuing. `save_every` also writes intermediate snapshots. Each write atomically replaces the named checkpoint. The loader checks the graph, resolved settings, seed, example contents, step, port names and shapes, exact FP32 state and CRC. Use trusted files on a local filesystem. Keep outputs separate from inputs. Do not share an output path between workers.

The default data counts upward from reserved starting tokens. [DeepSeek-V2-Lite](DEEPSEEK.md) uses packed token files and an extra next-token label per row. For ordinary byte inputs, set `training.model.vocab` to at least 256 and `trial.files` to a pair of paths in training, validation order. Supply at least `steps × batch × length` training bytes and `batch × length` held-out bytes. Hemax prepares this prefix in memory, rejects exact overlapping rows and masks the last target of each row. Screen for near-duplicates separately. Use a larger held-out corpus to assess research quality.

## Train on a real text corpus

Hemax includes pure-Blood tokenization (`tokenizer/`), corpus packing (`corpus/`), standard Hugging Face `LlamaForCausalLM` export and autoregressive text generation. No Python environment is required after obtaining a Hugging Face `tokenizer.json` and local text, JSONL, compressed JSONL (`.jsonl.zst`, `.jsonl.gz`) or Parquet (`.parquet`) files.

```sh
./hemax prepare \
  --tokenizer path/to/tokenizer.json \
  --data path/to/corpus_dir \
  --out data/packed \
  --steps 200 --batch 16 --length 512 \
  --text-field text --min-chars 100
```

`prepare` streams documents in deterministic file order, tokenizes chunks across worker threads, deduplicates exact documents across splits, rejects identical aligned training and validation rows, and writes NPY v1.0 `<u4` token shards with `<u8` cumulative document boundaries alongside `manifest.json`. Add `--shard-tokens N` for multi-shard output, or `--filter-field score --min-score 0.5` / `--filter-eq en` to filter JSONL and Parquet corpora (pruning Parquet row groups via column statistics).

Point a recipe at `manifest.json` (or `trial.token_files`) and enable `training.model.shifted_labels: true` for full look-ahead labels, `trial.shuffle: true` for deterministic O(1)-RAM Feistel row shuffling, and `trial.pack_segments: true` for cross-document attention and label masking. To export standard Hugging Face `LlamaForCausalLM` weights, set `training.model.variants.qk_norm: false` and `embed_norm: false`, then set `export_hf` and `export_tokenizer`:

```sh
./hemax train .pjrt recipe.json
./hemax generate .pjrt --weights out/hf --prompt "Once upon a time" --max-tokens 64 --temperature 0.7 --top-k 40
```

`generate` (and `generate-cuda`) loads either an exported Hugging Face directory (`--weights`, automatically reading `config.json` and `tokenizer.json`) or a Hemax checkpoint (`--recipe`, `--checkpoint`, `--tokenizer`). By default, generation traces a prefill program and a donated single-step KV-cache decode program covering GQA, RoPE offsets, causal and sliding-window masks, and DeepSeek MLA. Pass `--no-kv-cache` to recompute full-context logits at every step; short-convolution and key-offset MLA models fall back to full-context recomputation automatically. Use `./hemax tokenize path/to/tokenizer.json "sample text"` to inspect tokenization directly.

Use [`--prompt-list` with a JSON array of strings](learn/routing.md#can-the-decoder-reuse-its-work) or pass `--check-parity` for one prompt to compare cached and full-context continuation IDs. `--same-output` fails on divergence. Use a cache-compatible model with caching enabled to exercise both paths.

## Extend context and fine-tune

Use ordinary `train` or `train-cuda` recipes for each stage. [The delayed copy example](../examples/stages/prepare.py) puts a key at the beginning of each sequence and asks for it near the end. Pretraining uses 16 tokens per row. Long-context extension (LCE) uses 64 and cuts the batch from 32 to 8 to keep 512 input positions per update. Supervised fine-tuning (SFT) teaches a different response to a new instruction. Reinforcement learning (RL) rewards exact answers sampled from the fine-tuned policy. The optional `mixed` control branches from the LCE checkpoint and replaces one SFT row per batch with a base-task example.

From the repository root with the CPU plugin installed, pick a new directory. The fixture generator uses Python and NumPy. Hemax runs each training stage in Blood.

```sh
python3 examples/stages/prepare.py /tmp/hemax-stages
./hemax train .pjrt /tmp/hemax-stages/pre.json
./hemax train .pjrt /tmp/hemax-stages/lce.json
./hemax train .pjrt /tmp/hemax-stages/sft.json
./hemax train .pjrt /tmp/hemax-stages/rl.json --out /tmp/hemax-stages/rl-report.json
./hemax train .pjrt /tmp/hemax-stages/mixed.json
python3 examples/stages/probe.py /tmp/hemax-stages
```

[The CPU probe](../examples/stages/probe.py) scores every possible key for each held-out distractor sequence at lengths 16 and 64. It reads the logits immediately before the answer. All checkpoints use the LCE rotary base to isolate the effect of the weights. Check whether long-range recall improves and short-range recall survives extension. Compare the fine-tuning branches, then compare SFT with RL to see whether reward training changes base-task recall. The probe includes `mixed` and `rl` when their checkpoints exist.

To test whether cue distance explains a regression, repeat the commands in a fresh directory and pass `--short-cues` to `prepare.py`. In one of eight LCE training rows it swaps the cue, answer and end token with three distractors at the original distance. Both runs use the same tokens, validation sets and SFT batches.

For partitioned runs, pass `--devices 2`, `4` or `8` to the generator. Use the same recipes and input files on every host and follow the [multi-host instructions](#multi-host-training). Keep the checkpoints on rank zero. All ranks must see identical data. The example tests training behavior on short synthetic sequences. It gives no estimate of hero-scale throughput or quality.

### Transfer a checkpoint

- Set `warm_start` to a native training checkpoint to load its model weights and start a fresh optimizer and schedule at step zero. Write the new `checkpoint` to a separate path. The parent must use the same architecture and checkpoint slot layout. You can change batch, length, label lookahead, Llama rotary base, query multiplier and learning rate. The trainer checks the parent metadata, slot names, shapes, values and checksum.
- To extend context, increase `training.model.length`. Set `training.model.variants.rope_theta` explicitly in each Llama stage if you change the default rotary base of 10,000. The example uses 40,000 for both LCE and SFT. Hemax carries the base through Llama export and generation. DeepSeek uses its own YaRN settings. Test long-range retrieval and short-context retention for your data before choosing a base.
- To continue an interrupted stage, keep `warm_start` and set `resume` to that stage’s checkpoint. Hemax checks the parent fingerprint and restores the child’s exact optimizer state and step. The parent file must remain available. Use `stop_after` for an interruption test so the planned schedule and data stay fixed.

### Supervise selected tokens

Set `trial.sft_files` to `["train.jsonl", "valid.jsonl"]`. Supply one tokenized conversation per line after applying your own chat template. These two records select the same targets.

```jsonl
{"input_ids":[1,4,9,5,2,7],"loss_mask":[0,0,0,1,1,0]}
{"input_ids":[1,4,9,5,2,7],"labels":[-100,-100,-100,5,2,-100]}
```

The prediction at token 9 scores 5 and the prediction at 5 scores the end marker 2. The prompt stays visible and the trailing 7 has no loss. Use exactly one token-aligned field. A mask takes booleans or binary integers. Each label is either its input ID or `-100`. Hemax shifts once. The first token has no prediction. Right padding uses ID zero and has zero loss weight.

The trainer validates the first `steps × batch` training records and one held-out batch in file order. A record must fit `length` tokens (`length + 1` with lookahead) and have at least one predictable target. Overlong examples, repeated train/validation sequences and inconsistent labels fail before training. Use [audit-sft](VALIDATION.md#where-to-test-a-change) to check template-specific errors. SFT requires built-in cross-entropy, one microbatch, no segment packing and zero balance loss. Multiple devices can share this microbatch. The staged DeepSeek pipeline uses a separate training loop.

### Read the result

`plan.scored_targets_per_batch` is null for SFT. Compare each step’s `supervised_targets` with `runs[].supervised_validation_targets`. The loss divides by the number of selected targets across the batch. One fully supervised row can outweigh many short answers.

For a retention check, point `trial.replay_file` at a held-out, flat, little-endian uint32 NPY token shard. Hemax scores its first full batch with ordinary next-token weights at the start and at validation steps. Compare `initial_replay_loss` and the steps’ `replay_loss` alongside `initial_loss` and `validation`. The replay file only measures retention. To train on a mix, interleave fully supervised records in the training JSONL as the example does. [The experiment record](https://github.com/hammer/hemax/issues/34) reports the tradeoff on this task.

### Learn from rewards

Use the SFT checkpoint to sample several answers to the same prompt. In [the example](../examples/stages/prepare.py), a single zero asks for the first key plus eight, followed by token 2. Hemax gives one point for the exact response and zero otherwise. The answer goes to the verifier after sampling. Compare `initial_greedy_accuracy` with the last step’s `rl.greedy_accuracy` on disjoint prompts. The validation losses are per-token negative log likelihoods of the held-out answers. The training loss is a policy objective and can be negative.

Add this field to a training recipe with `warm_start` set to the SFT checkpoint. For example, a batch of 32 holds four complete groups of eight.

```json
{
  "rl": {"tasks": "questions.json", "group_size": 8, "max_tokens": 2, "eos": 2, "max_attempts": 8}
}
```

The tasks JSON has a `train` array and exactly one batch of `validation` records. Each record contains a nonempty tokenized prompt and its answer, for example `{"prompt":[5,21,0],"answer":[13,2]}`. Leave room for `max_tokens` after every prompt. Responses end at the first EOS, including EOS, or at the token limit. Omit `eos` for fixed-length responses. Training cycles through prompts in file order. Group draws use the full categorical distribution at temperature one. The seed, data seed, learner update and attempt determine the draw.

Use one seed, one microbatch and an unrolled Llama decoder with built-in kernels. Both dense and routed models support data parallelism and FSDP. Set `training.z_loss` and `training.balance` to zero. Leave prefetch, finite tracing and expert parallelism off. Give every host the same tasks file. Rank zero samples and shares complete groups before the learner partitions rows. By default, [the sampler](../train/rollout.blood) reuses the prompt's key/value cache across the group when supported. Set `rl.kv_cache` to false to recompute full contexts.

Choose `rl.reward` from `exact` (the default) and `token_share` (aligned matches divided by the longer length). The reported `greedy_accuracy` averages the chosen reward on greedy validation responses. Implement the [`Reward` trait](../train/reward.blood) in Blood for other scoring rules.

**Read the update.** Hemax uses a token-level GRPO objective. Center each reward and divide by the group’s population standard deviation. A constant-reward group has zero advantage. For each sampled action with advantage `A`, let `r = exp(learner_logp − behavior_logp)`. Minimize the negative sum of `min(r A, clip(r, 1 − clip_low, 1 + clip_high) A)` divided by the global count of generated actions. Defaults are 0.20 and 0.28. Prompt and padding positions carry zero weight. Set `rl.adv_eps` for the minimum group standard deviation and `rl.adv_clip` for a symmetric bound on advantages (zero disables clipping). Positive `rl.kl_coef` adds a KL penalty against weights frozen at the start of the invocation. The default is zero. With `rl.inner_epochs` greater than one, each collected group batch feeds several optimizer updates. The report records the last update of each batch.

- Track `rl.informative_actions / rl.sampled_actions` to include wasted draws. `rl.actions` counts the accepted batch including tied groups. `rl.reward` averages its completion rewards. `clip_fraction` counts the fraction of accepted actions whose surrogate was clipped.
- `max_attempts` defaults to one. A larger value redraws the same prompts only when the entire online batch has zero advantage. This conditions the update on observing some reward variation. Exhaustion fails before Adam advances. `rl.attempts` and `rl.collection_ns` include retries. Collection time is separate from `update_ns`.
- Keep the original tasks, RL settings and parent for `resume`. Restart uses the saved learner step to regenerate the next draw. See [the numerical and distributed checks](https://github.com/hammer/hemax/issues/35).

#### Train on preference pairs

Choose `rl.algorithm` as `dpo` for direct preference optimization. The [worked example](learn/preferences.md#supply-a-preference-pair) uses the same starting MoE as the GRPO lab. Supply a `preferences` array of tokenized `prompt`, `chosen` and `rejected` fields plus one disjoint validation batch in the tasks file. Leave `train` and `batches` out. Use an even batch size so chosen and rejected responses occupy adjacent rows. `rl.dpo_beta` scales the reference-relative margin. Check `dpo_margin` with `dpo_accuracy` because ties count as wins.

#### Replay delayed groups

Set `rl.capture` to true to include prompt tokens, sampled tokens, log probabilities and rewards in each step’s `rl.groups`. Treat these reports as training data. Replay uses the same validation records. Replace `train` with `batches`, an array containing one array of complete groups per update. Each group has a prompt, one weight version and exactly `group_size` samples. A group of two can look like this.

```json
{
  "version": 0,
  "prompt": [5, 21, 0],
  "samples": [
    {"tokens": [13, 2], "logprobs": [-0.7, -0.3], "reward": 1},
    {"tokens": [2], "logprobs": [-1.5], "reward": 0}
  ]
}
```

An external producer may assign any finite scalar reward. Supply the natural log probability of each action under the distribution that sampled it. Version zero denotes the weights at the start of the RL stage. Lag is the number of completed updates **before** the next update minus the group’s version. `rl.max_lag` defaults to zero. Future versions, excessive lag, incomplete groups and all-tied batches fail. Use `max_attempts: 1` for replay. The producer is responsible for weight identity and group provenance. Hemax reads a finite replay file into memory. It does not schedule asynchronous workers or distribute new weights to them.

To test a one-update delay on CPU, use `jq` after training through SFT above. Collect two different draws from the same initial checkpoint. Turn off warmup for replay so the first update changes the weights before the second draw reaches the learner. The last command prints lag and the fraction of clipped actions per step.

```sh
d=/tmp/hemax-stages
for seed in 0 93; do
  jq --argjson seed "$seed" '.trial.steps=1 | .trial.data_seed=$seed |
    .rl.capture=true | del(.checkpoint)' "$d/rl.json" > "$d/draw.json"
  ./hemax train .pjrt "$d/draw.json" --out "$d/draw-$seed.json"
done
jq -s '{validation: .[0].validation, batches: [.[1,2].runs[0].steps[0].rl.groups]}' \
  "$d/questions.json" "$d/draw-0.json" "$d/draw-93.json" > "$d/late.json"
jq --arg tasks "$d/late.json" '.trial.steps=2 | .training.optimizer.warmup=0 |
  .training.optimizer.lr=0.0008 | .rl.tasks=$tasks | .rl.max_attempts=1 |
  .rl.max_lag=1 | del(.checkpoint)' "$d/rl.json" > "$d/replay.json"
./hemax train .pjrt "$d/replay.json" | jq '.runs[0].steps[] | [.rl.max_lag, .clip_fraction]'
```

## Compare two training recipes

```sh
./hemax compare .pjrt examples/recipes/compare.json
```

[Acceptance gates](learn/scale.md#check-a-paired-comparison) apply `min`, `max`, `max_drop` or `max_increase` rules to metrics. `compare` checks paired means for loss and update time. `train` checks the last run, using its starting measurements as baselines where available. Set `fail_on_gate` to false to inspect failed checks in `gate_report` without failing the command. To stream training metrics, set [`metrics_file`](learn/training.md#watch-the-run-and-set-a-pass-condition) to a fresh JSONL path.

Use `compare-cuda` for the CUDA backend. In the [example](../examples/recipes/compare.json), the candidate adds a load-balancing penalty. Give [compare](../train/compare.blood) two training configurations and a single trial. It validates both configurations before reading the data once, compiles both programs, then alternates which runs first for each seed. Only one training state is live at a time. Keep the batch size, sequence length and vocabulary identical. Different architectures may initialize parameters differently with the same seed.

`loss_delta` is candidate minus baseline held-out cross-entropy, so negative favors the candidate. Compare the initial losses too. A win counts a strictly lower final loss. These counts and the mean describe the submitted seeds, without a significance test. With different parameter counts or FLOPs this is a fixed-token comparison. Set `audit` to include per-layer counts for the final held-out batch in each outcome. The update times include transfer and step metrics. Total time includes both compilations. For a genuine data experiment, set `trial.files` as above. The tiny synthetic example checks the machinery.

To compare a custom kernel with the built-in implementation, run `./hemax compare .pjrt examples/recipes/kernels.json`. The [kernel guide](../examples/kernels/README.md) covers StableHLO functions, [pure-Blood PTX kernels](PTX.md), trusted FFI libraries and checkpoint compatibility.

See [staged DeepSeek training](PIPELINE.md) to split layers and routed experts across device groups. The last stage can also [split the output vocabulary](PIPELINE.md#split-the-output-vocabulary) over two owners.

## Observe expert routing

```sh
./hemax train .pjrt examples/recipes/trace.json
```

The [trace recipe](../examples/recipes/trace.json) saves a checkpoint and four NumPy-compatible files under `out/routing-traces/`. Each `step-00000001.npz`-style file holds int32 `expert_ids` and float32 `gate_weights` from the forward pass used for that update. Axes are routed layer, batch, position and selection. Dense-prefix layers and shared experts have no routed IDs. In this example top-1 keeps a sigmoid and top-k with k > 1 normalizes selected scores. [DeepSeek](DEEPSEEK.md#what-the-recipe-implements) exports normalized weights and trains on raw selected probabilities. The final `expert_counts` in the report refer to validation examples.

The optional `training.balance` coefficient weights the sum of microbatch load losses across routed layers. Each term multiplies the expert count by the dot product of assignment fractions and mean router softmax probabilities. The default decoder uses sigmoid gates. DeepSeek computes each load loss per sequence and reports plain cross-entropy. Tracing and balance support gradient accumulation on unrolled layers without rematerialization. The [observation check](../scripts/train/check_observations.py) compares route order across microbatches and a data mesh. Use one seed for persistent artifacts.

## Inspect a recipe before renting a GPU

Add `--explain` after the input path. With `resolve`, Hemax lists the primary functions selected for this recipe alongside its settings. With `plan`, it also traces all inputs and outputs and reports their global and per-device shapes, sharding axes, owner and input donation. Normal `resolve` still produces a replayable recipe. The explanation is a separate report.

```sh
./hemax resolve examples/recipes/deepseek-tiny.json --explain
./hemax plan examples/recipes/mesh.json --explain
python tools/query.py --recipe examples/recipes/mesh.json --port tokens
python tools/query.py --symbol train_seed --callers 2
```

The mesh example partitions dimension one of the microbatched tokens over eight devices. Each device receives shape `[2,1,8]` and holds a full copy of parameters and optimizer slots. The optional Python query maps branch symbols to source lines via Blood’s language server. Use a port name substring to include matching tensors. With a symbol, the query reports individual calls as file, line and one-based UTF-16 column. Caller lists are static across recipes. A missing location means the server did not resolve it. Rerun the Blood build after source edits.

## Locate a divergence on CPU

Before an edit, save one trusted CPU update. Rebuild after the edit and run the comparison. Both commands default to [tiny DeepSeek](../examples/recipes/deepseek-tiny.json). Pass the same `--recipe` to each for another small model.

```sh
python tools/diagnose.py .pjrt --record .pjrt/reference.json
# Edit the model, then rebuild.
blood build hemax.main --release -o hemax
python tools/diagnose.py .pjrt --reference .pjrt/reference.json
```

Alternatively, `python tools/diagnose.py .pjrt --baseline /path/to/clean/hemax` runs both binaries. Use two builds that support `sample`. Keep recordings local. They contain unredacted inputs, learned parameters and optimizer state. Review changes intentionally affecting the objective against an independent reference before recording a new baseline.

The [Blood sampler](../train/sample.blood) performs the first training update, saves it to a scratch checkpoint, drops device state and restores every slot. It reports the inputs, target weights, global causal mask, route choices, per-layer hidden states, labels, logits, loss, raw gradients, update and restored state. The [standard-library comparison](../tools/diagnose.py) independently checks the global causal mask, next-token objective and bit-exact checkpoint round trip. It reports the first divergent named observation and row-major coordinate. A shared mistake in both gradient implementations can still pass. Run an independent gradient check before accepting new math.

Exit codes are 0 for agreement, 1 for a difference and 2 for a failed check or invalid invocation. Floating-point values use exact numerical equality by default. Supply `--atol` and `--rtol` only with a justified error budget. Integer comparisons and checkpoint round trips stay exact.

Use one seed, one CPU microbatch, built-in kernels and unrolled layers. Omit output paths and runtime instrumentation. Each probe observes one update regardless of trial duration, with a limit of two million graph output elements. Instrumentation may change compilation and fusion. Confirm the intended configuration separately with ordinary training.

### Compare two builds across four updates

For edits intended to preserve the model, keep the trusted executable at a separate path. With NumPy and CPU PJRT installed, run the full comparison from the workspace root.

```sh
python scripts/train/check_regression.py .pjrt --baseline /path/to/clean/hemax --candidate hemax
```

The [driver](../scripts/train/check_regression.py) runs tiny DeepSeek with FP32 and BF16 activations at lengths 8 and 7. Each build takes the same three paths for each case.

- `sample` records the first update and checks the observations described above.
- `train` runs four layers for four optimizer updates on one CPU device.
- `pipeline` partitions the same training job across four stages with two expert owners each. The even and odd token counts exercise different communication paths.

Both training paths compare per-step losses and gradient norms, final held-out loss and every named checkpoint slot with the corresponding path in the trusted build. Comparing each path to its own reference catches changes common to both. The candidate also resumes from update two on the same layout. Both paths must reproduce the uninterrupted checkpoint bytes and reject a changed seed. The four-stage run must also reject an older checkpoint for the last stage. Use [pipeline validation](PIPELINE.md) separately for agreement between paths.

Each JSON line identifies a case and the first exact and out-of-tolerance differences. For floating-point values the default criterion is `math.isclose` with absolute tolerance `2e-6` and relative tolerance `2e-5`. Add `--require-exact` to fail on any numerical change. Rerun with `--seed 31` for a different initialization and token stream. Exit statuses are 0 for a pass, 1 for a difference under the selected criterion and 2 for a failed check. The CPU checks use synthetic inputs and built-in kernels. Validate accelerator kernels on the intended devices.

## Follow an update

Start with the change you want to make. The modules below are in execution order. To inspect a definition with Blood, try `blood show Training.compile` from the workspace root. Add `--callers` to find its users.

| Change | Source |
|---|---|
| Accepted inputs and experiment policy | [CLI](../cli/main.blood), [dispatch](../train/dispatch.blood), [Recipe](../train/recipe.blood), [validation](../model/contracts.blood) |
| Dataset and initial conditions | [NativeTrial](../model/native_trial.blood), [example](../examples/recipes/moe.json) |
| Compiled programs and layout | [prepare](../train/engine.blood), [Training.compile](../model/training.blood) |
| Decoder layers and expert selection | [forward_pass and block](../model/llama.blood), [Variants](../model/variants.blood), [auxiliary loss](../model/balance.blood) |
| Update graph and optimizer | [vanilla_step and adam_state](../model/optimizer.blood), [microbatch lowering](../core/scan.blood), [Hyperball](../model/hyperball.blood) |
| Dispatch, reporting and recovery | [Engine.advance](../train/engine.blood), [PJRT](../pjrt/pjrt.blood), [PTX FFI bridge](../pjrt/ptx_ffi.blood), [checkpoints](../train/checkpoint.blood) |

The step report includes `gradient_norm` before clipping and `clip_scale`, the fraction of the gradient retained. A scale of 1 means no reduction. Both values are null when clipping is disabled. Check these alongside validation loss before changing learning rate.

## Library boundary

- [Recipe](../train/recipe.blood) validates the [training graph settings](../model/training.blood), [trial data](../model/native_trial.blood) and artifact policy. Unknown fields fail decoding.
- [Engine](../train/engine.blood) prepares a training graph and scorer. Call `hemax_train.train(client, recipe, opened_at)` for the complete loop. Call `hemax_train.prepare`, `Engine.advance` and `Engine.evaluate` for an experiment with a custom outer loop. Dedicate one PJRT client to each active trainer. Advancing replaces the live buffers and releases prior temporaries.
- [Checkpoints](../train/checkpoint.blood) and [route archives](../train/archive.blood) own binary persistence. [cli/main.blood](../cli/main.blood) is the command-line entry point and [train/dispatch.blood](../train/dispatch.blood) handles training subcommands. [The model package](../model/package.blood) supplies the [decoder](../model/llama.blood) and [optimizer](../model/optimizer.blood) with no FFI capability. [Hemax core](../core/package.blood) handles automatic differentiation, graph transformations and StableHLO lowering with no FFI capability. [Hemax PTX](../ptx/package.blood) emits pure-Blood PTX kernels (no FFI), [Hemax CUDA](../cuda/package.blood) wraps the CUDA Driver API via lazy `dlopen`, and [Hemax PJRT](../pjrt/package.blood) owns the C API runtime plus FFI and in-process PTX handler registration.

Timing fields are monotonic nanoseconds. The update timer covers batch transfer, dispatch, optional prefetch, completion and reading step metrics. It excludes token validation, state replacement, writing traces, checkpointing and validation. The overall timer includes those activities and compilation but excludes process startup, plugin loading and report serialization.

To use `hemax_train` in a separate workspace, copy `core/`, `ptx/`, `pjrt/` (including `pjrt/ptx_ffi.c`), `model/`, `tokenizer/`, `corpus/` and `train/` and list them as members in [workspace.blood](../workspace.blood) (add `cuda/` too if you also call the standalone CUDA Driver wrapper). The core, PJRT and model packages expose the `hemax` namespace; `ptx/` exposes `ptx`; `cuda/` exposes `cuda`; `tokenizer/` exposes `tokenizer`; `corpus/` exposes `corpus`; the trainer library uses `hemax_train`. The native trainer also needs a [PJRT installation](PJRT.md).

Data-parallel, FSDP, and 2D `(data, expert)` CUDA training runs across local GPUs or multiple hosts with sharded host data loading, automatic rank-0 to peer KV checkpoint sync, and multi-host route tracing. The [DeepSeek pipeline](PIPELINE.md) splits layers, routed experts, and optionally the output vocabulary across devices on one host or multiple hosts.
