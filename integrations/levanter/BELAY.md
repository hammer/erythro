# Measure one Belay edit

The first target is [vanilla-d512](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_tracks.py#L33-L69). Erythro emits a differentiated StableHLO training step from Blood. [The paired driver](belay.py) runs it alongside Marin’s donated Grug JAX step on the same local devices. Both receive independent copies of the same initialized parameters and AdamW state. JAX, jaxlib and XLA still provide device access, compilation and execution.

For dense GPU work, start with `--attention gpu_fa4_cute --link-attention --link-loss --link-embedding`. The linked kernels use Grug’s JAX lowering inside Blood’s model and optimizer. [The timing and memory table](#where-does-erythro-save-time-or-memory) compares unrolled and looped variants. [Search experiments](SEARCH.md) include a held-out score. They use public code as a proxy. The release comparison needs the matching training and evaluation data.

## Install

Use Linux x86-64, [Blood 0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), Clang 18, uv and Python 3.12. Run these commands in Bash from the Erythro repository root. Use a new sibling directory for the pinned Marin checkout. These commands import the local sources directly because the driver uses private functions from this release.

```sh
git init -q ../marin-belay
git -C ../marin-belay fetch --depth=1 https://github.com/marin-community/marin.git 1cc084d40a63918dadf813c4db8e530d4309bbd5
git -C ../marin-belay checkout --detach FETCH_HEAD
export BELAY="$(realpath ../marin-belay)"
export PYTHONPATH="$BELAY:$(printf '%s:' "$BELAY"/lib/*/src)"
blood check && blood lint && blood test && blood test --engine native
blood build erythro.main --release -o erythro
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r integrations/levanter/belay-requirements.txt
```

### Check the harness on CPU

```sh
PYTHONPATH="$PWD/integrations/levanter:$PYTHONPATH" JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 \
  .venv/bin/python -m unittest test_core test_runtime
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python integrations/levanter/belay.py \
  --tiny --compute fp32 --batch 16 --microbatches 2 --steps 8 --first jax --edit 1.125
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=1 .venv/bin/python integrations/levanter/check_belay.py
```

The [integration check](check_belay.py) builds a temporary tokenizer, training cache and two validation splits. It compares every checkpoint array after an uninterrupted run and a restart, then checks the two implementations’ macro loss and bits per byte. The local loader needs working process communication. Logical devices only test the partitioning and arithmetic.

## Separate the costs of an edit

Use the CPU setup above. The test commands use independent FP32 and BF16 comparisons. The full-shape probe carries abstract parameter shapes. Only the tiny tests here execute training.

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
.venv/bin/python integrations/levanter/check_edits.py
.venv/bin/python integrations/levanter/check_edits.py --compute fp32 --seed 73
.venv/bin/python integrations/levanter/frontends.py
.venv/bin/python integrations/levanter/frontends.py --layers 6 --compile --repeats 4
.venv/bin/python integrations/levanter/check_attention.py --length 31
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --microbatches 2 --compute fp32 \
  --scan-layers --runtime-scale --edit 1.17 --steps 3 --warmup 1 --fresh --replay
JAX_NUM_CPU_DEVICES=1 .venv/bin/python integrations/levanter/check_belay.py --scan-layers
OPENBLAS_NUM_THREADS=1 .venv/bin/python integrations/levanter/edit_workflow.py
unset JAX_NUM_CPU_DEVICES JAX_PLATFORMS
```

- **Scalar tuning.** `--runtime-scale` passes the same replicated FP32 query multiplier to both executables. `--edit` restarts from the same seed with a different multiplier. The initializer and the two compiled steps are reused. A `reused` record has zero compile time. The benchmark still initializes fresh state, prepares each batch and synchronizes. Checkpoint metadata includes the scalar. [The check](check_edits.py) compares each implementation with its static version on two successive updates.
- **Changing depth.** `--scan-layers` stacks parameters, stores layer inputs and recomputes each layer in reverse. It changes the Erythro state layout. Start a new checkpoint when toggling it. The [gradient test](test_runtime.py) compares one and three layers to unrolling. The loop can run inside gradient accumulation.
- **Frontend and compiler.** [The probe](frontends.py) alternates order and varies the static scale at each depth. `ready_ms` ends at an in-memory module. Erythro’s measurement includes JSON decoding and an independent MLIR parse. Grug’s includes tracing and lowering. `--compile` measures direct text and MLIR bytecode through uncached XLA loads. Each total charges only the work on that path. Bytecode pays for conversion because Blood emits text. The Grug comparison uses CPU reference attention.
- **Source changes.** [The workflow test](edit_workflow.py) copies the Blood workspace and Python drivers into a temporary Git repository, builds a baseline and alternates two and three layers. It edits Adam’s first decay coefficient in the copies of [the Blood optimizer](../../rill/model/optimizer.blood) and [the reference step](edit_step.py). Each engine gets a fresh Python process with the persistent compilation cache disabled. `elapsed` includes any Blood rebuild, Python startup, imports, Grug initialization, two training steps, conversion to Grug for scoring, evaluation on a third synthetic batch and process exit. Copying the files, the initial release build and writing the edit are outside the timer. The test uses a single CPU and checks agreement on the held-out loss. Its results say little about actual language modeling quality.
- **Linked attention.** `--link-attention` uses the selected Grug backend for both implementations. Blood emits two typed function calls. [The linker](packed.py) lowers Grug’s packed attention and vector–Jacobian product with JAX and merges them into the training module before XLA compilation. It uses local MLIR bytecode because the module is already in memory. The standard Erythro path still takes direct text. Each linked compile reports `emit` and `link` separately, both included in `lower`. The backward function can recompute forward work. [The kernel probe](check_attention.py) checks nonuniform segments, repeated vectors, causal masking and all three gradients against independent NumPy equations. Only use contiguous packed documents with distinct segment IDs within each row for FA4.

## Set up one H100 host

The original machine ran Ubuntu 24.04, NVIDIA driver 580.196.07, public JAX 0.11.1 CUDA 13 wheels and the pinned Marin Python source. This differs from Marin’s cluster image and custom PJRT build. Pin FA4 and CUTLASS for kernel initialization. The first benchmarks used [`apache-tvm-ffi` 0.1.14](https://pypi.org/project/apache-tvm-ffi/0.1.14/), which its maintainers withdrew. The linked attention runs and the installation below use 0.1.16. Check FA4 initialization again if changing versions.

```sh
uv pip install --python .venv/bin/python -r integrations/levanter/belay-requirements.txt \
  'jax[cuda13]==0.11.1' 'flash-attn-4[cu13]==4.0.0b28' \
  'nvidia-cutlass-dsl[cu13]==4.6.2' 'quack-kernels==0.6.4' 'apache-tvm-ffi==0.1.16'
export JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.90
```

List CUDA first and keep CPU available. [The validation loader](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/lib/levanter/src/levanter/data/text/datasets.py#L117-L131) explicitly places its host arrays on a CPU device. The synthetic timing runs work with just `cuda`.

Use a dedicated machine. The driver uses every visible local GPU in a single process. The preallocation setting allowed the paired run to fit on 80 GB H100s. Confirm the first JSON record names eight GPUs, BF16, width 512, six layers, four query heads, two KV heads and vocabulary 16,384. One H100 with `--batch 16` is useful for debugging the per-device shape. It changes global batch size and removes the distributed collectives.

### Check the linked GPU kernel

Use the pinned environment above, with `JAX_PLATFORMS=cuda,cpu` and all eight GPUs visible. Run the isolated check before the paired run. The probe prints relative L2, mean and maximum absolute errors against a separate FP32 reference. It also scans optimized HLO for tensors with two explicit sequence dimensions. A missing shape rules out that representation only. It cannot exclude flattened buffers or workspace inside a custom call.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python integrations/levanter/check_attention.py --backend gpu_fa4_cute --length 256
.venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --fresh --steps 37 \
  --attention gpu_fa4_cute --link-attention --scan-layers --first jax --replay
```

To reproduce the [four-way test](https://github.com/hammer/erythro/issues/2#issuecomment-8238773044), omit `--replay` and keep `--attention gpu_fa4_cute` on Grug. Run four processes with the following options.

| Erythro flags | Run order |
| --- | --- |
| Omit both flags | `--first erythro` |
| `--scan-layers` | `--first jax` |
| `--link-attention` | `--first jax` |
| `--link-attention --scan-layers` | `--first erythro` |

Allow extra time for the loop with materialized attention.

Use these two runs for the unrolled linked path. Keep the 720-step timing separate from replay. The second run measures a repeated Grug step and both Erythro attention implementations on the same incoming state.

```sh
.venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --fresh --steps 720 \
  --attention gpu_fa4_cute --link-attention --first jax
.venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --fresh --steps 37 \
  --attention gpu_fa4_cute --link-attention --first jax --replay attention
```

### Measure short trials

For a trial that genuinely needs a new executable, start with the layer loop and linked attention. Use the unrolled linked path for sustained training. For a scalar change, first try `--runtime-scale`. The following sweep uses deliberate static changes as a controlled way to force compilation. It does not represent every architecture change.

```sh
time_edits() {
    .venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --fresh --steps 8 \
      --attention gpu_fa4_cute --link-attention "$@"
}
time_edits --first jax --edit 1.125 --edit 0.875 --edit 1.25 --edit 0.75
time_edits --first erythro --edit 0.75 --edit 1.25 --edit 0.875 --edit 1.125
time_edits --scan-layers --first jax --edit 1.125 --edit 0.875 --edit 1.25 --edit 0.75
time_edits --scan-layers --first erythro --edit 0.75 --edit 1.25 --edit 0.875 --edit 1.125
time_edits --runtime-scale --first jax --edit 1.125 --edit 0.875 --edit 1.25 --edit 0.75
```

Discard the first configuration of each process for warm comparisons. Group each variant with its paired Grug control. The two-update value is `through_two`. For eight steps, add `lower`, `compile` and `step_time_total`, using zero for the first two on a reused configuration. Do not add `emit` or `link` a second time. Report `init` separately because state initialization is shared. Use different processes to measure the first use of CUDA and FA4, which otherwise favors the second compiler.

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

[Two-way replay](https://github.com/hammer/erythro/issues/2#issuecomment-8239801932) found that even from identical weights and moments, individual updates can differ substantially. Disabling XLA excess precision on both trainers shrank some discrepancies and also moved the Grug control. Track gradient drift and rankings alongside speed. The [release data test](#what-would-qualify-as-a-belay-comparison) remains open.

## Reproduce the original controls

Run one command at a time. The first pair below tests four distinct edits per process in reverse order, swapping which implementation compiles first. Each edit starts training from the same seed. The next pair measures a whole synthetic schedule with two different JAX attention backends. Each output checkpoint needs about 0.86 GB. Drop `--save` and the final file comparison for a timing-only run.

```sh
run_belay() {
    .venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --attention gpu_fa4_cute "$@"
}
run_belay --fresh --steps 8 --first jax \
  --edit 1.125 --edit 0.875 --edit 1.25 --edit 0.75
run_belay --fresh --steps 8 --first erythro \
  --edit 0.75 --edit 1.25 --edit 0.875 --edit 1.125
run_belay --fresh --first jax --steps 720 --save paired.npz
.venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --attention reference \
  --fresh --first jax --steps 720 --save control.npz
.venv/bin/python integrations/levanter/compare_belay.py paired.npz control.npz
```

Synthetic inputs have a repeated ID at the start of each row and an EOS boundary in the middle. `--fresh` samples new token IDs for each step. Omitting both `--fresh` and `--train-cache` cycles four batches and can lead to memorization. Neither stream measures language modeling quality.

### Read the JSON records

- `lower` and `compile` are seconds. The Erythro frontend includes starting the compiled Blood program. The JAX frontend includes tracing and any required kernel setup. `through_two` adds both times and two synchronized updates. The first scheduled learning rate is zero, so the second update is the first to change weights. These timings exclude imports, initial state creation, rebuilding Blood after source edits, data transfer, validation and checkpoint I/O.
- `median_ms`, `p10_ms` and `p90_ms` cover synchronized updates after five warmups by default. `step_time_total` includes warmups. The two paths alternate who goes first. The driver waits for both inputs before starting the timers. `memory.bytes` is the XLA estimate per device after accounting for donated buffers.
- `mfu_percent_at_median` uses [Grug’s architecture-based FLOP count](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/model.py#L2338-L2392), three times forward FLOPs for training and Fray’s device peak. It is a model FLOP utilization estimate at the median step. The learning rate uses the launcher’s separate compute-matching formula. `--wandb-offline DIR` writes per-step rates and sampled losses locally after timing.
- The loss printed at `index` uses incoming weights and includes z-loss. Samples cover local indices 0, 1, 7, 36, the final step and every 100th outgoing step. Parameter and moment differences compare outgoing states. `reference_l2`, `observed_l2` and `difference_l2` report the norms of the two sets of state tensors and their difference for each group. `relative_l2` divides the error norm by the corresponding JAX state norm. For a small denominator, inspect the absolute norms too. Use [the comparison tool](compare_belay.py) to measure both JAX-to-JAX and Erythro-to-Erythro drift. It checks the saved step and permits only the attention choice to differ in the recorded recipe. Repeat identical processes before attributing long-run divergence to a particular change.

To inspect the memory effect of gradient accumulation without running updates, use `run_belay --compile-only --microbatches 4`. Repeat with one, two or eight microbatches in separate processes. This only compiles Erythro. It cannot predict allocation failures caused by other users of the device heap.

### Compare the linked output layer

The [loss linker](packed.py) imports Grug’s fused output projection, cross-entropy and gradients. It divides the weighted sum by the total score weight with a safe denominator for a fully masked batch. `--link-embedding` uses Grug’s scatter derivative with local rounding before the collective. Check the derivatives independently before running a model.

```sh
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python integrations/levanter/check_loss.py
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 .venv/bin/python integrations/levanter/check_embedding.py
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=1 .venv/bin/python integrations/levanter/check_belay.py --linked --paloma-fixture
```

The third command checks a three-layer decoder, restarts after four updates and scores all 16 labels on synthetic caches. Use `--require-paloma` for coverage on a real run. The guard checks the pinned tag set, distinct root strings and finite macro scores. It cannot verify data provenance.

For a full-shape systems run on eight H100s, use the GPU environment above.

```sh
.venv/bin/python integrations/levanter/belay.py --batch 128 --length 4096 --fresh --steps 37 --warmup 5 \
    --attention gpu_fa4_cute --link-attention --link-loss --link-embedding
```

The default vocabulary tile is 8,192. Add `--scan-layers --vocab-tile 4096` to trade some speed for a lower allocation. Use `--vocab-tile 2048` with the same layer loop for the original smaller-tile comparison. The tile setting affects only Erythro. Hold the Grug tile constant when reproducing the table.

### Diagnose an update

Use `--audit --replay both --trigger 0.5` to measure both incoming states and include repeated Grug updates. The audit records gradient norms, clipping and embedding moments. It captures the first threshold crossing on each path. `--replay precision` adds a second pair compiled with XLA excess precision disabled, starting from the same default Grug state. Compare `strict_pair` with the ordinary Erythro replay. `grug_delta` measures the effect of changing precision on Grug alone. Compare absolute parameter distances across policies because the relative denominator is the respective Grug update. The [same-state test](https://github.com/hammer/erythro/issues/2#issuecomment-8239965727) shows why. Diagnostic copies and synchronization invalidate performance comparisons.

```sh
XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async run_belay --fresh --first jax --replay heads
run_belay --fresh --first jax --replay --profile trace-fp32
.venv/bin/python integrations/levanter/belay_profile.py trace-fp32
run_belay --fresh --first jax --replay --head-backward compute --profile trace-bf16
.venv/bin/python integrations/levanter/belay_profile.py trace-bf16
```

`--replay` copies the incoming Grug parameters and both moments at sampled indices, then executes an extra Erythro update outside timing. `relative_to_update` divides the one-step discrepancy by the norm of the actual JAX change. A zero denominator gives `null`. The optional `compute` path uses BF16 operands for the output projection backward pass in mixed precision. The default uses FP32. Use `--replay heads` to test both precisions against the exact same incoming Grug state and target update. The second replay program compiles outside the timing interval. Use separate, single-head processes for timings.

`--replay attention` also duplicates the JAX input state, runs the same JAX executable again, and tests both Erythro attention paths against the first JAX result. Compare `replay_impl`, `replay_linked` and `params.relative_to_update` at the same index. Keep layer layout and head precision fixed. The extra executable, state copies and replays use memory and run outside the step timers. To reproduce the long numerical check, use `--steps 720 --first erythro --replay attention` with the unrolled linked path. Use a separate run for speed measurements.

`--profile` captures two additional updates per implementation on the last batch after saving the measured state. The reader shows GPU 0 stream intervals and the largest summed kernel durations. The union counts concurrent work once. Summed kernel times can overlap. Use trace names as leads and confirm bottlenecks with controlled changes.

## Check data loading and validation

Build a local random fixture with its own toy tokenizer to exercise the 16,384-entry vocabulary and full length. The generated data is intended for short runs only. Each validation root contains a `validation` subdirectory. A checkpoint stores both states in one new NPZ file. Resume requires the same recipe, seed and cache paths. `--steps` counts additional updates up to 720 total. Keep checkpoints and traces private. Paths can identify local datasets.

```sh
JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_belay.py --write-d512-fixture toy-cache
export XLA_PYTHON_CLIENT_ALLOCATOR=cuda_async
run_fixture() {
    run_belay --tokenizer "$PWD/toy-cache/tokenizer" --train-cache "$PWD/toy-cache/train" \
      --eval-cache "toy/a=$PWD/toy-cache/a" --eval-cache "toy/b=$PWD/toy-cache/b" "$@"
}
run_fixture --steps 8 --save eight.npz
run_fixture --resume eight.npz --steps 2 --warmup 1 --save ten.npz
```

On the eight-H100 test host, the default allocator failed to find a 41.5 GiB temporary buffer on the second cache-backed update. Selecting `cuda_async` allowed the unsplit fixture to complete. The allocator is a process-level setting. Keep it fixed between implementations and record it with results. The long synthetic timing runs used the default allocator.

A second option is to pass `--microbatches 4` on both the save and resume commands. This reduced Erythro’s compiler estimate to 10.6 GiB per GPU on this shape. The compiled loop averages four microbatch means before clipping and applying AdamW. Use a new checkpoint filename for each experiment.

### What would qualify as a Belay comparison?

1. Run where the approved data lives. Use [the release’s document-shuffled `v16384_shuf` training cache](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/launch.py#L145-L154) and `hero-bpe-v16384`. Check cache provenance, tokenizer metadata and the first examples against Grug. Keep one microbatch for the primary comparison. Averaging microbatch means can change the objective with unequal loss weights.
2. Supply `--train-cache PATH` and a separate `--eval-cache paloma/SUBSET=ROOT` for **every** [Paloma split](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/datasets/paloma.py#L25-L45) from the `2026.09.17` detokenized release. The driver checks that each requested tag loads. Add `--require-paloma` to reject a partial list. Verify all 16 splits independently.
3. Run `--steps 720` and compare final `eval/paloma/macro_loss` and `eval/paloma/macro_bpb` across paired seeds. [Both parameter sets use Grug’s evaluator](belay_state.py) at compute precision with no training z-loss. Repeating native Grug runs establishes the variation to compare against. Report subdomain changes and runtime together.
4. Separately time the complete researcher workflow, including builds, startup, loading, checkpoints and evaluation. Measure sustained asynchronous training separately. This driver deliberately synchronizes each update to compare the two implementations.
