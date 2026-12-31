# Run a staged DeepSeek update

Use this path when the model or its optimizer will not fit on one device. Start with the small CPU experiment. The runtime uses one PJRT client per host and keeps parameters, moments and gradients on the owning devices.

~~~sh
blood build rill.main --release -o rill/run
jq '{stages: 4, owners: 2, window: 3, recipe: .} |
    .recipe.training.model.layers = 4 |
    .recipe.training.model.batch = 4 |
    .recipe.training.microbatches = 4' rill/examples/deepseek-tiny.json > /tmp/staged.json
./rill/run pipeline .pjrt /tmp/staged.json
python scripts/rill/check_pipeline.py .pjrt
~~~

The last command uses NumPy as an independent checkpoint reader. It compares each parameter and Adam moment against an ordinary update, stops at step two, rejects a different seed and checks every byte of the resumed step-four checkpoints. It runs one stage first, then four stages. Each owns two logical CPU devices.

## Choose the layout

`stages` splits contiguous layers. For 27 layers and four stages the ranges are [0,7), [7,14), [14,21) and [21,27). The first owns the embedding. The last owns final normalization and the output head. `owners` is one or two. With two, devices 0 and 1 own the first stage, 2 and 3 own the second, and so on. They split routed experts by ID. Non-expert parameters and stage boundaries are replicated within each pair. There is one data replica.

`training.microbatches` divides the global batch into equal pieces. The program consumes one piece per stage invocation. A global batch of 1,024 with 512 pieces gives **two rows per invocation**, both visible to each owner. A trainer which starts with one different sequence on each expert rank has a different physical layout. Specify the row ordering when comparing results.

`window` bounds the number of pieces in flight. Start with 1 to minimize activation storage. Raise it to overlap work across groups. Within each window, the runtime sends a diagonal of independent programs to PJRT before waiting. A stage keeps its incoming hidden state for recomputation. Backward follows the same sample order, transferring cotangents in the other direction. Gradient sums stay in FP32. The runtime computes a single clipping norm across all stages and updates Adam once per global batch.

### Split the output vocabulary

With two owners and an even vocabulary, set `shard_head` on the outer pipeline specification to split the terminal projection by vocabulary row. It defaults to `false`. Each owner stores half the head, its accumulated gradient and both Adam moments. The embedding remains on the first stage. The objective, clipping rule and requested precision stay the same.

XLA can keep logits and their gradients local, reducing a few numbers per token for the loss and summing the hidden-state gradients across owners. This is most useful when the last stage is the slowest. Small vocabularies and slow interconnects can favor replication. Floating-point reduction order changes, so compare losses and gradients before using the split for a long run. Start from matching initial weights for both layouts. Resume requires the same placement as the saved checkpoint.

~~~sh
jq '.shard_head = true' /tmp/staged.json > /tmp/split.json
./rill/run pipeline .pjrt /tmp/split.json
python scripts/rill/check_pipeline.py .pjrt --shard-head
python integrations/levanter/check_stage_adam.py --pjrt-dir .pjrt --expert-parallel 2 --shard-head
python integrations/levanter/check_deepseek_stages.py --pjrt-dir .pjrt \
    --expert-parallel 2 --shard-head --compute bf16
~~~

The final two checks use the [optional validation environment](../integrations/levanter/VALIDATION.md). They test clipped Adam with nonzero moments and compare four stages with an unpartitioned update, including labels at both ends of each shard.

To measure speed, alternate replicated and split runs on the same devices and inputs. Keep the window, precision, training data and kernels fixed. Use separate output directories. Compare median `update_ns` after warmup, `backward_group_ns`, held loss and per-device peak bytes. On a separate diagnostic run, set `XLA_FLAGS="--xla_dump_to=/tmp/head-hlo --xla_dump_hlo_as_text"` with an empty local directory and a fresh compilation. The optimized terminal graph should project half the vocabulary per owner, with no gather of full logits unless an observation explicitly requests them. Use the device trace below to compare exposed communication on the terminal pair.

### Budget for boundary activations

In a four-stage training run, a window of `r` microbatches requires `r + 2` forward and `r + 3` backward groups. The fourth stage runs its forward work in the backward graph. Each group waits for its slowest member. Increasing the window reduces the number of times the pipeline fills and drains.

For the 512-microbatch DeepSeek example, a BF16 boundary tensor holds `2 × 2048 × 2048` values, or 16 MiB on each receiving GPU.

| Window | Forward groups per update | Backward groups per update | Saved inputs per receiving GPU |
| ---: | ---: | ---: | ---: |
| 8 | 640 | 704 | 128 MiB |
| 32 | 544 | 560 | 512 MiB |
| 128 | 520 | 524 | 2 GiB |
| 512 | 514 | 515 | 8 GiB |

These figures count saved stage inputs only. Allow extra memory for training state, transfer buffers, temporary arrays and workspace. Validation releases each stage input after use. Compare an intermediate window to a larger one on the target hardware before committing to a long run.

The report separates compilation by stage, synchronized forward and backward group times, zeroing, gradient norm, Adam, total update time and the validation loss. Each backward group accumulates directly into its stage’s FP32 buffers. Transfer submission time covers the host calls. The destination program can still wait on a submitted transfer. Set `recipe.profile_memory` on CUDA to record the allocator peak on each GPU.

## Use GPUs and save results

Set `CUDA_VISIBLE_DEVICES` to exactly `stages × owners` devices. Use `pipeline-cuda` with the [CUDA plugin](../docs/PJRT.md). To enable the optional linked projections, first generate the inner recipe using [the expert bindings](../benchmarks/experts/bindings.py), then wrap that recipe in the outer layout. Review the library and append `--allow-ffi`. The native staged path supports DeepSeek, Adam, full causal sequences and a single seed. It currently uses local expert kernels and one host.

For `recipe.checkpoint` and `recipe.resume` supply directories. Each contains a file per stage. Keep the entire set together. Restore verifies the graph, initial weights, prepared batches, schedule and stage number, and rejects inconsistent completed steps. Saving materializes a stage's optimizer state in host memory. Use `recipe.export_hf` with a fresh directory to stream one Hugging Face model from the trained stage owners. Rill writes the model configuration and parameter file. Retain the matching tokenizer from the original source.

Tracing writes stage-local observations, one file per stage and microbatch containing routed layers. The row index in the filename is the microbatch index. Capturing inside the backward program observes the recomputed forward pass before the update. A staged timing includes requested transfers and file writes. Limit persistent traces when working with private data.

## Account for one update

Set `profile_step` on the outer pipeline specification to the absolute training step to inspect. Zero, the default, disables profiling. For example, to inspect step two of the CPU example above:

~~~sh
jq '.profile_step = 2' /tmp/staged.json > /tmp/profile.json
./rill/run pipeline .pjrt /tmp/profile.json | jq '.steps[] | select(.profile)'
~~~

The extra clocks cover that update only. They preserve launch order, waits and the training graph. No extra device synchronization is requested. Within `profile`, the `forward` and `backward` arrays are indexed by stage ID, even though backward launches in reverse order. The final stage scores inside backward, so its separate forward call count is zero.

| Host measurement | What it covers |
| --- | --- |
| `feed_ns` | Assemble the inputs, including any token staging |
| `submit_ns` | Submit the executable and register its pending outputs |
| `finish_ns` | Wait after prior finishes, validate outputs and register buffers |
| `transfer_submit_ns` | Enqueue transfers from that stage |
| `loss_read_ns` | Read and check the scalar loss |
| `routes_ns` | Read routes, package arrays and write files if tracing is on |
| `release_ns` | Check live buffers and release unused ones across the pipeline between groups and windows |

Submission and finish times are **inside** the top-level group timings. A long first finish may hide much of another stage’s work. Use a device trace to compare actual activity. Transfer times likewise break down the existing top-level transfer total. To account for the rest of the update, sum the top-level group, transfer, zero, norm and Adam times, then add feed, loss, route and release times. The remainder includes scheduling and accounting overhead. Validation and checkpoints run outside the update.

### Measure GPU activity

Use an Nsight Systems **node-level** CUDA capture. A graph-level capture can hide all kernels on an owner. This example measures an entire short run. To study one update, restrict capture to that update with an external profiler range. The host `profile_step` setting controls only Rill’s clocks.

~~~sh
nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none \
    -o pipeline ./rill/run pipeline-cuda .pjrt /tmp/profile.json
nsys export -t sqlite -o pipeline.sqlite pipeline.nsys-rep
python scripts/rill/profile_pipeline.py pipeline.sqlite --stages 4 --owners 2 > activity.json
python -m unittest discover -s scripts/rill -p test_profile_pipeline.py
~~~

This read-only analysis expects consecutive CUDA ordinals from zero in stage order. Use a single process and visible devices in that order. The tool rejects missing kernel devices, unresolved names and opaque graph ranges. It sweeps the interval from the first CUDA activity start to the last end, counting overlapping ranges once at each level. For each device, stage and the whole job, these four fields sum to `span_ns`:

- `work_only_ns` covers non-NCCL kernels, local copies or memory fills without observed communication.
- `communication_only_ns` covers kernels with NCCL in the symbol or host and peer copies without other observed work.
- `overlap_ns` covers simultaneous communication and work, potentially on different devices within a stage or job.
- `unobserved_ns` covers gaps in these CUDA records, including host work, synchronization and pipeline bubbles.

The `inclusive_ns` categories can overlap. Copy counts and bytes belong to the activity’s recorded device, including the sending device for typical peer copies. NCCL kernel time may include waiting. Other kernels can implement communication too. Treat these numbers as evidence for follow-up experiments. Neither the sum across devices nor the communication-only duration predicts the speedup from a change. Compare elapsed times with profiling disabled.
