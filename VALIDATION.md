# Validate a decoder edit

For a trial without Python, use [the Blood FFI runner](PJRT.md). The optional [Python PJRT host](PJRT.md#optional-python-host-without-jax) also works without JAX. For the core JAX path, start with the [CPU setup](README.md#try-it-on-cpu), then activate the environment with `source .venv/bin/activate`. These examples use Blood for the model, derivatives and optimizer. Python provides inputs and calls JAX and XLA to execute the program. You can run the whole CPU path without Grug or a Marin checkout.

## Does the edit reach the graph?

Try a trainable per-channel scale on each attention and MLP branch. [The decoder](llama.blood) adds one to each scale parameter before multiplication. Initializing those parameters to zero preserves the first forward pass.

```sh
base='{"compute":"fp32"}'
edit='{"compute":"fp32","model":{"variants":{"layer_scale":true}}}'
python verify.py --through graph --config "$edit"
python query.py --config "$base"
```

The default two-layer model has 4,960 parameters. This change adds 64, one per channel per branch per layer. Check the edited fields and parameter count. The graph ID fingerprints emitted MLIR. A different ID alone cannot establish that an edit changes predictions.

[verify.py](verify.py) prints one JSON object per stage with elapsed seconds and exits on the first failure. Stop at `check` for Blood’s static checks, `properties` for native Blood tests or `graph` to include a release rebuild, recipe checks and tracing. These stages require no accelerator. A static check alone never reads the candidate JSON. After a source edit, rebuild before calling `query.py --config`, `standalone.py` or the binary directly.

- `./erythro config "$edit"` shows every resolved field. Passing an explicit `{}` selects Blood defaults, including BF16. Omitting `--config` in the validation or standalone runner selects FP32.
- `python query.py --symbol Tensor.along --callers 3` gives the signature, caller count and three call sites. Use `blood show Tensor.along` to read the implementation.
- `python test_properties.py --seed 17 --cases 4` runs four generated cases against NumPy. Replay a reported failing seed with `--cases 1`. The tag list describes the traces exercised. Many distinct operations can share a tag. With the core JAX environment, add `--boundaries` and set `JAX_NUM_CPU_DEVICES=8` to run the separate numerical checks for tags omitted by the generated probe.

## Can the model train and score?

```sh
python verify.py --config "$edit"
python verify.py --through sweep --control "$base" --config "$edit"
```

The default CPU run checks selected numerical properties, the optimizer schedule and held-out scoring, then trains the candidate for eight updates. Use `--files TRAIN VALIDATION --steps 24` on either command to compare the same bytes with a vocabulary of at least 256. The sweep runs both designs with initialization seeds 31, 17 and 37. It rejects identical training graphs and mismatched compute types or data shapes, then checks the hashes of both input splits. Negative loss changes favor the candidate. A passing comparison means the experiment completed with matched inputs. The synthetic sequences count up from different starting tokens, so even a consistent win on this task is weak evidence for a research decision.

To use actual bytes, give [standalone.py](standalone.py) two separate files. This example consumes the first 3,072 training bytes and 128 validation bytes. Use different documents and check for near-duplicates yourself. The runner rejects identical files and exact matches between aligned training and validation rows. Shifted copies can still slip through.

```sh
python standalone.py \
  --config '{"model":{"vocab":256,"length":32,"batch":4,"variants":{"layer_scale":true}},"compute":"fp32","donate":true}' \
  --steps 24 --seed 31 --seed 17 --seed 37 --files llama.blood trace.blood
```

Shared weights are initialized by name and seed. Optimizer state comes from the training graph’s input ports. Each candidate reuses its compiled programs across seeds. The unrolled, forward-only scorer reports plain next-token cross-entropy, omitting the training z-loss and the final position of each row. Inspect `initial_loss` and `loss` on the same validation rows. Save the commit, resolved config, seeds and data hashes with results. Repeated tuning against these rows turns them into development data. Keep a separate test set for confirmation.

## When to use more compute

- For the full local regression suite, run `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8 python -m unittest discover`. Measure first builds, unchanged reruns and actual source edits separately. The stage timers include child process startup. The runner's outer startup and environment installation are extra.
- With GPU-enabled JAX and an available device, `python verify.py --through gpu --config "$edit"` adds one single-device trial after CPU validation. Remove any CPU-only JAX platform override first. The standalone runner requires fixed query scaling and no device mesh. JAX trials can opt into [the reference implementations](reference_kernels.py) with `linked_attention`, `linked_loss` and `linked_embedding`. The direct PJRT path uses built-in kernels. It never provisions hardware.
- For an independent kernel, use [the typed linker](linker.py). [This test](test_linker.py) binds a JAX embedding derivative without Grug and checks repeated indices against NumPy. Use [pooled transport](EXPERTS.md) to test sharded expert routing without Grug. Grug remains available for the [fused adapters](packed.py) and [comparison transport](grug_experts.py).
- For designs implemented in both trainers, run a [matched comparison](SEARCH.md). For the fixed vanilla-d512 recipe only, use the [Belay setup](BELAY.md) and `python verify.py --through belay --release-caches paths.json`. The file must contain a `train_cache` path and an `eval_cache` mapping from all 16 Paloma tags to their cache paths. This runs the GPU smoke test and then the 720-step paired baseline. It rejects candidate overrides. A new Blood-only design needs its own confirmation experiment.

Use the [paired agent benchmark](AGENTBENCH.md) to measure the effort required to produce a correct edit. A fast graph check tells you only one part of that cost.

## Where to test a change

Start with the earliest point where the bug becomes observable. Run the compiler tests with Blood alone, even on a machine with no Python environment.

```sh
blood check
blood test --engine native
blood test --engine native --seeds 128
```

The last command runs only seeded tests. It complements the ordinary suite. Use `blood test` for the VM engine and its replay and shrinking support.

| Question | Test |
| --- | --- |
| Is the model configuration valid? | [Blood recipe checks](contracts_tests.blood) and [MoE constraints](moe_tests.blood) |
| Did the compiler keep the right dtype, shape and layout through differentiation? | [Seeded Blood traces](trace_tests.blood), [mapped derivatives](properties_tests.blood) and [MoE gradient and placement tests](moe_tests.blood) |
| Does the Blood host generate the intended inputs? | [Native initializer, byte split and synthetic batch tests](native_inputs_tests.blood) |
| Does the compiled program return known values on a CPU? | [Blood checks](native.blood) via `./erythro native-check .pjrt` after the [native build](PJRT.md) |
| Does the resulting program compute the right derivatives? | [NumPy lane calculations](test_properties.py) and [an exhaustive MoE model with finite differences](test_moe.py) |
| Do the plugin, JAX and device collectives execute the same update? | [Blood trials against jaxlib](check_native.py), [all Python PJRT outputs](check_direct.py) and [sharded block comparison](test_expert_parallel.py) |

For example, a Blood test traces repeated expert selection and inspects the accumulation precision of the gradient. Checking the values also requires executing the program. The independent calculation evaluates every expert and compares individual gradients, avoiding reuse of the compiler’s derivative rules.
