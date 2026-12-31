# Check the routed expert block

Follow the [Belay installation](BELAY.md#install) to get the pinned Grug source and build Erythro. The checks exercise one block on synthetic batches with 128 experts and four selections per token, then 384 experts and eight selections. Width is 64, hidden width is 32 and each device receives 96 tokens. The [router check](check_router.py) also exercises 4,096-token batches independently.

Blood selects experts with biased logits, computes normalized sigmoid weights from the original logits and updates the router bias using a distributed histogram. It also computes the input and router gradients through the mixture weights. [The linker](experts.py) imports Grug's dispatch, expert MLP and pullback into the same module. The block returns the pending bias for the next batch. The optional [AdamW update](expert_update.blood) runs inside the same compiled module. The examples use one block and synthetic output gradients. A full training run still needs the surrounding decoder, data and training schedule.

## Run on CPU

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
.venv/bin/python -m unittest test_router
.venv/bin/python check_router.py
.venv/bin/python check_experts.py
.venv/bin/python check_experts.py --activation relu2
.venv/bin/python check_experts.py --compute bf16 --compare-rounding
.venv/bin/python check_expert_steps.py
.venv/bin/python check_experts.py --implementation ragged_all_to_all --lower-only
unset JAX_NUM_CPU_DEVICES JAX_PLATFORMS
```

Logical CPU devices exercise the fixed pooled transport. On CPU, XLA can lower the ragged path to MLIR but cannot execute its collective. For execution on [one H100 host](BELAY.md#set-up-one-h100-host) with two, four or eight GPUs, use the pinned Grug GPU settings.

```sh
export RAGGED_DOT_IMPL=xla
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_experimental_ragged_all_to_all_use_device_kernel=false --xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel=true"
.venv/bin/python check_experts.py --implementation ragged_all_to_all
.venv/bin/python check_experts.py --implementation ragged_all_to_all --activation relu2 --compute bf16 --compare-rounding
.venv/bin/python check_expert_steps.py --implementation ragged_all_to_all
```

## Check the d512 latent and shared experts

Use the Belay environment above with two, four or eight devices. The [comparison](check_latent.py) defaults to 96 synthetic tokens per device, strict BF16 rounding and the full d512 weight shapes. Add `--tiny` to use model width 64. CPU uses fixed pooled transport for both shapes. On GPU, use the flags above. The basic track uses fixed pooled transport and S7 defaults to ragged transport.

```sh
.venv/bin/python check_latent.py --track moe
.venv/bin/python check_latent.py --track s7
```

Both tracks route at width 512, normalize a 256-wide latent before dispatch, then expand the weighted expert output and add two shared experts. [Basic MoE](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_tracks.py#L49) selects four of 128 experts. It inherits [width 256](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/launch.py#L239-L271) and uses SwiGLU. [S7](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_s7.py#L128-L145) selects eight of 384 and uses squared ReLU at width 384 in both paths.

[Blood](latent.blood) implements the projection, normalization, shared experts and their derivatives around the linked expert bank. The check covers Grug's `moe_and_shared_fused` sublayer, from its input to the sum before short convolution. It checks dispatch and counts exactly, then reports relative L2 and maximum absolute error for each numerical result with a 0.1% relative L2 guard. It excludes attention, optimizer updates and training throughput.

## Follow a change in load across four updates

[The trajectory check](check_expert_steps.py) starts with zero router bias. One third of the second batch concentrates on a single input pattern. The next two batches return to the original distribution. Blood and Grug independently carry forward their own FP32 weights, AdamW moments and pending quantile bias. Both use strict BF16 compute, a constant learning rate and no clipping. Blood runs the update on the expert mesh. The reference runs Grug's expert block and a separate Optax update. The check compares all outputs and states after every step and reconstructs the number of overflows from the selected expert IDs. The reported objective is the inner product with the synthetic output gradient.

Check the first batch after the skew. The `replay` record reuses the same weights, moments and inputs for step 3, sets only the incoming bias to zero and discards the alternate update. With 384 experts on eight logical CPU devices, load was 8.00029 while the fixed pooled transport dropped 54 assignments out of 6,144. The replay changed the selected expert sets for 16 tokens and dropped zero assignments. This controlled distribution change illustrates why the load metric alone can miss overflow. It gives no evidence about how often this happens in natural training data.

## Read the checks

- **Balanced and overloaded routing.** Each test predicts which assignments fit capacity, checks drop counts and compares outputs and gradients. FP32 uses a dense reference with a mask. BF16 uses the pinned Grug block. The forced overload sends every token to the first group of experts. On eight logical CPUs with 384 experts the load metric stayed near 8 even as 6,008 of 6,144 assignments dropped. Log counts and drops alongside load.
- **Rounding.** The optional probe places more logits near the selection boundary. With XLA's default precision on eight CPU devices, the two implementations disagreed on expert membership for 16 of 768 tokens with 128 experts and 21 with 384. Strict rounding removed those differences in this test. Use `load_module(spec, runtime, strict=True)` for BF16 comparisons and set `xla_allow_excess_precision=False` on the reference. Compare the `strict` and `defaults` records on each backend. Slot differences include reordering the same experts.
- **Scope.** These fixtures measure correctness. See [issue #7](https://github.com/hammer/erythro/issues/7) for hardware results and remaining training work.
