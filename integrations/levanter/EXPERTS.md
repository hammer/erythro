# Check the routed expert block

The [expert-parallel block](experts.py) runs with just the [core CPU setup](VALIDATION.md#install-the-jax-cpu-environment). Blood selects experts, computes normalized sigmoid weights from the unbiased logits and estimates the next routing bias with a distributed histogram. A [linked JAX function](pooled_experts.py) moves selected rows to the devices that own their experts and returns weighted outputs and derivatives. Blood differentiates the routing weights and can apply [AdamW](../../rill/model/expert_update.blood) inside the same executable.

Use this block to study traffic, overflow, gradients and updates on a sharded expert bank. It accepts activations and output gradients. For language modeling, the [standalone MoE decoder](../../docs/MOE.md) trains a separate single-device model.

## Run without Marin or Grug

Run these commands from the Erythro repository root.

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
PYTHONPATH=integrations/levanter .venv/bin/python -m unittest test_router test_expert_parallel
.venv/bin/python integrations/levanter/check_experts.py --implementation pooled
.venv/bin/python integrations/levanter/check_experts.py --implementation pooled --activation relu2
```

[The two-device test](test_expert_parallel.py) uses a small FP64 NumPy model, central differences for every input, router and expert matrix entry, and the first AdamW update. It covers a balanced batch and a skewed batch with losses at both transport stages. [The larger checks](check_experts.py) select four of 128 experts and eight of 384. They use width 64, hidden width 32 and 96 tokens per device. The FP32 reference gathers the selected expert weights locally. The distributed implementation keeps the weights sharded. Look for `all_to_all` in the emitted program summary and compare the balanced and overloaded drop counts. Logical CPUs test collective semantics. Use physical devices to measure network performance.

The Python API defaults to `implementation="pooled"`. The comparison scripts retain their existing Marin defaults, so specify the implementation explicitly.

For an interactive Python session or a script outside the integration directory, put the driver modules on `PYTHONPATH`. This example uses the logical CPUs configured above.

```sh
PYTHONPATH=integrations/levanter .venv/bin/python - <<'PY'
from experts import routed_mlp
from host import Runtime, load_module

runtime = Runtime("cpu")
spec = routed_mlp(
    runtime, devices=2, tokens=8, experts=4, k=2, width=8, hidden=3,
    capacity_factor=1.0, optimizer=dict(clip=0, warmup=0, min_ratio=1),
)
step = load_module(spec, runtime, strict=True)
PY
```

See [the test](test_expert_parallel.py) for the initial feeds. Carry forward the returned FP32 weights, moments, step counter and bias. Without an optimizer the block returns gradients and pending bias. The BF16 latent mode adds two shared experts and currently supports just the forward and gradient computation. The BF16 transport sums route derivatives in FP32. A [regression check](test_expert_parallel.py) uses derivatives of 1280, 1.25, −1280 and 1.25. Summing those contributions in BF16 lost half of the correct input gradient of 2.5 on CPU.

### Match a decoder layer

The block's default normalized gates sum to 2.5, following the Marin router. A standalone decoder with at least two selections uses 1.0. Pass `renorm=1.0` to `routed_mlp` and use zero routing bias to compare their first updates. For top-1 the decoder instead uses an unnormalized sigmoid, so a fixed gate sum cannot reproduce it.

[The decoder comparison](test_expert_parallel.py) reconstructs the inputs of one attention-disabled layer, packs its expert matrices into the two-device layout and reserves enough capacity for every assignment. It scores the sharded output through the residual and language model head, then supplies the resulting cotangent to the block. It checks routes, loss, router and expert weights and both Adam moments against a complete decoder update. This requires two block invocations. Fusing the distributed block into decoder training and carrying bias across updates remain separate work.

### Which assignments survive?

For `T` total tokens, `K` selections, `E` experts, `D` devices and capacity factor `f`, the one-wave implementation applies two limits.

1. Each sender reserves `ceil(f × T × K / D²)` slots per destination. Fill them in local token order, then top-K order within a token. Send the expert IDs and activations in separate all-to-all calls.
2. Each receiver reserves `ceil(f × T × K / E)` slots per expert. Visit slot zero from every sender before slot one, continuing round-robin. Compute the local batched projections, then return the rows to their original sender. The pullback reverses this traffic.

Buffers are capped at the maximum possible assignments. Each sender can offer at most `T × K / D` rows to one destination. Each expert can see at most `T` rows because a token picks distinct experts. The reported `dropped` count includes both limits. The router normalizes before clipping. A surviving assignment keeps its original weight when another assignment drops. Route counts and the load metric include every attempted assignment. This implementation uses padded buffers and a stable sort. It makes no throughput claim for large GPU runs or equivalence to ragged dispatch.

## Compare with Grug

Follow the [Belay installation](BELAY.md#install) for the pinned Grug checkout. The BF16, trajectory and latent comparisons below pair Erythro’s independent transport with Grug’s fixed pooled reference. Both receive the same input fixtures. Use the [optional adapter](grug_experts.py) to link Marin’s own kernels instead by choosing `fixed_pooled_wave_all_to_all` or `ragged_all_to_all`.

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
.venv/bin/python integrations/levanter/check_experts.py --implementation pooled --compute bf16
.venv/bin/python integrations/levanter/check_experts.py --implementation pooled --compute bf16 --activation relu2
.venv/bin/python integrations/levanter/check_expert_steps.py --implementation pooled
.venv/bin/python integrations/levanter/check_latent.py --implementation pooled --track moe
.venv/bin/python integrations/levanter/check_latent.py --implementation pooled --track s7
.venv/bin/python integrations/levanter/check_router.py
.venv/bin/python integrations/levanter/check_experts.py --compute bf16 --compare-rounding
.venv/bin/python integrations/levanter/check_experts.py --implementation ragged_all_to_all --lower-only
unset JAX_NUM_CPU_DEVICES JAX_PLATFORMS
```

Logical CPU devices exercise the fixed pooled transport. On CPU, XLA can lower the ragged path to MLIR but cannot execute its collective. For execution on [one H100 host](BELAY.md#set-up-one-h100-host) with two, four or eight GPUs, use the pinned Grug GPU settings.

```sh
export RAGGED_DOT_IMPL=xla
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_experimental_ragged_all_to_all_use_device_kernel=false --xla_gpu_unsupported_use_ragged_all_to_all_one_shot_kernel=true"
.venv/bin/python integrations/levanter/check_experts.py --implementation ragged_all_to_all
.venv/bin/python integrations/levanter/check_experts.py --implementation ragged_all_to_all --activation relu2 --compute bf16 --compare-rounding
.venv/bin/python integrations/levanter/check_expert_steps.py --implementation ragged_all_to_all
```

## Check the d512 latent and shared experts

Use the Belay environment above with two, four or eight devices. The [comparison](check_latent.py) defaults to 96 synthetic tokens per device, strict BF16 rounding and the full d512 weight shapes. Add `--tiny` to use model width 64. CPU uses fixed pooled transport for both shapes. On GPU, use the flags above. The basic track uses fixed pooled transport and S7 defaults to ragged transport.

```sh
.venv/bin/python integrations/levanter/check_latent.py --track moe
.venv/bin/python integrations/levanter/check_latent.py --track s7
```

Both tracks route at width 512, normalize a 256-wide latent before dispatch, then expand the weighted expert output and add two shared experts. [Basic MoE](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_tracks.py#L49) selects four of 128 experts. It inherits [width 256](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/launch.py#L239-L271) and uses SwiGLU. [S7](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/belay_s7.py#L128-L145) selects eight of 384 and uses squared ReLU at width 384 in both paths.

[Blood](../../rill/model/latent.blood) implements the projection, normalization, shared experts and their derivatives around the linked expert bank. The check covers Grug's `moe_and_shared_fused` sublayer, from its input to the sum before short convolution. It checks dispatch and counts exactly, then reports relative L2 and maximum absolute error for each numerical result with a 0.1% relative L2 guard. It excludes attention, optimizer updates and training throughput.

## Follow a change in load across four updates

[The trajectory check](check_expert_steps.py) starts with zero router bias. One third of the second batch concentrates on a single input pattern. The next two batches return to the original distribution. Blood and Grug independently carry forward their own FP32 weights, AdamW moments and pending quantile bias. Both use strict BF16 compute, a constant learning rate and no clipping. Blood runs the update on the expert mesh. The reference runs Grug's expert block and a separate Optax update. The check compares all outputs and states after every step and reconstructs the number of overflows from the selected expert IDs. The reported objective is the inner product with the synthetic output gradient.

Check the first batch after the skew. The `replay` record reuses the same weights, moments and inputs for step 3, sets only the incoming bias to zero and discards the alternate update. With 384 experts on eight logical CPU devices, load was 8.00029 while the fixed pooled transport dropped 54 assignments out of 6,144. The replay changed the selected expert sets for 16 tokens and dropped zero assignments. This controlled distribution change illustrates why the load metric alone can miss overflow. It gives no evidence about how often this happens in natural training data.

## Read the checks

- **Balanced and overloaded routing.** Each test predicts which assignments fit capacity, checks drop counts and compares outputs and gradients. FP32 uses a dense reference with a mask. BF16 uses the pinned Grug block. The forced overload sends every token to the first group of experts. On eight logical CPUs with 384 experts the load metric stayed near 8 even as 6,008 of 6,144 assignments dropped. Log counts and drops alongside load.
- **Rounding.** The optional probe places more logits near the selection boundary. With XLA's default precision on eight CPU devices, the two implementations disagreed on expert membership for 16 of 768 tokens with 128 experts and 21 with 384. Strict rounding removed those differences in this test. Use `load_module(spec, runtime, strict=True)` for BF16 comparisons and set `xla_allow_excess_precision=False` on the reference. Compare the `strict` and `defaults` records on each backend. Slot differences include reordering the same experts.
- **Scope.** These fixtures measure correctness. See [issue #7](https://github.com/hammer/erythro/issues/7) for hardware results and remaining training work.
