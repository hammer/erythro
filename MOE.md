# Train a mixture of experts without Grug

The [Blood decoder](rill/model/llama.blood) can train a router and a bank of SwiGLU experts in every feed-forward block. Use this path to test routing, shared experts and mixed layer layouts. It needs no Marin checkout. Start with [the native MoE trial](PJRT.md#train-a-mixture-of-experts-on-two-files) for a Python-free run or activate the [core CPU environment](VALIDATION.md#install-the-jax-cpu-environment) for the commands below.

## Compare a dense and a sparse decoder

```sh
dense='{"compute":"fp32","model":{"hidden":24}}'
moe='{"compute":"fp32","model":{"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
python verify.py --through sweep --control "$dense" --config "$moe"
```

Each sparse layer runs two 8-channel experts plus one always-on 8-channel branch. The dense layer runs 24 hidden channels. This matches the active SwiGLU width. The sparse model also pays for routing and holds four expert matrices per projection. Compare total parameters with `python query.py --config "$moe"` and report elapsed time alongside loss. The `moe` summary separates the full routed bank from the subset selected per token across all routed layers. Both counts exclude shared weights and router weights. The [sweep](VALIDATION.md) uses short synthetic sequences.

To train on local bytes, use a vocabulary of at least 256 and pass separate training and validation files. The example consumes the first 3,072 bytes of one file and the first 128 of the other.

```sh
python standalone.py \
  --config '{"compute":"fp32","donate":true,"audit":true,"model":{"vocab":256,"length":32,"batch":4,"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}' \
  --steps 24 --seed 31 --seed 17 --seed 37 --files rill/model/llama.blood core/trace.blood
```

## Set the routing policy

| Field in `model.variants` | Behavior |
| --- | --- |
| `moe_experts` | Number of experts in each routed layer. Zero selects the dense decoder and requires all other MoE fields to be zero. |
| `moe_top_k` | Number of distinct experts per token, from 1 through `moe_experts`. |
| `moe_shared_hidden` | Width of a separate SwiGLU branch added to every routed token. Zero omits it. |
| `moe_dense_layers` | Number of leading dense layers. Leave at least one routed layer. Use unrolled or rematerialized layers for mixed stacks. |

`model.hidden` sets the width of each expert and of any leading dense layer. Router weights have shape `[experts, width]`. Expert weights have shape `[experts, out, in]`. Scanning stacks a leading layer dimension. AdamW updates the whole bank, so a weight can change through momentum or weight decay even when no token selects that expert. With Hyperball, the router uses Adam and each expert projection keeps its own Frobenius norm.

[Routing](rill/model/snowball.blood) chooses the largest logits with lower expert IDs winning ties. Top-1 uses the selected sigmoid directly so the router can learn. For larger K the selected sigmoid weights are divided by their sum plus 1e-9. Backpropagation treats the IDs as fixed and differentiates both the selected gates and the chosen experts. The combine sum and the scatter-add of repeated expert gradients use FP32.

Enable `audit` in the recipe to expose `model.layers.N.mlp.routes` and `model.layers.N.mlp.counts` on the forward-only `score` graph. N is the zero-based layer number including any dense prefix. Routes have shape `[batch, length, k]`. Counts include every position that executed the block, even ones with zero loss weight. They sum to `batch × length × k` per routed layer. The standalone runner reports the final validation histograms under `trials[].expert_counts`. Inspect these histograms across batches to find unused experts.

## What the checks establish

```sh
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 python -m unittest test_moe test_router
```

[The tests](test_moe.py) compare a complete one-layer model with its attention output zeroed against a float64 NumPy calculation that evaluates **all** experts. They check top-1 and top-2 routes, counts, loss and finite differences for every router, expert and embedding entry. Other checks exercise shared branches, tied logits, scanned layers, microbatch accumulation, expert norms and partitioning of the width across two logical CPU devices.

This implementation gathers selected weights for each token. Intermediate storage can grow with `tokens × k × width × hidden` per projection. Use small trials. There is no capacity drop, auxiliary load-balancing loss or carried balancing bias in the decoder. The [expert-parallel block](EXPERTS.md) covers inter-device dispatch and capacity experiments separately. Sharding weights over the batch mesh in the decoder does not provide that dispatch.
