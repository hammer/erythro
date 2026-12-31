# Train a mixture of experts

The [Blood decoder](rill/model/llama.blood) can replace a dense feed-forward layer with a router and a bank of SwiGLU experts. [Build Rill](rill/README.md#first-run) and install a CPU plugin first. Run the following from the repository root.

## Compare a dense and a sparse decoder

This comparison holds the active feed-forward width at 24 channels. The sparse model selects two eight-channel experts and always runs a shared eight-channel branch. It pays extra for routing and stores four expert matrices per projection.

```sh
dense='{"compute":"fp32","model":{"hidden":24}}'
moe='{"compute":"fp32","audit":true,"model":{"hidden":8,"variants":{"moe_experts":4,"moe_top_k":2,"moe_shared_hidden":8}}}'
./rill/run plan "{\"training\":$moe}"
./rill/run compare .pjrt "{\"baseline\":$dense,\"candidate\":$moe,\"trial\":{\"steps\":8,\"seeds\":[31,17,37]}}"
```

Inspect each pair’s `loss_delta` and update times. A negative delta favors the sparse model on the held-out batch. For a byte-level trial on local data, follow [the two-file example](PJRT.md#train-a-mixture-of-experts-on-two-files). To vary the balancing penalty alone, use [the paired routing experiment](README.md#try-it-on-cpu).

## Set the routing policy

| Field in `model.variants` | Behavior |
| --- | --- |
| `moe_experts` | Number of experts in each routed layer. Zero selects the dense decoder and requires all other MoE fields to be zero. |
| `moe_top_k` | Number of distinct experts per token, from 1 through `moe_experts`. |
| `moe_shared_hidden` | Width of a separate SwiGLU branch added to every routed token. Zero omits it. |
| `moe_dense_layers` | Number of leading dense layers. Leave at least one routed layer. Use unrolled or rematerialized layers for mixed stacks. |

`model.hidden` sets the width of each expert and of any leading dense layer. Router weights have shape `[experts, width]`. Expert weights have shape `[experts, out, in]`. Scanning stacks a leading layer dimension. AdamW updates the whole bank, so a weight can change through momentum or weight decay even when no token selects that expert. With Hyperball, the router uses Adam and each expert projection keeps its own Frobenius norm.

[Routing](rill/model/snowball.blood) chooses the largest logits with lower expert IDs winning ties. Top-1 uses the selected sigmoid directly so the router can learn. For larger K the selected sigmoid weights are divided by their sum plus 1e-9. Backpropagation treats the IDs as fixed and differentiates both the selected gates and the chosen experts. The combine sum and the scatter-add of repeated expert gradients use FP32.

Enable `audit` in the recipe to expose `model.layers.N.mlp.routes` and `model.layers.N.mlp.counts` on the forward-only `score` graph. N is the zero-based layer number including any dense prefix. Routes have shape `[batch, length, k]`. Counts include every position that executed the block, even ones with zero loss weight. They sum to `batch × length × k` per routed layer. Rill reports the final validation histograms under `runs[].expert_counts` in train mode. To inspect each training batch, [save route archives](rill/README.md#observe-expert-routing). Inspect these histograms across batches to find unused experts.

## What the checks establish

Run `./erythro native-check .pjrt` after `blood build --release` to exercise top-1, top-2, tie breaking and counts in Blood. The [optional comparison environment](integrations/levanter/VALIDATION.md) adds independent tests.

[The tests](integrations/levanter/test_moe.py) compare a complete one-layer model with its attention output zeroed against a float64 NumPy calculation that evaluates **all** experts. They check top-1 and top-2 routes, counts, loss and finite differences for every router, expert and embedding entry. Other checks exercise shared branches, tied logits, scanned layers, microbatch accumulation, expert norms and partitioning of the width across two logical CPU devices.

## Group expert rows

For small projections the decoder gathers the selected weights. Once `tokens × k × width × hidden` reaches 1,048,576 elements per projection it [groups rows by expert](rill/model/snowball.blood) instead. Each row carries its original slot so the sum still follows top-k order. The [grouped dot](core/grouped.blood) processes at most 32 consecutive rows from the same expert at once. The reverse pass recomputes the hidden activations and adds each tile’s weight gradients into an FP32 bank. This bounds storage for expanded activations by `tokens × k × (width + hidden)` and removes the expansion of expert weights per token.

The tile cursor runs sequentially in a StableHLO loop. Measure it on your device before choosing a large workload. `grouped_swiglu` accepts sorted local expert IDs and output-first weights. The caller handles cross-device dispatch and the final mix. The optional `./erythro expert-bank '{}'` graph contains the complete block and gradients for input, scales and three banks. Pass `{"gather":true}` for the small reference calculation.

The `balance` setting adds a training penalty for uneven routing. This decoder uses no capacity drop or carried balancing bias. The [expert-parallel block](integrations/levanter/EXPERTS.md) covers inter-device dispatch and capacity experiments separately. Sharding weights over the batch mesh in the decoder does not provide that dispatch.
