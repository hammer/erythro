# What survives a port from Levanter to Blood?

**A complete tiny FP32 training step works. Matching every attention output still leaves room for different training gradients.** Keep native JAX as the training implementation. Erythro is useful as an independent way to test which operations change a result.

These CPU measurements are from 30 December 2026. The [reproduction guide](REPRODUCE.md) pins the dependencies and includes commands for the passing and failing cases. [Marin at a9e370a](https://github.com/marin-community/marin/tree/a9e370a0e9b5387d62db5ef94c296e5eff354b26) supplies the reference functions. The [Blood implementation](https://github.com/hammer/erythro/tree/be47b559064ad4563053e4e571f3a153298c339c) and [additional JAX controls](https://github.com/hammer/erythro/commit/4b332ba130b721ff8e49b5909fa80c40909a89c5) use those functions only in the comparison scripts. The [changing-batch test](https://github.com/hammer/erythro/tree/b5bd928c2f52b9bf1381da447cd0b6f248e2d747) adds a mixed-precision update to the same implementation. Both implementations run on XLA, so a shared compiler error could evade these checks.

## A complete decoder

[Levanter's native Llama](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L428-L534) initializes a decoder with two blocks, four query heads, hidden width 16, MLP width 24 and vocabulary 32. Erythro takes those same named weights and two sequences of eight tokens. The reference builds the mask with [GrugLmExample.causal](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/data/text/examples.py#L135-L169). Erythro builds it independently from segment IDs and weights.

| [FP32 test](decoder.py) | Observed |
| --- | --- |
| Two or four key/value heads, 16 initializations each | All 32 sets of logits, losses, masks and 672 parameter-gradient arrays met the threshold. Largest absolute gradient error was 4.77 × 10⁻⁶. |
| Packed documents, padding, repeated IDs, all labels masked, or one label of weight 0.25 | Masks matched exactly. Editing an earlier document left the next document's logits unchanged. |
| 26 AdamW steps on one fixed batch | Loss before the first and last updates was 4.07795 and 1.56323. Relative L2 error against Levanter plus Optax over the final 20 losses was 6.57 × 10⁻⁸. Largest absolute state error at step 26 was 5.66 × 10⁻⁷. |
| Compiled loop with six disabled batches containing NaN loss weights | The 20 active updates matched individual Erythro calls exactly. Resuming from in-memory state at position 13 matched uninterrupted execution on all 64 arrays. |

The [training loop](../../core/scan.blood) applies the [AdamW update](../../rill/model/optimizer.blood) to 21 parameter tensors and two moments per parameter, plus the step count. The replay uses a floating-point counter for this short horizon. The threshold was `1e-5 + 1e-5 × abs(reference)` per FP32 element. The 26-step design follows [Marin's small-scale comparison](https://github.com/marin-community/marin-logbooks/blob/2b17db78aedc0a603664238fbfa0bc0c68542d2b/lib/levanter/scripts/bench/bench_llama_native.py#L58-L85). Repeated exposure to one synthetic batch tests optimizer drift. It gives no evidence of generalization.

### Four logical devices

[The partitioned test](mesh.py) splits storage over a 2 × 2 data/model mesh using [Levanter's layouts](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L44-L104). It executes four partitions and checks each output shard against its reconstructed slice. Eight FP32 cases passed, including 168 gradients with a maximum absolute error of 3.70 × 10⁻⁶. A separate [embedding test](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/tests/test_native_llama_embedding.py#L17-L82) uses repeated token IDs and indices spread across shards. BF16 lookups and the gradients of the master table matched exactly.

The optimized decoder program contained 41 all-gather, 31 all-to-all, 25 all-reduce and one collective-permute instruction sites. These are static counts on one host. They do not measure network traffic, waiting or scaling.

## Why checking the forward pass is risky

In [Grug attention](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/grug/attention/_core.py#L445-L472), multiple query heads share a key and a value head. Repeating those keys and values in advance looks equivalent. On one strict BF16 case, [that change in JAX](comparisons.py) preserved all 4,096 output elements and every query gradient. It changed **750 of 2,048 key gradients and 745 of 2,048 value gradients**. Summing over the group before rounding matters.

The first Erythro implementation also matched the output and missed 1,654 query and 949 key gradient elements on that fixture. [Preserving groups](https://github.com/hammer/erythro/commit/c85aa21748f76da35556d598c4efc3fcd8972a86) fixed this fixture. Fresh seeds exposed more failures. [General dot transposes](https://github.com/hammer/erythro/commit/2fd6bd13ed8a3b9a3368df12f82f00732e8b6834) and [softmax arithmetic](https://github.com/hammer/erythro/commit/2c2012cf79be180636cd5fddbd0f94137607eaaa) put the reductions and rounding in the right order for this test.

On [512 new batches](precision.py), seeds 1000–1511, outputs and all three gradients matched exactly under both XLA precision settings, with either BF16 or FP32 softmax. Each of the four comparisons covered 6,291,456 elements on the same inputs. These have two sequences of length 64, head width eight, four query heads, two key/value heads, random document boundaries and a window of 20 tokens.

### Does that hold through two layers?

[Mixed precision](mixed.py) keeps FP32 master parameters, computes with BF16 and uses an FP32 loss. With `upcast_attn=True`, Levanter [widens the rotated queries and keys](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/llama_native.py#L214-L256) before forming scores. Strict means `xla_allow_excess_precision=False` on both sides.

In development, [using direct BF16 division](https://github.com/hammer/erythro/commit/3435ffb7f04775bc1732bb0ca31f09e3c09485d3) removed 7,532 mismatched logits out of 16,384. [Summing broadcast gradients in one operation](https://github.com/hammer/erythro/commit/be47b559064ad4563053e4e571f3a153298c339c) reduced unequal gradient elements from 1,773 to 465. Both figures use strict rounding, native BF16 attention and the same 32 development seeds.

The following results use **128 new initializations** with seeds 2000–2127. The two attention policies share inputs. Each row covers 65,536 logits and 632,832 gradient elements. A model counts as an exact gradient match if every element agrees numerically. Relative L2 compares all parameter gradients together for each model.

| XLA rounding | Attention scores | Unequal logits | Exact gradient matches | Unequal gradient elements | Median / worst relative L2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Strict | BF16 | 0 | 123 / 128 | 1,427 | 0 / 0.2052% |
| Strict | FP32 | 0 | 124 / 128 | 10 | 0 / 0.00624% |
| Default | BF16 | 44,275 | 0 / 128 | 556,349 | 1.091% / 2.507% |
| Default | FP32 | 46,047 | 0 / 128 | 558,737 | 1.169% / 4.150% |

Strict losses agreed to within 4.77 × 10⁻⁷. The largest absolute loss gaps on default settings were 0.00444 and 0.00642. These are single forward and backward passes. The fixed-batch comparison above used FP32.

### Two controls narrow down the difference

Both controls change only the JAX side. The original reference remains the standard for a port.

* **Run the same two Levanter blocks in sequence** instead of the [stacked fold](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/layers/stacked.py#L137-L190). Under default XLA settings with BF16 scores, unequal logits fell from 44,275 to zero and median relative gradient error fell from 1.091% to 0.0661%. Each of the 128 models still had at least one unequal gradient element. With FP32 scores 23,273 logits still differed. The way the compiler sees the layers matters. This test cannot identify a specific XLA optimization.
* **Replace the loss head with FP32 projection and centered cross-entropy.** Under strict rounding with BF16 scores, unequal gradient elements fell from 1,427 to four. With FP32 scores they fell from ten to nine, spread over eight models instead of four. This intervention changes several operations in the head. On default settings it barely changed gradient error.

Combining both changes left four unequal gradient elements with strict BF16 scores. With default rounding and BF16 scores, every logit matched and all 128 models still had a gradient difference. Median gradient error was 0.0657%. Seed 2027 had the largest relative gradient error in the original strict BF16 comparison. It is a useful stress case.

One reason to inspect the loss separately is cancellation. For logits `[c, c − 12]` and the first class as target, the loss is always `log1p(exp(-12))` ≈ 6.14 × 10⁻⁶. At `c = 65536` the [native CPU reference](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/kernels/pallas/fused_cross_entropy_loss/reference.py#L87-L100) gave zero. Erythro gave 6.20 × 10⁻⁶. The gradient with respect to a common input multiplier at one was −0.003659 in Levanter and −0.00007373 in Erythro, with analytic value −0.00007373. This is an extreme [synthetic regression case](test_core.py). Its prevalence in Marin training is unknown.

## What happens after 26 updates?

[Each implementation trains independently](trajectory.py) with the same initial weights, AdamW hyperparameters and 26 changing packed batches. Compare the distance between final parameter vectors to the size of the change in Levanter's weights since initialization. This makes a difference in a small update visible even when the original weights are large. The metric is `‖E₂₆ − J₂₆‖₂ / ‖J₂₆ − J₀‖₂`, where E and J denote Erythro and native JAX.

Eight fresh seeds (3000–3007) contributed to each row. The last column counts runs where every weight, moment and step counter met the stated FP32 comparison threshold at step 26. That threshold is a diagnostic for BF16.

| Compute | Rounding | Scores | Median distance as % of native change | Worst | States within threshold |
| --- | --- | --- | ---: | ---: | ---: |
| FP32 | Both settings gave the same result | FP32 | 0.000088% | 0.000100% | 8 / 8 |
| BF16 | Strict | BF16 | 0.000011% | 0.307% | 6 / 8 |
| BF16 | Strict | FP32 | 0.000077% | 0.0170% | 7 / 8 |
| BF16 | Default | BF16 | 2.29% | 3.28% | 0 / 8 |
| BF16 | Default | FP32 | 2.62% | 4.29% | 0 / 8 |

Under default rounding with BF16 scores the median distance was just 0.079% of the full final parameter norm. Measured against the native weight change it was 10.95% after one update, 4.25% after six, and 2.29% after 26. The denominator changes over time. Those ratios alone cannot establish convergence.

Seed 2027 is separate because we selected it after observing a mismatch. With strict rounding and BF16 scores, the distance was **4.19% of the first update** and **2.19% of the final change**. With strict rounding and FP32 scores, the latter fell below 0.0001%. This case warrants a trace of the first divergent AdamW update. Eight models and 26 steps are too few to estimate how often this would matter at scale.

## Other Marin workloads

| Reference | What ran | Result |
| --- | --- | --- |
| [Snowball routed MLP](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/lib/levanter/src/levanter/models/snowball.py#L666-L764) | 24 top-two cases with four experts, mixed routing, skew and ties | All 240 route IDs matched. Input, router and three expert-bank gradients passed with max absolute error 1.43 × 10⁻⁶. The port gathers selected weights locally. |
| [Mochi policy loss](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/experiments/post_training/mochi_levanter/objective.py#L82-L115) | 128 cases with positive and negative advantages, clipping, fractional weights and NaNs in masked slots | All loss sums and gradients of current log probabilities matched exactly. This covers the objective alone. |
| [Grug Muon](https://github.com/marin-community/marin/blob/a9e370a0e9b5387d62db5ef94c296e5eff354b26/experiments/grug/moe_hero_ep/grugmuon_hero.py#L167-L193) | Five local Newton–Schulz iterations on 192 tall and wide matrices per precision setting, including zeros | Exact results under both settings, using nested `vmap`. Distributed optimizer state remains untested. |

## Timing

[Four processes](timing.py) timed the same flat AdamW interface on the CPU VM. Each process checked all 64 outputs before timing execution. These are medians across the four runs. Each range spans the smallest and largest run result.

| Phase | Erythro | Levanter via JAX |
| --- | ---: | ---: |
| Construct and print a fresh module | 3.39 ms (3.16–5.80) | 246.56 ms (244.70–252.06) |
| Lower and print with a reused JAX function | — | 15.47 ms (14.95–15.83) |
| XLA compilation and loading | 391 ms (369–415) | 664 ms (607–729) |
| Synchronized call on resident input buffers | 396 µs (332–491) | 550 µs (490–586) |

The Blood timer includes spawning the built executable and parsing its JSON. It excludes compiling the Blood source. Each process takes the median of 21 emissions, nine fresh JAX lowerings and 21 repeated JAX lowerings. Both modules pass through the same client with SPMD and Shardy enabled. The compile order alternates between processes. The execution order alternates between calls inside a process. Each hot measurement includes 101 synchronized calls after ten warmups, repeatedly using the same input buffers.

**The two programs schedule work differently.** Erythro emits the layers in sequence. The JAX program rebuilds Levanter's stacked representation from flat weights and uses its layer fold. A trainer can keep its native representation resident and reuse a compiled function. This experiment cannot separate the language from the layout, and cannot predict accelerator throughput.

The next comparison should time a real edit that forces a rebuild, with native stacked storage on one side and the same layer schedule on both. Measure wall time through the first valid update, then sustained execution. Keep the paired mixed-precision checks and inspect the compiler output for the first differing operation before expanding to accelerators.
