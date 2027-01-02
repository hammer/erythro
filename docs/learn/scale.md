# 8. Would the sparse model save time?

The two puzzle models got both answers right. A tempting next claim is that the sparse model can do this work faster. Before timing anything, ask what work changed.

## Count stored and active weights

Each SwiGLU branch has three projections. For width 16 and hidden width 8, a branch stores `3 × 16 × 8 = 384` weights. A position can use a fraction of the available branches.

| Feed-forward work | Dense | Routed |
| --- | ---: | ---: |
| Available width | 24 | 4 × 8 + 8 = 40 |
| Active width per position | 24 | 2 × 8 + 8 = 24 |
| Stored projection weights | 1,152 | 1,920 |
| Projection weights used per position | 1,152 | 1,152 |
| Additional router weights | 0 | 4 × 16 = 64 |
| All parameters including the rest of the model | 2,176 | 3,008 |

Run `plan` for each model. Look for `expert_parameters` and `resident_state_bytes`.

```sh
for model in dense moe; do
  ./hemax plan examples/learn/$model.json | jq '{parameters, expert_parameters, resident_state_bytes}'
done
```

The 1,536 expert parameters are the four routed branches only. The shared branch contributes 384 more. The routed plan adds `832 × 3 × 4 = 9,984` bytes for weights and optimizer state. Both designs do the same number of feed-forward projection multiplies per token here. The sparse one also scores experts, selects IDs and mixes results.

**Exercise.** Double the bank to eight experts. Keep two selected and the same shared branch. How many weights change? Does the number of assignments change?

```sh
./hemax plan "$(jq '.training.model.variants.moe_experts = 8' examples/learn/moe.json)"
```

<details>
<summary>Check your prediction</summary>

Four more branches add 1,536 weights. Four new router rows add 64. The total rises to 4,608. The validation batch still makes 20 selections. With a perfectly even split that's just 2.5 selections per expert on average. Some experts must receive more work than others.

</details>

## Run a modern decoder

The [tiny DeepSeek recipe](../../examples/recipes/deepseek-tiny.json) uses a different data generator, model and objective. Run four steps to inspect its structure. Use `plan` alone on the full [DeepSeek-V2-Lite recipe](../../examples/recipes/deepseek-v2-lite.json). The full model's weights and Adam state alone require about 175.5 GiB per replica.

```sh
jq '.training.audit = true' examples/recipes/deepseek-tiny.json > out/learn/tiny.json
./hemax train .pjrt out/learn/tiny.json |
  jq '.runs[0] | {initial_loss, loss, expert_counts}'
./hemax plan examples/recipes/deepseek-v2-lite.json
```

| Design choice | Puzzle MoE | Tiny DeepSeek | DeepSeek-V2-Lite plan |
| --- | --- | --- | --- |
| Block order | One routed | One dense, one routed | One dense, 26 routed |
| Attention | Four query heads share two key/value heads | Two heads, latent width 6 | 16 heads, latent width 512 |
| Routed selection | 2 of 4 | 6 of 8 | 6 of 64 |
| Always-active shared width | 8 | 24 | 2,816 |
| Gates in the forward pass | Normalize selected sigmoids | Select from a softmax over all experts | Same as tiny DeepSeek |

Multi-head latent attention (MLA) first compresses information for keys and values into a smaller vector, the latent. It then projects from that vector and also uses a positional component. The [DeepSeek guide](../DEEPSEEK.md#what-the-recipe-implements) describes the split and how the model adds a balancing gradient. An important detail for debugging is that DeepSeek uses raw selected probabilities during training while its route archive normalizes them. Matching expert IDs alone doesn't establish matching mixtures.

**Predict** which layer appears in the tiny run's report and what the counts sum to. Compare its loss only with its own initial loss.

<details>
<summary>Check the tiny run</summary>

Only `model.layers.1.mlp.counts` appears. Layer zero is dense. Two rows × eight positions × six choices give 96. One CPU run gave `[9,13,14,12,14,10,12,12]` and loss moved from 4.15613 to 4.15238. This exercises the training path. Four updates on synthetic data say little about language quality.

</details>

## Check a paired comparison

Use one trial for both training configurations. Before running, allow the candidate's mean loss to exceed the baseline's by at most 0.001. The tolerance here is an exercise choice.

```sh
jq -s '{baseline: .[0].training, candidate: .[1].training, trial: .[0].trial,
  gates: [{metric:"loss", mode:"max_increase", threshold:0.001}]}' \
  examples/learn/dense.json examples/learn/moe.json > out/learn/compare.json
./hemax compare .pjrt out/learn/compare.json | jq '.gate_report'
```

The reference was about 0.00071 and the candidate 0.00054. The difference was negative, so this rule passed. With multiple seeds, [`compare`](../../train/compare.blood) uses the mean losses over the pairs. [`GateRule`](../../train/gates.blood) also supports an absolute floor (`min`), an absolute ceiling (`max`) and a limit on a decrease (`max_drop`). Pick a direction that matches the measurement. A pass on one seed is weak evidence.

**Exercise.** Leave the candidate unchanged and replace the reference with a model whose loss is 0.0001. Does our gate still pass?

<details>
<summary>Check the direction</summary>

Yes. The increase is about 0.00044, within the allowed 0.001. Passing this rule allows some degradation. To require no increase, set the threshold to zero.

</details>

## Inspect a GPU kernel from your CPU

A kernel is a function that runs on a device. PTX is a language for describing GPU instructions. Hemax can inspect its generated PTX before you have a GPU. Try the full set for the `sm_80` target.

```sh
./hemax probe audit-ptx sm_80 all |
  jq '{passed, count: (.entries | length), example: .entries[0]}'
```

The [static audit](../../ptx/audit.blood) passed ten entries here. Compare the first entry's declared parameters (`param_count`) with those it loads (`loaded_params`). Both are five. The audit also looks for return instructions, checks on memory accesses and a nonportable BF16 conversion. What could slip through? An addition where the math requires a multiply can pass structural checks. Test numerical outputs before using device timings.

For a Blood exercise, read the [PTX property test](../../ptx/ptx_tests.blood). `std.Tape` supplies reproducible random choices over valid maps. The [gate](../../train/gates_tests.blood) and [advantage](../../train/policy_tests.blood) tests use the same technique to check inequalities and normalization. In the [CUDA probe](../../cli/ptx_probe.blood), each `defer` schedules cleanup when a scope exits. Compare it with `defer close_pjrt(move client)` in [our lesson runner](../../cli/lesson.blood). Which resource would be left live if the function returned early after allocation?

## Design the next experiment

On several devices, experts may live on different workers. Sending token features to the right worker and returning its results takes time. A worker with many assignments can delay the whole step. If one worker owns experts 0 and 1 and a second owns 2 and 3, the puzzle histogram puts 7 assignments on the first worker and 13 on the second. This hypothetical split uses our CPU counts. Measuring the delay would require running on two devices. Grouping small operations can help, but it also changes memory traffic. Arithmetic alone leaves the timing question open.

Write a short experiment proposal. Choose a quality target, name the independent variable and state a result that would persuade you to abandon your hypothesis. Separate the cost of a single step from the cost of reaching the target.

<details>
<summary>Compare your proposal with one possible design</summary>

**Question.** On a fixed device allocation, does replacing the dense feed-forward block with the routed version reduce total device time to a predeclared validation loss?

- Reserve a larger held-out set before tuning. Use identical examples in identical order, sequence lengths, active width, attention, optimizer, precision, hardware and evaluation schedule. Pair several initialization seeds. Record how stored parameter counts differ.
- Require the same loss threshold at a measured evaluation. Count setup, compilation, training and evaluation through that point. Report failures to reach the threshold within a fixed budget. Compare paired times and show variation across seeds.
- Also report steady-state update time, peak memory, per-expert counts and communication time to explain the result. If the sparse model has faster updates but needs enough extra steps to erase the gain, the time-to-quality hypothesis fails.

A useful rehearsal is the [paired routing benchmark](../../benchmarks/balance/README.md), which varies the balancing penalty. The [training guide](../TRAINING.md#extend-context-and-fine-tune) offers a different project. Extend the distance to the cue and measure how much short-distance recall survives.

</details>

---

[← Route a token](routing.md) · [Course](README.md) · [Next → Beyond copying](preferences.md)
