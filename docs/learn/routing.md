# 7. Which experts handle a token?

A dense feed-forward network applies the same matrices to every position. A **mixture of experts** gives a position several networks to choose from. A small learned projection called the **router** reads the position's current features and produces a score for each expert. The model spends some extra work on routing in exchange for access to a larger bank of weights.

## Mix one result by hand

Imagine four experts returning one number each. The router can pick two. A separate shared branch always contributes 1.

```text
expert ID             0       1       2       3
router score          0      −2       0      −1
expert output        10      20      30      40
selected?            yes      ·      yes      ·
```

The [default Hemax router](../../model/llama.blood) picks the two highest scores, with the lower ID first in a tie. It takes their sigmoids, here 0.5 each, and divides by their sum plus a tiny constant. Each selected expert contributes about half its output. Add the shared branch to get `0.5 × 10 + 0.5 × 30 + 1 = 21`.

```sh
./hemax probe lesson .pjrt route '[0,-2,0,-1]'
```

In [`lesson_route`](../../cli/lesson.blood) the scores go through the actual `decoder_routes` function. We give the experts fixed scalar outputs so we can audit the arithmetic. In the model each expert computes its own SwiGLU vector.

```text
experts = [0.0,2.0]
weights = [0.5,0.5]
output = [21.0]
gradient = [-2.5,0.0,2.5,0.0]
top_one_weight = [0.5]
```

Here the gradient measures how the **mixed output** changes with each score. Increasing expert 0's share moves the answer toward 10, so its derivative is negative. Increasing expert 2's share moves it toward 30. Backpropagation treats the chosen IDs as fixed. A large enough change can switch IDs abruptly. An expert with zero score derivative on this example may receive work on other examples.

**Try a tie and a clear winner.** Predict the two IDs when all scores are zero. Then raise expert 2's score to `ln(3)`. Its sigmoid is now 0.75.

```sh
./hemax probe lesson .pjrt route '[0,0,0,0]'
./hemax probe lesson .pjrt route '[0,-2,1.0986123,-1]'
```

<details>
<summary>Hint</summary>

The winning sigmoid gets divided by the sum of the two selected sigmoids. The runner also prints what happens if we ask for just one expert.

</details>

<details>
<summary>Check your mixture</summary>

A four-way tie selects 0 and 1, giving 16. Raising expert 2 selects 2 and 0 with weights 0.6 and 0.4, giving `0.6 × 30 + 0.4 × 10 + 1 = 23`. In the top-one case this router keeps the winning sigmoid of 0.75. Dividing a lone gate by itself would make its value constant and remove the learning signal through that gate.

</details>

## Swap the feed-forward layer

Compare the [dense](../../examples/learn/dense.json) and [routed](../../examples/learn/moe.json) recipes. Keep the data, seed, width, attention, optimizer, number of updates and validation schedule fixed. Use four experts of width 8, two chosen per position, plus one shared branch of width 8. That preserves the active feed-forward width of 24.

```sh
./hemax plan examples/learn/moe.json
./hemax train .pjrt examples/learn/moe.json --out out/learn/moe-report.json
jq '.runs[0] | {initial_loss, loss, supervised_validation_targets, expert_counts}' out/learn/moe-report.json
```

The reference run gave about 2.54010 before training and 0.00054 after 24 updates on CPU. Check both answers using the new checkpoint.

```sh
for color in red blue; do
  ./hemax generate .pjrt --recipe examples/learn/moe.json \
    --checkpoint out/learn/moe.bin --tokenizer examples/learn/tokenizer.json \
    --prompt "$color dot dash ?" --max-tokens 1 --temperature 0 |
    jq -r '.text'
done
```

Both prompts should end with their first word. The validation histogram for this run was `[4, 3, 7, 6]`. **Explain the sum before reading on.** Why do two supervised targets produce twenty expert assignments? Where is the shared branch?

<details>
<summary>Check the accounting</summary>

Each of two rows has five positions. All ten positions, including the last answer, go through the block. Each selects two distinct routed experts. Only the question marks contribute directly to loss. The shared branch runs ten times outside the router. Its work has no slot in the histogram. The exact distribution can change with the weights, but the sum must stay 20.

</details>

## Can the decoder reuse its work?

When generating several tokens, the keys and values for earlier positions stay unchanged under causal attention. A **key/value cache** stores them for reuse. To test the second generated token inside our five-position model, shorten the prompts to three tokens. Predict whether caching changes the token IDs.

```sh
printf '%s\n' '["red dot ?","blue dash ?"]' > out/learn/prompts.json
./hemax generate .pjrt --recipe examples/learn/moe.json \
  --checkpoint out/learn/moe.bin --tokenizer examples/learn/tokenizer.json \
  --prompt-list out/learn/prompts.json --max-tokens 2 --temperature 0 --same-output |
  jq '{all_exact, entries: [.entries[] | {prompt, kv_ids, full_ids, first_divergence}]}'
```

<details>
<summary>Check the continuations</summary>

Both paths returned `[1,1]` and `[2,2]` here. `--same-output` fails on a mismatch. `--check-parity` gives the comparison for a single `--prompt` without enforcing agreement. With a list, Hemax generates a comparison report automatically. A mismatch includes the first differing index.

The second word repeats the color. The model learned to produce one answer and was never taught when to stop. Two implementations can agree perfectly while the completion still looks odd. This check compares IDs. It says little about numerical differences in scores or relative speed. Use a [cache-compatible model](../../model/kv_cache.blood) with caching enabled. When caching is disabled or unavailable, both ID lists come from the full-context path.

</details>

## Find the question mark's experts

The previous counts describe the **final validation batch**. To see choices for individual tokens, inspect a fresh **first training update** on the same recipe. The `jq` slice skips the first three positions of row zero, each with two IDs.

```sh
scratch=$(mktemp -d out/learn/routes.XXXXXX)
jq --arg file "$scratch/state.bin" '.checkpoint = $file' examples/learn/moe.json > "$scratch/recipe.json"
./hemax sample .pjrt "$scratch/recipe.json" > "$scratch/tensors.json"
jq '.[] | select(.name == "model.layers.0.mlp.routes") |
    .bits as $ids | {shape, question: $ids[6:8],
    histogram: [range(4) as $id | [$ids[] | select(. == $id)] | length]}' "$scratch/tensors.json"
```

Counting each ID from 0 to 3 keeps an empty expert in its own slot. On this run the shape is `[2,5,2]`, the first question mark goes to experts 3 and 2 and the counts are `[4,5,5,6]`. A different batch and different weights can explain different counts. One histogram alone cannot show that an expert specializes in colors.

**Challenge.** Choose just one routed expert per token. Keep the checkpoint from the original MoE intact.

```sh
jq '.training.model.variants.moe_top_k = 1 | del(.checkpoint)' examples/learn/moe.json > out/learn/top1.json
./hemax train .pjrt out/learn/top1.json | jq '{parameters: .plan.parameters, counts: .runs[0].expert_counts}'
```

<details>
<summary>Check what changed</summary>

The model still stores 3,008 parameters. The routed assignments now sum to ten. This run gave `[3,0,4,3]`. A zero on this batch tells you little about previous batches. Active feed-forward width has fallen to 16 and the gate normalization rule changed, so this comparison cannot isolate a single cause for a change in loss.

</details>

---

[← Train on the puzzle](training.md) · [Course](README.md) · [Next → Compare and scale](scale.md)
