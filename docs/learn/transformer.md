# 5. Build a picture of a transformer

We want the question mark to carry information about the first color and use it to score six possible answers. A decoder-only transformer alternates two kinds of work. Attention mixes information across positions. A feed-forward network transforms the features at each position independently. Both can learn.

## Trace the puzzle model

Open [`dense.json`](../../examples/learn/dense.json). It describes a single decoder block. Run the plan before running any training. `jq` reads JSON. Here `.branches` selects the names of the functions Hemax chose.

```sh
./hemax plan examples/learn/dense.json --explain | jq '.branches'
```

Follow the red row through [`embed_tokens`, `block` and `head_loss`](../../model/llama.blood). The other row gets the same computations with its own inputs. A position's 16 numbers are its current features.

```text
x      = normalize(embedding(token IDs))    [2, 5, 16]
h      = x + attention_branch(norm(x))      [2, 5, 16]
y      = h + SwiGLU(norm(h))                [2, 5, 16]
scores = project(norm(y))                   [2, 5,  6]
```

To get `h`, normalize `x`, run the attention branch, then add the original `x`. In each shape the axes are examples, positions and features. Each normalization has its own gain.

1. **Look up a row.** The two question marks both start as embedding row 5. Normalizing a vector here means dividing by its root mean square with a small stabilizing constant, then multiplying each feature by its own learned gain. This is RMSNorm. For `[3, 4]` the divisor before stabilization is `sqrt((9 + 16)/2) ≈ 3.54`.
2. **Gather the clue.** A learned query projection mixes all 16 inputs before reshaping its output to `[2,5,4,4]`. That's four query heads with four channels each. The key and value projections each yield `[2,5,2,4]`. Each pair of query heads shares a key and value head, called grouped-query attention (GQA). Hemax normalizes queries and keys and rotates pairs of components according to the position. With these rotary position embeddings (RoPE), a query-key dot product can depend on relative distance. Each head uses the causal rule from chapter 4. A projection combines the four results.
3. **Keep and add.** The first **residual connection** adds that projection to the original `x`. Now the two question marks can carry different information. The addition supplies a direct path for the signal and its gradient, even if the branch learns a small correction.
4. **Transform features.** Normalize again. Two learned projections take 16 features to 24. Apply SiLU to the gate, multiply by the other projection and project back to 16. Add this result to the previous stream. This is the [gated network](network.md) with learned weights.
5. **Score the next word.** Normalize once more and multiply by the output matrix. Read row 0, position 3. Its six scores feed the loss from chapter 3. The loss at that position sends a gradient through the earlier branches. The other row contributes its own gradient.

## Count what can learn

Inspect the actual weights. The following filter keeps names starting with `model.` and the output head.

```sh
./hemax plan examples/learn/dense.json --explain |
  jq -c '.inputs[] | select(.name | startswith("model.") or . == "lm_head.weight") | [.name,.shape]'
```

A projection with 16 inputs and 8 outputs needs `8 × 16` weights. This model has no bias terms. Try calculating the total before looking at the last column.

| Part | Calculation | Parameters |
| --- | --- | ---: |
| Embedding table and separate output head | 2 × 6 × 16 | 192 |
| Query and output matrices | 2 × 16 × 16 | 512 |
| Key and value matrices | 2 × 8 × 16 | 256 |
| Gate, up and down matrices | 3 × 24 × 16 | 1,152 |
| Embedding, two block and final RMSNorm gains | 4 × 16 | 64 |

```sh
./hemax plan examples/learn/dense.json
```

**Experiment.** Change only `kv_heads` to 4. Which two matrices grow? Predict the count and ask Hemax to check it. Passing the edited JSON directly leaves the original file intact.

```sh
./hemax plan "$(jq '.training.model.kv_heads = 4' examples/learn/dense.json)"
```

<details>
<summary>Check the total and the change</summary>

The original total is 2,176. Four key and value heads require 16 output rows in each of the two matrices. Adding `2 × 8 × 16` brings the total to 2,432. The number of query heads, positions and logits stays fixed.

</details>

## Follow the state

Our recipe uses AdamW with a **constant learning rate of 0.02** and **zero weight decay**. The [optimizer](../../model/optimizer.blood) keeps two numbers for each weight, a moving average of gradients (`mu`) and one of squared gradients (`nu`). It corrects these averages for starting at zero. The first gives a direction. Dividing by the square root of the second plus a small constant adjusts the size of the step.

To see the settings that the recipe leaves implicit, run `resolve`. Then trace one key projection on both sides of the update.

```sh
./hemax resolve examples/learn/dense.json | jq '.training.optimizer, .training.donate'
./hemax plan examples/learn/dense.json --explain |
  jq -c '["inputs","outputs"][] as $side | .[$side][] |
         select(.name == "step" or (.name | endswith("k_proj.weight"))) |
         [$side,.name,.shape,.donated]'
```

Look for three arrays of shape `[8,16]` and a scalar step in both lists. The optimizer's schedule length (`steps` inside `optimizer`) is separate from `trial.steps`, the number of updates we'll actually run. Here there's no warmup and the minimum rate ratio is 1, so the rate stays fixed.

- **PyTorch.** The two moments correspond to `exp_avg` and `exp_avg_sq`. Match both coefficients (0.9 and 0.95 here) and the global gradient clipping threshold of 1 before comparing updates.
- **JAX.** Think of a compiled function `(state, batch) → (new_state, metrics)`. [`advance_with_batch_keeping`](../../train/native.blood) retains returned buffers for the next step. This recipe has donation off. With donation on, the device can reuse an input allocation, so keep the returned state.

**Challenge.** Reconstruct `resident_state_bytes`. Each FP32 number occupies four bytes.

<details>
<summary>Check the memory calculation</summary>

`(3 × 2,176 + 1) × 4 = 26,116` bytes for weights, two moments and a step. Intermediate activations, gradients and compiler workspaces require additional memory.

</details>

---

[← Causal attention](attention.md) · [Course](README.md) · [Next → Train on the puzzle](training.md)
