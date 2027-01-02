# 6. Did the transformer learn to copy?

Our rule is simple enough to check by eye. We'll train on six distinct examples, test both colors with a different pair of fillers and then erase the only useful clue. That last run lets us put a lower bound on the loss.

## Decide what would convince you

```sh
head -n 6 out/learn/train.jsonl
cat out/learn/valid.jsonl
```

The [generator](../../examples/learn/data.sh) pairs each color with `dot dot`, `dash dash` and `dash dot`. It repeats those six rows eight times. Validation reserves `dot dash` for both colors. A batch holds two rows, one of each color.

A useful first test is that both unseen prompts produce the correct word. A model that always says red gets only one right. Even a perfect result here leaves open whether the model can handle a longer prompt or a third color.

## Train from scratch

```sh
./hemax train .pjrt examples/learn/dense.json --out out/learn/dense-report.json
jq '.runs[0] | {initial_loss, loss, supervised_validation_targets,
    curve: [.steps[] | select(.validation != null) | [.step, .validation]]}' out/learn/dense-report.json
```

Each update runs the forward calculation, averages the loss over two answers, propagates the gradient backward and applies one optimizer update. Hemax also scores the same two validation rows before training and every six steps. The validation rows supply no updates.

Here is a reference CPU run with seed 17. Loss is measured in **nats**, the units that come from natural logarithms. Minor rounding differences are fine.

| Updates | 0 | 6 | 12 | 18 | 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation loss | 3.02373 | 0.04279 | 0.00761 | 0.00190 | 0.00071 |

**Inspect the first step.** The gradient norm measures the length of the whole gradient vector. The optimizer limits this length to 1 by scaling all components together when it exceeds 1.

```sh
jq '.runs[0].steps[0] | {gradient_norm, clip_scale, learning_rate}' out/learn/dense-report.json
```

The first update gives `1 / 5.81319 ≈ 0.17202` for the clipping factor. The optimizer then updates its moving averages using the clipped gradient. The learning rate remains 0.02.

The initial model can be worse than a uniform guess. Its random logits already favor some wrong answers. A low final loss means the correct answers now receive high probability. We can check their actual identities.

```sh
for color in red blue; do
  ./hemax generate .pjrt --recipe examples/learn/dense.json \
    --checkpoint out/learn/dense.bin --tokenizer examples/learn/tokenizer.json \
    --prompt "$color dot dash ?" --max-tokens 1 --temperature 0 |
    jq -r '.text'
done
```

```text
red dot dash ? red
blue dot dash ? blue
```

The checkpoint holds the learned state. Generation gets just the four-word prompt. Temperature zero picks the highest-scoring token. During training the complete five-word row was present, but the causal mask protected the prediction at `?`.

## Catch a misleading success

**Predict** the best loss if we turn both prompts into `dot dot dash ?` and keep the original answers. Only the first input ID changes. Save this control under fresh names to preserve the trained model.

```sh
for part in train valid; do
  jq -c '.input_ids[0] = 3' out/learn/$part.jsonl > out/learn/blind-$part.jsonl
done
jq '.trial.sft_files = ["out/learn/blind-train.jsonl","out/learn/blind-valid.jsonl"]
    | del(.checkpoint)' examples/learn/dense.json > out/learn/blind.json
./hemax train .pjrt out/learn/blind.json | jq '.runs[0] | {initial_loss, loss}'
```

<details>
<summary>Hint</summary>

The model has to give the same distribution to two identical prompts. What happens if it gives red 99% probability?

</details>

<details>
<summary>Why the loss stops near 0.693</summary>

Giving red 99% would leave at most 1% for blue. The two losses would average at least 2.31. Giving each color half yields `−ln(0.5) ≈ 0.6931`. This is optimal because the average loss is `−ln(p_red × p_blue)/2`, and the product of two probabilities with a given sum is largest at an equal split.

The control reached **0.69645** after 24 updates on CPU. If you see a loss well below 0.693, check both altered rows, the shifted target weights and the causal mask. If the loss stays high, check how many updates ran. A model can fall short of the best achievable result.

</details>

## Watch the run and set a pass condition

A **gate** on a run checks a result against a rule. This use of the word is separate from the gates inside a neural network. Try the same training run with a rule that the final validation loss must be at most 0.01. Save the live measurements to a fresh file because Hemax appends one JSON record per step. `jq` edits a copy of the recipe and removes the checkpoint path to protect our original.

```sh
watchdir=$(mktemp -d out/learn/metrics.XXXXXX)
jq --arg log "$watchdir/steps.jsonl" 'del(.checkpoint) | .metrics_file = $log |
  .gates = [{metric:"loss", mode:"max", threshold:0.01}]' \
  examples/learn/dense.json > "$watchdir/run.json"
./hemax train .pjrt "$watchdir/run.json" --out "$watchdir/report.json"
tail -1 "$watchdir/steps.jsonl" | jq '.metrics'
jq '.gate_report' "$watchdir/report.json"
```

**Why are there two numbers called `loss`?** Compare the final line of the stream with `candidate` in the gate report.

<details>
<summary>Check which quantity passed</summary>

The last line's `metrics.loss` is training loss, about 0.00081. The run gate compares final **validation** loss, about 0.00071, with 0.01. The rule passes. Look for intermediate evaluations under `metrics["aux.validation"]`. Hemax writes the last training record before its final evaluation, so use the completed report for the endpoint.

Try a threshold of 0.0001 and add `.fail_on_gate = false` to the `jq` expression. A failed rule now appears in the report without stopping the command. By default a failed gate fails the run. For multi-seed `train`, [Hemax checks the last run](../../train/engine.blood). Chapter 8 uses `compare` to check a paired mean.

</details>

## Inspect an actual update

Run this optional check on the original dense recipe. `sample` creates a fresh one-step experiment, saves the state and reloads it. The temporary directory gives each attempt a new checkpoint name.

```sh
scratch=$(mktemp -d out/learn/step.XXXXXX)
jq --arg file "$scratch/state.bin" '.checkpoint = $file' examples/learn/dense.json > "$scratch/recipe.json"
./hemax sample .pjrt "$scratch/recipe.json" > "$scratch/tensors.json"
jq -c '.[] | select(.name == "tokens" or .name == "labels" or .name == "target_weights")
       | [.name, .bits[:5]]' "$scratch/tensors.json"
```

`sample` reports input tensors, gradients and state as raw bits. Integer IDs read directly. The FP32 bit pattern `1065353216` represents 1.0. Find the only scored logit row in the first example.

<details>
<summary>Check the row and the restored state</summary>

The tokens are `[1,3,3,5,1]`. Labels are `[3,3,5,1,1]`. Only index 3 has a nonzero weight. The last label wraps around to the first token and has weight zero. It makes no contribution.

To check that the output projection survived saving and loading, compare its bit patterns in the same terminal.

```sh
jq 'map({key: .name, value: .bits}) | from_entries |
    (.["lm_head.weight"] | length) == 96 and
    (.["lm_head.weight"] == .["restored/lm_head.weight"])' "$scratch/tensors.json"
```

The comparison should be `true`. It requires all 6 × 16 output weights and an identical restored copy. This checks storage. The erased-clue experiment tests the meaning of the computation.

</details>

**Trace the clue backward.** Which embedding rows receive a gradient even though only the answers count? The first training batch contains both colors, two dots per row and the question marks. Predict the IDs, then run this in the same shell. It checks each row's 16 raw FP32 values for any nonzero magnitude, ignoring the sign bit so that negative zero counts as zero.

```sh
jq '.[] | select(.name == "grad/model.embed_tokens.weight") | .bits as $g |
    [range(6) as $id |
     select(any($g[$id*16:($id+1)*16][]; (. % 2147483648) != 0)) | $id]' "$scratch/tensors.json"
```

<details>
<summary>Check the embedding rows</summary>

The IDs are `[1,2,3,5]`. Both colors, dot and the question mark can influence a scored prediction through the prefix. The prompt participates in learning even where the loss mask is zero. Neither the unknown token nor dash occurs in this batch. Their embedding rows get no gradient here. The output head is a separate matrix.

</details>

**Count the work.** Why does `plan` say 240 training tokens?

<details>
<summary>Check your count</summary>

There are 24 batches × 2 rows × 5 positions = 240 input positions. Just 48 predictions carry loss in training. Each validation pass scores two more answers. The repeated rows give practice on only six distinct training cases.

</details>

---

[← A transformer](transformer.md) · [Course](README.md) · [Next → Route a token](routing.md)
