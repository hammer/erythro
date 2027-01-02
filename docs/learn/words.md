# 3. Which word should get a higher score?

The puzzle uses a tiny language. Every line starts with a color, includes two filler words and asks for the color again. First we need to turn words into numbers, then give the model a reason to prefer one possible answer.

## Give every word a number

A **token** is a unit the model can read or predict. Our [WordLevel tokenizer](../../examples/learn/tokenizer.json) gives each whole word and the question mark an ID.

| Token | `<unk>` | red | blue | dot | dash | ? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | 0 | 1 | 2 | 3 | 4 | 5 |

```sh
./hemax tokenize examples/learn/tokenizer.json 'red dot dash ? red'
cat out/learn/valid.jsonl
```

Look for `"ids":[1,3,4,5,1]`. The second command displays the two validation rows. An ID is an address in a table. The model looks up a trainable row of numbers called an **embedding**. The fact that 2 is twice 1 says nothing about the relationship between blue and red.

## Which position gets the credit?

A decoder predicts the **next** token from what it has seen so far. The [data script](../../examples/learn/data.sh) uses the supervised fine-tuning (SFT) input format to choose one target per row. We train from random weights. The format also works with pretrained models.

```text
position                      0    1     2     3    4
input word                   red  dot   dash   ?   red
loss_mask in the file         0    0     0     0    1
next word predicted here     dot  dash   ?    red   —
weight on that prediction     0    0     0     1    0
```

The mask marks the **answer** at position 4. [Hemax shifts its weight](../../train/sft.blood) to the **prediction** at position 3. The question mark is where we'll read the answer. The first color still influences that prediction, even with zero weight on its own output.

## Score the answer

The model produces a score called a **logit** for every ID. Softmax exponentiates each score and divides by the sum, turning scores into probabilities. Start with six zero logits. All six exponentials are 1, so red gets probability 1/6.

```sh
./hemax probe lesson .pjrt word '[0,0,0,0,0,0]'
```

The target in [`lesson_word`](../../cli/lesson.blood) is always red. Cross-entropy for one correct label is `−ln(probability of that label)`. The natural logarithm `ln` undoes `exp`. Probability 1 costs zero. A probability of 1/6 costs `ln(6) ≈ 1.792`. An increasingly confident wrong answer costs more and more.

```text
probabilities ≈ [0.167,  0.167, 0.167, 0.167, 0.167, 0.167]
gradient      ≈ [0.167, −0.833, 0.167, 0.167, 0.167, 0.167]
```

For this loss, each logit's derivative is its probability minus 1 for the correct answer, or simply its probability for every other answer. Subtracting the gradient would raise the red score and lower the others. The actual trainer backpropagates through these scores to change the weights that produced them.

**Connect this to one weight.** Suppose the red score is `2 × w` and every score starts at zero. From chapter 1 the slope of that score with respect to `w` is 2. The loss slope for the red score is −5/6. Multiplying gives `2 × (−5/6) = −5/3` for the weight. A gradient step increases `w`, so red becomes more likely. In a larger network this same rule propagates through the hidden features.

## Change one guess

Raise the red score to `ln(5) ≈ 1.609438`. Guess its new probability. Then give every ID the same two-point bonus, starting from the all-zero scores.

```sh
./hemax probe lesson .pjrt word '[0,1.609438,0,0,0,0]'
./hemax probe lesson .pjrt word '[2,2,2,2,2,2]'
```

<details>
<summary>Hint</summary>

There are five alternative words, each with an exponential of 1 in the first experiment.

</details>

<details>
<summary>Check your reasoning</summary>

Red gets 5 out of 10 and the loss falls to `ln(2) ≈ 0.693`. Adding the same number to all logits multiplies all exponentials by the same factor, which cancels in the division. The second loss is still `ln(6)`. [Hemax uses that fact](../../core/layers.blood) to subtract the maximum score before exponentiating.

Try moving the 1 in `loss_mask` from position 4 to 3 on paper. Now the dash position learns to predict the question mark. A very low loss on that task could hide a model that never learned to copy.

</details>

---

[← A neural network](network.md) · [Course](README.md) · [Next → Causal attention](attention.md)
