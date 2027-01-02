# 1. How does one weight learn?

Imagine a machine that sees the number 2 and should predict 6. It has one adjustable number, a **weight** called `w`. It predicts `2 × w`. A training example supplies the input and the desired output. A **loss** tells us how badly the prediction missed.

Start at `w = 1`. Choose half the squared error as the loss. Squaring makes misses on either side costly. The half keeps the next calculation simple.

```text
prediction = 2 × 1                    =  2
error      = prediction − target       = −4
loss       = error × error / 2         =  8
```

## Which way should we move?

Try changing the weight a little in each direction.

| Weight | Prediction | Loss |
| ---: | ---: | ---: |
| 0.9 | 1.8 | 8.82 |
| 1.0 | 2.0 | 8.00 |
| 1.1 | 2.2 | 7.22 |

Divide the change in loss by the change in weight. The slope is `(7.22 − 8.82) / (1.1 − 0.9) = −8`. A derivative is the slope as the interval shrinks. This symmetric estimate happens to be exact for a quadratic. With many weights, the list of slopes is called the **gradient**.

We can also work backward. The slope of half the squared error with respect to the error is the error itself, −4. A unit change in the prediction changes the error by one, and a unit change in the weight changes the prediction by two. Multiply along the path. This is the chain rule. Read the top row from left to right. Read the slopes of the loss below it from right to left. The 1 starts the backward pass because a unit change in loss changes the loss itself by one.

```text
weight  ──×2──▶  prediction  ──subtract 6──▶  error  ──square and halve──▶  loss
   −8   ◀──────       −4     ◀──────────────    −4   ◀───────────────────    1
```

Gradient descent subtracts the gradient times a **learning rate**. A rate of 0.125 gives `1 − 0.125 × (−8) = 2`. At that weight, the prediction is 4 and the loss has fallen to 2. Training repeats this process.

## Run one update

After [setup](README.md#set-up-once), the number in brackets is your initial weight. Each line of output lists the values of one tensor. A tensor is an array of numbers. A single number is a scalar, printed here as a list with one element.

```sh
./hemax probe lesson .pjrt step '[1]'
```

```text
prediction = [2.0]
loss = [8.0]
gradient = [-8.0]
next_weight = [2.0]
large_step_weight = [7.0]
```

Here is the math from [`lesson_step`](../../cli/lesson.blood). Read each `let` as “give this value a name.” A dot calls an operation on the value to its left. `scale` multiplies by a constant, `shift` adds its argument (here −6) and `mul` multiplies two values.

```blood
let w = input("weight", [], .F32)
let prediction = w.scale(2.0)
let error = prediction.shift(-6.0)
let loss = error.mul(error).scale(0.5)
let slope = grad(loss, [w])[0]
let next = w.sub(slope.scale(0.125))
```

The empty shape `[]` means a scalar. `.F32` means a 32-bit floating-point number. `[w]` asks for the derivative with respect to just one input. `[0]` takes the first result. In `error.mul(error)` the error appears twice. [Reverse mode](../../core/autodiff.blood) adds the two contributions on the way back.

## Try two rates

**Predict** the loss after using the larger rate of 0.75. Will the weight move in the right direction? Will the result be better? Then feed each new weight back in.

```sh
./hemax probe lesson .pjrt step '[2]'
./hemax probe lesson .pjrt step '[7]'
```

<details>
<summary>Hint</summary>

The best weight is 3. Compare each new weight's distance from 3.

</details>

<details>
<summary>Check your reasoning</summary>

Both updates increase the weight. One reduces the loss to 2. The other passes 3 and lands at 7, giving prediction 14, error 8 and loss 32. The gradient there is +16, so the next move will be to the left. A rate of 0.25 would land exactly at 3 on this example. Try `'[3]'` and check that both updates leave it fixed.

</details>

## Edit a line of Blood

Optional challenge for a clean checkout. In [`lesson_step`](../../cli/lesson.blood), change only `slope.scale(0.125)` to `slope.scale(0.25)`. Build a second binary so you can run the two versions side by side.

```bash
blood build hemax.main --release -o out/learn/try
./hemax probe lesson .pjrt step '[1]'
./out/learn/try probe lesson .pjrt step '[1]'
```

The gradient stays at −8. The new `next_weight` should be 3 instead of 2. Restore `0.125` in your editor before continuing. This edit changed the rule for using a gradient without changing the loss that produced it.

## Where the gradient lives

The five examples share a runner at the bottom of [`cli/lesson.blood`](../../cli/lesson.blood). Follow one input through it.

| Stage | What exists now |
| --- | --- |
| `provide { Trace.Local }` | A fresh record of operations. Each `Tensor` identifies a value in that record. `grad` adds operations that compute derivatives. |
| `freeze` and `lower` | Named outputs and a program expressed in StableHLO, a format the compiler understands. |
| `client.prepare` | A compiled program for the chosen device. |
| `put_f32` and `execute` | Actual numbers in device buffers. The name `weight` connects a buffer to the input. |
| `read_f32` | Numbers the host can print. The caller chooses whether to reuse the new weight. |

**PyTorch** users can think of `torch.autograd.grad(loss, [w])`. There's no accumulating `w.grad` field to clear here. **JAX** users can picture tracing a function returning both loss and gradient, lowering it and compiling it. Here `grad` takes an already traced scalar and the handles to differentiate. The CLI starts a fresh process on each call. Training prepares the program and feeds the resulting state back across updates.

---

[Course](README.md) · [Next → A neural network](network.md)
