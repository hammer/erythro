# 2. What can a hidden layer do?

Suppose a sensor reads −2, 0 or 2. First we want a signal that fires for either extreme. Later we'll want to tell the extremes apart. Can a network do both?

One neuron multiplies its inputs by weights, adds the products, optionally adds a bias and applies a function called an **activation**. A layer runs several neurons on the same input. A **hidden** layer produces features for another layer. The features are intermediate results we can inspect here.

## Two paths through a network

Give two neurons the weights +1 and −1 and no bias. On input `x` they produce `[x, −x]`. A final neuron with weights `[1, 1]` adds the pair. Before you run this, predict the sum for each of the three sensor readings.

```sh
./hemax probe lesson .pjrt gate '[-2,0,2]'
```

| Input | Hidden pair | `plain` | `curved` | `gated` |
| ---: | --- | ---: | ---: | ---: |
| −2 | [−2, 2] | 0 | 1.523 | −3.046 |
| 0 | [0, 0] | 0 | 0 | 0 |
| 2 | [2, −2] | 0 | 1.523 | 3.046 |

The output prints the three pairs as one list of six numbers. A list of features is a **vector**. A rectangular table of numbers is a **matrix**. A **shape** tells you where to break the list into rows. `[3, 2]` means three examples with two features each. Keeping the examples together like this is called batching.

**Plain.** Our chosen weights cancel exactly. Other weights could give a slope. Multiplying by any sequence of fixed matrices still gives a linear map. Even allowing a constant offset, a single straight line through zero can't be high on both sides.

**Curved.** Apply the SiLU activation to each number before adding. It uses a sigmoid, a smooth function that rises from nearly zero to nearly one. In these formulas `exp(x)` means the exponential function, also written `e^x`.

```text
sigmoid(x) = 1 / (1 + exp(−x))
SiLU(x)    = x × sigmoid(x)
SiLU(2)    ≈  2 × 0.881 =  1.762
SiLU(−2)   ≈ −2 × 0.119 = −0.238
```

Adding the unrounded values gives about 1.523 for either extreme. We have a magnitude signal.

**Gated.** Give each activated number a second input to multiply. Here the second path supplies `[x, x]`. Multiplication by the original signed reading restores the sign. A learned version of this operation, **SwiGLU**, appears in both of the transformers we'll train.

## Read the network in Blood

In [`lesson_gate`](../../cli/lesson.blood) the input has three examples in the first dimension and one feature in the second.

```blood
let x = input("x", [3, 1], .F32)
let hidden = x.concat(x.neg(), 1)
let down = scalar(1.0).expand([1, 2], [])
let plain = linear(hidden, down)
let curved = linear(hidden.silu(), down)
let gated = hidden.silu().mul(x.concat(x, 1))
```

Dimension numbers start at zero. `concat(..., 1)` joins columns, `expand` repeats the scalar across the requested shape and `linear` computes one weighted sum per output feature. We call that map a **projection**. The `[]` in `expand` maps the scalar's zero existing dimensions into the new shape. The final line builds two gated features per example. The runner projects them with `linear(gated, down)` for the last column of the table.

Hemax stores a linear layer's weights as `[output, input]`. That matches a PyTorch `Linear` weight. If your JAX code uses `x @ W` with `W` shaped `[input, output]`, transpose the weight when comparing. See [`linear` and `silu`](../../core/layers.blood).

## Change the input

Which output would you choose to detect a large absolute reading? Which could tell a negative reading from a positive one? Then predict whether doubling 1 to 2 will double the curved output.

```sh
./hemax probe lesson .pjrt gate '[1,2,3]'
```

<details>
<summary>Hint</summary>

Check whether reversing the sign of the input simply swaps two terms in a sum.

</details>

<details>
<summary>Check your reasoning</summary>

The curved output detects magnitude and the gated output also carries the sign. The curved outputs for 1 and 2 are about 0.462 and 1.523. Their ratio is about 3.30. A fixed multiplier couldn't produce both values. The weights here were chosen by hand. In chapter 5 each of the three projections gets its own trainable matrix.

</details>

---

[← One weight](one-weight.md) · [Course](README.md) · [Next → Predict a word](words.md)
