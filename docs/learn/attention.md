# 4. Can the question mark see the answer?

At position 3 both prompts contain the same word, `?`. A network that processes each position independently will give the same answer for both prompts. **Attention** lets this position read earlier positions. A causal mask prevents it from reading the answer at position 4.

## Start with an average

For this experiment give each position a single number to communicate. Use 4 for red and 0 for each filler and the question mark. These are invented features for the experiment. The token ID for red is still 1.

```text
                                     keys the reader can use
                                     red   dot  dash   ?   red
reader 0    red                       ✓     ·     ·    ·    ·
reader 1    dot                       ✓     ✓     ·    ·    ·
reader 2    dash                      ✓     ✓     ✓    ·    ·
reader 3    ?                         ✓     ✓     ✓    ✓    ·
reader 4    red                       ✓     ✓     ✓    ✓    ✓
```

With equal scores on the allowed keys, the output at `?` is `(4 + 0 + 0 + 0)/4 = 1`. Predict the other averages, then run the head.

```sh
./hemax probe lesson .pjrt head '[4,0,0,0,4]'
```

| Output | red | dot | dash | ? | red |
| --- | ---: | ---: | ---: | ---: | ---: |
| `prefix` | 4 | 2 | 1.333 | 1 | 1.6 |
| `recent` | 4 | 2 | 0 | 0 | 2 |
| `content` | 4 | 3.928 | 3.859 | 3.792 | 3.893 |

`recent` allows two positions including the current one. At `?` only dash and the question mark remain, so the clue has gone. This is an **attention mask**. The **loss mask** in chapter 3 decides which mistakes count toward training. You can change either without changing the other.

## Read a head

A head is one set of rules for gathering information. Each position supplies a **query** (what to look for), a **key** (how to match it) and a **value** (what to send). Hemax stores these as `[batch, position, heads, channels per head]`. This probe has shape `[1, 5, 1, 1]`. PyTorch users accustomed to `[batch, heads, position, channels]` should swap the middle axes when comparing.

1. For each reader, multiply matching query and key components, add the products and divide by the square root of the number of key channels. Our single channel makes that divisor 1.
2. Mask the forbidden scores before applying softmax across keys. A future token contributes zero weight.
3. Multiply each value by its weight and sum.

In [`lesson_head`](../../cli/lesson.blood), `q` is all ones and `k` is all zeros. That's why the first two rows are averages. For the `content` row we use the values themselves as keys.

```blood
let prefix = causal_mask(segment, 0)
let recent = causal_mask(segment, 2)
let q = v.fill(1.0)
let k = v.fill(0.0)
```

`attention(q, v, v, prefix, .F32)` gives the question mark scores `[4, 0, 0, 0]` over visible positions. The first position gets `exp(4)/(exp(4)+3) ≈ 0.948` of the weight. Its value is 4, producing about 3.792. In the transformer the model learns separate projections for queries, keys and values.

## Try to cheat

Replace the final red feature with −4. Which entries are allowed to change? Then move the first 4 to the question mark.

```sh
./hemax probe lesson .pjrt head '[4,0,0,0,-4]'
./hemax probe lesson .pjrt head '[0,0,0,4,4]'
```

<details>
<summary>Hint</summary>

Read one row of the triangle at a time. For the second run ask whether this simple head knows where the largest value occurred.

</details>

<details>
<summary>Check your reasoning</summary>

Changing the last value affects only the last output in each row. The final prefix mean is now zero. If the output at `?` changes, investigate the mask or which row you read.

Moving the 4 within the visible prefix leaves the `prefix` and `content` outputs at `?` unchanged. The `recent` output there rises from 0 to 2. To tell a value at the beginning from the same value later, our next model also uses position information.

</details>

---

[← Predict a word](words.md) · [Course](README.md) · [Next → A transformer](transformer.md)
