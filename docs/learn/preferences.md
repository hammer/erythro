# 9. Can the MoE learn from feedback?

In [chapter 7](routing.md), the model answered `red dot ?` with `red red` when we asked for two tokens. Now we want `red ?`. The first token copies the color. The second must be a question mark.

There are two ways to give feedback. We can **score what the model samples** or **give it pairs of answers in preference order**. We'll try both with the same starting weights and the same validation prompts. The aim is to understand the signals each method uses.

## Start while the model still makes different guesses

Run [setup](README.md#set-up-once) if you're jumping in here. Save a checkpoint after only three updates of the copy task.

```sh
jq '.stop_after = 3 | .checkpoint = "out/learn/early.bin"' \
  examples/learn/moe.json > out/learn/early.json
./hemax train .pjrt out/learn/early.json | jq '.runs[0].loss'
```

Why stop early? On the finished 24-step model, all 64 attempts to get a group with different rewards failed in one run. If every answer gets the same score, there's no evidence within that group for which answer to encourage. The early checkpoint has a higher copy loss (about 0.483 here) but still samples different answers.

## Reward sampled answers

A **policy** gives the probabilities of the next token. A **rollout** is an answer sampled by following those probabilities. Group relative policy optimization (GRPO) samples several answers to each prompt, scores them and increases the relative probability of the better ones.

Open [the task file](../../examples/learn/rewards.json). Training uses dot. Validation uses dash. For `red dot ?`, the reference is `[1,5]`. What would you give `[1,3]`?

| Reward | Score | Why |
| --- | ---: | --- |
| `exact` | 0 | One wrong token spoils the entire answer. |
| `token_share` | 0.5 | One aligned match divided by the longer length, two. |

[Blood's `Reward` trait](../../train/reward.blood) defines a scoring function over the prompt, reference and completion. The recipe accepts those two built-in names. In Blood you can also wrap a scorer in `LengthPenalized`. For example, a penalty of 0.1 per token beyond length one lowers that 0.5 to 0.4.

Use `warm_start` to load the early weights with fresh optimizer state. Remove the old supervised data source and give the learner [reward tasks](../../examples/learn/rewards.json) instead.

```sh
jq 'del(.trial.sft_files, .checkpoint) |
    .warm_start = "out/learn/early.bin" | .trial.steps = 4 | .validate_every = 1 |
    .training.optimizer.lr = 0.002 |
    .rl = {algorithm:"grpo", tasks:"examples/learn/rewards.json",
           max_tokens:2, group_size:2, max_attempts:64, reward:"token_share",
           kv_cache:true, kl_coef:0.02, adv_clip:1, inner_epochs:2, capture:true}' \
    examples/learn/moe.json > out/learn/grpo.json
./hemax train .pjrt out/learn/grpo.json --out out/learn/grpo-report.json
jq '.runs[0].steps[0] | {step, kl, clip_fraction, rl}' out/learn/grpo-report.json
jq '.runs[0] | {initial_loss, loss, initial_greedy_accuracy,
    final_greedy: .steps[-1].rl.greedy_accuracy}' out/learn/grpo-report.json
```

The [sampler](../../train/rollout.blood) processes the shared prompt once for a group. It copies the resulting key/value cache for the two answers and generates subsequent tokens together. `kv_cache: false` recomputes full contexts. The answer key is used only for scoring.

**Predict the learning signal.** In the first accepted group here, `[3,3]` got 0 and `[1,3]` got 0.5. Subtract the group mean and divide by its population standard deviation. These normalized rewards are called **advantages**. Which answer gets a positive advantage? Why does the first report say `step: 2`?

<details>
<summary>Check the arithmetic and the update count</summary>

The mean and standard deviation are both 0.25, so the advantages are −1 and +1. Both tokens of a completion get its advantage. Even the wrong final dot in `[1,3]` receives a positive signal for being part of the better answer. `adv_clip` bounds its magnitude. Below the `adv_eps` threshold for reward spread, a group gets zero advantages. The first attempt tied in this run. We sampled eight actions over two attempts and kept four. Draws can vary across backends.

With `inner_epochs: 2`, each accepted batch supplies two optimizer updates. Four collections give four report entries with step numbers 2, 4, 6 and 8. `clip_fraction` concerns the policy probability ratio, a separate constraint from clipping advantages or gradients.

</details>

There are three sets of probabilities to keep straight. The sampler records what it used to generate each action. The learner recomputes probabilities as its weights change. A frozen copy of the starting policy supplies a reference for a Kullback–Leibler (KL) penalty. Here `kl_coef` weights an estimate of that divergence by 0.02 to discourage large changes. The [objective](../../model/llama.blood) uses sampled positions. The report's `kl` is the estimate before multiplying by the coefficient.

## Supply a preference pair

If you came directly to this section, run [setup](README.md#set-up-once), [save the early checkpoint](#start-while-the-model-still-makes-different-guesses) and create `out/learn/grpo.json` in [the reward exercise](#reward-sampled-answers). You can skip training GRPO. Both experiments load the same early checkpoint.

Direct preference optimization (DPO) uses [fixed examples](../../examples/learn/preferences.json). On `red dot ?`, the preferred answer is `red ?` and the rejected answer is `blue ?`. Both end correctly, so this pair teaches the color distinction. It gives no direct comparison between `red ?` and `red red`.

```sh
jq '.rl = {algorithm:"dpo", tasks:"examples/learn/preferences.json", dpo_beta:0.1}' \
  out/learn/grpo.json > out/learn/dpo.json
./hemax train .pjrt out/learn/dpo.json --out out/learn/dpo-report.json
jq '.runs[0].steps[] | {step, train_loss, dpo_margin, dpo_accuracy, validation}' \
  out/learn/dpo-report.json
```

The learner places the chosen answer and then the rejected one in adjacent rows. Our batch size of two fits one pair. Steps alternate red and blue. For each response it adds up how much its token log probabilities have changed since the reference. The **margin** is the chosen change minus the rejected change. `dpo_beta` scales that margin inside the loss.

**Exercise.** At initialization the learner and reference agree. What margin and loss do you expect? Can the first `dpo_accuracy` tell you whether the model can answer the puzzle?

<details>
<summary>Check the tie</summary>

A zero margin gives `ln(1 + exp(−0.1 × 0)) = ln(2)`. Hemax counts a nonnegative margin as a win, including zero. The first step reported margin 0, training loss 0.69315 and accuracy 1.0. Tiny rounding differences can change which side of zero a tie lands on. Margin and accuracy describe one training pair **before** the update. The validation loss scores both held-out answers **after** the update. The last step here has pair accuracy zero even though validation loss has fallen since the start.

To teach the second token explicitly, copy the pairs and change the rejected red response to `[1,1]` and the rejected blue response to `[2,2]`. Keep the prompts, validation answers and starting weights fixed. Predict which token should benefit.

</details>

## Repeat with sharded state

Fully sharded data parallelism (FSDP) divides model and optimizer state among workers. Check the same experiment on two logical CPU devices. The two rows in a pair or group can now land on different devices.

```sh
for method in grpo dpo; do
  jq '.training.fsdp = true | .training.axes = [{name:"data", size:2}]' \
    out/learn/$method.json > out/learn/$method-sharded.json
  ./hemax train .pjrt out/learn/$method-sharded.json --out out/learn/$method-sharded-report.json
  jq -c '.runs[0] | {initial_loss, loss}' \
    out/learn/$method-report.json out/learn/$method-sharded-report.json
done
```

| Method | Starting validation loss | One CPU device | Two logical CPU devices |
| --- | ---: | ---: | ---: |
| Grouped rewards | 1.79754 | 1.76022 | 1.76022 |
| Preference pairs | 1.79754 | 1.61198 | 1.61198 |

The columns agree to five decimal places here. This checks a small sharded computation. The two methods used different supervision and different numbers of optimizer steps. Ranking them would require a separate experiment. Under `token_share`, the field named `greedy_accuracy` means average partial credit on greedy answers. The GRPO example scored 0.5 before and after training despite the lower validation loss.

**How is this possible?** Validation scores each correct token given the correct prefix. Increasing the probability of the final `?` from 0.1 to 0.3 reduces loss even if another token still wins. And an average score of 0.5 could mean two half-right answers or one perfect answer and one complete miss. Check complete answers before claiming success.

For a follow-up, inspect [replay of delayed answers](../TRAINING.md#replay-delayed-groups) or [the Blood tests](../../train/policy_tests.blood) that check advantage normalization for rewards with large offsets.

---

[← Compare and scale](scale.md) · [Course](README.md) · [Next → Reading guide](reading.md)
