# Compare agent effort on the same architecture edit

[Issue #10](https://github.com/hammer/erythro/issues/10) asks how much time and money an agent needs to produce a correct result. The [benchmark](agentbench/bench.py) gives a fresh agent one function to write in Blood or Python/JAX. A pass requires correct FP32 values **and gradients through both inputs**.

Use the [CPU setup](VALIDATION.md#install-the-jax-cpu-environment). The benchmark runs trusted local code with the current user's permissions. Keep the experiment directories outside the repository. Give each agent access only to its own prepared directory and the toolchain. The checker and examples are public. Holding back the scoring seed prevents accidental reuse of the public example. The harness provides no isolation against deliberate tampering.

## Run one pair

Choose a task and a positive scoring seed before starting. Keep the model, budget and tool access fixed across both runs. Start a new conversation for each arm. Run the preparation, scoring and reporting commands from the Erythro repository root.

```sh
source .venv/bin/activate
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=1
work=$(mktemp -d)
python integrations/levanter/agentbench/bench.py prepare blood "$work/blood" --task softmix
```

The timer starts when preparation completes. Ask the agent to read `TASK.md`, change only the function body in `cli/edit.blood` and run `python smoke.py` inside the prepared `$work/blood` directory. The harness copies the Blood workspace and the two Python modules it needs into this directory, preserving the `integrations/levanter/` layout. The same public example is available to both agents. Once the agent finishes, run the first check yourself, then prepare the second arm.

```sh
python integrations/levanter/agentbench/bench.py check "$work/blood" --seed 41
python integrations/levanter/agentbench/bench.py prepare jax "$work/jax" --task softmix
```

Give the second agent the same instruction with `edit.py` inside `$work/jax`. Check it and compare both submissions.

```sh
python integrations/levanter/agentbench/bench.py check "$work/jax" --seed 41
python integrations/levanter/agentbench/bench.py report "$work/blood" "$work/jax"
```

A pass requires a successful exit and a fresh completion record for all 25 cases. Check even an unfinished stub or missing edit file when a budget expires. The checker exits nonzero on failure and records each attempt in `checks.jsonl`. On Linux it terminates the verification process group, including child compilers, after 120 seconds by default. Adjust this with `--timeout`. If the protocol permits repairs, keep the same workspace and seed until the first success. The agent can learn from any failures you disclose. Report first-attempt success separately. A fresh measurement needs a new directory.

## What the result measures

The tasks `blend`, `center`, `residual`, `rms`, `softmix`, `rotary`, `attention` and `causal` cover small channel and sequence operations. Every task uses tensors of shape `[2, 3, 8]`. The checker evaluates 25 examples including zeros and equal inputs. A separate float64 NumPy implementation supplies the values. Central differences of the output dotted with a random cotangent supply both gradients. The difference step is 1e-6. The absolute and relative tolerances are 2e-5. Run `python -m unittest discover -s integrations/levanter -p test_bench.py` to exercise the checker, including a correct forward pass with a detached gradient.

- `verification` sums seconds inside the scoring calls, including example generation, subprocess startup, builds and execution. Blood runs its package checks and release build. JAX traces and compiles the function. Both use the local CPU. Record whether the agent already warmed the build cache.
- `elapsed` sums wall seconds from preparation through the final check in each directory. It includes time spent waiting for agents, manual handoffs, retries and public tests. Run arms sequentially and automate handoffs for timing claims.
- Optionally write `usage.json` in each trial directory with totals from the agent platform for **all attempts**. Accepted fields are `input_tokens`, `cached_tokens` (a subset of the input count), `output_tokens`, `tool_calls`, `gpu_hours` and `usd` (the full cost including any compute). A metric stays null if any trial for that engine lacks it. The benchmark does not infer usage from source length.
- `elapsed_per_pass` and `usd_per_pass` divide the total across all trials, including failed trials, by the number that passed. With zero passes the result is null.

For a larger run, give `report` all directories together. Use distinct task and seed pairs for each repeat and reverse engine order between repeats. The report rejects missing partners, duplicate pairs and sources edited after verification. These small tasks measure the cost of a local edit. Use [the search comparison](SEARCH.md) for training and architecture decisions.
