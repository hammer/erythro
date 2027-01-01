# Compare the effort of answering questions about two source trees

For the full three-arm protocol, see [the ATE suite](SUITE.md).

The [ATE-Bench paper](https://arxiv.org/abs/2605.31463) separates correctness from the effort a coding agent spends on a task. The [experiment log](https://github.com/hammer/hemax/issues/11) records the design, failure cases and measurements. For the separate cost of an MoE operation, use the [execution benchmark](../balance).

## Reproduce the source comparison

Use Linux, Python 3.12, Git, and an authenticated Codex CLI that can run the selected model and retain local session counters. The original run used CLI 0.179.0 and GPT-6.3 Astra at high effort. Running the following commands starts **30 billable agent sessions** with up to three active pairs. Use an isolated account with clean home directories, no unrelated files and no third-party connectors. Read-only workspaces protect against writes. The agent can still read files outside the checkout, including installed libraries.

```sh
git clone https://github.com/mlc-ai/ate-bench.git ../ate-bench
git clone https://github.com/mlc-ai/pith-train.git ../pith-train
root=$(mktemp -d /var/tmp/hemax-ate.XXXXXXXX)
python benchmarks/ate/run.py --ate ../ate-bench --pith ../pith-train \
  --hemax-rev 758806f9ddaf1fadbedf7d3a5ae32403de71be1e \
  --root "$root" --workers 3 --rounds 3 --timeout 300
```

For a smoke test use a new root and add `--task Q7 --rounds 1` for two sessions. For the development trial use revision `66447c8e37fa33a56e64cd06f7842baeb612d6a1`. The [driver](run.py) loads the original prompts from [ATE-Bench 8589465](https://github.com/mlc-ai/ate-bench/tree/85894651366d3193f550515828429cd3d80c4bee), substituting the checkout name. Each attempt gets a fresh archive of [PithTrain 23db182](https://github.com/mlc-ai/pith-train/tree/23db1829a2e55596a5347a94e53a770721e79539) or the Hemax workspace excluding this benchmark directory. Order alternates by task and round. Reuse a root only to resume the same run. An interrupted attempt counts as a failure.

## Interpret the result

1. Keep private workspaces, answers, session logs and transcripts local. Inspect `report.json` for provenance, counts and wall times. Check `status` on every row. The driver counts distinct increases in cumulative token usage and cross-checks totals against the CLI. Input includes cached tokens. The mean input per call measures how much context the agent carries. It does not measure dollars.
2. Have two reviewers independently verify the claims, cited lines and evidence of missing features against the archived sources. Resolve disagreements with a third reviewer. The [source check](SUITE.md#check-source-citations) requires final tags and locally resolvable ranges. Use a fresh directory for the new protocol and keep historical results separate. A valid line number can support a wrong claim. A correct external citation can fail this check. Record judgments separately and keep all attempts.
3. At comparable quality, compare task medians within each framework. For each metric, `effort` gives the percentage reduction relative to PithTrain for each task and the median of those percentages. Positive favors Hemax. Failed or unmeasured attempts suppress this comparison. The primary target specified before collection was at least 20% fewer model calls. Timing is secondary and includes network latency and contention.

The shared subset covers configuration, rotary positions, the feed-forward block, normalization and clipping. The other seven questions and eight operational or implementation challenges have different prerequisites. This is a subset with a different model and review procedure from the paper. The scripts contain neither benchmark answers nor a replacement for human grading.

Run `python -m unittest discover -s benchmarks/ate` for offline checks without launching agents.

## Check whether a bad edit survives local validation

Run `python benchmarks/ate/check_local.py .pjrt` after setting up [CPU PJRT](../../docs/PJRT.md). The driver copies the Blood workspace sources (including `pjrt/ptx_ffi.c`) into a temporary workspace and builds a clean executable and four independent faulty versions. It reverses causality, halves gather gradients, drops the next-token shift, and zeros first moments on restore. It uses the [tiny DeepSeek recipe](../../examples/recipes/deepseek-tiny.json) at three initialization seeds, disables the PJRT executable cache and checks a fresh clean process at every seed. It does not launch GPU jobs or agent sessions.

Each JSON line includes the measured build time, wall time for one [comparison](../../tools/diagnose.py) and first difference. A broken build or command is a failed experiment. A faulty executable must produce the expected diagnosis and a nonzero exit status. The summary counts how many faulty candidates would have passed the CPU gate. The combined time charges one build per diagnostic, even though the driver reuses each binary across seeds. Build times can include compiler cache hits.

These public mutations are development checks for [#10](https://github.com/hammer/hemax/issues/10). Keep this directory outside agent archives, as the [driver](run.py) does. In held-out comparisons use different edits, a fresh checkout per attempt and an external grader. Record every diagnosis, repair and GPU admission alongside agent time and token use. Passing the CPU checks alone establishes neither agent productivity nor production-scale correctness.
