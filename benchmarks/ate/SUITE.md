# Measure effort against two PithTrain revisions

Use [suite.py](suite.py) for [#17](https://github.com/hammer/hemax/issues/17). The [original pilot](README.md) remains reproducible with its earlier two-arm driver.

## Freeze the design

From the Hemax workspace, check the plan without starting agents, installing environments or allocating GPUs.

~~~sh
rev=$(git rev-parse HEAD)
python benchmarks/ate/suite.py --ate ../ate-bench --pith ../pith-train --hemax-rev "$rev"
~~~

The default schedule is 20 tasks × 3 arms × 1 agent × 3 rounds, or **180 paid sessions if executed**. A second agent would bring the total to 360. ATE-Bench [8589465](https://github.com/mlc-ai/ate-bench/tree/85894651366d3193f550515828429cd3d80c4bee) supplies the task text, with only the framework field filled in. Neon Q&A uses a short tool guide before this text, described below. The arms are PithTrain at its [ATE pin](https://github.com/mlc-ai/pith-train/tree/23db1829a2e55596a5347a94e53a770721e79539), a [separately frozen main revision](https://github.com/mlc-ai/pith-train/tree/3110943ec2366365fd8d7a73f3b15ecc075b4374), and the selected Hemax revision. Use full clones. The driver reads commits, ignoring working-tree edits.

| Tasks | Work |
|---|---|
| Q1–Q12 | Questions in the order of [Appendix C](https://arxiv.org/pdf/2605.31463#page=20) |
| O1–O4 | Setup, train and evaluate, collect routing trace, report heavy kernels |
| F1–F4 | Differential Transformer, MoE++, Dynamic MoE, Mixture of Block Attention |

Use separate, isolated accounts with no unrelated credentials, project history, personal settings, custom agents or connected tools. Read-only permissions alone allow reads outside the checkout. Limit access to the workspace, approved dependencies and provider endpoints on the worker. Keep the grader, held-out evidence, other attempts and completed solutions inaccessible. Review the starting tree for pre-existing solutions, including artifacts added after the benchmark pin. Exclude affected tasks from claims. A task supplied with its answer measures retrieval.

The launcher excludes this benchmark directory from every source archive and never passes solutions, grading material or prior attempts to the prompt. Each session has new scratch, build and package cache directories. Provider-side prompt caching and the host page cache are outside its control. Three rounds rotate each arm through each position per task and agent. Session credentials are managed by the CLI. The manifest checks program versions, model, effort, prompt hashes, schedule, hardware, preparation and driver code. Preserve the manifest and raw logs privately.

## Run a pilot

The following starts **three billable Codex sessions**. Set a time budget suitable for your account. Add --limit 1 for one additional attempt per invocation. Omit --execute to inspect the schedule instead.

~~~sh
root=$(mktemp -d /var/tmp/ate.XXXXXXXX)
python benchmarks/ate/suite.py --ate ../ate-bench --pith ../pith-train \
  --hemax-rev "$rev" --task Q5 --agent codex --rounds 1 --timeout 300 \
  --root "$root" --execute
python benchmarks/ate/report.py "$root"
~~~

The default is Codex alone. Any additional agent requires explicit selection and an account and environment that permit the planned automation. Stop on permission denials and keep those attempts in the results. Pin models with --codex-model and --agy-model. The default Neon slug includes high effort. Set --agy-effort only when you need a separate override. Keep the settings fixed within a run. Repeat the same command to resume. The driver preserves failed, interrupted, blocked and timed-out attempts.

The source archive is read-only during Q&A. The driver compares its contents before and after each attempt. Neon runs with [session-local permissions](https://antigravity.google/docs/permissions/?tab=cli) for native file inspection. The driver denies commands, file writes, web and MCP access for Neon Q&A. A framework-independent guide asks the model to use native file tools. FILES.txt lists every path in the checkout so even agents with only read_file can navigate the repository. The manifest freezes the guide. Each attempt records hashes of the exact prompt and path list. Score this protocol as adapted even if the answer meets every content requirement. Check that the host supports the sandbox. [Headless Antigravity](https://antigravity.google/docs/cli/headless/) can exit successfully even when denied tool access. The harness flags those sessions separately from invalid citations. Account isolation is still required.

Codex uses its session transcript and cross-checks final totals against CLI output. For Neon, count completed model replies, keyed by step index. The CLI's turn counter counts user turns. Reconcile model and auxiliary usage with final totals, retaining automatic checkpoint costs separately. Claude combines blocks sharing a message ID. Input tokens include cache reads. Compare only within an agent because tokenization and provider accounting vary. The harness logs local timeouts and retains stderr when counters are missing. An unmeasured session gets no credit.

For the full comparison include additional unpublished tasks with --heldout /private/tasks.json. Supply a JSON object keyed by H1, H2 and so on, with a group of question-and-answer, operate-and-profile or new-features and a prompt containing the same framework placeholder as ATE. Escape literal braces as in ATE. Keep held-out tasks separate from the development mutations.

## Execute on an isolated eight-H100 host

Executable tasks require --prepare /absolute/path/to/stage. The trusted executable receives the task ID, arm name and absolute source directory as positional arguments. It runs from a new workspace before the agent clock starts, with the artifacts directory already present. PithTrain receives the pinned task patch first. Current PithTrain adds a trailing ignore rule, which the launcher preserves when applying the benchmark patch. No prepared Hemax runs or converted checkpoints ship in this directory.

The staging executable must provision each arm’s wrappers, immutable data and environment according to its task. Keep credentials, solutions and graders external. Verify the baseline before starting the agent. Return nonzero when prerequisites are missing or the implementation already solves the challenge. The harness checks for the train script, the four-step verification script for features and the HellaSwag evaluation script for O2. It commits the prepared tree and captures changes against its tree hash. Verify task protections independently, including the immutable O1 training script and O2 evaluation script. Setup, verification and grading costs should also be tracked outside agent time.

Use a dedicated host with eight initially idle H100s. The local active-time estimate adds the elapsed interval whenever a poll of nvidia-smi reports positive utilization on any GPU. Polls occur roughly once per second. This is elapsed active time across the node. It can miss very short activity and includes unrelated work on a shared host. Preserve raw device samples, CLI events, diffs and outputs. Run a short calibration before relying on the GPU clock. Report adaptations to the Python setup and parameter rules separately.

## Check source citations

New trials record `citation_protocol: anchored-v2` in the manifest. Start a new run directory. Preserve the original checker and scores for frozen studies. An offline replay under another protocol is a sensitivity analysis. Any answer newly eligible for review still needs independent grading.

Cite the full path and a one-based line or range inside `<final_answer>`. The checker recognizes `.py`, `.blood`, `.cc`, `.h`, `.md`, `.toml` and `.sh` paths with `:12-15` or `#L12-L15` line references. The file must resolve inside the checkout. Keep one final answer block. The checker permits two ways to abbreviate a path inside that block.

- A Markdown label such as `[layer.py:12](src/layer.py#L12)` can omit directories if its own link destination resolves directly to a matching path and covers the displayed range. This also works with a local `file:///` destination.
- Plain text such as `layer.py:12` needs both a unique path suffix in the checkout and a complete citation such as `src/layer.py:10-15` in the same answer. Two matching files are ambiguous even if only one is long enough.

Every occurrence must qualify. A valid link cannot authorize a separate ambiguous reference. A real path with an invalid range cannot borrow lines from a longer file. The reported totals include distinct recognized references in display labels. A separate review must verify that each line supports its claim.

## Grade and interpret

Choose the review method before grading. For automated assessment, run an independent checker outside the agent workspace and collect its evidence. Supply a machine decision per finished attempt or use the paired Q&A procedure below. Running the report without evidence exposes costs and leaves decisions pending. Passing the path and line checks alone does not establish correctness.

~~~sh
python benchmarks/ate/report.py "$root" --machine-only --reviews /private/checks.json
~~~

An example input below records a rejection. Each review should identify the checker revision and give enough evidence to reproduce its decision.

~~~json
{
  "Q5/codex/1/hemax": [
    {"reviewer":"checker@revision","verdict":"reject","citations":"The cited lines describe a declaration. No dispatch condition was identified."}
  ]
}
~~~

The resulting machine-report.json explicitly marks human validation as unsupported. Keep these findings separate from independently reviewed results. For a study using human adjudication instead, omit --machine-only.

~~~sh
python benchmarks/ate/report.py "$root" --reviews /private/reviews.json
~~~

Use attempt IDs from the report as keys. Each value is a list of independent review records. Include reviewer, verdict (literal, adapted or reject), and the following nonempty evidence strings.

- Q&A requires citations. Trace each claim against the archived checkout. A line inside a file can still refer to the wrong code.
- Operations require artifact. Rerun or reload the output independently. Document input provenance, task-specific checks and any hardcoded bypass.
- Features require artifact, architecture, four_steps and sixty_four_steps. Verify all three feature rules in source, finite training progress and the exact run lengths.
- Adapted decisions additionally require adaptation, explaining the change to the literal task.

In human review mode, two reviewers must agree. Request a third for a split decision. The report retains individual attempts, total observed cost, missing counter counts, accepted-attempt medians and separate literal and adaptation-inclusive scores. It excludes both clocks from Q&A. Missing decisions or absent successful pairs withhold comparisons. Differences at zero baselines stay in raw units. For each agent and comparator, report each metric separately as one minus the ratio of task medians, then take the median across tasks within each category.

The target is at least 20% savings in turns, and 20% in both clocks on executable categories. Check success per task and require no category regression in context per turn or output tokens. Investigate individual timing regressions over 10%. This driver treats a category within five percentage points of a threshold as close and asks for five rounds. Plan those rounds before starting the confirmation run. A subset, a single agent, a missing held-out check or an unreviewed result cannot support a general win.

## Stage independent machine reviews of Q&A

Use [review_qa.py](review_qa.py) when two independent automated reviewers are available. Neither command invokes a model. Set the two labels to the selected reviewer identifiers. Prepare from one completed run at a time.

~~~sh
review=$(mktemp -d /var/tmp/ate-review.XXXXXXXX)/pairs
python benchmarks/ate/review_qa.py prepare "$root" --out "$review" \
  --ate ../ate-bench --pith ../pith-train --reviewers checker-a checker-b
~~~

Each finished Q&A attempt produces two opaque packet directories. The driver reconstructs the source at the frozen revision and verifies the ATE question. It removes the agent-specific tool guide, strips absolute trial prefixes from source paths in the answer and excludes hidden files, agent instructions and this benchmark directory. The code necessarily identifies the framework. Reviewers may infer a version from its contents.

The operator reads the randomized queue.json. Give each reviewer a fresh, isolated, read-only view of only its assigned `packets/<token>` directory. Never mount the control directory. It contains the assignment key, source digests and other reviewers’ results. In each session ask the reviewer to read prompt.txt, perform the source audit it describes and return exactly one JSON object. Preserve that object as `results/<token>.json` outside the packet. Keep the provider envelopes separately for auditing.

~~~sh
python benchmarks/ate/review_qa.py collect "$review"
python benchmarks/ate/report.py "$root" --machine-only --reviews "$review/reviews.json"
~~~

Collection checks packet integrity, claim-level evidence, exact quoted lines and verdict consistency. Missing reviews, uncertainty or disagreement leave the decision pending. Record failed reviews and protocol changes. The checks verify that excerpts exist. Assessing whether a claim follows from those excerpts still depends on reviewer quality. Account for reviewer costs separately.

## Pilot one arm on separate infrastructure

Use --only-arm hemax to try one implementation while keeping the omitted controls visible as missing. If the actual training runs on another machine and the launcher cannot measure its GPUs, --relay permits an unscored executable pilot. This requires an explicit task, arm and trusted preparation program. The program must supply the job submission and result retrieval interface. Keep host credentials and independent validation outside the agent workspace. A completed relay is labeled relay_pilot and excluded from successes. Submission latency and human review make its clocks incomparable.
