"""Run paired, read-only ATE-Bench questions against local pinned repositories.

The per-attempt folders contain private transcripts. Only report.json is intended
for sharing. A resolvable citation does not establish correctness (paper §C.1.2).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from io import BytesIO
import json
import os
from pathlib import Path
import re
import signal
from statistics import median
import subprocess
import tarfile
import time


ATE = "85894651366d3193f550515828429cd3d80c4bee"
PITH = "23db1829a2e55596a5347a94e53a770721e79539"
MODEL = "gpt-6.3-astra"
EFFORT = "high"
TASKS = {
    "Q2": "configuration-propagation",
    "Q6": "rope-implementation",
    "Q7": "swiglu-mlp-block",
    "Q8": "normalization-placement",
    "Q11": "global-gradient-clipping",
}
CITATION = re.compile(
    r"([\w./-]+\.(?:py|blood|cc|h|md|toml|sh))(?::|#L)(\d+)(?:[-–]L?(\d+))?"
)
FINAL_ANSWER = re.compile(r"<final_answer>\s*\S.*?</final_answer>", re.S)
MARKDOWN_LINK = re.compile(r"\[([^\[\]\n]*)\]\(([^)\n]*)(?:\)|$)", re.MULTILINE)
CITATION_PROTOCOL = "anchored-v2"
METRICS = ("seconds", "calls", "mean_input", "output")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def check_hemax_revision(repo, rev):
    """Accept both unified train/ revisions and pre-unification rill/ revisions."""
    for tree in ("train", "rill"):
        if (
            subprocess.run(
                ["git", "-C", repo, "cat-file", "-e", f"{rev}:{tree}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        ):
            return
    raise ValueError(f"revision {rev} has neither train/ nor rill/")


def unpack(repo, rev, target):
    archive = git(repo, "archive", rev, "--", ".", ":(exclude)benchmarks/ate")
    with tarfile.open(fileobj=BytesIO(archive)) as contents:
        contents.extractall(target, filter="data")


def direct_reference(source, reference):
    """Resolve a complete, in-bounds citation without guessing file names."""
    name, start, end = reference
    path = Path(name)
    candidates = [source / path]
    if not path.is_absolute() and path.parts[0] == source.name:
        # An agent may cite either from the checkout or from its parent.
        candidates.append(source / path.relative_to(source.name))
    for candidate in candidates:
        full = candidate.resolve()
        if full.is_relative_to(source) and full.is_file():
            lines = len(full.read_bytes().splitlines())
            if 1 <= int(start) <= int(end or start) <= lines:
                return full.relative_to(source), int(start), int(end or start)
    return None


def covered(short, target):
    """Require the full citation to cover the entire displayed line range."""
    name, start, end = short
    path, first, last = target
    return (
        path.as_posix().endswith("/" + name)
        and first <= int(start) <= int(end or start) <= last
    )


def unresolved_references(answer, source, matches, resolved, final):
    """Check every occurrence. Only direct references can anchor a shorthand."""
    missing = {ref for ref, target in resolved.items() if target is None}
    if not missing or len(final) != 1:
        return missing
    block = final[0]
    anchors = {
        resolved[m.groups()]
        for m in matches
        if block.start() <= m.start() < block.end() and resolved[m.groups()]
    }
    if not anchors:
        return missing
    links = list(MARKDOWN_LINK.finditer(answer))
    paths = [
        p.relative_to(source)
        for p in source.rglob("*")
        if p.is_symlink() or p.is_file()
    ]
    bad = set()
    for match in matches:
        ref = match.groups()
        if ref not in missing or ref in bad:
            continue
        name = ref[0]
        path = Path(name)
        if (
            not block.start() <= match.start() < block.end()
            or path.is_absolute()
            or ".." in path.parts
            or name != path.as_posix()
            or path.parts[0] == source.name
            or path in paths
        ):
            # An actual file with bad line numbers can't be rescued by a suffix.
            bad.add(ref)
            continue
        link = next(
            (link for link in links if link.start() <= match.start() < link.end()), None
        )
        if link:
            # A display label can be short. The destination must stand on its own.
            dest = link.group(2)
            if dest.startswith("file:///"):
                dest = dest.removeprefix("file:")
            direct = CITATION.fullmatch(dest)
            target = resolved.get(direct.groups()) if direct else None
            if not (
                match.end() <= link.end(1)
                and link.start() >= block.start()
                and link.end() <= block.end()
                and link.group().endswith(")")
                and target in anchors
                and covered(ref, target)
            ):
                bad.add(ref)
        else:
            # Count paths before considering line ranges, even if only one is long enough.
            options = [p for p in paths if p.as_posix().endswith("/" + name)]
            if len(options) != 1 or not any(
                target[0] == options[0] and covered(ref, target) for target in anchors
            ):
                bad.add(ref)
    return bad


def citations(answer, source):
    """Check recognized references and require a tagged final answer."""
    source = source.resolve()
    blocks = list(FINAL_ANSWER.finditer(answer))
    matches = list(CITATION.finditer(answer))
    references = {m.groups() for m in matches}
    resolved = {ref: direct_reference(source, ref) for ref in references}
    bad = unresolved_references(answer, source, matches, resolved, blocks)
    return {"tagged": bool(blocks), "citations": len(resolved), "unresolved": len(bad)}


def telemetry(lines, model=MODEL, effort=EFFORT):
    """Count distinct increases of cumulative usage, including cached input."""
    observed = set()
    calls = inputs = outputs = 0
    for line in lines:
        event = json.loads(line)
        payload = event["payload"]
        if event["type"] == "turn_context":
            observed.add((payload.get("model"), payload.get("effort")))
        if event["type"] != "event_msg" or payload.get("type") != "token_count":
            continue
        info = payload.get("info")
        if not info:
            continue
        total = info["total_token_usage"]
        new_in, new_out = total["input_tokens"], total["output_tokens"]
        if new_in < inputs or new_out < outputs:
            raise ValueError("decreasing token counts")
        if (new_in, new_out) != (inputs, outputs):
            calls += 1
            inputs, outputs = new_in, new_out
    if not calls or observed != {(model, effort)}:
        raise ValueError("missing counts or incorrect agent configuration")
    return dict(
        calls=calls, mean_input=round(inputs / calls, 2), input=inputs, output=outputs
    )


def counters(events, model=MODEL, effort=EFFORT):
    with events.open() as stream:
        thread = json.loads(next(stream))["thread_id"]
        if not re.fullmatch("[0-9a-f-]{36}", thread):
            raise ValueError("malformed thread id")
        completed = [
            x["usage"] for x in map(json.loads, stream) if x["type"] == "turn.completed"
        ]
    home = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    paths = list((home / "sessions").rglob(f"*-{thread}.jsonl"))
    if len(paths) != 1:
        raise ValueError("missing or ambiguous transcript")
    with paths[0].open() as stream:
        result = telemetry(stream, model, effort)
    if completed and (
        len(completed) != 1
        or any(result[k] != completed[0][k + "_tokens"] for k in ("input", "output"))
    ):
        raise ValueError("session and event usage disagree")
    return result | {"completed": len(completed) == 1}


def invoke(folder, workspace, prompt, timeout):
    command = [
        "codex",
        "--ask-for-approval",
        "never",
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--sandbox",
        "read-only",
        "-c",
        f'model_reasoning_effort="{EFFORT}"',
        "--model",
        MODEL,
        "--json",
        "-o",
        folder / "answer.txt",
        prompt,
    ]
    with (
        (folder / "events.jsonl").open("wb") as events,
        (folder / "stderr").open("wb") as err,
    ):
        start = time.monotonic()
        with subprocess.Popen(
            command,
            cwd=workspace,
            stdin=subprocess.DEVNULL,
            stdout=events,
            stderr=err,
            start_new_session=True,
        ) as proc:
            try:
                code = proc.wait(timeout=timeout)
                status = "finished" if code == 0 else "failed"
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                code = proc.wait()
                status = "timeout"
        return dict(
            seconds=round(time.monotonic() - start, 3), status=status, exit_code=code
        )


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def attempt(folder, repo, revision, prompt, timeout):
    stats = folder / "stats.json"
    if stats.exists():
        return json.loads(stats.read_text())
    if folder.exists():
        # Never silently replace a recorded attempt after a crash.
        interrupted = dict(status="interrupted", mechanical=False)
        write_json(stats, interrupted)
        return interrupted
    folder.mkdir(parents=True, exist_ok=False)
    workspace = folder / "workspace"
    source = workspace / folder.name
    unpack(repo, revision, source)
    row = invoke(folder, workspace, prompt.format(framework=folder.name), timeout)
    answer = folder / "answer.txt"
    row.update(citations(answer.read_text() if answer.is_file() else "", source))
    try:
        row.update(counters(folder / "events.jsonl"))
    except (ValueError, KeyError, StopIteration, OSError) as exc:
        (folder / "counter-error.txt").write_text(str(exc))
        if row["status"] == "finished":
            row["status"] = "unmeasured"
    if row["status"] == "finished" and not row["completed"]:
        row["status"] = "incomplete"
    row["mechanical"] = bool(
        row["status"] == "finished"
        and row["tagged"]
        and row["citations"]
        and not row["unresolved"]
    )
    write_json(stats, row)
    return row


def summarize(records):
    """Report median effort only for complete batches. Keep failures visible."""
    summary = {}
    for task in sorted({r["task"] for r in records}):
        summary[task] = {}
        for framework in ("pith-train", "hemax"):
            rows = [
                r for r in records if r["task"] == task and r["framework"] == framework
            ]
            counts = dict(
                attempts=len(rows), mechanical=sum(r["mechanical"] for r in rows)
            )
            if rows and all(r["status"] == "finished" for r in rows):
                counts["median"] = {
                    key: median(r[key] for r in rows) for key in METRICS
                }
            summary[task][framework] = counts
    return summary


def paired_effort(records, tasks, rounds):
    """Give each task equal weight. Withhold comparisons for incomplete pairs."""
    expected = {
        (task, i, framework)
        for task in tasks
        for i in range(1, rounds + 1)
        for framework in ("pith-train", "hemax")
    }
    keys = {(row["task"], row["round"], row["framework"]) for row in records}
    if keys != expected or len(keys) != len(records):
        raise ValueError("mismatched task, round or framework in paired attempts")
    if any(row["status"] != "finished" for row in records):
        return None
    summary = summarize(records)
    results = {}
    for metric in METRICS:
        changes = {}
        for task, arms in summary.items():
            baseline = arms["pith-train"]["median"][metric]
            candidate = arms["hemax"]["median"][metric]
            if baseline <= 0:
                raise ValueError(f"invalid {metric} baseline")
            changes[task] = 100 * (1 - candidate / baseline)
        results[metric] = dict(
            by_task=changes, median_reduction_percent=median(changes.values())
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ate", type=Path, required=True, help="local mlc-ai/ate-bench checkout"
    )
    parser.add_argument(
        "--pith", type=Path, required=True, help="local mlc-ai/pith-train checkout"
    )
    parser.add_argument("--hemax-rev", required=True)
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="new private run directory outside any repository",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--task", choices=TASKS, action="append")
    args = parser.parse_args()
    tasks = args.task or list(TASKS)
    if min(args.rounds, args.workers, args.timeout) < 1 or len(tasks) != len(
        set(tasks)
    ):
        parser.error("use positive rounds, workers and timeout and distinct tasks")
    hemax = Path(__file__).resolve().parents[2]
    revision = (
        git(
            hemax,
            "rev-parse",
            "--verify",
            "--end-of-options",
            args.hemax_rev + "^{commit}",
        )
        .decode()
        .strip()
    )
    check_hemax_revision(hemax, revision)
    git(args.pith, "cat-file", "-e", PITH + "^{commit}")
    prompts = {
        q: git(
            args.ate,
            "show",
            f"{ATE}:challenges/question-and-answer/{TASKS[q]}/instruction.md",
        ).decode()
        for q in tasks
    }
    root = args.root.resolve()
    if any((folder / ".git").exists() for folder in (root, *root.parents)):
        parser.error("choose a directory outside version control")
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        parser.error("use a private directory (mode 700)")
    lock = (root / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = dict(
        ate=ATE,
        citation_protocol=CITATION_PROTOCOL,
        pith=PITH,
        hemax=revision,
        model=MODEL,
        effort=EFFORT,
        cli=subprocess.check_output(["codex", "--version"], text=True).strip(),
        tasks=tasks,
        rounds=args.rounds,
        timeout=args.timeout,
        workers=args.workers,
    )
    config = root / "manifest.json"
    if config.exists():
        if json.loads(config.read_text()) != manifest:
            parser.error("run parameters changed; choose a new root")
    elif any(file.name != ".lock" for file in root.iterdir()):
        parser.error("nonempty new run directory")
    else:
        write_json(config, manifest)

    def pair(part):
        task, repeat = part
        order = [("pith-train", args.pith, PITH), ("hemax", hemax, revision)]
        if (tasks.index(task) + repeat - 1) % 2:
            order.reverse()
        rows = []
        for index, (name, repo, rev) in enumerate(order):
            folder = root / task / str(repeat) / name
            stats = attempt(folder, repo, rev, prompts[task], args.timeout)
            row = dict(
                task=task, round=repeat, order=index + 1, framework=name, **stats
            )
            print(json.dumps(row), flush=True)
            rows.append(row)
        return rows

    jobs = [(q, i) for i in range(1, args.rounds + 1) for q in tasks]
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        records = [
            item for pair_records in workers.map(pair, jobs) for item in pair_records
        ]
    report = dict(
        protocol=manifest,
        grading="human review pending",
        attempts=records,
        summary=summarize(records),
        effort=paired_effort(records, tasks, args.rounds),
    )
    write_json(root / "report.json", report)
    lock.close()


if __name__ == "__main__":
    main()
