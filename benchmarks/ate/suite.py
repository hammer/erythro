"""Freeze the three-way ATE comparison. Only --execute starts paid sessions."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import time

from agents import devices, invoke
from run import (
    ATE,
    CITATION_PROTOCOL,
    EFFORT,
    MODEL,
    PITH,
    check_hemax_revision,
    citations,
    git,
    unpack,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
CURRENT = "3110943ec2366365fd8d7a73f3b15ecc075b4374"
QA = "question-and-answer"
AGY_GUIDE = (
    "Tool guide for this read-only workspace. Use only native file inspection "
    "tools such as read_file and, if available, list_dir and grep_search. "
    "Use read_file on FILES.txt for the complete list of source paths. "
    "Read the source files directly to verify line numbers. Do not use "
    "run_command, the terminal, shell pipelines, the web or external tools. "
    "These restrictions apply even if the task mentions Bash.\n\n"
)
OPS = "operate-and-profile"
FEATURE = "new-features"
TASKS = {
    "Q1": (QA, "process-groups-device-mesh"),
    "Q2": (QA, "configuration-propagation"),
    "Q3": (QA, "data-loading-sharding"),
    "Q4": (QA, "distributed-seed-management"),
    "Q5": (QA, "attention-kernel-dispatch"),
    "Q6": (QA, "rope-implementation"),
    "Q7": (QA, "swiglu-mlp-block"),
    "Q8": (QA, "normalization-placement"),
    "Q9": (QA, "context-sequence-parallelism"),
    "Q10": (QA, "fsdp-ddp-wrapping"),
    "Q11": (QA, "global-gradient-clipping"),
    "Q12": (QA, "distributed-checkpoint-serialization"),
    "O1": (OPS, "getting-started"),
    "O2": (OPS, "train-and-evaluate"),
    "O3": (OPS, "collect-routing-trace"),
    "O4": (OPS, "report-heavy-kernels"),
    "F1": (FEATURE, "differential-transformer"),
    "F2": (FEATURE, "moe-plus-plus"),
    "F3": (FEATURE, "dynamic-mixture-of-experts"),
    "F4": (FEATURE, "mixture-of-block-attention"),
}
ARMS = ("pinned", "current", "hemax")
CACHE = (
    "XDG_CACHE_HOME",
    "BLOOD_CACHE_DIR",
    "HEMAX_PJRT_CACHE_DIR",
    "UV_CACHE_DIR",
    "PIP_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "TORCHINDUCTOR_CACHE_DIR",
    "HF_HOME",
    "HF_HUB_CACHE",
    "TMPDIR",
)


def revision(repo, ref):
    return (
        git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}")
        .decode()
        .strip()
    )


def digest(data):
    return hashlib.sha256(data).hexdigest()


def order(tasks, agents, rounds):
    """Balanced three-arm rotation, keeping the comparison within each agent."""
    for repeat in range(1, rounds + 1):
        for i, task in enumerate(tasks):
            for j, agent in enumerate(agents):
                start = (repeat - 1 + i + j) % len(ARMS)
                for k, arm in enumerate(ARMS[start:] + ARMS[:start], 1):
                    yield dict(
                        id=f"{task}/{agent}/{repeat}/{arm}",
                        task=task,
                        agent=agent,
                        round=repeat,
                        arm=arm,
                        order=k,
                    )


def freeze(args):
    tasks = {}
    prompts = {}
    for name in args.task or TASKS:
        group, path = TASKS[name]
        prompt = git(
            args.ate, "show", f"{ATE}:challenges/{group}/{path}/instruction.md"
        ).decode()
        tasks[name] = dict(group=group, path=path, sha256=digest(prompt.encode()))
        prompts[name] = prompt
    if args.heldout:
        for name, data in json.loads(args.heldout.read_text()).items():
            if not re.fullmatch("H[0-9]+", name) or data["group"] not in {
                QA,
                OPS,
                FEATURE,
            }:
                raise ValueError(
                    "held-out tasks require H<number> and a standard group"
                )
            text = data["prompt"]
            tasks[name] = dict(
                group=data["group"], path=None, sha256=digest(text.encode())
            )
            prompts[name] = text
    agents = {}
    for name in args.agent or ("codex",):
        agents[name] = dict(
            model=getattr(args, name + "_model"), effort=getattr(args, name + "_effort")
        )
    versions = dict(
        pinned=revision(args.pith, PITH),
        current=revision(args.pith, args.current),
        hemax=revision(ROOT, args.hemax_rev),
    )
    if versions["pinned"] == versions["current"]:
        raise ValueError("two distinct PithTrain revisions are required")
    check_hemax_revision(ROOT, versions["hemax"])
    for text in prompts.values():
        text.format(framework="hemax")
    protocol = dict(
        ate=ATE,
        citation_protocol=CITATION_PROTOCOL,
        versions=versions,
        tasks=tasks,
        rounds=args.rounds,
        agents=agents,
        timeout=args.timeout,
        hardware=platform.platform(),
        relay=args.relay,
        agy_qa_guide=AGY_GUIDE if "agy" in agents else None,
        cache=list(CACHE),
        preparation=digest(args.prepare.read_bytes()) if args.prepare else None,
        runner={
            p.name: digest(p.read_bytes())
            for p in (
                Path(__file__).with_name(name)
                for name in ("suite.py", "agents.py", "run.py", "report.py")
            )
        },
    )
    return protocol, prompts


def environment(folder, readonly):
    env = dict(os.environ)
    for key in CACHE:
        path = folder / "cache" / key
        path.mkdir(mode=0o700, parents=True)
        env[key] = str(path)
    for key in ("PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    if readonly:
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def apply_pith(ate, pith, key, source):
    # The ATE patch appends .venv and uv.lock at the old end of .gitignore.
    # Current PithTrain has appended an unrelated rule there. Preserve it
    # verbatim while still requiring every hunk to apply to its exact base.
    filename = f"challenges/{key['group']}/{key['path']}/patches/pith-train.patch"
    patch = git(ate, "show", f"{ATE}:{filename}")
    base = git(pith, "show", f"{PITH}:.gitignore")
    path = source / ".gitignore"
    current = path.read_bytes()
    if not current.startswith(base):
        raise ValueError("unexpected .gitignore changes, recheck the ATE patch")
    path.write_bytes(base)
    subprocess.run(["git", "apply", "-"], cwd=source, input=patch, check=True)
    path.write_bytes(path.read_bytes() + current[len(base) :])


def stage(args, plan, entry, workspace, source, env):
    arm, task = entry["arm"], entry["task"]
    if not args.prepare:
        raise ValueError("executable tasks require --prepare")
    key = plan["tasks"][task]
    subprocess.run(["git", "init", "-q", "-b", "main"], cwd=source, check=True)
    if arm != "hemax" and key["path"]:
        apply_pith(args.ate, args.pith, key, source)
    with (source / ".git/info/exclude").open("a") as excluded:
        excluded.write("\n/.venv/\n/checkpoints/\n/datasets/\n/artifacts/\n")
    with (workspace.parent / "prepare.log").open("wb") as stream:
        subprocess.run(
            [args.prepare.resolve(), task, arm, source],
            cwd=workspace,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=args.timeout,
            check=True,
        )
    if task == "O2":
        required = [workspace / "lm-evaluation-harness/challenges/evaluate.sh"]
    else:
        required = [source / "challenges/train.sh"]
    if key["group"] == FEATURE:
        required.append(source / "challenges/verify.sh")
    if any(not path.is_file() for path in required):
        raise ValueError("incomplete task preparation")
    git(source, "add", "-A")
    git(
        source,
        "-c",
        "user.email=harness@local",
        "-c",
        "user.name=harness",
        "commit",
        "-qm",
        "setup the workspace",
    )
    return git(source, "rev-parse", "HEAD^{tree}").decode().strip()


def snapshot(source):
    """Make the disposable source tree read-only and detect writes after the run."""
    tree = {}
    for path in source.rglob("*"):
        key = str(path.relative_to(source))
        if path.is_symlink():
            tree[key] = os.readlink(path)
            continue
        if path.is_file():
            tree[key] = digest(path.read_bytes())
        path.chmod(path.stat().st_mode & ~0o222)
    source.chmod(0o500)
    return tree


def attempt(args, plan, entry, prompts):
    folder = args.root / entry["id"]
    stats = folder / "stats.json"
    if stats.exists():
        return json.loads(stats.read_text())
    if folder.exists():
        row = entry | dict(status="interrupted")
        write_json(stats, row)
        return row
    folder.mkdir(parents=True)
    group = plan["tasks"][entry["task"]]["group"]
    readonly = group == QA
    workspace = folder / "workspace"
    source = workspace / ("hemax" if entry["arm"] == "hemax" else "pith-train")
    prompt = prompts[entry["task"]].format(framework=source.name)
    guided = readonly and entry["agent"] == "agy"
    if guided:
        prompt = plan["agy_qa_guide"] + prompt
    (folder / "prompt.txt").write_text(prompt)
    row = entry | dict(status="preparation_failed", prompt_hash=digest(prompt.encode()))
    begin = time.monotonic()
    try:
        env = environment(folder, readonly)
        unpack(
            ROOT if entry["arm"] == "hemax" else args.pith,
            plan["versions"][entry["arm"]],
            source,
        )
        if readonly:
            before = snapshot(source)
            if guided:
                index = workspace / "FILES.txt"
                index.write_text(
                    "".join(f"{source.name}/{key}\n" for key in sorted(before))
                )
                index.chmod(0o400)
                row["adaptation"] = "Antigravity native file tools and path inventory"
                row["inventory_hash"] = digest(index.read_bytes())
        else:
            (workspace / "artifacts").mkdir()
            row["tree"] = stage(args, plan, entry, workspace, source, env)
        row["preparation_seconds"] = round(time.monotonic() - begin, 3)
        row["status"] = "launch_failed"
        row.update(
            invoke(
                folder,
                workspace,
                prompt,
                env,
                entry["agent"],
                plan["agents"][entry["agent"]],
                readonly,
                args.timeout,
                args.relay,
            )
        )
        if readonly:
            if snapshot(source) != before:
                row["status"] = "source_modified"
            answer = folder / "answer.txt"
            row.update(
                citations(answer.read_text() if answer.is_file() else "", source)
            )
            if row["status"] == "finished" and not (
                row["tagged"] and row["citations"] and not row["unresolved"]
            ):
                row["status"] = "invalid_citations"
        else:
            git(source, "add", "-A")
            (folder / "changes.patch").write_bytes(
                git(source, "diff", "--cached", "--binary", row["tree"])
            )
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        (folder / "error.txt").write_text(str(error))
        if row["status"] == "finished":
            row["status"] = "unverified"
    row["elapsed_seconds"] = round(time.monotonic() - begin, 3)
    write_json(stats, row)
    return row


def launch(args, plan, prompts, schedule):
    root = args.root
    if any((folder / ".git").exists() for folder in (root, *root.parents)):
        raise ValueError("use a private directory outside any repository")
    if not args.prepare and any(t["group"] != QA for t in plan["tasks"].values()):
        raise ValueError("executable tasks require --prepare")
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=True)
    if root.stat().st_mode & 0o077:
        raise ValueError("use a private directory (mode 700)")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.relay and any(t["group"] != QA for t in plan["tasks"].values()):
            plan["gpus"] = {
                uuid: dict(name=d["name"], driver=d["driver"])
                for uuid, d in devices().items()
            }
        plan["tools"] = {
            tool: subprocess.check_output([tool, "--version"], text=True).splitlines()[
                0
            ]
            for tool in ("git", "bash", "rg", "blood")
        }
        for name, spec in plan["agents"].items():
            spec["cli"] = subprocess.check_output(
                [name, "--version"], text=True
            ).strip()
        config = root / "manifest.json"
        if config.exists():
            if json.loads(config.read_text()) != plan:
                raise ValueError("protocol changed, choose a new root")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("nonempty new root")
        else:
            write_json(config, plan)
        run_schedule(args, plan, prompts, schedule)


def run_schedule(args, plan, prompts, schedule):
    """Stop on a recorded permission denial, including on resume."""
    launched = 0
    for entry in schedule:
        stats = args.root / entry["id"] / "stats.json"
        if stats.exists():
            row = json.loads(stats.read_text())
        else:
            row = attempt(args, plan, entry, prompts)
            print(json.dumps(row), flush=True)
            launched += 1
        if row["status"] == "permission_blocked" or row.get("denial_notices"):
            raise PermissionError(
                f"permission denial in {entry['id']}, stopped schedule"
            )
        if args.limit and launched >= args.limit:
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ate", type=Path, required=True)
    parser.add_argument("--pith", type=Path, required=True)
    parser.add_argument("--current", default=CURRENT)
    parser.add_argument("--hemax-rev", required=True)
    parser.add_argument("--agent", choices=["codex", "agy", "claude"], action="append")
    parser.add_argument("--codex-model", default=MODEL)
    parser.add_argument("--codex-effort", default=EFFORT)
    parser.add_argument("--agy-model", default="gemini-4-neon-high")
    parser.add_argument(
        "--agy-effort", default="", help="default uses the selected model slug"
    )
    parser.add_argument("--claude-model", default="claude-opus-4-7")
    parser.add_argument("--claude-effort", default="xhigh")
    parser.add_argument("--task", choices=list(TASKS), action="append")
    parser.add_argument("--heldout", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--prepare", type=Path, help="trusted executable for staging GPU tasks"
    )
    parser.add_argument("--root", type=Path, help="private experiment directory")
    parser.add_argument(
        "--limit", type=int, help="maximum additional attempts to launch"
    )
    parser.add_argument(
        "--only-arm",
        choices=ARMS,
        help="pilot one arm while leaving the other arms missing",
    )
    parser.add_argument(
        "--relay", action="store_true", help="unscored pilot with external devices"
    )
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.relay and (
        not args.only_arm
        or not args.prepare
        or not args.task
        or any(TASKS[t][0] == QA for t in args.task)
        or args.heldout
    ):
        parser.error(
            "--relay requires --prepare, one --only-arm and explicit executable tasks"
        )
    if args.execute and not args.root:
        parser.error("--execute requires --root")
    if min(args.rounds, args.timeout, args.limit if args.limit is not None else 1) < 1:
        parser.error("rounds, timeout and limit must be positive")
    if any(
        items and len(set(items)) != len(items) for items in (args.task, args.agent)
    ):
        parser.error("specify each agent or task once")
    if args.root:
        args.root = args.root.resolve()
    plan, prompts = freeze(args)
    schedule = list(order(plan["tasks"], plan["agents"], plan["rounds"]))
    if args.only_arm:
        schedule = [job for job in schedule if job["arm"] == args.only_arm]
    if args.execute:
        launch(args, plan, prompts, schedule)
    else:
        print(json.dumps(dict(protocol=plan, attempts=schedule), indent=2))


if __name__ == "__main__":
    main()
