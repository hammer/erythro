"""Prepare, verify and compare trusted local architecture edits."""

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INTEGRATION = HERE.parent.relative_to(ROOT)
SHAPE = (2, 3, 8)
CASE_COUNT = 25
TASKS = {
    "blend": "Set g = sigmoid(y). Return g*x + (1-g)*y.",
    "center": "Return (x - mean(x))*y.",
    "residual": "Return x - y*sum(x*y)/(sum(y*y)+1e-4).",
    "rms": "Return y*x/sqrt(mean(x*x)+1e-4).",
    "softmix": "Set p = softmax(x). Return y + p*sum(p*y).",
    "rotary": "Split x into halves a and b on the channel axis. Return concat(-b, a)*sin(y) + x*cos(y).",
    "attention": "For each batch compute softmax((x @ y.T)/sqrt(8)) @ y. Transpose only the last two axes.",
    "causal": "For each token return x + sigmoid(y)*previous(x) with a zero previous value at time zero.",
}
BLOOD = """namespace hemax

priv fn edit(x: Tensor, y: Tensor) -> Tensor needs { Trace } {
    x.add(y)
}
"""
JAX = """import jax
import jax.numpy as jnp


def edit(x, y):
    return x + y
"""


def reference(task, x, y):
    """Evaluate in float64 including any leading axes of finite differences."""

    def softmax(a):
        exps = np.exp(a - a.max(-1, keepdims=True))
        return exps / exps.sum(-1, keepdims=True)

    if task == "blend":
        return y + (x - y) / (1 + np.exp(-y))
    if task == "center":
        return (x - x.mean(-1, keepdims=True)) * y
    if task == "residual":
        return x - y * (x * y).sum(-1, keepdims=True) / (
            (y * y).sum(-1, keepdims=True) + 1e-4
        )
    if task == "rms":
        return y * x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-4)
    if task == "softmix":
        p = softmax(x)
        return y + p * (p * y).sum(-1, keepdims=True)
    if task == "rotary":
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((-b, a), axis=-1) * np.sin(y) + x * np.cos(y)
    if task == "attention":
        return softmax((x @ y.swapaxes(-1, -2)) / math.sqrt(8)) @ y
    if task == "causal":
        previous = np.roll(x, 1, axis=-2)
        previous[..., 0, :] = 0
        return x + previous / (1 + np.exp(-y))
    raise ValueError(task)


def expected(task, inputs):
    """Differentiate the scalar product against a random cotangent by coordinate."""
    x, y, cot = inputs.astype(np.float64)
    h = 1e-6
    delta = h * np.eye(x.size).reshape(-1, *x.shape)

    def vjp(pos, neg):
        return ((pos - neg) * cot).reshape(x.size, -1).sum(1).reshape(x.shape) / (2 * h)

    return (
        reference(task, x, y),
        vjp(reference(task, x + delta, y), reference(task, x - delta, y)),
        vjp(reference(task, x, y + delta), reference(task, x, y - delta)),
    )


def fixture(path, task, seed, count):
    inputs = (
        np.random.default_rng(seed)
        .standard_normal((count, 3, *SHAPE))
        .astype(np.float32)
    )
    if count >= 4:
        inputs[1, 0] = 0
        inputs[2, 1] = 0
        inputs[3, 0] = inputs[3, 1]
    out, dx, dy = zip(*(expected(task, case) for case in inputs), strict=True)
    np.savez(path, inputs=inputs, out=out, dx=dx, dy=dy)


def harness_hash(folder, edit):
    """Detect accidental edits to the compiler, runner or verification script."""
    digest = hashlib.sha256()
    for path in sorted([*folder.rglob("*.py"), *folder.rglob("*.blood"), *folder.rglob("*.c")]):
        if path != folder / edit:
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare(folder, engine, task):
    """Give the agent a fresh workspace and one public example."""
    folder.mkdir()
    if engine == "blood":
        subprocess.run(["git", "init", "-q"], cwd=folder, check=True)
        shutil.copyfile(ROOT / "workspace.blood", folder / "workspace.blood")
        for package in ["core", "ptx", "cuda", "pjrt", "model", "tokenizer", "corpus", "train"]:
            (folder / package).mkdir(parents=True, exist_ok=True)
            for pattern in ("*.blood", "*.c"):
                for path in (ROOT / package).glob(pattern):
                    shutil.copyfile(path, folder / path.relative_to(ROOT))
        (folder / "cli").mkdir()
        shutil.copyfile(ROOT / "cli/package.blood", folder / "cli/package.blood")
        (folder / INTEGRATION).mkdir(parents=True)
        for name in ("host.py", "artifact.py"):
            shutil.copyfile(ROOT / INTEGRATION / name, folder / INTEGRATION / name)
        shutil.copyfile(ROOT / "AGENTS.md", folder / "AGENTS.md")
        shutil.copyfile(HERE / "blood.in", folder / "cli/main.blood")
        edit = "cli/edit.blood"
        (folder / edit).write_text(BLOOD)
    else:
        edit = "edit.py"
        (folder / edit).write_text(JAX)
    shutil.copyfile(HERE / f"run_{engine}.in", folder / "runner.py")
    shutil.copyfile(HERE / "smoke.in", folder / "smoke.py")
    fixture(folder / "example.npz", task, seed=0, count=1)
    (folder / "TASK.md").write_text(
        f"Edit only the function body in `{edit}`. Both inputs are FP32 tensors with "
        "shape [2, 3, 8] for batch, time and channel. Keep the same shape and dtype. "
        "All reductions and softmax use the last axis with dimensions preserved. "
        "The harness differentiates through both inputs.\n\n"
        f"{TASKS[task]}\n\nRun `JAX_PLATFORMS=cpu python smoke.py` here to check one example.\n"
    )
    meta = dict(
        task=task,
        engine=engine,
        edit=edit,
        harness=harness_hash(folder, edit),
        start=time.time(),
    )
    (folder / "trial.json").write_text(json.dumps(meta))


def workspace(folder):
    meta = json.loads((folder / "trial.json").read_text())
    if harness_hash(folder, meta["edit"]) != meta["harness"]:
        raise ValueError(f"verification harness in {folder} changed")
    return meta


def attempts(folder):
    path = folder / "checks.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def submission_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def verify(folder, task, seed, timeout):
    """Require completion of the numerical checks and bound the compiler's lifetime."""
    with tempfile.TemporaryDirectory() as tmp:
        cases = Path(tmp) / "heldout.npz"
        done = Path(tmp) / "completed"
        fixture(cases, task, seed, count=CASE_COUNT)
        with subprocess.Popen(
            [sys.executable, "smoke.py", str(cases), str(done)],
            cwd=folder,
            env=dict(
                os.environ,
                JAX_PLATFORMS="cpu",
                JAX_NUM_CPU_DEVICES="1",
                JAX_ENABLE_COMPILATION_CACHE="false",
            ),
            stdout=sys.stderr,
            start_new_session=True,
        ) as worker:
            try:
                status = worker.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(worker.pid, signal.SIGKILL)
                print(f"verification exceeded {timeout} seconds", file=sys.stderr)
                return 124
        if status == 0 and (not done.is_file() or done.read_text() != str(CASE_COUNT)):
            print("checker exited without completing all cases", file=sys.stderr)
            return 1
        return status


def check(folder, seed, timeout=120):
    """Record failures as well as the wall time through a successful check."""
    meta = workspace(folder)
    previous = attempts(folder)
    if previous and (previous[-1]["passed"] or previous[-1]["seed"] != seed):
        raise ValueError("use a fresh trial after success or when changing seed")
    start = time.perf_counter()
    digest = submission_hash(folder / meta["edit"])
    if digest is None:
        print(f"missing submission {meta['edit']}", file=sys.stderr)
        status = 1
    else:
        status = verify(folder, meta["task"], seed, timeout)
    entry = dict(
        seed=seed,
        passed=status == 0,
        status=status,
        verification=time.perf_counter() - start,
        elapsed=time.time() - meta["start"],
        sha256=digest,
    )
    with (folder / "checks.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    print(json.dumps(entry))
    return status


def trial(folder):
    meta = workspace(folder)
    history = attempts(folder)
    if not history:
        raise ValueError(f"{folder} has no checked submission")
    last = history[-1]
    if submission_hash(folder / meta["edit"]) != last["sha256"]:
        raise ValueError(f"{folder} changed after its last check")
    usage_file = folder / "usage.json"
    usage = json.loads(usage_file.read_text()) if usage_file.exists() else {}
    return dict(
        task=meta["task"],
        engine=meta["engine"],
        seed=last["seed"],
        passed=last["passed"],
        elapsed=last["elapsed"],
        verification=sum(t["verification"] for t in history),
        failures=sum(not t["passed"] for t in history),
        usage=usage,
    )


def summary(rows):
    """Charge every failed check and unsuccessful trial to surviving experiments."""
    total = dict(
        trials=len(rows),
        passed=sum(r["passed"] for r in rows),
        first_passes=sum(r["failures"] == 0 for r in rows),
        failed_checks=sum(r["failures"] for r in rows),
        elapsed=sum(r["elapsed"] for r in rows),
        verification=sum(r["verification"] for r in rows),
    )
    for metric in (
        "input_tokens",
        "cached_tokens",
        "output_tokens",
        "tool_calls",
        "gpu_hours",
        "usd",
    ):
        values = [r["usage"].get(metric) for r in rows]
        for value in values:
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"invalid {metric}")
        total[metric] = None if None in values else sum(values)
    for metric in ("elapsed", "usd"):
        total[metric + "_per_pass"] = (
            total[metric] / total["passed"]
            if total["passed"] and total[metric] is not None
            else None
        )
    return total


def report(folders):
    """Compare each engine on the same set of task and seed pairs."""
    groups = {"blood": {}, "jax": {}}
    for folder in folders:
        row = trial(folder)
        key = (row["task"], row["seed"])
        group = groups[row["engine"]]
        if key in group:
            raise ValueError(f"duplicate task and seed {key}")
        group[key] = row
    if groups["blood"].keys() != groups["jax"].keys():
        raise ValueError("pair Blood and JAX on the same tasks and seeds")
    summaries = {k: summary(list(v.values())) for k, v in groups.items()}
    summaries["pairs"] = [
        dict(
            task=task,
            seed=seed,
            blood=rows["passed"],
            jax=groups["jax"][task, seed]["passed"],
        )
        for (task, seed), rows in groups["blood"].items()
    ]
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    create = commands.add_parser("prepare")
    create.add_argument("engine", choices=("blood", "jax"))
    create.add_argument("directory", type=Path)
    create.add_argument("--task", choices=TASKS, default="blend")
    verify = commands.add_parser("check")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--seed", type=int, default=17)
    verify.add_argument(
        "--timeout", type=int, default=120, help="verification timeout in seconds"
    )
    compare = commands.add_parser("report")
    compare.add_argument("directories", type=Path, nargs="+")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.directory, args.engine, args.task)
    elif args.command == "check":
        if args.seed < 1:
            p.error("choose a positive seed distinct from the example")
        if args.timeout < 1:
            p.error("timeout must be positive")
        return check(args.directory, args.seed, args.timeout)
    else:
        print(json.dumps(report(args.directories), indent=2))


if __name__ == "__main__":
    sys.exit(main())
