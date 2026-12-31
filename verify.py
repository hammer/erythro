"""Validate a dense edit in stages and emit one JSON record per completed stage."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
STAGES = ("check", "properties", "graph", "cpu", "gpu", "sweep", "belay")


def stage(name, command, *, cpu=True, show=False):
    """Stop on the first error. Include process startup and synchronization time."""
    start = perf_counter()
    env = os.environ.copy()
    if cpu:
        env["JAX_PLATFORMS"] = "cpu"
        env["JAX_NUM_CPU_DEVICES"] = "1"
    record = dict(stage=name)
    try:
        process = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True
        )
        record["passed"] = process.returncode == 0
        if not record["passed"]:
            record["status"] = process.returncode
            record["diagnostic"] = (process.stdout + process.stderr).strip()[-2000:]
        elif show:
            record["result"] = json.loads(process.stdout)
        elif name == "belay":
            record["validation"] = {
                row["impl"]: row["validation"]
                for line in process.stdout.splitlines()
                if line.startswith("{") and "validation" in (row := json.loads(line))
            }
            if set(record["validation"]) != {"jax", "erythro"}:
                raise ValueError("expected both Grug and Erythro validation scores")
    except (OSError, ValueError) as error:
        record.update(passed=False, diagnostic=str(error))
    record["seconds"] = perf_counter() - start
    print(json.dumps(record, allow_nan=False), flush=True)
    if not record["passed"]:
        sys.exit(1)
    return record.get("result")


def release_command(data):
    """Run the existing pinned vanilla-d512 comparison on prebuilt caches."""
    command = [
        PYTHON,
        "belay.py",
        "--steps",
        "720",
        "--batch",
        "128",
        "--length",
        "4096",
        "--attention",
        "gpu_fa4_cute",
        "--link-attention",
        "--link-loss",
        "--link-embedding",
        "--train-cache",
        data["train_cache"],
        "--require-paloma",
    ]
    for tag, path in data["eval_cache"].items():
        command.extend(["--eval-cache", f"{tag}={path}"])
    return command


def reject(reason):
    print(json.dumps(dict(stage="comparison", passed=False, diagnostic=reason)))
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=STAGES, default="cpu")
    parser.add_argument("--config", type=json.loads, help="standalone candidate JSON")
    parser.add_argument(
        "--control", type=json.loads, help="standalone baseline JSON for sweep"
    )
    parser.add_argument(
        "--release-caches", type=Path, help="JSON cache paths for the paired Belay run"
    )
    args = parser.parse_args()
    through = args.through
    if through == "belay":
        if (
            args.config is not None
            or args.control is not None
            or not args.release_caches
        ):
            parser.error(
                "belay is the pinned vanilla run only. Supply --release-caches and no overrides"
            )
        caches = json.loads(args.release_caches.read_text())
        if not caches.get("train_cache") or len(caches.get("eval_cache", {})) != 16:
            parser.error(
                "provide train_cache and an eval_cache mapping of all 16 Paloma tags"
            )
    elif args.release_caches:
        parser.error("--release-caches requires --through belay")
    if through == "sweep" and (args.control is None or args.config is None):
        parser.error("sweep needs both --control and --config")
    if through != "sweep" and args.control is not None:
        parser.error("--control requires --through sweep")
    recipe = args.config if args.config is not None else {"compute": "fp32"}
    spec = json.dumps(recipe)
    stage("check", ["blood", "check"])
    if through == "check":
        return
    stage("properties", ["blood", "test"])
    if through == "properties":
        return
    stage("build", ["blood", "build", "--release"])
    candidate = stage("graph", [PYTHON, "query.py", "--config", spec], show=True)
    if through == "graph":
        return
    if through == "sweep":
        control_spec = json.dumps(args.control)
        control = stage(
            "control_graph", [PYTHON, "query.py", "--config", control_spec], show=True
        )
        for key in ("batch", "length", "vocab"):
            if candidate["model"][key] != control["model"][key]:
                reject(f"candidate and control must match on {key}")
        if candidate["compute"] != control["compute"]:
            reject("candidate and control must match on compute")
        if candidate["graph_id"] == control["graph_id"]:
            reject("control and candidate emit identical training graphs")

    stage(
        "numerics",
        [
            PYTHON,
            "-m",
            "unittest",
            "test_properties",
            "test_runtime.RuntimeTests.test_cosine_and_decay_mask",
            "test_standalone.StandaloneTests.test_heldout_score_uses_plain_cross_entropy",
        ],
    )
    trial = [PYTHON, "standalone.py", "--config", spec]
    if through == "sweep":
        seeds = ["--seed", "31", "--seed", "17", "--seed", "37"]
        baseline = stage(
            "control",
            [PYTHON, "standalone.py", "--config", control_spec, *seeds],
            show=True,
        )
        edited = stage("candidate", [*trial, *seeds], show=True)
        if any(baseline[k] != edited[k] for k in ("train_hash", "validation_hash")):
            reject("sweep data differ")
        print(
            json.dumps(
                dict(
                    stage="comparison",
                    passed=True,
                    loss_change=edited["loss"] - baseline["loss"],
                    paired_changes=[
                        e["loss"] - b["loss"]
                        for b, e in zip(
                            baseline["trials"], edited["trials"], strict=True
                        )
                    ],
                )
            )
        )
        return
    stage("cpu", trial, show=True)
    if through == "cpu":
        return
    stage("gpu", [*trial, "--backend", "gpu"], cpu=False, show=True)
    if through == "belay":
        stage("belay", release_command(caches), cpu=False)


if __name__ == "__main__":
    main()
