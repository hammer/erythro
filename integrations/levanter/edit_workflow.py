"""Measure a depth change and an optimizer source edit in a disposable checkout."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
EDIT_STEP = SCRIPTS.relative_to(ROOT) / "edit_step.py"


def change(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"expected a unique occurrence of {old} in {path.name}")
    path.write_text(text.replace(old, new))


def build(root):
    start = perf_counter()
    subprocess.run(
        ["blood", "build", "hemax.main", "--release", "-o", "hemax"],
        cwd=root,
        check=True,
        stdout=sys.stderr,
    )
    return perf_counter() - start


def trial(root, edit, iteration, engine, depth, rebuild):
    start = perf_counter()
    build_time = build(root) if rebuild else 0
    result = subprocess.run(
        [sys.executable, EDIT_STEP, engine, str(depth)],
        env=dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            JAX_NUM_CPU_DEVICES="1",
            JAX_ENABLE_COMPILATION_CACHE="false",
        ),
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    elapsed = perf_counter() - start
    loss = json.loads(result.stdout.splitlines()[-1])["loss"]
    print(
        json.dumps(
            dict(
                edit=edit,
                iteration=iteration,
                engine=engine,
                depth=depth,
                build=build_time,
                elapsed=elapsed,
                loss=loss,
            )
        ),
        flush=True,
    )
    return loss


def benchmark(root, repeats):
    shutil.copyfile(ROOT / "workspace.blood", root / "workspace.blood")
    for package in ["core", "ptx", "cuda", "pjrt", "model", "tokenizer", "corpus", "train", "cli"]:
        (root / package).mkdir(parents=True, exist_ok=True)
        for pattern in ("*.blood", "*.c"):
            for source in (ROOT / package).glob(pattern):
                shutil.copyfile(source, root / package / source.name)
    (root / EDIT_STEP.parent).mkdir(parents=True)
    for path in SCRIPTS.glob("*.py"):
        shutil.copyfile(path, root / path.relative_to(ROOT))
    build(root)
    beta = "0.9"
    for i in range(repeats):
        for edit in ["depth", "optimizer"]:
            if edit == "optimizer":
                new = "0.85" if i % 2 == 0 else "0.9"
                change(
                    root / "model/optimizer.blood",
                    f"b1: f64 = {beta}",
                    f"b1: f64 = {new}",
                )
                change(root / EDIT_STEP, f"beta1={beta})", f"beta1={new})")
                beta = new
            engines = ["jax", "hemax"] if i % 2 == 0 else ["hemax", "jax"]
            losses = [
                trial(
                    root,
                    edit,
                    i,
                    engine,
                    3 if i % 2 == 0 else 2,
                    edit == "optimizer" and engine == "hemax",
                )
                for engine in engines
            ]
            if not math.isclose(*losses, rel_tol=1e-6, abs_tol=1e-6):
                raise AssertionError((edit, losses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("provide a positive repeat count")
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "hemax"
        root.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        benchmark(root, args.repeats)
