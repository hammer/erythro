"""Compare two Hemax CPU builds on tiny DeepSeek and verify exact candidate restarts."""

import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

import numpy as np

from bench_linker import ROOT, slots
from check_pipeline import attempt, check_restart, read

sys.path.insert(0, str(ROOT / "tools"))
import diagnose  # noqa: E402

STEPS = 4
STAGES = 4
ATOL, RTOL = 2e-6, 2e-5


def training_state(args, binary, recipe, path, stages):
    """Retain all parameters and moments, plus deterministic per-step statistics."""
    result = attempt(
        args,
        stages,
        2 if stages else 1,
        recipe | {"checkpoint": str(path)},
        binary=binary,
    )
    if stages:
        state = read(path, stages)
        steps = result["steps"]
        held = steps[-1]["held"]
        loss, norm = "loss", "grad_norm"
    else:
        state = slots(path)
        (run,) = result["runs"]
        steps = run["steps"]
        held = run["loss"]
        loss, norm = "train_loss", "gradient_norm"
    indices = [s["step"] for s in steps]
    if indices != list(range(1, STEPS + 1)) or state["step"].item() != STEPS:
        raise ValueError(f"{binary} did not complete {STEPS} updates")
    traces = {
        "train_loss": np.array([s[loss] for s in steps]),
        "gradient_norm": np.array([s[norm] for s in steps]),
        "held_loss": np.array([held], dtype=float),
    }
    for key, values in traces.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{binary} reported nonfinite {key}")
    return {"metrics/" + key: v for key, v in traces.items()} | {
        "state/" + key: v for key, v in state.items()
    }


def state_difference(rows, baseline, atol=0.0, rtol=0.0):
    """Report the first differing value without broadcasting shape mismatches."""
    if rows.keys() != baseline.keys():
        return dict(
            missing=sorted(baseline.keys() - rows.keys()),
            extra=sorted(rows.keys() - baseline.keys()),
        )
    for key, expected in baseline.items():
        actual = rows[key]
        if actual.shape != expected.shape:
            return dict(
                tensor=key, source="shape", actual=actual.shape, expected=expected.shape
            )
        a, b = actual.astype(np.float64), expected.astype(np.float64)
        # Match math.isclose in diagnose.compare, even for near-zero values.
        differs = np.abs(a - b) > np.maximum(
            atol, rtol * np.maximum(np.abs(a), np.abs(b))
        )
        if differs.any():
            index = tuple(
                int(i) for i in np.unravel_index(differs.argmax(), differs.shape)
            )
            return dict(
                tensor=key,
                index=index,
                actual=float(a[index]),
                expected=float(b[index]),
            )
    return None


def compare(args, work, precision, length, mode):
    recipe = json.loads((ROOT / "examples/recipes/deepseek-tiny.json").read_text())
    cfg = recipe["training"]
    cfg["compute"] = precision
    cfg["model"]["length"] = length
    recipe["trial"].update(seeds=[args.seed], data_seed=args.seed + 3)
    report = {}
    if mode == "sample":
        reference = diagnose.sample(args.baseline, args.pjrt_dir, recipe)
        if error := diagnose.compare(reference, reference):
            raise ValueError(f"invalid baseline observation {error}")
        rows = diagnose.sample(args.candidate, args.pjrt_dir, recipe)
        difference = diagnose.compare
    else:
        cfg.update(microbatches=4)
        cfg["model"].update(layers=STAGES, batch=4)
        files = [work / f"{name}.npy" for name in ("train", "held")]
        recipe["trial"].update(steps=STEPS, files=list(map(str, files)))
        rng = np.random.default_rng(args.seed)
        count = cfg["model"]["batch"] * length * STEPS + 1
        for path in files:
            np.save(
                path,
                rng.integers(0, cfg["model"]["vocab"], size=count, dtype=np.uint32),
            )
        stages = STAGES if mode == "pipeline" else 0
        reference = training_state(
            args, args.baseline, recipe, work / "reference", stages
        )
        candidate = work / "candidate"
        rows = training_state(args, args.candidate, recipe, candidate, stages)
        report["restart"] = check_restart(
            args, stages, recipe, candidate, binary=args.candidate
        )
        difference = state_difference
    return dict(
        observations=len(rows),
        exact_difference=difference(rows, reference),
        tolerance_difference=difference(rows, reference, atol=ATOL, rtol=RTOL),
        **report,
    )


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def run(args):
    if args.baseline.samefile(args.candidate):
        raise ValueError("use distinct baseline and candidate files")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.pop("HEMAX_PJRT_CACHE_DIR", None)
    paths = {"baseline": args.baseline, "candidate": args.candidate}
    digests = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in paths.items()
    }
    emit(
        sha256=digests,
        seed=args.seed,
        atol=ATOL,
        rtol=RTOL,
        require_exact=args.require_exact,
    )
    exact, tolerant = [], []
    matrix = product(("sample", "train", "pipeline"), ("fp32", "bf16"), (8, 7))
    for mode, precision, length in matrix:
        tag = f"{mode}/{precision}/length-{length}"
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as scratch:
            try:
                result = compare(args, Path(scratch), precision, length, mode)
            except (
                OSError,
                AssertionError,
                ValueError,
                TypeError,
                LookupError,
                RuntimeError,
                struct.error,
            ) as exc:
                raise ValueError(f"{tag} failed ({type(exc).__name__}) {exc}") from exc
        emit(tag=tag, seconds=round(time.monotonic() - start, 4), **result)
        if result["exact_difference"] is not None:
            exact.append(tag)
        if result["tolerance_difference"] is not None:
            tolerant.append(tag)
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[name]:
            raise ValueError(f"{name} executable changed during comparison")
    emit(exact_failures=exact, tolerance_failures=tolerant)
    return int(bool(exact if args.require_exact else tolerant))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pjrt_dir", type=Path, help="CPU PJRT directory")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--require-exact", action="store_true", help="fail on any numerical difference"
    )
    parser.set_defaults(cuda=False)
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**64 - 4:
        parser.error("seed and seed + 3 must be unsigned 64-bit integers")
    try:
        sys.exit(run(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
