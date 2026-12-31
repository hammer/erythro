"""Compare one instrumented Hemax CPU update with a known-good binary or recording."""

import argparse
from array import array
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def sample(run, plugin, recipe):
    if recipe.get("checkpoint"):
        raise ValueError("omit checkpoint, the diagnostic supplies a scratch path")
    with tempfile.TemporaryDirectory() as work:
        spec = recipe | {"checkpoint": str(Path(work).resolve() / "scratch")}
        process = subprocess.run(
            [run, "sample", plugin, json.dumps(spec)], capture_output=True
        )
    if process.returncode:
        raise ValueError(
            process.stderr.decode().strip() or f"exit {process.returncode}"
        )
    return json.loads(process.stdout)


def values(row):
    shape = row["shape"]
    if math.prod(shape) != len(row["bits"]):
        raise ValueError(f"wrong buffer length for {row['name']}")
    data = array("I", row["bits"])
    return memoryview(data).cast("B").cast({"f32": "f", "i32": "i"}[row["dtype"]])


def index(shape, offset):
    result = []
    for dim in reversed(shape):
        offset, coordinate = divmod(offset, dim)
        result.append(coordinate)
    return result[::-1]


def difference(row, expected, source, atol=0.0, rtol=0.0):
    """Return the first row-major disagreement, rejecting nonfinite observations."""
    observed = values(row)
    for i, (x, y) in enumerate(zip(observed, expected, strict=True)):
        if math.isfinite(x) and math.isclose(x, y, rel_tol=rtol, abs_tol=atol):
            continue
        return {
            "tensor": row["name"],
            "shape": row["shape"],
            "index": index(row["shape"], i),
            "actual": x if math.isfinite(x) else str(x),
            "expected": y if math.isfinite(y) else str(y),
            "source": source,
        }
    return None


def invariant(row, seen):
    """Independent CPU checks even if the candidate and reference share a bug."""
    name = row["name"]
    if name in {"labels", "causal_mask", "target_weights"}:
        batch, stride = seen["tokens"]["shape"]
        _, length = seen["segments"]["shape"]
        tokens = values(seen["tokens"])
        segments = values(seen["segments"])
        if name == "labels":
            expected = (
                tokens[b * stride + (i + 1) % stride]
                for b in range(batch)
                for i in range(length)
            )
        elif name == "causal_mask":
            expected = (
                int(j <= i and segments[b * length + i] == segments[b * length + j])
                for b in range(batch)
                for i in range(length)
                for j in range(length)
            )
        else:
            expected = (
                float(i + 1 < stride) for _ in range(batch) for i in range(length)
            )
        return difference(row, expected, "next-token objective")
    if name.startswith("restored/"):
        prior = seen[name.removeprefix("restored/")]
        if prior["bits"] != row["bits"]:
            diff = difference(row, values(prior), "checkpoint round trip")
            return diff or {"tensor": name, "source": "checkpoint bit pattern"}
    return None


def compare(rows, baseline, atol=0.0, rtol=0.0):
    """Walk native observation order, from inputs and masks through restored state."""
    seen = {}
    for i, row in enumerate(rows):
        name = row["name"]
        if name in seen:
            raise ValueError(f"duplicate observation {name}")
        if i >= len(baseline):
            return {"tensor": name, "source": "unexpected observation"}
        expected = baseline[i]
        for key in ("name", "shape", "dtype"):
            if row[key] != expected[key]:
                return {
                    "tensor": name,
                    "source": key,
                    "expected": expected[key],
                    "actual": row[key],
                }
        diff = invariant(row, seen)
        if diff:
            return diff
        tol = (atol, rtol) if row["dtype"] == "f32" else (0, 0)
        diff = difference(row, values(expected), "reference", *tol)
        if diff:
            return diff
        seen[name] = row
    if len(rows) < len(baseline):
        return {"tensor": baseline[len(rows)]["name"], "source": "missing observation"}
    required = {
        "tokens",
        "segments",
        "labels",
        "causal_mask",
        "target_weights",
        "loss",
        "logits",
        "step",
        "grad/model.embed_tokens.weight",
    }
    required.update(
        f"restored/{key}"
        for key in seen
        if key.endswith(".weight") and not key.startswith(("grad/", "restored/"))
    )
    required.add("restored/step")
    if missing := required - seen.keys():
        raise ValueError(f"missing observations {sorted(missing)}")
    return None


def diagnose(args):
    recipe = json.loads(args.recipe.read_text())
    start = time.monotonic()
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if recipe != reference["recipe"]:
            raise ValueError("recording uses another recipe")
        baseline = reference["observations"]
    elif args.baseline:
        baseline = sample(args.baseline, args.plugin, recipe)
    rows = sample(args.candidate, args.plugin, recipe)
    if args.record:
        baseline = rows
    diff = compare(rows, baseline, args.atol, args.rtol)
    if args.record and not diff:
        with args.record.open("x") as stream:
            json.dump({"recipe": recipe, "observations": rows}, stream)
    return {
        "tensors": len(rows),
        "gradients": sum(r["name"].startswith("grad/") for r in rows),
        "first_difference": diff,
        "seconds": round(time.monotonic() - start, 4),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path, help="CPU PJRT directory")
    parser.add_argument(
        "--recipe", type=Path, default=ROOT / "examples/recipes/deepseek-tiny.json"
    )
    parser.add_argument("--candidate", type=Path, default=ROOT / "hemax")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--record",
        type=Path,
        help="save observations from a trusted build to a new file",
    )
    mode.add_argument(
        "--reference", type=Path, help="compare to a previously recorded file"
    )
    mode.add_argument(
        "--baseline", type=Path, help="compare to a trusted Hemax executable"
    )
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--rtol", type=float, default=0.0)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("tolerances must be finite and nonnegative")
    try:
        report = diagnose(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(json.dumps(report, allow_nan=False))
    sys.exit(int(report["first_difference"] is not None))
