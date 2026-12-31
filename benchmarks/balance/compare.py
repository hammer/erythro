"""Measure the same MoE assignment loss and gradient in two fresh processes per pair."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np

PIN = "23db1829a2e55596a5347a94e53a770721e79539"
SCATTER = "3110943ec2366365fd8d7a73f3b15ecc075b4374"
DIGESTS = {
    PIN: "a8bdc924d70e21ea0012a944f04a93aee0fe08971e6e8daf637360320e069f6a",
    SCATTER: "f739a8d741d618ab0151d93dc09d8fc176052e03034aee6889ab15291700beb0",
}
HERE = Path(__file__).resolve().parent


def prepare_pith(checkout, module, revision):
    """Read only the benchmark's pinned loss module and verify before importing."""
    source = (
        checkout.read_bytes()
        if checkout.is_file()
        else subprocess.check_output(
            [
                "git",
                "--no-replace-objects",
                "-C",
                checkout,
                "show",
                f"{revision}:pithtrain/modules/load_balance.py",
            ]
        )
    )
    if hashlib.sha256(source).hexdigest() != DIGESTS[revision]:
        raise ValueError("PithTrain loss module does not match the selected pin")
    module.write_bytes(source)


def example(args, seed, skewed):
    """Make fixed routes, along with a float64 closed-form loss and derivative."""
    t, e, k = args.tokens, args.experts, args.k
    logits = np.random.default_rng(seed).standard_normal((t, e), dtype=np.float32)
    if skewed:
        logits[:, :k] += 5
    ids = np.argpartition(-logits, k - 1, axis=1)[:, :k].astype("<i4")
    probabilities = np.exp(
        logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    )
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    x = logits if args.logits else probabilities.astype("<f4")
    scores = probabilities if args.logits else x.astype(np.float64)
    fraction = np.bincount(ids.ravel(), minlength=e) / (t * k)
    expected = e * (fraction @ scores.mean(axis=0))
    grad = np.broadcast_to(e * fraction / t, scores.shape)
    if args.logits:
        grad = scores * (grad - (scores * grad).sum(axis=1, keepdims=True))
    return x.tobytes() + ids.tobytes(), np.r_[expected, grad.ravel()]


def run(command, request, expected):
    output = Path(request["output"])
    output.unlink(missing_ok=True)
    start = perf_counter_ns()
    data = subprocess.check_output(command)
    elapsed = perf_counter_ns() - start
    record = json.loads(data)
    result = np.fromfile(output, dtype="<f4")
    if result.shape != expected.shape or not np.all(np.isfinite(result)):
        raise ValueError("invalid loss or gradient")
    np.testing.assert_allclose(result, expected, rtol=2e-5, atol=1e-8, equal_nan=False)
    return record | dict(
        process_ns=elapsed,
        median_us=statistics.median(record["samples_ns"]) / (1000 * request["calls"]),
        loss=float(result[0]),
        max_abs_grad_error=float(np.max(np.abs(result[1:] - expected[1:]))),
    )


def benchmark(args, tmp):
    module = tmp / "load_balance.py"
    revision = SCATTER if args.scatter else PIN
    prepare_pith(args.pith, module, revision)
    path = tmp / "request.json"
    request = {
        name: getattr(args, name)
        for name in ("tokens", "experts", "k", "logits", "warmup", "calls", "samples")
    }
    path.write_text(
        json.dumps(
            request | dict(input=str(tmp / "input.bin"), output=str(tmp / "output.bin"))
        )
    )
    device = "cuda" if args.cuda else "cpu"
    mode = args.mode
    commands = {
        "pith": [
            sys.executable,
            HERE / "pith.py",
            path,
            module,
            device,
            mode,
            "scatter" if args.scatter else "bincount",
        ],
        "hemax": [
            args.hemax,
            "probe",
            "balance-probe-cuda" if args.cuda else "balance-probe",
            args.pjrt_dir,
            path,
        ],
    }
    records = []
    for pair in range(args.pairs):
        for skewed in (False, True):
            order = list(commands)
            if (pair + skewed) % 2:
                order.reverse()
            batch, expected = example(args, args.seed + pair, skewed)
            (tmp / "input.bin").write_bytes(batch)
            row = dict(
                pair=pair,
                skewed=skewed,
                input_sha256=hashlib.sha256(batch).hexdigest(),
                order=order,
            )
            for name in order:
                row[name] = run(
                    commands[name],
                    request | dict(output=str(tmp / "output.bin")),
                    expected,
                )
            records.append(row)
    summary = {}
    for skewed in (False, True):
        rows = [row for row in records if row["skewed"] == skewed]
        summary["skewed" if skewed else "random"] = {
            name: statistics.median(row[name]["median_us"] for row in rows)
            for name in commands
        }
    return dict(
        pith_commit=revision,
        pith_mode=mode,
        device=device,
        request=request,
        seed=args.seed,
        pairs=args.pairs,
        median_us=summary,
        records=records,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pith",
        required=True,
        type=Path,
        help="PithTrain Git checkout or a copy of pinned load_balance.py",
    )
    parser.add_argument("--pjrt-dir", required=True, type=Path)
    parser.add_argument("--hemax", type=Path, default=HERE.parents[1] / "hemax")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument(
        "--scatter",
        action="store_true",
        help="Use PithTrain 3110943 with scatter-based counting",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay",
        dest="mode",
        action="store_const",
        const="replay",
        help="CUDA graph replay of jointly compiled PithTrain, requires --scatter --cuda",
    )
    mode.add_argument(
        "--joint",
        dest="mode",
        action="store_const",
        const="joint",
        help="Compile torch.func.grad_and_value as a single graph",
    )
    mode.add_argument(
        "--compile",
        dest="mode",
        action="store_const",
        const="compile",
        help="Require torch.compile(fullgraph=True), no eager fallback",
    )
    parser.add_argument(
        "--logits",
        action="store_true",
        help="Include softmax and differentiate through logits",
    )
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--calls", type=int, default=100)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--pairs", type=int, default=3)
    parser.set_defaults(mode="eager")
    args = parser.parse_args()
    if (
        not 0 < args.k <= args.experts
        or min(args.tokens, args.calls, args.samples, args.pairs) <= 0
        or min(args.seed, args.warmup) < 0
    ):
        parser.error(
            "require positive sizes and repeats, k <= experts, nonnegative seed and warmup"
        )
    if args.mode == "replay" and not (args.cuda and args.scatter):
        parser.error("--replay requires --cuda --scatter")
    if not args.cuda:
        # Limit both process trees before any tensor runtime initializes.
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        os.environ.update(
            OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
        )
    with TemporaryDirectory() as work:
        print(json.dumps(benchmark(args, Path(work)), allow_nan=False))
