"""Compare local PJRT partitions at a fixed global batch without importing JAX."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HEMAX = ROOT / "hemax"


def run(recipe, directory, plugin, count, cuda, mode):
    env = os.environ.copy()
    env["HEMAX_PJRT_TRANSFER"] = mode
    if cuda:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(count)))
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    args = [HEMAX, "train-cuda" if cuda else "train", plugin, json.dumps(recipe)]
    with tempfile.TemporaryFile() as stdout:
        start = time.perf_counter()
        subprocess.run(
            args, cwd=directory, env=env, stdout=stdout, check=True, timeout=300
        )
        elapsed = time.perf_counter() - start
        stdout.seek(0)
        report = json.load(stdout)
    assert report["plan"]["partitions"] == count
    return report, elapsed


def check_close(left, right):
    if len(left) != len(right):
        raise AssertionError("different number of scores")
    for x, y in zip(left, right, strict=True):
        if not math.isclose(x, y, rel_tol=2e-5, abs_tol=2e-6):
            raise AssertionError(f"different scores: {x} versus {y}")


def sample_devices(directory, cuda):
    if not cuda:
        return None
    with (directory / "memory.csv").open("w") as log:
        return subprocess.Popen(
            [
                "stdbuf",
                "-oL",
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=50",
            ],
            stdout=log,
        )


def measure(args, count, directory):
    recipe = json.loads((ROOT / "examples/recipes/mesh.json").read_text())
    recipe["profile_memory"] = args.cuda
    training = recipe["training"]
    training["axes"] = [dict(name="data", size=count)] if count > 1 else []
    # Keep the committed example's model, two microbatches and seed. Disable
    # periodic scoring during measurement so only update work is scheduled.
    recipe.update(validate_every=0, checkpoint="full", prefetch=args.prefetch)
    recipe["trial"]["steps"] = args.steps

    def invoke(settings):
        return run(settings, directory, args.pjrt_dir, count, args.cuda, args.transfer)

    sampler = sample_devices(directory, args.cuda)
    try:
        report, elapsed = invoke(recipe)
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait()
    peaks = []
    if sampler is not None:
        peaks = [0] * count
        for line in (directory / "memory.csv").read_text().splitlines():
            device, used = map(int, line.split(","))
            if device < count:
                peaks[device] = max(peaks[device], used)
        if not all(peaks):
            raise AssertionError("no GPU memory samples")
    full = report["runs"][0]
    times = [item["update_ns"] / 1e6 for item in full["steps"][args.warmup :]]
    model = report["plan"]
    result = dict(
        partitions=count,
        loss=full["loss"],
        median_ms=statistics.median(times),
        tokens_per_second=model["train_tokens"]
        / args.steps
        * 1000
        / statistics.mean(times),
        sampled_peak_mib=peaks,
        allocator_peak_bytes=report["peak_bytes"],
        compile_ms=report["trace_compile_ns"] / 1e6,
        wall_seconds=elapsed,
    )
    if not args.timing_only:
        # Compare a synchronous restart to the full trial, including the exact
        # serialized optimizer state. Checkpoint identity excludes scheduling.
        sync = recipe | dict(prefetch=False, checkpoint="resumed")
        invoke(sync | dict(stop_after=args.steps // 2))
        resumed, _ = invoke(sync | dict(resume="resumed"))
        if (directory / "full").read_bytes() != (directory / "resumed").read_bytes():
            raise AssertionError(f"restart changed state on {count} devices")
        result["restart_compile_ms"] = resumed["trace_compile_ns"] / 1e6
        # Routing telemetry requires one microbatch. Compare the exact expert
        # choices on the same full batch for every topology.
        trace = recipe | dict(
            training=training | dict(microbatches=1, trace_routes=True),
            trial=recipe["trial"] | dict(steps=2),
            routes="routes",
            checkpoint="",
        )
        invoke(trace)
    return full, result


def check(args):
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        if not args.timing_only and not os.environ.get("HEMAX_PJRT_CACHE_DIR"):
            os.environ["HEMAX_PJRT_CACHE_DIR"] = stack.enter_context(
                tempfile.TemporaryDirectory()
            )

        def run_device(count):
            directory = Path(tmp) / str(count)
            directory.mkdir()
            return count, directory, *measure(args, count, directory)

        if not args.cuda and not args.timing_only and len(args.devices) > 1:
            workers = min(len(args.devices), os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                measured = list(pool.map(run_device, args.devices))
        else:
            measured = [run_device(count) for count in args.devices]

        reference = None
        for count, directory, full, result in measured:
            scores = [full["initial_loss"], full["loss"]] + [
                s["train_loss"] for s in full["steps"]
            ]
            routes = []
            if not args.timing_only:
                for step in (1, 2):
                    with zipfile.ZipFile(
                        directory / "routes" / f"step-{step:08d}.npz"
                    ) as tape:
                        routes.append(tape.read("expert_ids.npy"))
            if reference is None:
                reference = scores, full["expert_counts"], routes
            check_close(reference[0], scores)
            if reference[1:] != (full["expert_counts"], routes):
                raise AssertionError(f"expert assignments changed on {count} devices")
            result["max_score_error"] = max(
                abs(x - y) for x, y in zip(scores, reference[0], strict=True)
            )
            print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    parser.add_argument(
        "--cuda", action="store_true", help="Use dedicated GPUs starting at index zero"
    )
    parser.add_argument("--devices", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--transfer", choices=["copy", "pinned"], default="copy")
    parser.add_argument(
        "--timing-only", action="store_true", help="Skip restart and route archives"
    )
    config = parser.parse_args()
    if not 0 <= config.warmup < config.steps or config.steps < 2:
        parser.error("require at least two updates and fewer warmups than updates")
    config.pjrt_dir = config.pjrt_dir.resolve(strict=True)
    check(config)
