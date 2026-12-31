"""Time native causal attention and transfers in a fixed small BF16 training job."""

import argparse
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from check_mesh import run


def trial(args, directory, fused, prefetch, transfer, repetition):
    training = dict(
        compute="bf16",
        donate=True,
        cudnn_attention=fused,
        model=dict(
            batch=args.batch,
            length=args.length,
            layers=2,
            width=256,
            heads=4,
            kv_heads=2,
            hidden=512,
            vocab=256,
        ),
        microbatches=args.microbatches,
    )
    if args.devices > 1:
        training["axes"] = [dict(name="data", size=args.devices)]
    recipe = dict(
        training=training,
        profile_memory=True,
        prefetch=prefetch,
        trial=dict(steps=args.steps, seeds=[31], data_seed=7),
    )
    result, elapsed = run(
        recipe, directory, args.pjrt_dir, args.devices, True, transfer
    )
    output = result["runs"][0]
    times = [s["update_ns"] / 1e6 for s in output["steps"][args.warmup :]]
    scores = [output["initial_loss"], output["loss"]] + [
        s["train_loss"] for s in output["steps"]
    ]
    if not all(map(math.isfinite, scores)):
        raise AssertionError("nonfinite training or validation loss")
    print(
        json.dumps(
            dict(
                repetition=repetition,
                devices=args.devices,
                fused=fused,
                prefetch=prefetch,
                transfer=transfer,
                length=args.length,
                batch=args.batch,
                initial_loss=scores[0],
                loss=scores[1],
                median_ms=statistics.median(times),
                tokens_per_second=args.batch
                * args.length
                * 1000
                / statistics.mean(times),
                peak_bytes=result["peak_bytes"],
                compile_ms=result["trace_compile_ns"] / 1e6,
                wall_seconds=elapsed,
            ),
            allow_nan=False,
        ),
        flush=True,
    )
    return scores


def benchmark(args):
    controls = [(False, False, "copy"), (True, False, "copy")]
    if args.transfers:
        controls.extend([(True, True, "copy"), (True, True, "pinned")])
    with TemporaryDirectory() as tmp:
        for i in range(args.repeats):
            reference = {}
            for fused, prefetch, transfer in (
                controls if i % 2 == 0 else reversed(controls)
            ):
                scores = trial(args, Path(tmp), fused, prefetch, transfer, i + 1)
                if reference.setdefault(fused, scores) != scores:
                    raise AssertionError(
                        "same graph changed scores with a different transfer schedule"
                    )
            # Report BF16 drift separately from kernel-level FP32 comparisons.
            error = max(
                abs(x - y)
                for x, y in zip(reference[False], reference[True], strict=True)
            )
            print(
                json.dumps(dict(repetition=i + 1, max_score_difference=error)),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--microbatches", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--transfers", action="store_true")
    config = parser.parse_args()
    if not 0 <= config.warmup < config.steps or config.repeats < 1:
        parser.error("use at least one repeat and fewer warmups than steps")
    config.pjrt_dir = config.pjrt_dir.resolve(strict=True)
    benchmark(config)
