"""Time a device-initialized expert bank and its pullback without a host oracle."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess

from bindings import bindings

BINARY = Path(__file__).resolve().parents[2] / "hemax"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pjrt-dir", default=".pjrt")
    cli.add_argument("--library", type=Path, help="load this trusted CUDA library")
    cli.add_argument("--cuda", action="store_true")
    cli.add_argument("--fp32", action="store_true")
    cli.add_argument("--expert-parallel", type=int, choices=(1, 2), default=2)
    cli.add_argument("--tokens", type=int, default=2048)
    cli.add_argument("--width", type=int, default=2048)
    cli.add_argument("--hidden", type=int, default=1408)
    cli.add_argument("--experts", type=int, default=64)
    cli.add_argument("--k", type=int, default=6)
    cli.add_argument("--samples", type=int, default=10)
    cli.add_argument("--warmup", type=int, default=3)
    cli.add_argument(
        "--load", choices=("balanced", "skew", "starve"), default="balanced"
    )
    args = cli.parse_args()
    if args.library and not args.cuda:
        cli.error("the CUDA library requires --cuda")
    p = args.expert_parallel
    q = {
        k: vars(args)[k]
        for k in ("tokens", "width", "hidden", "experts", "k", "expert_parallel")
    }
    q.update(bf16=not args.fp32, linked=bool(args.library))
    request = dict(
        probe=q, synthetic=args.load, samples=args.samples, warmup=args.warmup
    )
    flags = []
    if args.library:
        request["kernels"] = bindings(args.library)
        flags.append("--allow-ffi")
    cmd = "expert-bench-cuda" if args.cuda else "expert-bench"
    data = subprocess.check_output(
        [BINARY, "probe", cmd, args.pjrt_dir, json.dumps(request), *flags]
    )
    stats = json.loads(data)
    t = args.tokens // p if args.tokens % p == 0 else args.tokens
    bank = args.width * args.hidden * (args.experts // p)
    # The six FP32 banks are the master weights and the returned gradients.
    resident = 4 * (6 * bank + t * (4 * args.width + 3 * args.k))
    median = statistics.median(stats["samples_ns"])
    stats.update(
        shape=q,
        load=args.load,
        median_ms=median / 1e6,
        resident_io_bytes=resident,
        peak_above_io_bytes=[b - resident for b in stats["peak_bytes"]],
        useful_tflops_per_device=18
        * args.tokens
        * args.k
        * args.width
        * args.hidden
        / (median * 1e3 * p),
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
