"""Time a complete local expert bank plus VJP. Check each result against NumPy."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np

from bindings import bindings

BINARY = Path(__file__).resolve().parents[2] / "hemax"
# Reserve eight experts on each owner. The sixteenth receives the remainder.
BOUNDARY_COUNTS = (0, 1, 31, 32, 33, 63, 64, 65, 0, 127, 128, 129, 191, 192, 193)


def batch(q, load):
    rng = np.random.default_rng(2509)
    t, d, h, e, k = (q[key] for key in ("tokens", "width", "hidden", "experts", "k"))

    def noise(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    logits = noise(t, e)
    if load == "skew":
        logits[:, : max(1, k // 2)] += 4
    if load == "starve":
        logits[:, k:] = -100
    if load == "boundaries":
        if e < 16 + k - 1 or t < sum(BOUNDARY_COUNTS):
            raise ValueError(
                "boundaries requires at least k+15 experts and 1,249 tokens"
            )
        reserved = np.r_[0:8, e // 2 : e // 2 + 8].astype(np.int32)
        counts = (*BOUNDARY_COUNTS, t - sum(BOUNDARY_COUNTS))
        # Shuffle the known groups so the implementation must sort and
        # restore them. Other slots cannot alter the reserved group sizes.
        ranked = logits.copy()
        ranked[:, reserved] = -np.inf
        ids = np.argsort(-ranked, axis=1)[:, :k].astype(np.int32)
        ids[:, -1] = rng.permutation(np.repeat(reserved, counts))
    else:
        ids = np.argsort(-logits, axis=1)[:, :k].astype(np.int32)
    prob = np.exp(logits)
    prob /= prob.sum(1, keepdims=True)
    return dict(
        x=noise(t, d),
        ids=ids,
        scales=np.take_along_axis(prob, ids, 1),
        gate=noise(e, h, d) / np.sqrt(np.float32(d)),
        up=noise(e, h, d) / np.sqrt(np.float32(d)),
        down=noise(e, d, h) / np.sqrt(np.float32(d)),
        cot=noise(t, d),
    )


def reference(x, ids, scales, gate, up, down, cot):
    """Independent dense operations per expert and analytic derivatives in FP32."""
    y, dx, ds, dg, du, dd = map(np.zeros_like, (x, x, scales, gate, up, down))
    for e in range(len(gate)):
        t, slot = np.nonzero(ids == e)
        if not t.size:
            continue
        # Expert IDs come from a top-k. Each token occurs at most once here.
        rows = x[t]
        a = rows @ gate[e].T
        b = rows @ up[e].T
        sigmoid = 1 / (1 + np.exp(-a))
        act = a * sigmoid
        hidden = act * b
        value = hidden @ down[e].T
        weight = scales[t, slot, None]
        y[t] += weight * value
        ds[t, slot] = (cot[t] * value).sum(axis=1)
        dv = cot[t] * weight
        dd[e] = dv.T @ hidden
        dh = dv @ down[e]
        db = dh * act
        da = dh * b * sigmoid * (1 + a * (1 - sigmoid))
        du[e] = db.T @ rows
        dg[e] = da.T @ rows
        dx[t] += da @ gate[e] + db @ up[e]
    return dict(y=y, dx=dx, ds=ds, dg=dg, du=du, dd=dd)


def blood(args, q, feed):
    graph = json.loads(
        subprocess.check_output([BINARY, "emit", "expert-bank", json.dumps(q)])
    )
    request = dict(probe=q, samples=args.samples, warmup=args.warmup)
    command = "expert-bench-cuda" if args.cuda else "expert-bench"
    options = []
    if q["linked"]:
        request["kernels"] = bindings(args.library)
        options.append("--allow-ffi")
    blob = subprocess.check_output(
        [BINARY, "probe", command, args.pjrt_dir, json.dumps(request), *options],
        input=b"".join(feed[p["name"]].tobytes() for p in graph["inputs"]),
    )
    stats, data = blob.split(b"\n", 1)
    result = {}
    offset = 0
    for p in graph["outputs"]:
        elements = int(np.prod(p["shape"]))
        y = np.frombuffer(data, dtype=np.float32, count=elements, offset=offset)
        result[p["name"]] = y.reshape(p["shape"])
        offset += y.nbytes
    if offset != len(data):
        raise ValueError("unexpected result byte count")
    return result, json.loads(stats)


def check(actual, expected, counts, bf16):
    errors = {}
    for name, ref in expected.items():
        x = actual[name]
        if name in ("dg", "du", "dd"):
            np.testing.assert_array_equal(x[counts == 0], 0)
        error = float(np.linalg.norm(x - ref) / max(float(np.linalg.norm(ref)), 1e-10))
        if not error < (0.04 if bf16 else 2e-5):
            raise ValueError(f"{name} relative L2 error {error}")
        errors[name] = error
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", default=".pjrt")
    parser.add_argument(
        "--library", type=Path, help="also run trusted CUDA grouped kernels"
    )
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument(
        "--torch", action="store_true", help="include torch._grouped_mm"
    )
    parser.add_argument(
        "--gather", action="store_true", help="include the gathered oracle"
    )
    parser.add_argument("--expert-parallel", type=int, choices=(1, 2), default=1)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=48)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument(
        "--load", choices=("normal", "skew", "starve", "boundaries"), action="append"
    )
    args = parser.parse_args()
    q = {
        key: vars(args)[key]
        for key in (
            "tokens",
            "width",
            "hidden",
            "experts",
            "k",
            "bf16",
            "expert_parallel",
        )
    }
    if (
        min(args.tokens, args.width, args.hidden, args.k, args.samples) < 1
        or args.warmup < 0
        or args.k > args.experts
    ):
        parser.error("invalid shape or sample count")
    if args.library and not args.cuda:
        parser.error("the linked CUDA kernel requires --cuda")
    if args.expert_parallel == 2 and (args.gather or args.torch or args.experts % 2):
        parser.error(
            "two owners require an even number of experts. Gather and Torch are local controls."
        )
    if args.torch and args.cuda and not args.bf16:
        parser.error("CUDA torch._grouped_mm requires --bf16")
    # Finish PJRT jobs before Torch creates a CUDA context or reserves any memory.
    methods = (
        ["tile32"]
        + (["linked"] if args.library else [])
        + (["gather"] if args.gather else [])
        + (["torch"] if args.torch else [])
    )
    for method in methods:
        for load in args.load or ("normal", "skew", "starve"):
            feed = batch(q, load)
            counts = np.bincount(feed["ids"].ravel(), minlength=args.experts)
            if method == "torch":
                from torch_control import run

                result, stats = run(args, feed)
            else:
                result, stats = blood(
                    args,
                    q | dict(gather=method == "gather", linked=method == "linked"),
                    feed,
                )
            errors = check(result, reference(**feed), counts, args.bf16)
            stats.update(
                shape=q,
                method=method,
                cuda=args.cuda,
                load=load,
                assignments=int(counts.sum()),
                empty=int((counts == 0).sum()),
                busiest=int(counts.max()),
                relative_l2=errors,
                median_ms=statistics.median(stats["samples_ns"]) / 1e6,
            )
            print(json.dumps(stats, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
