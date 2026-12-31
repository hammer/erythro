"""Check the order and numerical effect of observations on real accumulated updates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from bench_linker import ROOT, RUN, slots


def run(args, root, parts, count, capture):
    cfg = json.loads((ROOT / "examples/recipes/deepseek-tiny.json").read_text())
    c = cfg["training"]
    cfg["trial"]["files"] = [str(root / "train.npy"), str(root / "held.npy")]
    c.update(microbatches=count, trace_routes=capture, donate=True)
    c["model"]["batch"] = 8
    if parts > 1:
        c["axes"] = [dict(name="data", size=parts)]
    out = root / f"p{parts}-m{count}-{capture}"
    if capture:
        cfg["routes"] = str(out)
    cfg["checkpoint"] = str(out.with_suffix(".bin"))
    env = dict(os.environ)
    if args.cuda:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(parts)))
    subprocess.run(
        [RUN, "train-cuda" if args.cuda else "train", args.pjrt_dir, json.dumps(cfg)],
        check=True,
        env=env,
        stdout=subprocess.DEVNULL,
    )
    observations = []
    if capture:
        files = sorted(out.glob("*.npz"))
        assert len(files) == cfg["trial"]["steps"]
        for f in files:
            with np.load(f) as data:
                ids, weights = data["expert_ids"], data["gate_weights"]
                assert ids.shape == weights.shape == (1, 8, 8, 6)
                assert ids.dtype == np.int32 and weights.dtype == np.float32
                assert np.unique(ids[0], axis=0).shape[0] == 8
                np.testing.assert_allclose(weights.sum(-1), 1, atol=1e-6)
                observations.append((ids, weights))
    return slots(Path(cfg["checkpoint"])), observations


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pjrt_dir")
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--devices", type=int, nargs="+", default=[1, 2])
    args = p.parse_args()
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        if not os.environ.get("HEMAX_PJRT_CACHE_DIR"):
            os.environ["HEMAX_PJRT_CACHE_DIR"] = stack.enter_context(
                tempfile.TemporaryDirectory()
            )
        rng = np.random.default_rng(71)
        for name in ("train.npy", "held.npy"):
            np.save(root / name, rng.integers(0, 64, 257, dtype=np.uint32))
        jobs = [(1, 1, True)] + [
            (n, 4, capture) for n in args.devices for capture in (False, True)
        ]
        if args.cuda:
            outputs = {spec: run(args, root, *spec) for spec in jobs}
        else:
            workers = min(len(jobs), os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {spec: pool.submit(run, args, root, *spec) for spec in jobs}
                outputs = {spec: future.result() for spec, future in futures.items()}
        _, reference = outputs[(1, 1, True)]
        for n in args.devices:
            before, _ = outputs[(n, 4, False)]
            after, traces = outputs[(n, 4, True)]
            assert before.keys() == after.keys()
            for key in before:
                np.testing.assert_array_equal(before[key], after[key], err_msg=key)
            for (ids, weights), (expected, scores) in zip(
                traces, reference, strict=True
            ):
                np.testing.assert_array_equal(ids, expected)
                np.testing.assert_allclose(weights, scores, rtol=2e-5, atol=2e-6)
            print(
                f"{n} devices, {len(traces)} ordered snapshots, {len(before)} unchanged slots"
            )
