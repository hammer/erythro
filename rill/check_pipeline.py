"""Compare actual optimizer states across a stage boundary, device group and restart."""

import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from bench_linker import ROOT, RUN, slots


def attempt(
    args,
    stages,
    owners,
    recipe,
    *,
    reject=False,
    profile_step=0,
    binary=RUN,
    shard_head=False,
):
    cmd = "pipeline" if stages else "train"
    config = (
        dict(stages=stages, owners=owners, recipe=recipe, window=3)
        if stages
        else recipe
    )
    if stages and shard_head:
        config["shard_head"] = True
    if profile_step:
        config["profile_step"] = profile_step
    if args.cuda:
        cmd += "-cuda"
    env = dict(os.environ)
    devices = max(stages * owners, 1)
    if args.cuda:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(devices)))
    invocation = [binary, cmd, args.pjrt_dir, json.dumps(config)]
    if recipe["training"].get("linked_experts"):
        invocation.append("--allow-ffi")
    result = subprocess.run(invocation, capture_output=True, env=env, text=True)
    if reject:
        if not result.returncode or "StorageError" not in result.stderr:
            raise AssertionError(result.stderr[-2200:])
        return
    if result.returncode:
        raise RuntimeError(result.stderr[-3000:])
    return json.loads(result.stdout)


def read(path, stages):
    state = {}
    for i in range(stages):
        part = slots(path / f"stage-{i}")
        if i:
            assert part.pop("step") == state["step"]
        assert not state.keys() & part.keys()
        state.update(part)
    return state


def check(args, root):
    recipe = json.loads((ROOT / "rill/examples/deepseek-tiny.json").read_text())
    cfg = recipe["training"]
    cfg["model"].update(batch=4, layers=4)
    cfg.update(microbatches=4)
    recipe.update(profile_memory=args.cuda)
    recipe["trial"].update(steps=4, files=[str(root / f"{n}.npy") for n in range(2)])
    rng = np.random.default_rng(43)
    for name in recipe["trial"]["files"]:
        np.save(name, rng.integers(0, 64, size=129, dtype=np.uint32))
    baseline = root / "reference"
    mono = attempt(args, 0, 1, recipe | dict(checkpoint=str(baseline)))["runs"][0]
    ref = slots(baseline)
    if args.link:
        bound = subprocess.check_output(
            [
                "python3",
                ROOT / "benchmarks/experts/bindings.py",
                args.link,
                "/dev/stdin",
            ],
            input=json.dumps(recipe),
            text=True,
        )
        recipe = json.loads(bound)
    pipeline = partial(attempt, args, shard_head=args.shard_head)
    for stages in args.stages:
        path = root / f"split-{stages}"
        full = pipeline(stages, 2, recipe | dict(checkpoint=str(path)), profile_step=2)
        measured = [step for step in full["steps"] if "profile" in step]
        assert [step["step"] for step in measured] == [2]
        step = measured[0]
        transfers = 0
        for direction in ("forward", "backward"):
            parts = step["profile"][direction]
            counts = [cfg["microbatches"]] * stages
            if direction == "forward":
                counts[-1] = 0  # The final stage recomputes and scores during backward.
            assert [part["calls"] for part in parts] == counts
            elapsed = sum(p["submit_ns"] + p["finish_ns"] for p in parts)
            assert elapsed <= step[f"{direction}_group_ns"]
            transfers += sum(p["transfer_submit_ns"] for p in parts)
        assert transfers == step["transfer_submit_ns"]
        state = read(path, stages)
        assert state.keys() == ref.keys()
        np.testing.assert_allclose(
            full["steps"][-1]["held"], mono["loss"], rtol=2e-5, atol=2e-6
        )
        for name in ref:
            np.testing.assert_allclose(
                state[name], ref[name], rtol=2e-5, atol=2e-6, err_msg=name
            )
        early, resumed = root / "early", root / "resumed"
        pipeline(stages, 2, recipe | dict(checkpoint=str(early), stop_after=2))
        run = recipe | dict(resume=str(early), checkpoint=str(resumed))
        broken = dict(run, trial=dict(recipe["trial"], seeds=[99]))
        pipeline(stages, 2, broken, reject=True)
        if args.shard_head:
            # The graph fingerprint covers the stage placement on restart.
            attempt(args, stages, 2, run, reject=True)
        if stages > 1:
            # A crash partway through a save can leave individually valid stages
            # at different, individually resumable steps. Keep the older one last.
            first = root / "first"
            pipeline(stages, 2, recipe | dict(checkpoint=str(first), stop_after=1))
            stale = early / f"stage-{stages - 1}"
            original = stale.read_bytes()
            stale.write_bytes((first / stale.name).read_bytes())
            pipeline(stages, 2, run, reject=True)
            stale.write_bytes(original)
        continued = pipeline(stages, 2, run)
        assert [step["step"] for step in continued["steps"]] == [3, 4]
        assert all("profile" not in step for step in continued["steps"])
        for i in range(stages):
            part = f"stage-{i}"
            assert (resumed / part).read_bytes() == (path / part).read_bytes()
        print(
            json.dumps(
                dict(
                    stages=stages,
                    tensors=len(state),
                    held=mono["loss"],
                    restart="exact",
                    peak=full["peak_bytes"],
                    max_abs=max(
                        float(np.max(abs(state[k] - v))) for k, v in ref.items()
                    ),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pjrt_dir", type=Path)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--stages", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--link", type=Path)
    parser.add_argument("--shard-head", action="store_true")
    with tempfile.TemporaryDirectory() as directory:
        check(parser.parse_args(), Path(directory))
