"""Exercise pipeline boundaries against an unpartitioned Hemax update on CPU.

Only the test harness transfers activations and cotangents through NumPy.
All model computation and differentiation run inside Blood-generated graphs.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from artifact import ROOT, emit
from direct import Executable


def fixture(ports, model):
    rng = np.random.default_rng(101)
    feed = {}
    for p in ports:
        if p.name == "tokens":
            x = rng.integers(model["vocab"], size=p.shape, dtype=np.int32)
        elif p.name == "segments":
            x = np.zeros(p.shape, np.int32)
        elif p.name == "weights":
            x = np.ones(p.shape, np.float32)
        elif p.name.startswith(("mu/", "nu/")) or p.name == "step":
            x = np.zeros(p.shape, np.float32)
        else:
            x = rng.normal(0, 0.08, p.shape).astype(np.float32)
            if p.name.endswith("norm.weight"):
                x += 1.0
        feed[p.name] = x
    return feed


def check(plugin, compute, expert_parallel, shard_head=False):
    recipe = json.loads((ROOT / "examples/recipes/deepseek-tiny.json").read_text())
    cfg = recipe["training"] | {"compute": compute, "audit": True, "trace_routes": True}
    cfg["optimizer"]["clip"] = 0.0
    cfg["model"]["layers"] = 4
    param = json.dumps(cfg)
    with Executable(json.loads(emit("train", param)), plugin) as run:
        feed = fixture(run.inputs, cfg["model"])
        if shard_head:
            # Include both sides of the vocabulary split and the two end rows.
            vocab = cfg["model"]["vocab"]
            feed["tokens"][0, 1:5] = [0, vocab // 2 - 1, vocab // 2, vocab - 1]
        expected = run(feed)
    with Executable(json.loads(emit("score", param)), plugin) as run:
        scores = run({p.name: feed[p.name] for p in run.inputs})
    expected["logits"] = scores["logits"]

    def stage(index, mode, boundary):
        desc = dict(first=index, last=index + 1, mode=mode, observe=True)
        if expert_parallel > 1:
            desc["expert_parallel"] = expert_parallel
        if shard_head:
            desc["shard_head"] = True
        artifact = json.loads(emit("stage", param, json.dumps(desc)))
        with Executable(artifact, plugin) as run:
            inputs = feed | boundary
            return run({p.name: inputs[p.name] for p in run.inputs})

    hidden = [{}]
    stages = range(4)
    for i in stages:
        out = stage(i, "forward", hidden[i])
        if i + 1 < len(stages):
            hidden.append({"hidden": out.pop("hidden")})
        for key, value in out.items():
            np.testing.assert_allclose(
                value.astype(np.float32),
                expected[key].astype(np.float32),
                atol=2e-6,
                rtol=2e-5,
                err_msg=key,
            )

    backward = {}
    dy = {}
    for i in reversed(stages):
        out = stage(i, "backward", hidden[i] | dy)
        if i:
            dy = {"dy": out.pop("dx")}
        for key, value in out.items():
            if key.startswith("grad/"):
                assert key not in backward
                backward[key] = value
    params = [k for k in feed if k.startswith(("model.", "lm_head."))]
    assert set(backward) == {"grad/" + k for k in params}
    want = np.concatenate([expected["mu/" + k].ravel() / 0.1 for k in params])
    got = np.concatenate([backward["grad/" + k].ravel() for k in params])
    np.testing.assert_allclose(got, want, atol=2e-6, rtol=2e-5)
    return dict(
        compute=compute,
        stages=len(stages),
        parameters=got.size,
        loss=float(scores["loss"]),
        max_absolute_gradient_error=float(np.max(np.abs(want - got))),
        relative_gradient_error=float(
            np.linalg.norm(want - got) / np.linalg.norm(want)
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    parser.add_argument("--compute", choices=["fp32", "bf16"], default="fp32")
    parser.add_argument("--expert-parallel", type=int, choices=[1, 2], default=1)
    parser.add_argument("--shard-head", action="store_true")
    args = parser.parse_args()
    if args.shard_head and args.expert_parallel != 2:
        parser.error("--shard-head requires --expert-parallel 2")
    print(
        json.dumps(
            check(
                args.pjrt_dir.resolve(),
                args.compute,
                args.expert_parallel,
                args.shard_head,
            )
        )
    )


if __name__ == "__main__":
    main()
