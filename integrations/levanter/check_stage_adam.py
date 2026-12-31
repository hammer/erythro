"""Compare a two-stage two-microbatch Adam update to the ordinary trainer."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from artifact import ROOT, emit
from check_deepseek_stages import fixture
from direct import Executable


def invoke(program, feed):
    return program({p.name: feed[p.name] for p in program.inputs})


def check(plugin, owners, clip, shard_head=False):
    recipe = json.loads((ROOT / "examples/recipes/deepseek-tiny.json").read_text())
    cfg = recipe["training"] | {"microbatches": 2}
    cfg["optimizer"].update(clip=clip, warmup=2, steps=8, min_ratio=0.1, decay=0.03)
    param = json.dumps(cfg)
    with Executable(json.loads(emit("train", param)), plugin) as train:
        feed = fixture(train.inputs, cfg["model"])
        feed["step"] = np.asarray(3, dtype=np.float32)
        for key in feed:
            if key.startswith("mu/"):
                feed[key].fill(-0.03)
            if key.startswith("nu/"):
                feed[key].fill(0.01)
        expected = train(feed)

    def graph(i, mode, operation="model"):
        desc = dict(first=i, last=i + 1, mode=mode, expert_parallel=owners)
        if shard_head:
            desc["shard_head"] = True
        artifact = json.loads(emit("stage", param, json.dumps(desc), operation))
        return Executable(artifact, plugin)

    micro = [feed | {"tokens": row} for row in feed["tokens"]]
    with graph(0, "forward") as forward:
        for item in micro:
            item.update(invoke(forward, item))
    total_loss, squared = 0.0, 0.0
    sums = {}
    for i in [1, 0]:
        with graph(i, "backward") as backward:
            values = [invoke(backward, item) for item in micro]
        if i == 1:
            total_loss = sum(float(v["loss"]) for v in values) / len(micro)
            for item, result in zip(micro, values, strict=True):
                item["dy"] = result["dx"]
        with graph(i, "forward", "zero") as zero:
            acc = zero({})
            assert all(np.count_nonzero(x) == 0 for x in acc.values())
        with graph(i, "forward", "add") as add:
            for result in values:
                acc = invoke(add, acc | result)
        with graph(i, "forward", "squared") as reduce:
            squared += float(reduce(acc)["squared"])
        sums.update(acc)

    norm = np.asarray(math.sqrt(squared), np.float32)
    np.testing.assert_allclose(total_loss, expected["loss"], atol=2e-6, rtol=0)
    if clip:
        assert norm > clip
        np.testing.assert_allclose(norm, expected["grad_norm"], atol=2e-6, rtol=2e-5)
    updated = {}
    for i in [0, 1]:
        with graph(i, "forward", "adam") as adam:
            update = invoke(adam, feed | sums | {"grad_norm": norm})
            updated.update(update)
    assert set(updated) == {
        k for k in feed if k.startswith(("model.", "lm_head.", "mu/", "nu/"))
    }
    errors = []
    for k, got in updated.items():
        np.testing.assert_allclose(got, expected[k], atol=2e-6, rtol=2e-5, err_msg=k)
        errors.append(float(np.max(np.abs(got - expected[k]))))
    return dict(
        expert_parallel=owners,
        clip=clip,
        grad_norm=float(norm),
        loss=total_loss,
        states=len(updated),
        max_absolute_state_error=max(errors),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    parser.add_argument("--expert-parallel", type=int, choices=[1, 2], default=1)
    parser.add_argument("--clip", type=float, default=0.05)
    parser.add_argument("--shard-head", action="store_true")
    args = parser.parse_args()
    if args.shard_head and args.expert_parallel != 2:
        parser.error("--shard-head requires --expert-parallel 2")
    result = check(
        args.pjrt_dir.resolve(), args.expert_parallel, args.clip, args.shard_head
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
