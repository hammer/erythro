"""Compare Blood's native CPU trials to the independent jaxlib host adapter."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from artifact import emit, probe
from standalone import (
    BATCH,
    batch,
    examples,
    layer_key,
    parameter,
    parameters,
    programs,
)

MASK = (1 << 64) - 1
LOSSES = ("initial_loss", "loss", "last_train_loss")


def words(seed):
    """Recreate Blood's SplitMix64 stream using Python integer arithmetic."""
    while True:
        seed = (seed + 0x9E3779B97F4A7C15) & MASK
        z = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9 & MASK
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB & MASK
        yield z ^ (z >> 31)


def below(stream, n):
    skip = (1 << 64) % n
    return next(x for x in stream if x >= skip) % n


def normals(name, seed):
    """FNV-1a per parameter, then Marsaglia polar with one output per pair."""
    key = 14695981039346656037
    for byte in name.encode():
        key = (key ^ byte) * 1099511628211 & MASK
    stream = words(key ^ seed)
    while True:
        x = (next(stream) >> 11) / 2**52 - 1
        y = (next(stream) >> 11) / 2**52 - 1
        r = x * x + y * y
        if 0 < r < 1:
            yield x * math.sqrt(-2 * math.log(r) / r)


def initial(name, shape, seed, scan=False):
    if name == "step" or name.startswith(("mu/", "nu/")):
        return np.zeros(shape, np.float32)
    if scan and name.startswith("model.layers."):
        return np.stack(
            [initial(layer_key(name, i), shape[1:], seed) for i in range(shape[0])]
        )
    if (
        len(shape) == 1
        or name.endswith("norm.weight")
        or name.endswith(".attn_gate.weight")
        or ".sconv_" in name
    ):
        return parameter(name, shape, seed)
    values = np.fromiter(normals(name, seed), np.float32, count=math.prod(shape))
    return values.reshape(shape) / np.float32(math.sqrt(shape[-1]))


def synthetic(model, steps, seed):
    b, n, vocab = model["batch"], model["length"], model["vocab"]
    starts = list(range(vocab))
    order = words(seed)
    for i in range(vocab - 1, 0, -1):
        j = below(order, i + 1)
        starts[i], starts[j] = starts[j], starts[i]
    split = min(b, max(1, vocab // 4))
    offsets = [[starts[i % split] for i in range(b)]]
    keys = words(seed)
    next(keys)  # Batch zero is reserved for validation.
    for _ in range(steps):
        rng = words(next(keys))
        offsets.append([starts[split + below(rng, vocab - split)] for _ in range(b)])
    tokens = ((np.array(offsets)[:, :, None] + np.arange(n)) % vocab).astype(np.int32)
    return tokens[1:], tokens[0]


def reference(spec, trial):
    cfg = json.loads(emit("config", spec))
    step, score = programs(cfg, spec, "cpu", None)
    scan = cfg["scan_layers"]
    steps, data_seed = trial["steps"], trial["data_seed"]
    if "files" in trial:
        train, test = examples(cfg, steps, data_seed, list(map(Path, trial["files"])))
    else:
        train, test = synthetic(cfg["model"], steps, data_seed)
    held = batch(test)
    for seed in trial["seeds"]:
        state = {
            p.name: initial(p.name, p.shape, seed, scan)
            for p in step.inputs
            if p.name not in BATCH
        }
        first = score(parameters(state, scan) | held)
        for tokens in train:
            result = step(state | batch(tokens, cfg["microbatches"]))
            state = {name: result[name] for name in state}
        final = score(parameters(state, scan) | held)
        counts = {
            k: np.asarray(v).tolist() for k, v in final.items() if k.endswith(".counts")
        }
        yield seed, [float(x["loss"]) for x in (first, final, result)], counts


def check(directory, recipe, trial):
    spec = json.dumps(recipe)
    native = json.loads(probe("native", str(directory), spec, json.dumps(trial)))
    maximum = 0
    for row, (seed, expected, counts) in zip(
        native["trials"], reference(spec, trial), strict=True
    ):
        np.testing.assert_equal(row["seed"], seed)
        np.testing.assert_equal(
            row.get("expert_counts", {}), counts, err_msg=f"seed {seed}"
        )
        if not np.all(np.isfinite(expected)):
            raise ArithmeticError(f"nonfinite reference for seed {seed}")
        actual = np.array([row[k] for k in LOSSES])
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2e-5,
            atol=2e-6,
            equal_nan=False,
            err_msg=f"seed {seed}, {LOSSES}",
        )
        maximum = max(maximum, float(np.max(np.abs(actual - expected))))
    return maximum


def cases(tmp):
    trial = dict(steps=2, seeds=[31, 17], data_seed=7)
    dense = dict(compute="fp32")
    routes = dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8)
    moe = dict(
        compute="fp32", donate=True, audit=True, model=dict(hidden=8, variants=routes)
    )
    yield "dense", dense, trial
    yield "moe", moe, trial
    yield "scan", moe | dict(microbatches=2, scan_layers=True), trial
    yield "bf16", moe | dict(compute="bf16"), trial
    train, held = tmp / "train", tmp / "held"
    train.write_bytes(bytes(range(128)))
    held.write_bytes(bytes(range(255, 127, -1)))
    yield (
        "bytes",
        dense | dict(model=dict(vocab=256)),
        trial | dict(files=[str(train), str(held)]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-dir", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        errors = {
            name: check(args.pjrt_dir, recipe, trial)
            for name, recipe, trial in cases(Path(tmp))
        }
    print(json.dumps({"max_abs": errors}, allow_nan=False))
