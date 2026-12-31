"""Run CPU properties against per-lane NumPy oracles and report traced primitive tags."""

import argparse
import json
import unittest

import numpy as np
from ml_dtypes import bfloat16

from artifact import emit


def _layout(data, rows, indices, cot, tangent, offset):
    # Build the map back to original flat indices. -1 denotes a padding element.
    slots = np.arange(data.size).reshape(data.shape)
    source = np.concatenate([slots[rows], slots[:, ::-1]], axis=1)[:, offset::2]
    padded = np.full((len(rows), 1 + 2 * data.shape[1]), -1)
    padded[:, 1::2] = source
    positions = np.take_along_axis(padded, indices, axis=1)

    def gather(x):
        return np.where(positions >= 0, x.ravel()[positions], 0)

    dx = np.zeros(data.size + 1)
    np.add.at(dx, positions, cot.astype(np.float64))
    return dict(
        layout=gather(data),
        tangent_out=gather(tangent),
        transpose=dx[:-1].reshape(data.shape),
    )


def _projection(x, w, labels, seed):
    x, w = x.astype(np.float64), w.astype(np.float64)
    w = w.reshape(x.shape[1], -1)
    scores = x @ w
    sigmoid = 1 / (1 + np.exp(-scores))
    keep = np.tri(*scores.shape, dtype=bool)
    logits = np.where(keep, scores * sigmoid, -scores)
    probs = np.exp(logits - logits.max(-1, keepdims=True))
    probs /= probs.sum(-1, keepdims=True)
    picked = probs[np.arange(len(x)), labels]
    # Differentiate only the selected probability in each row.
    dp = picked[:, None] * (np.eye(w.shape[1])[labels] - probs)
    ds = np.where(keep, sigmoid * (1 + scores * (1 - sigmoid)), -1)
    dz = seed[:, None] * dp * ds
    dx, dw = dz @ w.T, (x.T @ dz).ravel()
    return dict(probability=picked, dx=dx, dw=dw, recomputed_dx=dx, recomputed_dw=dw)


def check_seed(seed, plugin=None):
    """Generate a mapped graph, check actual results, then return its observed tags."""
    rng = np.random.default_rng(seed)
    b, r, w, c = (
        int(rng.integers(lo, hi)) for lo, hi in ((2, 5), (2, 9), (3, 13), (2, 10))
    )
    # Any four consecutive seeds cover both offsets in both layout dtypes.
    offset = (seed // 2) % 2
    config = dict(
        rows=r, width=w, channels=c, batch=b, offset=offset, bf16=bool(seed % 2)
    )
    probe = json.loads(emit("properties", json.dumps(config)))
    # Even if every scatter hits one slot, 8 rows × 12 columns × 2 fits BF16 exactly.
    dtype = bfloat16 if config["bf16"] else np.float32
    feed = {
        k: rng.integers(-2, 3, (b, r, w)).astype(dtype)
        for k in ("data", "tangent", "cot")
    }
    feed.update(
        rows=rng.integers(0, r, (b, r), dtype=np.int32),
        indices=rng.integers(0, 2 * w + 1, (b, r, w), dtype=np.int32),
        labels=rng.integers(0, c, (b, r), dtype=np.int32),
        x=rng.uniform(-1, 1, (b, r, w)).astype(np.float32),
        w=rng.uniform(-1, 1, (b, w * c)).astype(np.float32),
        seed=rng.uniform(-1, 1, (b, r)).astype(np.float32),
    )
    # Guarantee collisions and a padding read even in the smallest case.
    feed["rows"][:, 1] = feed["rows"][:, 0]
    feed["indices"][:, :, :3] = [1, 1, 0]
    if plugin:
        from direct import Executable

        with Executable(probe["artifact"], plugin) as program:
            got = program(feed)
    else:
        from host import Runtime, load_module

        program = load_module(probe["artifact"], Runtime(backend="cpu"), strict=True)
        got = {name: np.asarray(value) for name, value in program(feed).items()}
    for lane in range(b):
        item = {key: val[lane] for key, val in feed.items()}
        layout = _layout(
            item["data"],
            item["rows"],
            item["indices"],
            item["cot"],
            item["tangent"],
            offset,
        )
        projection = _projection(item["x"], item["w"], item["labels"], item["seed"])
        for k, expected in layout.items():
            np.testing.assert_array_equal(
                got[k][lane], expected, err_msg=f"{k} lane={lane}"
            )
        for k, expected in projection.items():
            np.testing.assert_allclose(
                got[k][lane],
                expected,
                rtol=1e-5,
                atol=1e-6,
                equal_nan=False,
                err_msg=f"{k} lane={lane}",
            )
    return {probe["names"][i] for i in probe["tags"]}, set(probe["names"])


def check_cases(seed, cases, plugin=None):
    """Count tags on successfully checked traces. A tag may cover multiple operations."""
    if cases <= 0 or seed < 0:
        raise ValueError("need a nonnegative seed and positive case count")
    observed = set()
    for i in range(seed, seed + cases):
        try:
            reached, names = check_seed(i, plugin)
            observed.update(reached)
        except Exception as error:
            error.add_note(
                f"Replay with python integrations/levanter/test_properties.py --seed {i} --cases 1"
                + (f" --pjrt-plugin {plugin}" if plugin else "")
            )
            raise
    return dict(
        seed=seed,
        cases=cases,
        traced=sorted(observed),
        missing=sorted(names - observed),
    )


# These operations need separate programs, for example an FFI registration,
# mesh or linked kernel. This mapping is a test index, never a trace counter.
BOUNDARIES = {
    "test_indexing.IndexingTests.test_bitcast_and_compare_signed_and_unsigned": [
        "Bitcast"
    ],
    "test_partition.PartitionTests.test_sharded_update_loop": ["Constraint"],
    "test_ffi.ForeignCallTests.test_masked_gate_and_parameter_pullback": ["CustomCall"],
    "test_runtime.RuntimeTests.test_layer_loop_matches_unrolled_gradients_and_updates": [
        "LoopValue"
    ],
    "test_mx_product.ProductTests.test_mixed_experts_and_shared_projection": [
        "MxProduct"
    ],
    "test_reference_kernels.ReferenceTests.test_complete_update": [
        "Custom",
        "Pullback",
        "Packed",
        "PackedGrad",
    ],
    "test_reference_kernels.ReferenceTests.test_low_precision_loss_and_both_partials": [
        "Objective"
    ],
}


def check_boundaries():
    """Run CPU numerical tests for operations outside the generated vmap probe."""
    suite = unittest.defaultTestLoader.loadTestsFromNames(list(BOUNDARIES))
    results = unittest.TextTestRunner().run(suite)
    if not results.wasSuccessful():
        raise SystemExit(1)
    skipped = {case.id(): why for case, why in results.skipped}
    return {
        name: dict(targets=tags, passed=name not in skipped, skipped=skipped.get(name))
        for name, tags in BOUNDARIES.items()
    }


class PrimitiveProperties(unittest.TestCase):
    def test_generated_transforms(self):
        check_cases(0, 4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument(
        "--boundaries",
        action="store_true",
        help="also run the separate numerical tests. Use at least four CPU devices for the sharding check",
    )
    parser.add_argument(
        "--pjrt-plugin", help="use this trusted CPU library instead of JAX"
    )
    args = parser.parse_args()
    if args.pjrt_plugin and args.boundaries:
        parser.error("--boundaries exercises JAX-only bindings and sharding")
    result = check_cases(args.seed, args.cases, args.pjrt_plugin)
    if args.boundaries:
        result["boundary_checks"] = check_boundaries()
    print(json.dumps(result))
