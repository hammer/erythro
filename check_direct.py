"""Check direct CPU PJRT state and scoring, optionally against pinned JAX."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

import _erythro_pjrt as pjrt
from artifact import emit
from direct import Executable
from standalone import batch, examples, initial_state, parameters, programs


def check_io(plugin):
    """Check noncontiguous input, a bad dtype, port count and compiler error handling."""
    spec = json.loads(emit("diff"))
    fn = Executable(spec, plugin)
    x = np.arange(48, dtype=np.float32).reshape(2, 3, 8)[:, :, ::2] / 48
    v = np.zeros((2, 3, 8), np.float32)[:, :, ::2]
    feed = {"x": x, "v": v}
    # The plugin is initialized once, but buffers retain their own client even
    # after the Python runtime wrapper is gone. Foreign arguments must fail.
    x_copy = np.ascontiguousarray(x)
    other_buffer = pjrt.Runtime(str(plugin)).put(x_copy)
    restored = np.empty_like(x_copy)
    other_buffer.read(restored)
    np.testing.assert_array_equal(restored, x)
    with np.testing.assert_raises_regex(ValueError, "foreign PJRT buffer"):
        fn.program.run([other_buffer, fn.client.put(np.ascontiguousarray(v))])
    value = fn(feed)["hvp"]
    np.testing.assert_array_equal(value, np.zeros(value.shape))
    with np.testing.assert_raises(TypeError):
        fn.client.put(x.astype(">f4"))
    with np.testing.assert_raises(TypeError):
        value.buffer.read(np.empty(value.shape, dtype=object))
    with np.testing.assert_raises(TypeError):
        value.buffer.read(np.empty(value.shape, dtype=np.int32))
    with np.testing.assert_raises(TypeError):
        value.buffer.read(np.empty(x.size, dtype=np.float32))
    with np.testing.assert_raises(TypeError):
        fn(feed | {"v": v.astype(np.float64)})
    with np.testing.assert_raises(ValueError):
        Executable(spec | {"outputs": spec["outputs"][:-1]}, plugin)
    with np.testing.assert_raises(RuntimeError):
        Executable(spec | {"mlir": "invalid module"}, plugin)


def compare(left, right):
    """Check discrete decisions exactly and report the largest floating-point error."""
    if left.keys() != right.keys():
        raise AssertionError("different result names")
    maximum = 0
    for name, value in left.items():
        x, y = np.asarray(value), np.asarray(right[name])
        if x.shape != y.shape or x.dtype != y.dtype:
            raise AssertionError(f"different port types for {name}")
        if np.issubdtype(x.dtype, np.integer):
            np.testing.assert_array_equal(x, y, err_msg=name)
        else:
            x, y = x.astype(np.float64), y.astype(np.float64)
            np.testing.assert_allclose(
                x, y, rtol=2e-5, atol=2e-6, equal_nan=False, err_msg=name
            )
            maximum = max(maximum, float(np.max(np.abs(x - y))))
    return maximum


def check_sharding(plugin):
    """Gather non-leading splits and compare both activations and adjoints."""
    plain, sharded = [
        Executable(json.loads(emit(name)), plugin)
        for name in ("recurrence", "mesh-recurrence")
    ]
    rng = np.random.default_rng(37)
    feed = {
        p.name: (
            rng.integers(0, 2, size=p.shape).astype(bool)
            if p.name == "enabled"
            else rng.normal(0, 0.5, p.shape).astype(np.float32)
        )
        for p in plain.inputs
    }
    np.testing.assert_equal(sharded.program.partitions, 2)
    error = compare(plain(feed), sharded(feed))
    # A replicated argument has the same global shape but the wrong layout.
    with np.testing.assert_raises_regex(ValueError, "wrong sharding"):
        sharded.program.run([sharded.client.put(feed[p.name]) for p in sharded.inputs])
    with np.testing.assert_raises_regex(ValueError, "partition axis"):
        sharded.client.compile(json.loads(emit("diff"))["mlir"], 0, [0, -1], [], True)
    return error


def check_training(plugin, recipe, compare_jax):
    """Inspect all step outputs before allowing donation on the next update."""
    text = json.dumps(recipe)
    cfg = json.loads(emit("config", text))
    step, score = programs(cfg, text, "cpu", plugin)
    train, test = examples(cfg, 3, 41)
    scan = cfg["scan_layers"]
    state = initial_state(step, 17, scan)
    validation = batch(test)
    initial = score(parameters(state, scan) | validation)
    if compare_jax:
        # Keep the reference on one device to catch incorrect shard placement
        # or missing cross-device reductions even when both hosts use XLA.
        ref_cfg = cfg | dict(axes=[])
        ref_step, ref_score = programs(ref_cfg, json.dumps(ref_cfg), "cpu", None)
        ref_state = initial_state(ref_step, 17, scan)
        error = compare(initial, ref_score(parameters(ref_state, scan) | validation))
    for tokens in train:
        data = batch(tokens, cfg["microbatches"])
        updated = step(state | data)
        state = {name: updated[name] for name in state}
        if compare_jax:
            ref = ref_step(ref_state | data)
            error = max(error, compare(updated, ref))
            ref_state = {name: ref[name] for name in ref_state}
    final = score(parameters(state, scan) | validation)
    if float(state["step"]) != len(train) or not np.isfinite(float(final["loss"])):
        raise AssertionError("failed to complete three finite updates")
    if float(initial["loss"]) == float(final["loss"]):
        raise AssertionError("no change in held-out loss")
    v = cfg["model"]["variants"]
    for i in range(v["moe_dense_layers"], cfg["model"]["layers"]):
        if v["moe_experts"]:
            key = f"model.layers.{i}.mlp"
            routes = np.asarray(final[key + ".routes"])
            if np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
                raise AssertionError("repeated expert for one token")
            np.testing.assert_array_equal(
                final[key + ".counts"],
                np.bincount(routes.ravel(), minlength=v["moe_experts"]),
            )
    result = dict(
        initial=float(initial["loss"]), final=float(final["loss"]), outputs=len(updated)
    )
    if compare_jax:
        result["max_abs"] = max(
            error, compare(final, ref_score(parameters(ref_state, scan) | validation))
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-plugin", type=Path, required=True)
    parser.add_argument("--compare-jax", action="store_true")
    args = parser.parse_args()
    check_io(args.pjrt_plugin)
    mesh_error = check_sharding(args.pjrt_plugin)
    base = dict(compute="fp32", donate=True, audit=True, optimizer=dict(clip=0, b1=0))
    routes = dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8)
    moe = dict(model=dict(hidden=8, variants=routes))
    mesh = Path(__file__).parent / "rill/examples/mesh.json"
    recipes = {
        "dense": base,
        "mesh": json.loads(mesh.read_text())["training"],
        "moe": base | moe,
        "scan": base | moe | dict(microbatches=2, scan_layers=True),
        "bf16": base | moe | dict(compute="bf16"),
    }
    results = {
        name: check_training(args.pjrt_plugin, recipe, args.compare_jax)
        for name, recipe in recipes.items()
    }
    results["mesh_recurrence_max_abs"] = mesh_error
    forbidden = {"experiments.grug", "levanter", "marin"}
    if not args.compare_jax:
        forbidden.update(("jax", "jaxlib"))
    if forbidden.intersection(sys.modules):
        raise AssertionError(
            f"unexpected imports {forbidden.intersection(sys.modules)}"
        )
    print(json.dumps(results, allow_nan=False))
