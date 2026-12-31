"""Check direct CPU PJRT state and scoring, optionally against pinned JAX."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys

import numpy as np

from artifact import ROOT, emit
from direct import Executable
from standalone import batch, examples, initial_state, parameters, programs


def check_io(plugin):
    """Check noncontiguous input, a bad dtype, port count and compiler error handling."""
    spec = json.loads(emit("diff"))
    x = np.arange(48, dtype=np.float32).reshape(2, 3, 8)[:, :, ::2] / 48
    v = np.zeros((2, 3, 8), np.float32)[:, :, ::2]
    feed = {"x": x, "v": v}
    with Executable(spec, plugin) as fn:
        np.testing.assert_array_equal(fn(feed)["hvp"], np.zeros(x.shape))
        for bad in (x.astype(">f4"), x.astype(np.float64), x.reshape(-1)):
            with np.testing.assert_raises(TypeError):
                fn(feed | {"x": bad})
        for bad in ({"x": x}, feed | {"unused": x}):
            with np.testing.assert_raises(ValueError):
                fn(bad)
        # A rejected feed must not corrupt framing for the next update.
        out = fn({"x": np.zeros_like(x), "v": np.ones_like(x)})
        np.testing.assert_array_equal(out["loss"], [9.0, 9.0])
        np.testing.assert_array_equal(out["hvp"], np.full(x.shape, 6.0))
    for invalid in ({"outputs": spec["outputs"][:-1]}, {"mlir": "invalid module"}):
        with np.testing.assert_raises(RuntimeError), Executable(spec | invalid, plugin):
            pass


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
    plain_spec = json.loads(emit("recurrence"))
    mesh_spec = json.loads(emit("mesh-recurrence"))
    with (
        Executable(plain_spec, plugin) as plain,
        Executable(mesh_spec, plugin) as sharded,
    ):
        rng = np.random.default_rng(37)
        feed = {
            p.name: (
                rng.integers(0, 2, size=p.shape).astype(bool)
                if p.name == "enabled"
                else rng.normal(0, 0.5, p.shape).astype(np.float32)
            )
            for p in plain.inputs
        }
        np.testing.assert_equal(sharded.partitions, 2)
        error = compare(plain(feed), sharded(feed))
    # Removing the mesh leaves the partitioned port annotations invalid.
    with (
        np.testing.assert_raises(RuntimeError),
        Executable(mesh_spec | {"mesh": []}, plugin),
    ):
        pass
    return error


def check_training(plugin, recipe, compare_jax):
    """Inspect all step outputs before allowing donation on the next update."""
    text = json.dumps(recipe)
    cfg = json.loads(emit("config", text))
    with ExitStack() as workers:
        step, score = programs(cfg, text, "cpu", plugin, workers=workers)
        return run_training(cfg, step, score, compare_jax)


def run_training(cfg, step, score, compare_jax):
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
    all_recipes = ("dense", "mesh", "moe", "scan", "bf16")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-plugin", type=Path, required=True)
    parser.add_argument("--compare-jax", action="store_true")
    parser.add_argument("--recipes", nargs="+", choices=all_recipes)
    args = parser.parse_args()
    check_io(args.pjrt_plugin)
    mesh_error = check_sharding(args.pjrt_plugin)
    base = dict(compute="fp32", donate=True, audit=True, optimizer=dict(clip=0, b1=0))
    routes = dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8)
    moe = dict(model=dict(hidden=8, variants=routes))
    mesh = ROOT / "examples/recipes/mesh.json"
    recipes = {
        "dense": base,
        "mesh": json.loads(mesh.read_text())["training"],
        "moe": base | moe,
        "scan": base | moe | dict(microbatches=2, scan_layers=True),
        "bf16": base | moe | dict(compute="bf16"),
    }
    selected = args.recipes or list(recipes)
    if args.compare_jax or len(selected) == 1:
        results = {
            name: check_training(args.pjrt_plugin, recipes[name], args.compare_jax)
            for name in selected
        }
    else:
        workers = min(len(selected), os.cpu_count() or 1)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                name: pool.submit(check_training, args.pjrt_plugin, recipes[name], False)
                for name in selected
            }
            results = {name: futures[name].result() for name in selected}
    results["mesh_recurrence_max_abs"] = mesh_error
    forbidden = {"experiments.grug", "levanter", "marin"}
    if not args.compare_jax:
        forbidden.update(("jax", "jaxlib"))
    if forbidden.intersection(sys.modules):
        raise AssertionError(
            f"unexpected imports {forbidden.intersection(sys.modules)}"
        )
    print(json.dumps(results, allow_nan=False))
