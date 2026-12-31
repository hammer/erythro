"""Exercise the packed kernel boundary on one host before running Belay."""

import argparse
import json
import re

import jax
import ml_dtypes
import numpy as np
from levanter.grug.sharding import compact_grug_mesh

from host import Runtime, emit, load_module
from packed import link_kernels


def dense(feed, window=None):
    """Independent FP32 causal softmax and analytic pullback, per example."""
    s = feed["segments"]
    q, k, v, cot = [
        feed[key].astype(np.float32).transpose(0, 2, 1, 3)
        for key in ("q", "k", "v", "cot")
    ]
    groups = q.shape[1] // k.shape[1]
    scale = np.float32(q.shape[-1] ** -0.5)
    key = np.repeat(k, groups, axis=1)
    value = np.repeat(v, groups, axis=1)
    mask = np.tril(s[:, :, None] == s[:, None, :])[:, None]
    if window:
        mask = np.triu(mask, 1 - window)
    scores = np.where(mask, (q * scale) @ key.swapaxes(-1, -2), -np.inf)
    numer = np.exp(scores - scores.max(-1, keepdims=True))
    weights = numer / numer.sum(-1, keepdims=True)
    dw = cot @ value.swapaxes(-1, -2)
    ds = weights * (dw - (weights * dw).sum(-1, keepdims=True))

    def reduce_groups(x):
        return x.reshape(k.shape[:2] + (groups,) + k.shape[2:]).sum(2)

    result = dict(
        y=weights @ value,
        dq=(ds @ key) * scale,
        dk=reduce_groups(ds.swapaxes(-1, -2) @ (q * scale)),
        dv=reduce_groups(weights.swapaxes(-1, -2) @ cot),
    )
    return {name: x.transpose(0, 2, 1, 3) for name, x in result.items()}


def score_shapes(executable, length):
    """Find explicit tensors with two sequence axes in the optimized HLO."""
    shapes = set()
    for module in executable.compiled.hlo_modules():
        for shape in re.findall(
            r"\b(?:pred|[suf]\d+|bf16)\[([0-9,]+)\]", module.to_string()
        ):
            if shape.split(",").count(str(length)) >= 2:
                shapes.add(shape)
    return sorted(shapes)


def probe(mesh, backend, length, window=None):
    gpu = backend == "gpu_fa4_cute"
    if gpu != (jax.default_backend() == "gpu"):
        raise ValueError("select the reference on CPU or gpu_fa4_cute on GPU")
    batch = 2 * mesh.size
    width = 128 if gpu else 8
    shape = dict(batch=batch, length=length, heads=4, kv_heads=2, width=4 * width)
    if window:
        shape["variants"] = dict(sliding_window=window)
    config = dict(model=shape, compute="bf16" if gpu else "fp32")
    if mesh.size > 1:
        config["axes"] = [dict(name=k, size=v) for k, v in mesh.shape.items()]
    rng = np.random.default_rng(81)
    positions = np.arange(length)
    # One-token segments, unequal boundaries, a full row and repeated vectors.
    segments = np.stack(
        [
            np.searchsorted([1, length // 3, length - 1], positions, side="right"),
            np.zeros_like(positions),
        ]
    )
    feed = dict(segments=np.tile(segments, (mesh.size, 1)).astype(np.int32))
    for key, h in [("q", 4), ("k", 2), ("v", 2), ("cot", 4)]:
        x = rng.standard_normal((batch, length, h, width)).astype(
            ml_dtypes.bfloat16 if gpu else np.float32
        )
        x[:, 3] = x[:, 2]
        feed[key] = x
    reference = dense(feed, window)
    for linked in [False, True]:
        config["linked_attention"] = linked
        spec = json.loads(emit("packed", json.dumps(config)))
        if linked:
            spec = link_kernels(spec, config, backend, mesh)
        exe = load_module(spec, Runtime(jax.default_backend()))
        outputs = jax.device_get(exe(feed))
        shapes = score_shapes(exe, length)
        errors = {}
        for name, expected in reference.items():
            value = outputs[name].astype(np.float32)
            diff = abs(value - expected)
            norm = np.linalg.norm(expected)
            relative = (
                float(np.linalg.norm(diff) / norm)
                if norm
                else float(np.linalg.norm(diff))
            )
            errors[name] = dict(
                max_abs=float(diff.max()),
                mean_abs=float(diff.mean()),
                relative_l2=relative,
            )
        print(
            json.dumps(
                dict(
                    linked=linked,
                    backend=backend,
                    devices=mesh.size,
                    shape=shape,
                    full_scores=shapes,
                    errors=errors,
                )
            ),
            flush=True,
        )
        if gpu and linked and shapes:
            raise AssertionError(f"full scores in FA4 graph: {shapes}")
        for name, error in errors.items():
            if not error["relative_l2"] < (0.04 if gpu else 1e-5):
                raise AssertionError((name, error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=["reference", "gpu_fa4_cute"], default="reference"
    )
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--sliding-window", type=int)
    args = parser.parse_args()
    if args.sliding_window is not None and args.sliding_window < 1:
        parser.error("window must be positive")
    if not 16 <= args.length <= 512 or args.length == 128:
        parser.error(
            "choose 16–512 positions, distinct from the GPU head dimension 128"
        )
    with jax.set_mesh(mesh := compact_grug_mesh(replica_axis_size=1)):
        probe(mesh, args.backend, args.length, args.sliding_window)
