"""Check an expert-parallel routed MLP against an independent dense reference."""

import argparse
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from experts import routed_mlp
from host import Runtime, load_module


def batch(tokens, experts, k, width, hidden):
    """Evenly spread distinct groups of K experts across all sending devices."""
    groups = experts // k
    rng = np.random.default_rng(7)

    def sample(shape, scale):
        return rng.normal(0, scale, shape).astype(np.float32)

    x = sample((tokens, width), 0.02)
    x[np.arange(tokens), np.arange(tokens) % groups] += 1
    router = sample((width, experts), 0.02)
    router[np.arange(experts) % groups, np.arange(experts)] += 1
    return dict(
        x=x,
        router=router,
        bias=sample((experts,), 0.02),
        gate_up=sample((experts, width, hidden * 2), 0.1),
        down=sample((experts, hidden, width), 0.1),
        cot=sample((tokens, width), 0.1),
    )


def dense(feed, keep):
    """Differentiate local FP32 SwiGLU with gathered expert parameters."""

    def forward(x, router, gate_up, down, bias, cot, keep):
        k = keep.shape[1]
        logits = x @ router
        _, ids = jax.lax.top_k(logits + bias, k)
        w = jax.nn.sigmoid(jnp.take_along_axis(logits, ids, axis=1))
        w = w * (2.5 / (w.sum(axis=1, keepdims=True) + 1e-9))
        gu = jnp.einsum("td,tkdh->tkh", x, gate_up[ids])
        g, u = jnp.split(gu, 2, axis=-1)
        outputs = jnp.einsum("tkh,tkhd->tkd", jax.nn.silu(g) * u, down[ids])
        y = jnp.sum((w * keep)[..., None] * outputs, axis=1)
        return (y * cot).sum(), (y, ids)

    f = jax.jit(jax.value_and_grad(forward, argnums=(0, 1, 2, 3), has_aux=True))
    (_, (y, ids)), (dx, dr, dg, dd) = f(
        feed["x"],
        feed["router"],
        feed["gate_up"],
        feed["down"],
        feed["bias"],
        feed["cot"],
        keep,
    )
    return dict(routes=ids, output=y, dx=dx, drouter=dr, dgate_up=dg, ddown=dd)


def validate(fn, feed, keep):
    result = jax.device_get(fn(feed))
    dropped = int(np.sum(~keep))
    if int(result["dropped"]) != dropped:
        raise AssertionError(f"expected {dropped} drops, got {result['dropped']}")
    if not all(np.isfinite(value).all() for value in result.values()):
        raise AssertionError("nonfinite result")
    errors = {}
    for key, target in jax.device_get(dense(feed, keep)).items():
        value = result[key]
        if key == "routes":
            np.testing.assert_array_equal(value, target)
        else:
            np.testing.assert_allclose(
                value, target, atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=key
            )
        errors[key] = float(np.max(abs(value - target)))
    counts = np.bincount(result["routes"].ravel(), minlength=feed["router"].shape[-1])
    np.testing.assert_array_equal(result["counts"], counts)
    return dict(max_abs=errors, drops=dropped, load=float(result["load"]))


def overloaded_mask(implementation, devices, tokens, experts, k, capacity):
    """Given all tokens choose the first K experts in order, predict surviving slots."""
    row, slot = np.indices((tokens, k))
    if implementation == "ragged_all_to_all":
        # All chosen experts live in the first of two receiver chunks. Within
        # that chunk priority is expert first, then sender and local row.
        limit = math.ceil(capacity * tokens * k / devices / 2)
        return slot * tokens + row < limit
    # The sender packs each destination in row-major order. Receivers then
    # give each expert its own allocation, round-robin over sender ranks.
    local = tokens // devices
    sender = row % local * k + slot
    receiver = row % local * devices + row // local
    return (sender < math.ceil(capacity * local * k / devices)) & (
        receiver < math.ceil(capacity * tokens * k / experts)
    )


def compare(experts, k, implementation, lower_only):
    devices = jax.local_device_count()
    tokens = 96 * devices
    width, hidden = 64, 32
    runtime = Runtime(jax.default_backend())
    capacity = 1.05
    spec = routed_mlp(
        runtime,
        devices=devices,
        experts=experts,
        k=k,
        tokens=tokens,
        width=width,
        hidden=hidden,
        implementation=implementation,
        capacity_factor=capacity,
    )
    with mlir.make_ir_context():
        source = str(ir.Module.parse(spec["mlir"]))
    report = dict(
        devices=devices,
        backend=runtime.backend,
        experts=experts,
        k=k,
        tokens=tokens,
        implementation=implementation,
        ragged_calls=source.count("ragged_all_to_all"),
        manual=source.count("sdy.manual_computation"),
        capacity=capacity,
        lower_only=lower_only,
    )
    if lower_only:
        print(json.dumps(report), flush=True)
        return

    fn = load_module(spec, runtime)
    feed = batch(tokens, experts, k, width, hidden)
    report["balanced"] = validate(fn, feed, np.ones((tokens, k), bool))
    feed["bias"][:k] = 10 + 4 * np.arange(k, 0, -1)
    keep = overloaded_mask(implementation, devices, tokens, experts, k, capacity)
    report["overloaded"] = validate(fn, feed, keep)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--implementation",
        choices=("fixed_pooled_wave_all_to_all", "ragged_all_to_all"),
        default="fixed_pooled_wave_all_to_all",
    )
    parser.add_argument("--lower-only", action="store_true")
    args = parser.parse_args()
    if jax.local_device_count() not in (2, 4, 8):
        parser.error(
            "use 2, 4 or 8 local devices for the balanced and overloaded fixtures"
        )
    with jax.default_matmul_precision("highest"):
        for experts, k in [(128, 4), (384, 8)]:
            compare(experts, k, args.implementation, args.lower_only)
