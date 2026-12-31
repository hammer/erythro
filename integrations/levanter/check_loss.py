"""Check the linked loss and both derivatives against dense NumPy equations."""

import json

import jax
import ml_dtypes
import numpy as np
from levanter.grug.sharding import compact_grug_mesh

from host import Runtime, emit, load_module
from packed import link_kernels


def dense(hidden, head, tokens, weights, z):
    x = hidden.astype(np.float64)
    w = head.astype(np.float64)
    labels = np.pad(tokens[:, 1:], ((0, 0), (0, 1)))
    logits = x @ w.T
    lse = np.logaddexp.reduce(logits, axis=-1)
    normalized = weights.astype(np.float64) / (weights.sum() or 1)
    target = np.take_along_axis(logits, labels[..., None], axis=-1)[..., 0]
    loss = ((lse - target + z * lse**2) * normalized).sum()
    g = np.exp(logits - lse[..., None]) * (1 + 2 * z * lse[..., None])
    np.put_along_axis(
        g,
        labels[..., None],
        np.take_along_axis(g, labels[..., None], axis=-1) - 1,
        axis=-1,
    )
    g *= normalized[..., None]
    return dict(
        loss=loss, dx=g @ w, dw=g.reshape(-1, len(w)).T @ x.reshape(-1, x.shape[-1])
    )


def check(mesh, compute, tile):
    rng = np.random.default_rng(453)
    dtype = ml_dtypes.bfloat16 if compute == "bf16" else np.float32
    b, s, d, v = 2 * mesh.size, 11, 16, 67
    config = dict(
        model=dict(batch=b, length=s, width=d, heads=4, kv_heads=2, vocab=v),
        z_loss=0.0001,
        compute=compute,
        linked_loss=True,
        vocab_tile=tile,
    )
    if mesh.size > 1:
        config["axes"] = [dict(name=k, size=n) for k, n in mesh.shape.items()]
    spec = json.loads(emit("objective", json.dumps(config)))
    run = load_module(
        link_kernels(spec, config, "reference", mesh),
        Runtime(backend=jax.default_backend()),
    )
    feed = dict(
        hidden=rng.normal(size=(b, s, d)).astype(dtype),
        head=rng.normal(scale=0.25, size=(v, d)).astype(dtype),
        tokens=rng.integers(0, v, size=(b, s), dtype=np.int32),
        weights=rng.choice([0, 0.25, 1], size=(b, s)).astype(np.float32),
    )
    feed["tokens"][:, 1] = v - 1
    for masked in (False, True):
        if masked:
            feed["weights"].fill(0)
        truth = dense(**feed, z=config["z_loss"])
        result = run(feed)
        errors = {}
        for name, ref in truth.items():
            val = np.asarray(result[name], np.float64)
            if masked:
                np.testing.assert_array_equal(val, ref)
            relative = np.linalg.norm(val - ref) / max(np.linalg.norm(ref), 1e-15)
            if not relative < (0.025 if compute == "bf16" else 1e-5):
                raise AssertionError((compute, tile, name, relative))
            errors[name] = float(relative)
        print(compute, tile, masked, errors, flush=True)


if __name__ == "__main__":
    with jax.set_mesh(mesh := compact_grug_mesh(replica_axis_size=1)):
        for compute in ("fp32", "bf16"):
            for tile in (8192, 32):
                check(mesh, compute, tile)
