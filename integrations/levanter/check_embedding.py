"""Exercise a symbolic pullback that does local scatter before rounding."""

import json

import jax
import ml_dtypes
import numpy as np
from experiments.grug.fast_track.model import _embedding_gather
from levanter.grug.sharding import compact_grug_mesh

from host import Runtime, emit, load_module
from packed import link_kernels


def check(mesh):
    b, n, d, v = mesh.size * 2, 257, 16, 32
    config = dict(
        model=dict(batch=b, length=n, width=d, vocab=v, heads=4, kv_heads=2),
        linked_embedding=True,
        compute="bf16",
    )
    if mesh.size > 1:
        config["axes"] = [dict(name=k, size=size) for k, size in mesh.shape.items()]
    spec = json.loads(emit("embedding-vjp", json.dumps(config)))
    fn = load_module(
        link_kernels(spec, config, "reference", mesh),
        Runtime(backend=jax.default_backend()),
    )
    rng = np.random.default_rng(131)
    ids = rng.integers(0, v, (b, n), dtype=np.int32)
    ids[:, :200] = 0
    # Dyadic values keep the FP32 scatter exact in any addition order.
    cot = rng.integers(-50, 51, (b, n, d)).astype(ml_dtypes.bfloat16)
    table = rng.normal(size=(v, d)).astype(ml_dtypes.bfloat16)
    feed = dict(table=table, tokens=ids, hidden=cot)
    answer = fn(feed)

    @jax.jit
    def reference(table, ids, dy):
        y, backward = jax.vjp(lambda x: _embedding_gather(x, ids), table)
        return y, backward(jax.sharding.reshard(dy, jax.typeof(y).sharding))[0]

    args = {p.name: x for p, x in zip(fn.inputs, fn.place(feed), strict=True)}
    y, dw = reference(args["table"], args["tokens"], args["hidden"])
    np.testing.assert_array_equal(answer["dx"], y)
    np.testing.assert_array_equal(answer["dw"], dw)
    np.testing.assert_array_equal(answer["dx"], table[ids])
    # A global FP32 scatter would round only after the cross-shard sum.
    wide = np.zeros((v, d), dtype=np.float32)
    np.add.at(wide, ids, cot.astype(np.float32))
    print(
        "exact Grug match",
        mesh.size,
        "shards, differing from global FP32",
        np.count_nonzero(np.asarray(dw) != np.asarray(wide).astype(table.dtype)),
    )


if __name__ == "__main__":
    with jax.set_mesh(mesh := compact_grug_mesh(replica_axis_size=1)):
        check(mesh)
