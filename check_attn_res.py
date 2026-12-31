"""Check eight Block AttnRes sums, running partials and 33 gate queries against Grug."""

import jax
import numpy as np
from experiments.grug.fast_track import model
from jax.sharding import NamedSharding, PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from host import Runtime, jit


def oracle(x, branches, queries):
    blocks, logits = (), ()
    partial = x
    for i in range(32):
        if i % 4 == 0:
            blocks += (partial,)
            logits += (
                model._logit_rows(
                    model._attn_res_source_logits(partial, queries[i:], 1e-5)
                ),
            )
            partial = None
        mixed, _, _ = model._attn_res_mix(
            blocks, logits, partial, queries, i, 1e-5, plain_sum=False
        )
        delta = branches[i] + 0.125 * jax.nn.silu(mixed)
        partial = delta if partial is None else partial + delta
    return model._attn_res_mix(
        blocks, logits, partial, queries, 32, 1e-5, plain_sum=False
    )[0]


@jax.jit
def reference(x, branches, queries, cot):
    result, pullback = jax.vjp(oracle, x, branches, queries)
    dx, db, dq = pullback(cot)
    return dict(result=result, dx=dx, dbranches=db, dqueries=dq)


def run(mesh):
    layouts = {
        "x": P(model._BATCH_AXES, None, None),
        "cot": P(model._BATCH_AXES, None, None),
        "queries": P(None, None),
        "branches": P(None, model._BATCH_AXES, None, None),
    }
    fn = jit("attn-res", runtime=Runtime(jax.default_backend()))
    errors = {}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        data = {
            p.name: rng.normal(0, 0.3, p.shape).astype(np.float32) for p in fn.inputs
        }
        if seed == 0:
            data["queries"].fill(0.0)
        actual = fn(data)
        expected = reference(
            **{
                name: jax.device_put(value, NamedSharding(mesh, layouts[name]))
                for name, value in data.items()
            }
        )
        for key, target in expected.items():
            np.testing.assert_allclose(
                actual[key], target, atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=key
            )
            errors[key] = max(
                errors.get(key, 0.0),
                float(np.max(np.abs(np.asarray(actual[key]) - np.asarray(target)))),
            )
    print("Max absolute errors over 8 seeds", errors)


if __name__ == "__main__":
    # The Blood probe emits HIGHEST for every FP32 contraction.
    with (
        jax.default_matmul_precision("highest"),
        jax.set_mesh(mesh := compact_grug_mesh(replica_axis_size=1)),
    ):
        run(mesh)
