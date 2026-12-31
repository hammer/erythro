"""Compare Erythro's sharded QB router against the pinned Belay release."""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.fast_track.model import (
    GrugModelConfig,
    MoEMLP,
    _QB_HIST_BINS,
    _small_top_k,
)
from experiments.grug.fast_track.qb_balancing import qb_beta_hist
from jax.sharding import NamedSharding, PartitionSpec as P
from levanter.grug.sharding import compact_grug_mesh

from host import Runtime, jit


def oracle(experts, k, mesh):
    cfg = GrugModelConfig(
        hidden_dim=16,
        intermediate_dim=16,
        latent_dim=None,
        num_experts=experts,
        num_experts_per_token=k,
    )
    mlp = MoEMLP.init(cfg, key=jax.random.key(0))

    def route(logits, bias, cot):
        scores, order = _small_top_k(logits + bias, k + 1)
        margin = logits - scores[:, -1:]
        beta, lo, hi = qb_beta_hist(
            margin,
            mesh.abstract_mesh,
            target_share=k / experts,
            num_experts=experts,
            n_bins=_QB_HIST_BINS,
            batch_axes=("data",),
        )
        ids = order[:, :-1]

        def combine(x):
            return mlp._combine_weights(jnp.take_along_axis(x, ids, axis=1))

        weights, back = jax.vjp(combine, logits)
        return dict(
            bias=-beta,
            min=lo,
            max=hi,
            routes=ids,
            weights=weights,
            dlogits=back(cot)[0],
        )

    return jax.jit(route)


def compare(tokens, experts, k):
    config = dict(tokens=tokens, experts=experts, k=k, devices=jax.local_device_count())
    fn = jit("router", json.dumps(config), runtime=Runtime(jax.default_backend()))
    mesh = compact_grug_mesh()
    with jax.set_mesh(mesh):
        oracle_fn = oracle(experts, k, mesh)
        sharded = NamedSharding(mesh, P("data", None))
        replicated = NamedSharding(mesh, P(None))
        rng = np.random.default_rng(1)
        bias = np.zeros(experts, np.float32)
        expected_bias = jax.device_put(bias, replicated)
        errors = {}
        for step in range(5):
            logits = rng.standard_normal((tokens, experts), dtype=np.float32)
            if step == 0:
                logits.fill(0.0)
            elif step == 1:
                # Different shards set the extreme values of the global range.
                logits[0, 0] = -8
                logits[-1, -1] = 11
            elif step == 3:
                logits[:, :k] += 5
            cot = rng.standard_normal((tokens, k), dtype=np.float32)
            expected = oracle_fn(
                jax.device_put(logits, sharded),
                expected_bias,
                jax.device_put(cot, sharded),
            )
            result = fn(dict(logits=logits, bias=bias, cot=cot))
            bias, expected_bias = result["bias"], expected["bias"]
            for name, ref in jax.device_get(expected).items():
                value = np.asarray(result[name])
                if name == "routes":
                    np.testing.assert_array_equal(value, ref)
                else:
                    np.testing.assert_allclose(
                        value,
                        ref,
                        rtol=1e-5,
                        atol=1e-5,
                        equal_nan=False,
                        err_msg=f"{name} at step {step}",
                    )
                errors[name] = max(
                    errors.get(name, 0.0), float(np.max(abs(value - ref)))
                )
        hlo = fn.compiled.hlo_modules()[0].to_string()
        print(
            json.dumps(
                dict(
                    **config,
                    backend=jax.default_backend(),
                    max_abs=errors,
                    all_gathers=hlo.count(" all-gather("),
                    all_reduces=hlo.count(" all-reduce("),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=4096)
    args = parser.parse_args()
    for e, k in [(128, 4), (384, 8)]:
        compare(args.tokens, e, k)
