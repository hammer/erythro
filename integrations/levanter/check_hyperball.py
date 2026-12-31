"""Compare grouped state, projection and updates on identical gradients across steps."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import jmp
import numpy as np
import optax

import belay
import hyperball
from host import jit


def check(mesh, schedule, power, scan, seed):
    steps = 12
    model = dataclasses.replace(
        belay.vanilla(),
        hidden_dim=16,
        head_dim=4,
        intermediate_dim=48,
        num_layers=2,
        vocab_size=32,
        initializer_std=0.125,
        max_seq_len=8,
        attn_output_gate=True,
        sublayer_gated_norm=True,
        embed_gated_norm=True,
        final_gated_norm=True,
        attn_res=not scan,
        sconv=True,
        gpu_attention="reference",
    )
    config, settings = hyperball.recipe(steps, 16, 8, 16, schedule, power)
    tx = hyperball.reference(config, steps, mesh)
    policy = jmp.Policy(jnp.float32, jnp.float32, jnp.float32)
    state = jax.jit(
        lambda key: belay.train.initial_state(model, optimizer=tx, mp=policy, key=key)
    )(jax.random.PRNGKey(seed))
    params = belay.named(jax.device_get(state.params), scan)
    ports = [dict(name=name, shape=w.shape) for name, w in params.items()]
    spec = dict(params=ports, optimizer=settings)
    step = jit("hyperball", json.dumps(spec), strict=True)
    current = belay.unpack(state, scan)
    rng = np.random.default_rng(seed + 1)

    @jax.jit(compiler_options={"xla_allow_excess_precision": False})
    def update(s, g):
        change, opt_state = tx.update(g, s.opt_state, s.params)
        return dataclasses.replace(
            s,
            params=optax.apply_updates(s.params, change),
            opt_state=opt_state,
            step=s.step + 1,
        )

    def sample(x):
        g = rng.normal(size=x.shape).astype(np.float32)
        return jax.device_put(g, x.sharding)

    worst = dict(params=0, mu=0, nu=0)
    for _ in range(steps):
        grads = jax.tree.map(sample, state.params)
        gradient = belay.named(jax.device_get(grads), scan)
        state = update(state, grads)
        result = jax.device_get(
            step(current | {"grad/" + k: g for k, g in gradient.items()})
        )
        current = {k: result[k] for k in current}
        expected = belay.unpack(state, scan)
        diff = belay.compare(expected, current)
        for group, scores in diff.items():
            worst[group] = max(worst[group], scores["relative_l2"])
        for key, metric in [("lr", "learning_rate"), ("adam_lr", "adam_lr")]:
            np.testing.assert_allclose(
                result[key], state.opt_state.hyperparams[metric], rtol=1e-5, atol=1e-10
            )
        for k, initial in params.items():
            if f"nu/{k}" in expected:
                np.testing.assert_allclose(
                    current[k], expected[k], atol=5e-6, rtol=1e-5, err_msg=k
                )
                if k != "lm_head.weight":
                    continue
            else:
                # The BF16 quintic magnifies differences in reduction order.
                delta = np.linalg.norm(current[k] - expected[k])
                if delta > 0.005 * np.linalg.norm(expected[k]):
                    raise AssertionError((k, delta))
            np.testing.assert_allclose(
                np.linalg.norm(current[k], axis=(-2, -1)),
                np.linalg.norm(initial, axis=(-2, -1)),
                rtol=1e-5,
                atol=1e-7,
                err_msg=k,
            )
    if worst["params"] > 0.001 or max(worst["mu"], worst["nu"]) > 1e-6:
        raise AssertionError(worst)
    print(schedule, power, scan, steps, worst, flush=True)


if __name__ == "__main__":
    mesh = belay.compact_grug_mesh(replica_axis_size=1)
    with jax.set_mesh(mesh):
        check(mesh, "linear", None, True, 17)
        check(mesh, "cosine", 2.0, False, 41)
