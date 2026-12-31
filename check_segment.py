"""Resume Grug after a Blood segment and compare every state leaf on CPU."""

import jax
import jax.numpy as jnp
import jmp
import numpy as np

import belay
from host import Runtime
from segment import AdamSegment


def check(mesh, scan):
    flags = "--tiny --compute fp32 --steps 8 --batch 16 --fresh --link-embedding --link-loss --link-attention".split()
    if scan:
        flags.append("--scan-layers")
    options = belay.parse_args(flags)
    model, config, recipe = belay.dense_recipe(options, mesh)
    config["precision"] = "HIGHEST"
    opt = recipe.build(belay.STEPS)
    mp = jmp.Policy(jnp.float32, jnp.float32, jnp.float32)
    data = list(belay.synthetic_batches(options, model, mesh, 0))
    state = jax.jit(
        lambda k: belay.train.initial_state(model, optimizer=opt, mp=mp, key=k)
    )(jax.random.key(43))
    leaves, tree = jax.tree.flatten(state)
    native, _ = belay.compile_grug(opt, mp, 1, tree, leaves, data[0], False)
    step, _ = belay.compile_erythro(
        config, Runtime(jax.default_backend()), mesh, options.attention
    )
    segment = AdamSegment(step, options, state)

    def advance(leaves, batches):
        for batch in batches:
            leaves, _, _ = native(leaves, batch)
        return leaves

    prefix = advance(leaves, data[:3])
    expected = advance([x.copy() for x in prefix], data[3:6])
    handoff, metrics = segment(tree.unflatten(prefix), data[3:6])
    actual, structure = jax.tree.flatten(handoff)
    if structure != tree:
        raise ValueError("Grug state tree changed")
    np.testing.assert_allclose(
        metrics["lr"],
        tree.unflatten(expected).opt_state.hyperparams["learning_rate"],
        atol=1e-10,
        rtol=1e-5,
    )

    def compare(control, observed):
        worst = 0.0
        for a, b in zip(control, observed, strict=True):
            if a.dtype != b.dtype or a.shape != b.shape or a.sharding != b.sharding:
                raise ValueError(f"layout changed: {a.sharding} -> {b.sharding}")
            if np.issubdtype(a.dtype, np.integer):
                np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=False)
            worst = max(worst, float(np.max(np.abs(np.asarray(a) - np.asarray(b)))))
        return worst

    at_switch = compare(expected, actual)
    final = compare(advance(expected, data[6:]), advance(actual, data[6:]))
    print(
        f"scan={scan} leaves={len(actual)} max_abs_switch={at_switch:.3g} max_abs_final={final:.3g}"
    )


if __name__ == "__main__":
    with (
        jax.default_matmul_precision("highest"),
        jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)),
    ):
        check(mesh, True)
        check(mesh, False)
