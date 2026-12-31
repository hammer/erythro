"""Check a Blood KDA state pass, composed with Grug chunk preparation, against token recurrence."""

import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.moe import kda

from host import jit


GROUPS, CHUNKS, SIZE, KEYS, VALUES = 2, 3, 32, 8, 4
LENGTH = CHUNKS * SIZE


def prepare(q, k, v, g, beta, segments):
    def split(x):
        return x.reshape(GROUPS, CHUNKS, SIZE, *x.shape[2:])

    q, k = kda._prepare_qk(q, k, use_qk_l2norm=False)
    qc, kc, vc, gc, bc = map(split, (q, k, v, g, beta))
    masks = kda._segment_masks(split(kda.doc_starts(segments)))
    return kda._chunk_prep_xla(qc, kc, kc, vc, gc, bc, jnp.einsum, None, SIZE, masks)


def oracle(q, k, v, g, beta, state, segments):
    return kda.recurrent_kda(
        q, k, v, g, beta, initial_state=state, use_qk_l2norm=False, segment_ids=segments
    )


def trial(fn, seed):
    rng = np.random.default_rng(seed)

    def sample(*shape):
        return rng.normal(size=shape).astype(np.float32)

    q, k = sample(2, GROUPS, LENGTH, KEYS)
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    v = sample(GROUPS, LENGTH, VALUES)
    g = rng.uniform(-0.05, 0, size=k.shape).astype(np.float32)
    beta = rng.uniform(0.1, 0.9, size=k.shape[:2]).astype(np.float32)
    state = sample(GROUPS, KEYS, VALUES)
    dout, ds = sample(*v.shape), sample(*state.shape)
    segments = np.zeros(beta.shape, np.int32)
    for start in (1, 31, 32, 33, 70):
        segments[0, start:] += 1

    args = (q, k, v, g, beta)
    (out, final), pullback = jax.vjp(jax.jit(oracle), *args, state, segments)
    expected = pullback((dout, ds))
    prep, prep_back = jax.vjp(jax.jit(prepare), *args, segments)
    # Grug uses [groups, chunks, ...] and Erythro scans the leading axis.
    feed = {
        name: np.asarray(value).swapaxes(0, 1) for name, value in prep._asdict().items()
    }
    feed["readout_seed"] = dout.reshape(GROUPS, CHUNKS, SIZE, VALUES).swapaxes(0, 1)
    feed["state"] = np.pad(state, ((0, 0), (0, 1), (0, 0)))
    feed["cot"] = np.pad(ds, ((0, 0), (0, 1), (0, 0)), constant_values=1.0)
    actual = fn(feed)
    dprep = kda.ChunkPrep(
        *(actual[f"grad/{name}"].swapaxes(0, 1) for name in prep._fields)
    )
    grads = (*prep_back(dprep)[:5], actual["grad/state"][:, :KEYS])
    got_out = actual["grad/readout_seed"].swapaxes(0, 1).reshape(out.shape)
    operands = (got_out, actual["result"][:, :KEYS], *grads)
    targets = (out, final, *expected[:6])
    errors = {}
    for name, value, target in zip(
        ("output", "state", "dq", "dk", "dv", "dg", "dbeta", "dstate"),
        operands,
        targets,
        strict=True,
    ):
        np.testing.assert_allclose(
            value, target, rtol=1e-5, atol=1e-5, equal_nan=False, err_msg=name
        )
        errors[name] = float(np.max(np.abs(value - target)))
    return errors


if __name__ == "__main__":
    fn = jit("kda-state")
    errors = [trial(fn, seed) for seed in range(8)]
    print(
        "Maximum absolute errors across 8 seeds",
        {name: max(e[name] for e in errors) for name in errors[0]},
    )
