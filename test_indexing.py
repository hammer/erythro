"""Test Blood array transformations on JAX's CPU backend."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from host import jit


def indexed(x, y, ids):
    selected = jnp.concatenate((x, y), axis=1)[:, 1:7:2, :]
    padded = lax.pad(selected, 0.0, [(2, 1, 1), (0, 0, 0), (0, 0, 0)])
    return jnp.take_along_axis(padded, ids, axis=1)


def transforms(x, y, ids, cot, tangent):
    z, pullback = jax.vjp(lambda a, b: indexed(a, b, ids), x, y)
    dx, dy = pullback(cot)
    _, dz = jax.jvp(lambda a: indexed(a, y, ids), (x,), (tangent,))
    return dict(z=z, dx=dx, dy=dy, dz=dz)


class IndexingTests(unittest.TestCase):
    def test_repeated_indices_broadcasts_and_strided_transposes(self):
        fn = jit("indexing")
        rng = np.random.default_rng(47)
        # Exact dyadic inputs keep comparisons independent of scatter order.
        data = {
            p.name: (
                rng.integers(0, 3, size=p.shape, dtype=np.int32)
                if p.name == "ids"
                else rng.integers(-32, 32, size=p.shape).astype(np.float32) / 8
            )
            for p in fn.inputs
        }
        actual = fn(data)
        expected = jax.vmap(jax.vmap(transforms))(**data)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
