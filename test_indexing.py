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

    def test_bitcast_and_compare_signed_and_unsigned(self):
        x = np.array([[-0.0, 0.0, -2.5], [10.25, -np.inf, np.inf]], dtype=np.float32)
        words = np.array(
            [[0, 2**31, 2**32 - 1], [1, 2**31, 2**32 - 1]], dtype=np.uint32
        )
        wide = np.array(
            [[-(2**63), -1, 2**63 - 1], [2**32, 0, 2**32 - 1]], dtype=np.int64
        )
        data = dict(x=x, words=words, wide=wide)
        with jax.enable_x64():
            fn = jit("bits")
            actual = fn(data)
            bits = lax.bitcast_convert_type(x, jnp.uint32)
            np.testing.assert_array_equal(actual["bits"], bits)
            np.testing.assert_array_equal(np.signbit(actual["restored"]), np.signbit(x))
            np.testing.assert_array_equal(actual["restored"], x)
            np.testing.assert_array_equal(actual["below"], bits < words)
            np.testing.assert_array_equal(
                actual["pair"], lax.bitcast_convert_type(wide, jnp.uint32)
            )
            np.testing.assert_array_equal(actual["roundtrip"], wide)
            np.testing.assert_array_equal(actual["signed"], wide < words)
            np.testing.assert_array_equal(actual["dx"], np.zeros_like(x))
        with (
            jax.enable_x64(False),
            self.assertRaisesRegex(ValueError, "JAX_ENABLE_X64"),
        ):
            fn(data)
