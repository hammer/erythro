"""Standalone numerical tests. Run with python -m unittest discover -s integrations/levanter -p test_core.py."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from host import jit


def objective(x):
    gram = x @ x.T
    return jnp.sum(jnp.exp(jnp.sin(gram) * jnp.cos(gram)))


class TransformTests(unittest.TestCase):
    def test_mapped_hessian_product(self):
        fn = jit("diff")
        rng = np.random.default_rng(138)
        for _ in range(8):
            x, v = rng.uniform(-0.5, 0.5, (2, 2, 3, 4)).astype(np.float32)
            got = fn({"x": x, "v": v})
            grad = jax.grad(objective)
            expected = jax.vmap(lambda z, t: jax.jvp(grad, (z,), (t,))[1])(x, v)
            np.testing.assert_allclose(
                got["loss"], jax.vmap(objective)(x), atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(
                got["grad"], jax.vmap(grad)(x), atol=1e-5, rtol=1e-5
            )
            np.testing.assert_allclose(got["hvp"], expected, atol=1e-5, rtol=1e-5)

    def test_scatter_accumulates_repeated_indices(self):
        fn = jit("embedding", strict=True)
        tokens = (np.arange(64, dtype=np.int32) % 11).reshape(4, 16)
        table = np.arange(4096, dtype=np.float32).reshape(128, 32)
        cot = np.ones((4, 16, 32), dtype=jnp.bfloat16)
        actual = fn({"tokens": tokens, "table": table, "cot": cot})
        expected = np.zeros_like(table)
        np.add.at(expected, tokens, 1)
        np.testing.assert_array_equal(
            actual["output"], table.astype(jnp.bfloat16)[tokens]
        )
        np.testing.assert_array_equal(actual["grad"], expected)

    def test_confident_loss_is_invariant_to_a_common_offset(self):
        fn = jit("margin")
        for c in (0, 1024, 65536):
            got = fn(
                dict(
                    x=np.ones((1, 1), np.float32),
                    w=np.array([[c, c - 12]], np.float32),
                    ids=np.array([0], np.int32),
                    weight=np.ones(1, np.float32),
                )
            )
            np.testing.assert_allclose(
                got["loss"], np.log1p(np.exp(-12)), atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                got["dx"][0, 0], -12 / (np.exp(12) + 1), atol=1e-9, rtol=0
            )

    def test_disabled_batches_leave_adam_state_intact(self):
        fn = jit("scan")
        rng = np.random.default_rng(10)
        data = {}
        for p in fn.inputs:
            if p.name == "enabled":
                data[p.name] = np.zeros(p.shape, dtype=bool)
            elif p.name in ("tokens", "segments"):
                data[p.name] = np.zeros(p.shape, dtype=np.int32)
            elif p.name == "weights":
                data[p.name] = np.full(p.shape, np.nan, dtype=np.float32)
            else:
                data[p.name] = rng.standard_normal(p.shape, dtype=np.float32)
        for name, value in fn(data).items():
            np.testing.assert_array_equal(value, data[name])
