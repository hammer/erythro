"""Compare nested reverse loops with an independently unrolled JAX trace."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from host import jit


def compare(fn):
    rng = np.random.default_rng(37)
    for _ in range(4):
        feed = {
            p.name: (
                rng.integers(0, 2, size=p.shape, dtype=np.int32).astype(bool)
                if p.name == "enabled"
                else rng.normal(0, 0.5, p.shape).astype(np.float32)
            )
            for p in fn.inputs
        }

        def unrolled(h, weight, data):
            for i in range(2):
                for j in range(3):
                    y = jnp.sin(h @ weight[i, j] + data[i, j])
                    h = jnp.where(feed["enabled"][i, j, :, None], y, h)
            return h

        result, pullback = jax.vjp(unrolled, feed["state"], feed["weight"], feed["x"])
        dh, dw, dx = pullback(feed["cot"])
        expected = {"result": result, "grad/state": dh, "grad/weight": dw, "grad/x": dx}
        actual = fn(feed)
        for name, value in expected.items():
            np.testing.assert_allclose(
                actual[name], value, rtol=1e-5, atol=1e-5, equal_nan=False, err_msg=name
            )


class RecurrenceTests(unittest.TestCase):
    def test_nested_transform(self):
        compare(jit("recurrence"))

    @unittest.skipUnless(
        jax.local_device_count() >= 2, "use JAX_NUM_CPU_DEVICES=2 or more"
    )
    def test_partitioned_nested_transform(self):
        compare(jit("mesh-recurrence"))
