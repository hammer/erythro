"""Check per-step sharding and carry donation against a direct recurrence."""

import json
import unittest

import jax
import numpy as np

from host import emit, jit


def example():
    rng = np.random.default_rng(901)
    x = rng.integers(-4, 4, size=(5, 8, 8)).astype(np.float32)
    weight = np.arange(8, dtype=np.float32)
    enabled = np.array([True, False, True, True, False])
    x[~enabled] = np.nan
    expected = weight.copy()
    for batch in x[enabled]:
        expected += 0.25 * (batch.mean(axis=0) - expected)
    return dict(weight=weight, x=x, enabled=enabled), expected


class PartitionTests(unittest.TestCase):
    @unittest.skipUnless(jax.local_device_count() >= 4, "use JAX_NUM_CPU_DEVICES=4")
    def test_sharded_update_loop(self):
        text = json.loads(emit("mesh-weight-scan"))["mlir"]
        self.assertEqual(text.count("sdy.sharding_constraint"), 2)
        for name in ("weight-scan", "mesh-weight-scan"):
            fn = jit(name)
            data, expected = example()
            args = fn.place(data)
            (out,) = fn.execute(args)
            np.testing.assert_array_equal(out, expected)
            self.assertTrue(args[0].is_deleted())
            self.assertFalse(args[1].is_deleted())
            self.assertFalse(args[2].is_deleted())
            if fn.mesh is not None:
                self.assertEqual(len(out.addressable_shards), 4)
                for shard in out.addressable_shards:
                    np.testing.assert_array_equal(shard.data, expected[shard.index])
