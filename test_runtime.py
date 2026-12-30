"""Check real aliasing, precision and placement with one or more local devices."""

import json
import unittest

import jax
import numpy as np

from host import Runtime, emit, jit


def sample(fn):
    rng = np.random.default_rng(47)
    feed = {}
    for p in fn.inputs:
        if p.name == "tokens":
            data = rng.integers(0, 32, size=p.shape, dtype=np.int32)
        elif p.name == "segments":
            data = np.zeros(p.shape, np.int32)
        elif p.name == "weights":
            data = np.ones(p.shape, np.float32)
        elif p.name.startswith(("mu/", "nu/")) or p.name == "step":
            data = np.zeros(p.shape, np.float32)
        else:
            data = rng.normal(0, 0.2, size=p.shape).astype(np.float32)
        feed[p.name] = data
    return feed


class RuntimeTests(unittest.TestCase):
    def test_aliases_follow_names_across_reordered_outputs(self):
        runtime = Runtime(device_ids=(jax.local_devices()[-1].id,))
        baseline = jit("train", "{}", strict=True, runtime=runtime)
        donated = jit("train", '{"donate":true}', strict=True, runtime=runtime)
        self.assertEqual(
            baseline.compiled.get_compiled_memory_stats().alias_size_in_bytes, 0
        )
        self.check_steps(baseline, donated)

    def check_steps(self, baseline, donated):
        original = sample(baseline)
        batch = {k: original[k] for k in ("tokens", "segments", "weights")}
        state = original
        other = original
        self.assertGreater(
            donated.compiled.get_compiled_memory_stats().alias_size_in_bytes, 0
        )
        for _ in range(2):
            expected = baseline(state)
            args = donated.place(other)
            got = dict(
                zip(
                    (p.name for p in donated.outputs),
                    donated.execute(args),
                    strict=True,
                )
            )
            jax.block_until_ready(got)
            for buf, p in zip(args, donated.inputs, strict=True):
                self.assertEqual(buf.is_deleted(), p.name not in batch)
            for k, value in expected.items():
                np.testing.assert_allclose(
                    got[k], value, atol=1e-5, rtol=1e-5, err_msg=k, equal_nan=False
                )
            state = {k: expected[k] for k in original.keys() - batch.keys()} | batch
            other = {k: got[k] for k in original.keys() - batch.keys()} | batch

    @unittest.skipUnless(
        jax.local_device_count() >= 2, "run with JAX_NUM_CPU_DEVICES=2 or more"
    )
    def test_sharded_donation(self):
        axes = [
            dict(name=k, size=2 if k == "samples" else 1)
            for k in ("replica_dcn", "samples", "context", "expert", "model")
        ]
        cfg = dict(axes=axes, batch_axis="samples", fsdp=True, compute="fp32")
        self.check_steps(
            jit("train", json.dumps(cfg)),
            jit("train", json.dumps(cfg | {"donate": True})),
        )

    def test_bf16_head_keeps_one_wide_dot(self):
        text = json.loads(emit("train", '{"precision":"HIGH"}'))["mlir"]
        dots = [line for line in text.splitlines() if "dot_general" in line]
        head = [op for op in dots if "-> tensor<2x8x32x" in op]
        self.assertEqual(len(head), 1)
        self.assertIn("bf16>) -> tensor<2x8x32xf32>", head[0])
        self.assertTrue(all("precision = [HIGH, HIGH]" in op for op in dots))
