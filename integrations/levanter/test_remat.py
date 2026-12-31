"""Check activation checkpointing and selective saves through the CPU compiler."""

import json
import unittest

import jax
import numpy as np

from check_numerics import sample
from host import jit


def stack(x, up, down):
    for _ in range(6):
        x = x + jax.nn.silu(x @ up) @ down
    return x


class CheckpointTests(unittest.TestCase):
    def test_hidden_projection_save_policy(self):
        baseline = jit("remat-off")
        rng = np.random.default_rng(8)
        data = {
            p.name: rng.normal(0.0, 0.05, p.shape).astype(np.float32)
            for p in baseline.inputs
        }
        y, pullback = jax.vjp(stack, data["x"], data["up"], data["down"])
        dx, dup, ddown = pullback(data["cot"])
        expected = dict(output=y, dx=dx, dup=dup, ddown=ddown)
        memory = {}
        for mode in ("remat-off", "remat-save", "remat"):
            fn = jit(mode)
            actual = fn(data)
            for key in expected:
                np.testing.assert_allclose(
                    actual[key],
                    expected[key],
                    atol=1e-5,
                    rtol=1e-5,
                    equal_nan=False,
                    err_msg=f"{mode} {key}",
                )
            memory[mode] = fn.compiled.get_compiled_memory_stats().temp_size_in_bytes
        self.assertLess(memory["remat"], memory["remat-save"])
        self.assertLess(memory["remat-save"], memory["remat-off"])

    def test_unrolled_gradient_accumulation(self):
        config = dict(
            model=dict(batch=4),
            microbatches=2,
            compute="fp32",
            optimizer=dict(clip=0.0, b1=0.0),
        )
        baseline = jit("train", json.dumps(config))
        replay = jit("train", json.dumps(config | dict(remat_layers=True)))
        feed = sample(baseline)
        feed["step"] = np.asarray(7, np.float32)
        feed["segments"][..., 4:] = 1
        actual = replay(feed)
        for key, value in baseline(feed).items():
            np.testing.assert_allclose(
                actual[key], value, atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=key
            )
