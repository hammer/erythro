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

    def test_moe_selective_remat_preserves_routes_on_near_ties(self):
        baseline = jit("remat-moe-off")
        saved = jit("remat-moe-save")
        full = jit("remat-moe")
        rng = np.random.default_rng(17)
        x = rng.normal(0.0, 0.5, size=(8, 16)).astype(np.float32)
        # Construct near-tie router weights so experts 0 and 1 differ by ~1e-6.
        base_col = rng.normal(0.0, 0.5, size=(16, 1)).astype(np.float32)
        router = np.concatenate(
            [base_col, base_col + np.float32(1e-6), base_col - np.float32(1e-6), -base_col],
            axis=1,
        )
        bank = rng.normal(0.0, 0.25, size=(4, 16, 16)).astype(np.float32)
        cot = rng.normal(0.0, 0.5, size=(8, 16)).astype(np.float32)
        feed = dict(x=x, router=router, bank=bank, cot=cot)
        ref = baseline(feed)
        for name, fn in (("remat-moe-save", saved), ("remat-moe", full)):
            got = fn(feed)
            np.testing.assert_array_equal(got["selected_experts"], ref["selected_experts"], err_msg=name)
            for key in ("output", "dx", "dbank"):
                np.testing.assert_allclose(
                    got[key], ref[key], atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=f"{name} {key}"
                )

    def test_moe_decoder_remat_matches_unrematted_gradients(self):
        config = dict(
            model=dict(
                batch=2,
                length=8,
                vocab=32,
                width=16,
                hidden=8,
                layers=2,
                heads=4,
                kv_heads=2,
                variants=dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8),
            ),
            compute="fp32",
            optimizer=dict(clip=0.0, b1=0.0),
        )
        baseline = jit("train", json.dumps(config))
        rematted = jit("train", json.dumps(config | dict(remat_layers=True)))
        feed = sample(baseline)
        feed["step"] = np.asarray(3, np.float32)
        ref = baseline(feed)
        got = rematted(feed)
        for key, value in ref.items():
            np.testing.assert_allclose(
                got[key], value, atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=key
            )
