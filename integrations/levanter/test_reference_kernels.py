"""Check the standalone decoder's JAX bindings against Blood and NumPy."""

import json
import unittest

from ml_dtypes import bfloat16
import numpy as np

from check_numerics import sample
from host import Runtime, emit, jit, load_module
from reference_kernels import link_reference


def _linked(program, recipe):
    text = json.dumps(recipe)
    config = json.loads(emit("config", text))
    artifact = json.loads(emit(program, text))
    return load_module(link_reference(artifact, config), Runtime(), strict=True)


class ReferenceTests(unittest.TestCase):
    def test_complete_update(self):
        # Observe the raw gradient through Adam's first moment. A larger epsilon
        # keeps near-zero gradient roundoff from dominating the update.
        recipe = dict(
            compute="fp32",
            precision="HIGH",
            model=dict(vocab=33, variants=dict(sliding_window=3, global_every=2)),
            optimizer=dict(clip=0, b1=0, eps=1e-4),
            z_loss=0.13,
            microbatches=2,
        )
        baseline = jit("train", json.dumps(recipe), strict=True)
        linked = _linked(
            "train",
            recipe
            | dict(
                linked_attention=True,
                linked_embedding=True,
                linked_loss=True,
                vocab_tile=10,
            ),
        )
        feed = sample(baseline)
        feed["step"] = np.asarray(7, np.float32)
        feed["segments"][..., 3:] = 1
        feed["weights"][..., [2, -1]] = 0
        feed["weights"][..., 3] = 0.25
        feed["tokens"][..., 1] = feed["tokens"][..., 0]
        feed["tokens"][..., 4] = 32  # Last, partially filled vocabulary tile.
        expected = baseline(feed)
        actual = linked(feed)
        for name, value in expected.items():
            np.testing.assert_allclose(
                actual[name], value, rtol=2e-5, atol=2e-6, equal_nan=False, err_msg=name
            )

    def test_low_precision_loss_and_both_partials(self):
        # Hand-compute the derivatives from dense FP64 logits. Token zero is
        # repeated, one row has no labels and only one element of the last tile is real.
        model = dict(width=4, heads=2, kv_heads=1, batch=2, length=4, vocab=7)
        recipe = dict(model=model, compute="bf16", linked_loss=True, z_loss=0.07)
        rng = np.random.default_rng(216)
        x = rng.normal(size=(2, 4, 4)).astype(bfloat16)
        w = rng.normal(size=(7, 4), scale=0.4).astype(bfloat16)
        tokens = np.array([[2, 0, 6, 0], [1, 2, 5, 4]], np.int32)
        weights = np.array([[0.25, 1, 0.75, 0], [0, 0, 0, 0]], np.float32)
        hidden = x.astype(np.float64)
        head = w.astype(np.float64)
        scores = hidden @ head.T
        lse = np.logaddexp.reduce(scores, axis=-1)
        labels = np.eye(7)[np.roll(tokens, -1, axis=1)]
        z = recipe["z_loss"]
        norm = weights / weights.sum()
        loss = ((lse + z * lse**2 - (scores * labels).sum(-1)) * norm).sum()
        prob = np.exp(scores - lse[..., None])
        grad = (prob * (1 + 2 * z * lse[..., None]) - labels) * norm[..., None]
        expected = dict(
            loss=loss, dx=grad @ head, dw=grad.reshape(-1, 7).T @ hidden.reshape(-1, 4)
        )
        for tile in (3, 64):
            with self.subTest(tile=tile):
                run = _linked("objective", recipe | dict(vocab_tile=tile))
                data = dict(hidden=x, head=w, tokens=tokens, weights=weights)
                out = run(data)
                for key, ref in expected.items():
                    np.testing.assert_allclose(
                        np.asarray(out[key], np.float32),
                        ref,
                        rtol=2e-6 if key == "loss" else 4e-3,
                        atol=2e-7,
                        equal_nan=False,
                        err_msg=key,
                    )
                masked = run(data | dict(weights=np.zeros_like(weights)))
                for key in expected:
                    np.testing.assert_array_equal(masked[key], 0, err_msg=key)
