"""Cross-check held-out scores, shared parameter initialization and layer updates."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_numerics import check_score
from host import emit, jit
from standalone import batch, examples, experiment, initial_state, parameters


class StandaloneTests(unittest.TestCase):
    def test_heldout_score_uses_plain_cross_entropy(self):
        spec = '{"compute":"fp32","z_loss":0.2,"model":{"vocab":4}}'
        evaluate = jit("score", spec)
        train = jit("train", spec)
        check_score(train, evaluate)

    def test_scale_inserts_identity_and_learns_under_scan(self):
        variants = dict(layer_scale=True)
        model = dict(width=8, hidden=12, heads=2, kv_heads=1, vocab=16)
        recipe = dict(compute="fp32", z_loss=0, model=model, optimizer=dict(warmup=0))
        data = batch(np.arange(16, dtype=np.int32).reshape(2, 8))
        base = jit("train", json.dumps(recipe))
        initial = base(initial_state(base, 5, False) | data)
        recipe.update(model=model | dict(variants=variants))
        score = jit("score", json.dumps(recipe))
        for scan in (False, True):
            run = jit("train", json.dumps(recipe | dict(scan_layers=scan, donate=True)))
            state = initial_state(run, 5, scan)
            before = score(parameters(state, scan) | data)["loss"]
            np.testing.assert_allclose(before, initial["loss"], rtol=1e-6)
            result = run(state | data)
            np.testing.assert_allclose(before, result["loss"], rtol=1e-6)
            learned = parameters({k: result[k] for k in state}, scan)
            for branch in ("attn", "mlp"):
                self.assertGreater(
                    np.linalg.norm(learned[f"model.layers.0.{branch}_scale.weight"]), 0
                )
            scored = score(learned | data)["loss"]
            if not scan:
                unrolled = scored
            else:
                np.testing.assert_allclose(scored, unrolled, rtol=1e-6)

    def test_training_and_validation_samples_are_separate(self):
        small = dict(layers=1, width=8, hidden=8, heads=2, kv_heads=1, vocab=256)
        cfg = json.loads(emit("config", json.dumps(dict(model=small))))
        train, held = examples(cfg, 20, 0)
        self.assertFalse(np.isin(held[:, 0], train[:, :, 0]).any())
        with TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "src", Path(tmp) / "test"
            left.write_bytes(bytes(range(64)))
            right.write_bytes(bytes(range(8, 24)))
            with self.assertRaisesRegex(ValueError, "distinct"):
                examples(cfg, 4, 0, (left, right))
            right.write_bytes(bytes(range(64, 80)))
            out = experiment(dict(model=small), 2, [11, 17], files=(left, right))
            self.assertNotEqual(
                out["trials"][0]["initial_loss"], out["trials"][1]["initial_loss"]
            )
            self.assertNotEqual(
                out["trials"][0]["initial_loss"], out["trials"][0]["loss"]
            )
