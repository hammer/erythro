"""Guard decisions from repeated architecture sweeps."""

import unittest

from rankings import compare


def trial(engine, losses):
    return {
        name: dict(
            engine=engine,
            seed=1,
            steps=3,
            data_hash="same",
            model={"key": name},
            elapsed=2,
            loss=loss,
        )
        for name, loss in zip(("base", "deep", "gate"), losses, strict=True)
    }


class RankingTest(unittest.TestCase):
    def test_repeat_ranges_and_reversed_preference(self):
        result = compare(
            [
                trial("jax", [3, 2, 1]),
                trial("jax", [2, 3, 1]),
                trial("erythro", [1, 3, 2]),
            ]
        )
        self.assertEqual(result["unresolved"], [["base", "deep"]])
        self.assertEqual(result["reversed"], [["base", "gate"]])
        self.assertEqual(result["agreed"], 1)
        self.assertEqual(result["jax"]["possible_winners"], ["gate"])
        self.assertFalse(result["repeated"])
        self.assertEqual(result["worst_grug_loss_missed"], {1: 2, 2: 0, 3: 0})

    def test_cutoff_ties_keep_both_candidates(self):
        result = compare([trial("jax", [2, 1, 4]), trial("erythro", [1, 1, 3])])
        self.assertEqual(result["worst_grug_loss_missed"][1], 0)

    def test_both_logs_truncated_to_the_same_prefix(self):
        runs = [trial(name, [1, 2, 4]) for name in ("jax", "erythro")]
        for run in runs:
            for row in run.values():
                row["candidate_count"] = 4
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(runs)

    def test_candidate_data_or_recipe_changed(self):
        for field in ("data_hash", "recipe", "model"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                edited = trial("erythro", [3, 2, 1])
                edited["deep"][field] = "changed"
                compare([trial("jax", [3, 2, 1]), edited])
