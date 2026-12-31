"""Guard decisions from repeated architecture sweeps."""

import unittest

from rankings import compare, compare_initializations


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

    def test_mean_hides_a_reversal_with_one_initialization(self):
        runs = [trial(e, [2, 2.5, 4]) for e in ("jax", "erythro")]
        for run in runs:
            for name, row in run.items():
                row["recipe"] = {"initialization_seeds": [1, 9]}
                delta = 1 if name == "base" and row["engine"] == "jax" else 0
                row["trials"] = [
                    dict(seed=1, loss=row["loss"] + delta, elapsed=1.5),
                    dict(seed=9, loss=row["loss"] - delta, elapsed=0.5),
                ]
        result = compare_initializations(runs)
        self.assertEqual(result["means"]["reversed"], [])
        self.assertEqual(result["by_initialization"][1]["reversed"], [["base", "deep"]])
        self.assertEqual(result["by_initialization"][9]["reversed"], [])

    def test_order_reverses_the_preference_at_fixed_initialization(self):
        runs = [trial(e, [2, 2.5, 4]) for e in ("jax", "erythro")]
        for run in runs:
            for name, row in run.items():
                row["recipe"] = {
                    "initialization_seeds": [1, 9],
                    "training_orders": {"original": [0, 1, 2], "11": [2, 1, 0]},
                }
                delta = 1 if name == "base" and row["engine"] == "jax" else 0
                row["trials"] = [
                    dict(seed=seed, order=order, loss=row["loss"] + effect, elapsed=0.5)
                    for order, effect in (("original", delta), ("11", -delta))
                    for seed in (1, 9)
                ]
        result = compare_initializations(runs)
        self.assertEqual(result["by_initialization"][1]["reversed"], [])
        original = result["by_order"]["original"]
        self.assertEqual(original["means"]["reversed"], [["base", "deep"]])
        self.assertEqual(
            original["by_initialization"][1]["reversed"], [["base", "deep"]]
        )
        self.assertEqual(result["by_order"]["11"]["means"]["reversed"], [])
        for run in runs:
            run["gate"]["recipe"]["training_orders"]["11"] = [1, 0, 2]
        with self.assertRaisesRegex(ValueError, "trial designs"):
            compare_initializations(runs)
        for run in runs:
            run["gate"]["recipe"]["training_orders"]["11"] = [2, 1, 0]
        runs[0]["gate"]["trials"].pop()
        with self.assertRaisesRegex(ValueError, "sets differ"):
            compare_initializations(runs)

    def test_cutoff_ties_keep_both_candidates(self):
        result = compare([trial("jax", [2, 1, 4]), trial("erythro", [1, 1, 3])])
        self.assertEqual(result["worst_grug_loss_missed"][1], 0)
        # Each candidate takes two seconds. The top-one tie requires two confirmations.
        replay = result["confirmation_replay"][1]
        self.assertEqual(replay["combined_seconds"], [10, 10])
        self.assertEqual(replay["break_even_screen_seconds"], [2, 2])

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
