"""Measure how often architecture choices survive a change of trainer."""

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import median


def read_run(path):
    """Read one complete architecture.py process, retaining candidate order."""
    run = {}
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        name = row.get("candidate")
        if name is None:
            continue
        if (
            name in run
            or not math.isfinite(row["loss"])
            or not (0 < row["elapsed"] < math.inf)
        ):
            raise ValueError(
                f"{path}: duplicate candidate or invalid result for {name}"
            )
        run[name] = row
    if len(run) < 2:
        raise ValueError(f"{path}: expected a sweep of at least two candidates")
    return run


def compare(runs):
    """Count a pair as resolved only when observed loss ranges are disjoint."""
    base = runs[0]
    anchor = next(iter(base.values()))
    groups = {"jax": [], "erythro": []}
    for run in runs:
        if any(
            row.get("candidate_count", len(run)) != len(run) for row in run.values()
        ):
            raise ValueError("incomplete candidate sweep")
        if list(run) != list(base):
            raise ValueError("candidate order differs or a sweep is incomplete")
        engine = next(iter(run.values()))["engine"]
        for name, row in run.items():
            if row["engine"] != engine or any(
                row[k] != anchor[k] for k in ("seed", "data_hash", "steps")
            ):
                raise ValueError("mixed engines, seeds, data or training budgets")
            if row["model"] != base[name]["model"] or row.get("recipe") != base[
                name
            ].get("recipe"):
                raise ValueError(f"candidate {name} has different settings")
        groups[engine].append(run)
    if not all(groups.values()):
        raise ValueError("supply both backends for the same seed")

    def bounds(trials, name):
        losses = [trial[name]["loss"] for trial in trials]
        return min(losses), max(losses)

    def direction(trials, left, right):
        a, b = bounds(trials, left), bounds(trials, right)
        if a[1] < b[0]:
            return left
        if b[1] < a[0]:
            return right
        return None

    unresolved, reversed_pairs = [], []
    agreed = 0
    for a, b in itertools.combinations(base, 2):
        winners = {direction(trials, a, b) for trials in groups.values()}
        if None in winners:
            unresolved.append([a, b])
        elif len(winners) > 1:
            reversed_pairs.append([a, b])
        else:
            agreed += 1

    def summary(trials):
        seconds = [sum(row["elapsed"] for row in trial.values()) for trial in trials]
        intervals = {name: bounds(trials, name) for name in base}
        best_upper = min(high for _, high in intervals.values())
        return dict(
            runs=len(trials),
            possible_winners=[
                name for name, (low, _) in intervals.items() if low <= best_upper
            ],
            loss_ranges=intervals,
            seconds=seconds,
            median_seconds=median(seconds),
        )

    # A screen should retain the best Grug design. Report the largest missed
    # improvement over all pairings of repeats, keeping exact ties at the cutoff.
    def replay(screen, control, k):
        cutoff = sorted(row["loss"] for row in screen.values())[k - 1]
        selected = [name for name in base if screen[name]["loss"] <= cutoff]
        best = min(row["loss"] for row in control.values())
        missed = min(control[name]["loss"] for name in selected) - best
        # Recorded candidate times omit cold costs if the first design is skipped.
        full = sum(row["elapsed"] for row in control.values())
        confirm = sum(control[name]["elapsed"] for name in selected)
        screen_time = sum(row["elapsed"] for row in screen.values())
        return missed, screen_time + confirm, full - confirm

    worst_regret, confirmation = {}, {}
    for k in range(1, len(base) + 1):
        estimates = [
            replay(screen, control, k)
            for screen in groups["erythro"]
            for control in groups["jax"]
        ]
        missed, combined, budget = zip(*estimates, strict=True)
        worst_regret[k] = max(missed)
        confirmation[k] = dict(
            combined_seconds=[min(combined), max(combined)],
            break_even_screen_seconds=[min(budget), max(budget)],
        )
    return dict(
        worst_grug_loss_missed=worst_regret,
        confirmation_replay=confirmation,
        seed=anchor["seed"],
        data_hash=anchor["data_hash"],
        repeated=all(len(trials) >= 2 for trials in groups.values()),
        agreed=agreed,
        unresolved=unresolved,
        reversed=reversed_pairs,
        **{name: summary(trials) for name, trials in groups.items()},
    )


def compare_initializations(runs):
    """Keep process repeats separate from initialization and training order."""
    means = compare(runs)
    anchor = next(iter(runs[0].values()))
    recipe = anchor["recipe"]
    seeds = recipe["initialization_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct model initialization seeds")
    original = list(range(anchor["steps"]))
    orders = recipe.get("training_orders", {"original": original})
    if (
        orders.get("original") != original
        or any(sorted(indices) != original for indices in orders.values())
        or len(set(map(tuple, orders.values()))) != len(orders)
    ):
        raise ValueError("expected distinct permutations of the training batches")
    grid = list(itertools.product(orders, seeds))
    for run in runs:
        for row in run.values():
            if any(
                row["recipe"].get(k) != recipe.get(k)
                for k in ("initialization_seeds", "training_orders")
            ):
                raise ValueError("different trial designs across candidates")
            trials = row["trials"]
            if [(t.get("order", "original"), t["seed"]) for t in trials] != grid:
                raise ValueError("initialization or batch order sets differ")
            if any(
                not math.isfinite(t["loss"]) or not 0 < t["elapsed"] < math.inf
                for t in trials
            ):
                raise ValueError("invalid trial")
            if not math.isclose(
                row["loss"], sum(t["loss"] for t in trials) / len(grid)
            ):
                raise ValueError("trial losses do not match the reported mean")

    def subset(indices):
        def aggregate(row):
            trials = [row["trials"][i] for i in indices]
            return row | dict(
                loss=sum(t["loss"] for t in trials) / len(indices),
                elapsed=sum(t["elapsed"] for t in trials),
            )

        return compare(
            [{name: aggregate(row) for name, row in run.items()} for run in runs]
        )

    result = dict(
        means=means,
        by_initialization={
            seed: subset(range(i, len(grid), len(seeds)))
            for i, seed in enumerate(seeds)
        },
    )
    if len(orders) > 1:
        result["by_order"] = {}
        for i, order in enumerate(orders):
            indices = range(i * len(seeds), (i + 1) * len(seeds))
            result["by_order"][order] = dict(
                means=subset(indices),
                by_initialization={
                    seed: subset([j]) for seed, j in zip(seeds, indices, strict=True)
                },
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument(
        "--by-initialization",
        action="store_true",
        help="compare overall means, matched seeds and training batch orders",
    )
    args = parser.parse_args()
    analyze = compare_initializations if args.by_initialization else compare
    print(json.dumps(analyze([read_run(path) for path in args.logs]), indent=2))
