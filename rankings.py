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
    def regret(screen, control, k):
        cutoff = sorted(row["loss"] for row in screen.values())[k - 1]
        selected = [name for name in base if screen[name]["loss"] <= cutoff]
        best = min(row["loss"] for row in control.values())
        return min(control[name]["loss"] for name in selected) - best

    worst_regret = {
        k: max(
            regret(screen, control, k)
            for screen in groups["erythro"]
            for control in groups["jax"]
        )
        for k in range(1, len(base) + 1)
    }
    return dict(
        worst_grug_loss_missed=worst_regret,
        seed=anchor["seed"],
        data_hash=anchor["data_hash"],
        repeated=all(len(trials) >= 2 for trials in groups.values()),
        agreed=agreed,
        unresolved=unresolved,
        reversed=reversed_pairs,
        **{name: summary(trials) for name, trials in groups.items()},
    )


def compare_initializations(runs):
    """Pair initializations by seed without mixing them with process repeats."""
    means = compare(runs)
    seeds = next(iter(runs[0].values()))["recipe"]["initialization_seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected distinct model initialization seeds")
    paired = {seed: [] for seed in seeds}
    for run in runs:
        for row in run.values():
            if [t["seed"] for t in row["trials"]] != seeds:
                raise ValueError("initialization sets differ")
        for index, seed in enumerate(seeds):
            paired[seed].append(
                {
                    name: row
                    | {
                        "loss": row["trials"][index]["loss"],
                        "elapsed": row["trials"][index]["elapsed"],
                    }
                    for name, row in run.items()
                }
            )
    return dict(
        means=means,
        by_initialization={seed: compare(rows) for seed, rows in paired.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument(
        "--by-initialization",
        action="store_true",
        help="compare the means and each matching seed on the same data separately",
    )
    args = parser.parse_args()
    analyze = compare_initializations if args.by_initialization else compare
    print(json.dumps(analyze([read_run(path) for path in args.logs]), indent=2))
