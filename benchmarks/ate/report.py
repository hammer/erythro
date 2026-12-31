"""Grade a frozen ATE schedule with independent reviews, retaining failures."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from run import write_json
from suite import ARMS, FEATURE, QA, TASKS, order


def verdict(group, reviews, machine=False):
    """Require two independent judgments, with a third for a split decision."""
    if not reviews:
        return "pending"
    seen = set()
    votes = []
    for item in reviews:
        identity = item["reviewer"].strip()
        decision = item["verdict"]
        if (
            identity in seen
            or not identity
            or decision not in ("literal", "adapted", "reject")
        ):
            raise ValueError("invalid reviewer or decision")
        seen.add(identity)
        evidence = ["citations"] if group == QA else ["artifact"]
        if group == FEATURE:
            evidence += ["architecture", "four_steps", "sixty_four_steps"]
        if decision == "adapted":
            evidence.append("adaptation")
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in evidence):
            raise ValueError(f"review requires {evidence}")
        votes.append(decision)
    if machine and len(votes) == 1:
        return votes[0]
    if len(votes) > 3:
        raise ValueError("too many reviewers")
    for vote in votes:
        if votes.count(vote) >= 2:
            return vote
    return "pending"


def collect(root, plan, reviews, machine=False):
    rows = []
    seen = set()
    for entry in order(plan["tasks"], plan["agents"], plan["rounds"]):
        key = entry["id"]
        seen.add(key)
        group = plan["tasks"][entry["task"]]["group"]
        path = root / key / "stats.json"
        if not path.is_file():
            rows.append(entry | dict(status="missing", verdict="pending"))
            continue
        row = json.loads(path.read_text())
        if any(row[k] != v for k, v in entry.items()):
            raise ValueError(f"attempt identity changed for {key}")
        row["verdict"] = "reject"
        if row["status"] == "finished":
            for field in metrics(group):
                if not math.isfinite(row[field]) or row[field] < 0:
                    raise ValueError(f"invalid {field} on {key}")
            row["verdict"] = verdict(group, reviews.get(key, []), machine)
            if row.get("adaptation") and row["verdict"] == "literal":
                row["verdict"] = "adapted"
        rows.append(row)
    if unknown := reviews.keys() - seen:
        raise ValueError(f"reviews outside the schedule {unknown}")
    return rows


def metrics(group):
    standard = ("calls", "mean_input", "output")
    if group == QA:
        return standard
    return standard + ("seconds", "gpu_seconds")


def summarize(rows, group, adapted):
    """Include failure costs even when a successful-attempt median is available."""
    accepted = {"literal", "adapted"} if adapted else {"literal"}
    good = [r for r in rows if r["verdict"] in accepted]
    pending = sum(r["verdict"] == "pending" for r in rows)
    costs = ("input", "output", "calls")
    if group != QA:
        costs += ("seconds", "gpu_seconds", "elapsed_seconds")
    return dict(
        attempts=len(rows),
        accepted=len(good),
        pending=pending,
        failed=len(rows) - pending - len(good),
        observed_cost={k: sum(row[k] for row in rows if k in row) for k in costs},
        missing_costs={k: sum(k not in row for row in rows) for k in costs},
        median={k: median(row[k] for row in good) for k in metrics(group)}
        if good
        else {},
    )


def compare(group, tasks, baseline, rounds):
    """Give every task equal weight and expose noisy or incomplete comparisons."""
    problems = []
    changes = {}
    for name, arms in tasks.items():
        base, edit = arms[baseline], arms["hemax"]
        if base["pending"] or edit["pending"]:
            problems.append(f"{name} incomplete or unreviewed")
            continue
        if not base["accepted"] or not edit["accepted"]:
            problems.append(f"{name} has no successful pair")
            continue
        if edit["accepted"] < base["accepted"]:
            problems.append(f"{name} lower success rate")
        changes[name] = {}
        for key in metrics(group):
            ref, new = base["median"][key], edit["median"][key]
            change = {"difference": new - ref}
            if ref:
                change["savings"] = 1 - new / ref
                if key in ("seconds", "gpu_seconds") and new > 1.1 * ref:
                    problems.append(f"{name} investigate {key} regression")
            elif new:
                problems.append(f"{name} positive {key} against zero")
            changes[name][key] = change
    reductions = {}
    for key in metrics(group):
        values = [t[key]["savings"] for t in changes.values() if "savings" in t[key]]
        if len(values) != len(tasks):
            problems.append(f"no full category comparison for {key}")
            continue
        gain = median(values)
        goal = 0.0 if key in ("mean_input", "output") else 0.2
        if gain + 1e-12 < goal:
            problems.append(f"missed {key} target")
        if rounds < 5 and abs(gain - goal) <= 0.05:
            problems.append(f"repeat close {key} result")
        reductions[key] = round(gain, 6)
    return dict(by_task=changes, median_savings=reductions, holds=problems)


def evaluate(plan, rows, adapted):
    result = {}
    eligible = (
        set(TASKS).issubset(plan["tasks"])
        and len(plan["agents"]) >= 2
        and plan["rounds"] >= 3
        and any(name.startswith("H") for name in plan["tasks"])
    )
    for agent in plan["agents"]:
        groups = {}
        for name, task in plan["tasks"].items():
            group = task["group"]
            label = "held-out-" + group if name.startswith("H") else group
            block = groups.setdefault(label, dict(group=group, tasks={}))
            matches = [r for r in rows if r["task"] == name and r["agent"] == agent]
            block["tasks"][name] = {
                arm: summarize([r for r in matches if r["arm"] == arm], group, adapted)
                for arm in ARMS
            }
        for block in groups.values():
            for baseline in ("pinned", "current"):
                comparison = compare(
                    block["group"], block["tasks"], baseline, plan["rounds"]
                )
                block[baseline] = comparison
                if comparison["holds"]:
                    eligible = False
        result[agent] = groups
    return {"meets_targets": eligible, "agents": result}


def report(root, reviews, machine=False):
    plan = json.loads((root / "manifest.json").read_text())
    rows = collect(root, plan, reviews, machine)
    for row in rows:
        if plan["tasks"][row["task"]]["group"] == QA:
            for field in (
                "seconds",
                "gpu_seconds",
                "elapsed_seconds",
                "preparation_seconds",
            ):
                row.pop(field, None)
    return dict(
        protocol=plan,
        assessment="external-machine-only" if machine else "independent-human",
        human_validation="unsupported" if machine else "see review evidence",
        attempts=rows,
        literal=evaluate(plan, rows, False),
        including_adaptations=evaluate(plan, rows, True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reviews", type=Path)
    parser.add_argument(
        "--machine-only",
        action="store_true",
        help="one external machine review per attempt, no human validation",
    )
    args = parser.parse_args()
    results = report(
        args.root,
        json.loads(args.reviews.read_text()) if args.reviews else {},
        args.machine_only,
    )
    output = "machine-report.json" if args.machine_only else "report.json"
    write_json(args.root / output, results)
    print(
        json.dumps(
            {
                "attempts": len(results["attempts"]),
                "assessment": results["assessment"],
                "missing": sum(r["status"] == "missing" for r in results["attempts"]),
                "pending": sum(r["verdict"] == "pending" for r in results["attempts"]),
                "literal": results["literal"]["meets_targets"],
                "including_adaptations": results["including_adaptations"][
                    "meets_targets"
                ],
            }
        )
    )
