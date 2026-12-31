"""Produce paired cold/restart summaries from bench_linker.py JSON lines."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def summarize(path):
    groups = defaultdict(dict)
    for row in map(json.loads, path.read_text().splitlines()):
        if "start" not in row:
            continue
        key = (row["devices"], row["test"], row["arm"])
        trial = (row["repeat"], row["start"])
        if trial in groups[key] or row["steps"] < 100:
            raise ValueError(
                f"duplicate trial or fewer than 100 timed updates in {key}"
            )
        if len(row["peak_bytes"]) != key[0]:
            raise ValueError("missing allocation measurements")
        groups[key][trial] = row

    if not groups:
        raise ValueError("no timing data")
    lines = [
        "| GPUs | Model | Embedding | Link ms | Prepare ms | Trace + compile ms | First update ms | Step p50 / p95 ms | Tokens/s | Paired Δ % (range) | Peak MiB |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (n, model, arm), series in sorted(groups.items()):
        ref = groups[n, model, "builtin"]
        count = len(ref) // 2
        expected = [(i, t) for i in range(count) for t in ("cold", "restart")]
        if count < 3 or series.keys() != set(expected) or ref.keys() != series.keys():
            raise ValueError(f"incomplete pairing for {model}, {n} GPUs")
        pairs = []
        for label in ["cold", "restart"]:
            runs = [series[i, label] for i in range(count)]
            pairs.append(
                [
                    median(r[k] for r in runs)
                    for k in ("link_ms", "prepare_ms", "trace_compile_ms", "first_ms")
                ]
            )
        times = " | ".join(
            f"{a:.3f} / {b:.3f}" if i == 0 else f"{a:.1f} / {b:.1f}"
            for i, (a, b) in enumerate(zip(*pairs, strict=True))
        )
        speed = "tokens_per_second"
        delta = [100 * (series[t][speed] / ref[t][speed] - 1) for t in expected]
        change = (
            f"{median(delta):+.1f} ({min(delta):+.1f} to {max(delta):+.1f})"
            if arm != "builtin"
            else "reference"
        )
        p50, p95, tps = [
            median(r[k] for r in series.values())
            for k in ("median_ms", "p95_ms", speed)
        ]
        peak = max(max(r["peak_bytes"]) for r in series.values()) / 2**20
        lines.append(
            f"| {n} | {model} | {arm} | {times} | {p50:.3f} / {p95:.3f} | {tps:,.0f} | {change} | {peak:.1f} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timing", type=Path)
    print(summarize(parser.parse_args().timing))
