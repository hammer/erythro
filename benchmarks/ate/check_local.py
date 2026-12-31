"""Compile four faulty Hemax builds in a private tree and grade CPU diagnostics."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import monotonic


ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Mutation:
    path: str
    before: str
    after: str
    expected: str


MUTATIONS = {
    "mask": Mutation(
        "core/layers.blood",
        "let allowed = k.le(q).both(same)",
        "let allowed = q.le(k).both(same)",
        "causal_mask",
    ),
    "gradient": Mutation(
        "core/autodiff.blood",
        "let dx = bind(.Scatter(g.cast(dt), ids), x.shape(), dt)",
        "let dx = bind(.Scatter(g.cast(dt).scale(0.5), ids), x.shape(), dt)",
        "grad/model.embed_tokens.weight",
    ),
    "labels": Mutation(
        "model/llama.blood",
        "data.slice(1, 1, c.length + 1, 1)",
        "data.slice(1, 0, c.length, 1)",
        "labels",
    ),
    "restore": Mutation(
        "train/checkpoint.blood",
        "state.insert(port.name.clone(), p.stage_f32(train, port, values)?)",
        'if port.name.starts_with("mu/") { values = Vec.filled(n, 0.0) }\n'
        "        state.insert(port.name.clone(), p.stage_f32(train, port, values)?)",
        "restored/mu/model.embed_tokens.weight",
    ),
}


def build(work, mutation):
    if mutation is not None:
        path = work / mutation.path
        clean = path.read_text()
        if clean.count(mutation.before) != 1:
            raise ValueError(f"refresh mutation for {mutation.path}")
        path.write_text(clean.replace(mutation.before, mutation.after))
    start = monotonic()
    try:
        subprocess.run(
            ["blood", "build", "hemax.main", "--release", "-o", "hemax"],
            cwd=work,
            stdout=sys.stderr,
            check=True,
        )
    finally:
        if mutation is not None:
            path.write_text(clean)
    return round(monotonic() - start, 4)


def diagnose(plugin, work, seed, case, timing):
    recipe = work / f"{seed}.json"
    record = work / f"{seed}.baseline"
    cmd = [
        sys.executable,
        ROOT / "tools/diagnose.py",
        plugin,
        "--recipe",
        recipe,
        "--candidate",
        work / "hemax",
        "--record" if case == "record" else "--reference",
        record,
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("HEMAX_PJRT_CACHE_DIR", None)
    start = monotonic()
    run = subprocess.run(cmd, env=env, stdout=subprocess.PIPE)
    wall = monotonic() - start
    if run.returncode not in (0, 1) or not run.stdout:
        raise RuntimeError(f"diagnostic failed for {case}, seed {seed}")
    report = json.loads(run.stdout)
    first = report["first_difference"]
    name = first["tensor"] if first else None
    expected = MUTATIONS[case].expected if case in MUTATIONS else None
    passed = name == expected and run.returncode == int(expected is not None)
    result = dict(
        case=case,
        seed=seed,
        seconds=round(wall, 4),
        build_seconds=timing,
        first_difference=first,
        passed=passed,
        accepted=run.returncode == 0,
    )
    print(json.dumps(result), flush=True)
    return result


def benchmark(plugin, work, seeds):
    subprocess.run(["git", "init", "-q", work], check=True)
    shutil.copy(ROOT / "workspace.blood", work / "workspace.blood")
    for folder in ["core", "ptx", "cuda", "pjrt", "model", "tokenizer", "corpus", "train", "cli"]:
        (work / folder).mkdir(parents=True, exist_ok=True)
        for pattern in ("*.blood", "*.c"):
            for path in (ROOT / folder).glob(pattern):
                shutil.copy(path, work / folder)
    recipe = json.loads((ROOT / "examples/recipes/deepseek-tiny.json").read_text())
    for seed in seeds:
        recipe["trial"]["seeds"] = [seed]
        (work / f"{seed}.json").write_text(json.dumps(recipe))
    reports = []
    clean = build(work, None)
    for seed in seeds:
        for case in ("record", "control"):
            reports.append(diagnose(plugin, work, seed, case, clean))
    for case, mutation in MUTATIONS.items():
        timing = build(work, mutation)
        for seed in seeds:
            reports.append(diagnose(plugin, work, seed, case, timing))
    mutants = [row for row in reports if row["case"] in MUTATIONS]
    print(
        json.dumps(
            dict(
                mutant_trials=len(mutants),
                accepted_mutants=sum(row["accepted"] for row in mutants),
                localized_mutants=sum(row["passed"] for row in mutants),
                median_mutant_seconds=median(row["seconds"] for row in mutants),
                median_build_and_check_seconds=median(
                    row["build_seconds"] + row["seconds"] for row in mutants
                ),
            )
        )
    )
    return all(row["passed"] for row in reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plugin", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 31, 37])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    with tempfile.TemporaryDirectory() as folder:
        sys.exit(0 if benchmark(args.plugin.resolve(), Path(folder), args.seeds) else 1)
