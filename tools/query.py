"""Ask for a Blood API or inspect a training graph without importing JAX."""

import argparse
import difflib
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from blood_source import calls, sources

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "hemax"


def read(*command):
    output = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if output.returncode:
        raise ValueError((output.stderr or output.stdout).strip())
    return json.loads(output.stdout)


def symbol(name, limit):
    """Return the compiler's signature and a bounded list of direct callers."""
    signature = read("blood", "show", "--json", "--sig", name)
    result = {"signature": signature["text"], "definition": f"blood show {name}"}
    qualified = signature["name"]
    if limit:
        refs = read("blood", "show", "--json", "--callers", name)
        result["caller_count"] = refs["count"]
        callers = refs["callers"][:limit]
        paths, sites = calls(qualified, callers)
        result["callers"] = [
            {
                "name": item["name"],
                "definition": paths.get(item["name"]),
                "sites": sites.get(item["name"], []),
            }
            for item in callers
        ]
    else:
        paths = sources([qualified])
    result["source"] = paths.get(qualified)
    return result


def changes(recipe, defaults, path=""):
    """Find nested spelling errors and report only edits to compiler defaults."""
    if not isinstance(recipe, dict):
        raise ValueError(f"{path or 'config'} must be an object")
    for name, value in recipe.items():
        field = path + name
        if name not in defaults:
            near = difflib.get_close_matches(name, defaults, n=1)
            hint = f". Did you mean {path}{near[0]}?" if near else ""
            raise ValueError(f"unknown option {field}{hint}")
        if isinstance(defaults[name], dict):
            yield from changes(value, defaults[name], field + ".")
        elif defaults[name] != value:
            yield field, value


def graph(recipe):
    """Summarize the traced graph without dumping its StableHLO or allocating arrays."""
    defaults = read(BINARY, "emit", "config")
    edits = dict(changes(recipe, defaults))
    spec = json.dumps(recipe, allow_nan=False)
    config = read(BINARY, "emit", "config", spec)
    program = read(BINARY, "emit", "train", spec)
    model = config["model"].copy()
    variants = model.pop("variants")
    weights = [
        p
        for p in program["inputs"]
        if p["name"].endswith(".weight") and not p["name"].startswith(("mu/", "nu/"))
    ]
    summary = dict(
        model=model,
        compute=config["compute"],
        edits=edits,
        parameters=sum(math.prod(p["shape"]) for p in weights),
        weight_arrays=len(weights),
        graph_id=hashlib.sha256(program["mlir"].encode()).hexdigest()[:16],
        loops=program["mlir"].count("stablehlo.while"),
        linked=[k for k, v in config.items() if k.startswith("linked_") and v],
    )

    experts = variants["moe_experts"]
    if experts:
        bank = sum(
            math.prod(p["shape"]) for p in weights if ".mlp.experts." in p["name"]
        )
        k = variants["moe_top_k"]
        summary["moe"] = dict(
            routed_layers=model["layers"] - variants["moe_dense_layers"],
            experts=experts,
            top_k=k,
            bank_parameters=bank,
            selected_bank_parameters_per_token=bank // experts * k,
            active_ffn_width=k * model["hidden"] + variants["moe_shared_hidden"],
        )
    return summary


def explain(recipe, port):
    """Locate selected branches and optionally filter actual graph ports by name."""
    report = read(BINARY, "plan", Path(recipe).resolve(), "--explain")
    selected = report["branches"]
    found = sources(list(dict.fromkeys(selected.values())))
    report["branches"] = {
        role: {"symbol": symbol, "source": found.get(symbol)}
        for role, symbol in selected.items()
    }
    for key in ("inputs", "outputs"):
        if port is None:
            del report[key]
        else:
            report[key] = [row for row in report[key] if port in row["name"]]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--symbol")
    choice.add_argument("--recipe", help="Hemax recipe to trace with --explain")
    parser.add_argument("--port", help="filter --recipe ports by name substring")
    choice.add_argument("--config", type=json.loads, default={})
    parser.add_argument("--callers", type=int, default=0, metavar="LIMIT")
    args = parser.parse_args()
    if args.callers < 0 or (args.callers and not args.symbol):
        parser.error("use --callers with --symbol and a nonnegative limit")
    if args.port is not None and not args.recipe:
        parser.error("use --port with --recipe")
    try:
        if args.symbol:
            answer = symbol(args.symbol, args.callers)
        elif args.recipe:
            answer = explain(args.recipe, args.port)
        else:
            answer = graph(args.config)
    except (ValueError, OSError) as error:
        print(json.dumps({"error": str(error)}), file=sys.stderr)
        sys.exit(1)
    print(json.dumps(answer, separators=(",", ":")))
