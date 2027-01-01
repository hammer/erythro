"""Measure first-token recall at the original and extended context lengths."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def probe(root, plugin, work, split, length):
    # Hold the LCE rotary base fixed, even when evaluating pretraining.
    recipe = json.loads((root / "lce.json").read_text())
    valid = np.load(root / f"{split}-valid.npy").reshape(-1, length)
    # For each suffix vary only the key and the expected answer. Score the
    # cue immediately before the answer so attention cannot read it yet.
    rows = np.repeat(valid, 8, axis=0)
    rows[:, 0] = np.tile(np.arange(3, 11), len(valid))
    rows[:, -2] = rows[:, 0]
    np.save(work / "keys.npy", rows.ravel())
    recipe["training"].pop("axes", None)
    recipe["training"]["model"].update(batch=len(rows), length=length)
    recipe["trial"]["token_files"] = [
        str(work / "keys.npy"),
        str(root / f"{split}-train.npy"),
    ]
    recipe["prefetch"] = False
    for name in ("pre", "lce", "sft", "mixed", "rl"):
        if name in ("mixed", "rl") and not (root / f"{name}.cp").exists():
            continue
        recipe["warm_start"] = str(root / f"{name}.cp")
        recipe["checkpoint"] = str(work / f"{name}-{length}.cp")
        raw = subprocess.check_output(["./hemax", "sample", plugin, json.dumps(recipe)])
        output = next(x for x in json.loads(raw) if x["name"] == "logits")
        logits = np.asarray(output["bits"], "<u4").view("<f4").reshape(output["shape"])
        scores = logits[:, -3, :].astype(np.float64)
        correct = np.count_nonzero(scores.argmax(axis=-1) == rows[:, 0])
        loss = (
            np.logaddexp.reduce(scores, axis=1)
            - scores[np.arange(len(rows)), rows[:, 0]]
        )
        print(
            f"length {length}  {name:6}  {correct}/{len(rows)} correct  mean key loss {loss.mean():.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pjrt-dir", type=Path, default=Path(".pjrt"))
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        probe(args.output, args.pjrt_dir, Path(work), "pre", 16)
        probe(args.output, args.pjrt_dir, Path(work), "lce", 64)
