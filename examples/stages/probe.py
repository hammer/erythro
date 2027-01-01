"""Measure how the first token affects recall after 60 identical distractors."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


def probe(root, plugin, work):
    recipe = json.loads((root / "lce.json").read_text())
    valid = np.load(root / "lce-valid.npy").reshape(-1, 64)
    # For each suffix, vary only the key and the expected answer. The answer
    # follows the cue at position 61, so causal attention cannot read it yet.
    rows = np.repeat(valid, 8, axis=0)
    rows[:, 0] = np.tile(np.arange(3, 11), len(valid))
    rows[:, 62] = rows[:, 0]
    np.save(work / "keys.npy", rows.ravel())
    recipe["training"].pop("axes", None)
    recipe["training"]["model"]["batch"] = len(rows)
    recipe["trial"]["token_files"] = [
        str(work / "keys.npy"),
        str(root / "lce-train.npy"),
    ]
    recipe["prefetch"] = False
    for name in ("pre", "lce", "sft", "mixed"):
        recipe["warm_start"] = str(root / f"{name}.cp")
        recipe["checkpoint"] = str(work / f"{name}.cp")
        raw = subprocess.check_output(["./hemax", "sample", plugin, json.dumps(recipe)])
        output = next(x for x in json.loads(raw) if x["name"] == "logits")
        logits = np.asarray(output["bits"], "<u4").view("<f4").reshape(output["shape"])
        scores = logits[:, 61, :].astype(np.float64)
        correct = np.count_nonzero(scores.argmax(axis=-1) == rows[:, 0])
        loss = (
            np.logaddexp.reduce(scores, axis=1)
            - scores[np.arange(len(rows)), rows[:, 0]]
        )
        print(
            f"{name:6}  {correct}/{len(rows)} correct  mean key loss {loss.mean():.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pjrt-dir", type=Path, default=Path(".pjrt"))
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        probe(args.output, args.pjrt_dir, Path(work))
