"""Measure parameter drift across two paired dense Belay checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

# The pinned dense Grug state flattens as step, stacked parameters, Adam count,
# then the remaining optimizer leaves. Reject a different layout.
GRUG_COUNT = 14


def distance(before, after, keys):
    """Compute relative L2 distance without concatenating model-sized vectors."""
    delta = norm = 0.0
    count = 0
    for key in keys:
        x, y = before[key], after[key]
        if (
            x.shape != y.shape
            or x.ndim == 0
            or x.dtype != y.dtype
            or x.dtype != np.float32
        ):
            raise ValueError(f"incompatible parameter at {key}")
        count += x.size
        base = x.astype(np.float64)
        delta += float(np.sum(np.square(y - base)))
        norm += float(np.sum(np.square(base)))
    if not (np.isfinite(delta) and np.isfinite(norm) and norm > 0):
        raise ValueError("parameter norms must be finite with a nonzero reference")
    return dict(parameters=count, relative_l2=(delta / norm) ** 0.5)


def compare(before, after):
    """Allow the JAX attention implementation to vary while holding the recipe fixed."""
    if set(before.files) != set(after.files):
        raise ValueError("checkpoint schemas differ")
    recipes = [json.loads(f["recipe"].item()) for f in (before, after)]
    attention = [r.pop("attention") for r in recipes]
    if recipes[0] != recipes[1]:
        raise ValueError("recipes differ beyond JAX attention")
    step = before["jax/0"].item()
    for saved in (before, after):
        for key in ("jax/0", f"jax/{GRUG_COUNT}", "erythro/step"):
            if saved[key].item() != step:
                raise ValueError(f"checkpoint step differs at {key}")
    jax = distance(before, after, [f"jax/{i}" for i in range(1, GRUG_COUNT)])
    erythro = distance(
        before,
        after,
        [
            k
            for k in before.files
            if k.startswith(("erythro/model.", "erythro/lm_head."))
        ],
    )
    if jax["parameters"] != erythro["parameters"]:
        raise ValueError("incomplete dense model mapping")
    return dict(step=step, attention=attention, jax=jax, erythro=erythro)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    with (
        np.load(args.before, allow_pickle=False) as before,
        np.load(args.after, allow_pickle=False) as after,
    ):
        print(json.dumps(compare(before, after)))
