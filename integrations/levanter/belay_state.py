"""Local checkpoints for the paired Belay experiment. Arrays only, no pickle."""

import json
from pathlib import Path

import jax
import numpy as np
from experiments.datasets.paloma import _PALOMA_SUBSETS
from experiments.grug.fast_track import train
from levanter.data.text.datasets import DatasetComponent, LmDataConfig
from levanter.data.text.formats import TextLmDatasetFormat


def save_pair(path: Path, recipe, native, erythro):
    """Store both donated states at the same step. Refuse to replace an existing file."""
    arrays = {f"jax/{i}": x for i, x in enumerate(jax.device_get(native))}
    arrays.update({f"erythro/{name}": x for name, x in jax.device_get(erythro).items()})
    with path.open("xb") as f:
        np.savez(f, recipe=json.dumps(recipe, sort_keys=True), **arrays)


def load_pair(path: Path, recipe, native, erythro):
    """Check the recipe and restore each flat Grug leaf to its original sharding."""
    with np.load(path, allow_pickle=False) as saved:
        if saved["recipe"].item() != json.dumps(recipe, sort_keys=True):
            raise ValueError("checkpoint recipe differs from this run")
        restored = []
        for i, arr in enumerate(native):
            value = saved[f"jax/{i}"]
            if value.shape != arr.shape or value.dtype != arr.dtype:
                raise ValueError(f"Grug leaf {i} differs in shape or dtype")
            restored.append(jax.device_put(value, arr.sharding))
        weights = {name: saved[f"erythro/{name}"] for name in erythro}
    return restored, weights


def validation_roots(items, *, require_paloma):
    """Parse cache labels and optionally require the complete pinned Paloma set."""
    roots = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path or name in roots:
            raise ValueError("expected unique --eval-cache name=directory entries")
        roots[name] = path
    if require_paloma:
        expected = {f"paloma/{name}" for name in _PALOMA_SUBSETS}
        if roots.keys() != expected:
            raise ValueError(
                f"Paloma missing {sorted(expected - roots.keys())}, unexpected {sorted(roots.keys() - expected)}"
            )
        if len({path.rstrip("/") for path in roots.values()}) != len(roots):
            raise ValueError("Paloma subsets require different cache roots")
    return roots


def evaluation(options, mesh, mp, model):
    """Use the pinned Grug per-position loss and tagged loss and bits-per-byte reductions."""
    components = {}
    for name, path in validation_roots(
        options.eval_cache, require_paloma=options.require_paloma
    ).items():
        components[name] = DatasetComponent(
            source=None, cache_dir=path, format=TextLmDatasetFormat()
        )
    data = LmDataConfig(
        tokenizer=options.tokenizer,
        vocab_size=model.vocab_size,
        components=components,
        auto_build_caches=False,
    )
    evaluator = train.build_tagged_evaluator(
        data_config=data,
        max_seq_len=model.max_seq_len,
        mesh=mesh,
        # The release evaluates one sequence per GPU. The reference mask
        # needs two rows on a single CPU device.
        eval_cfg=train.GrugEvalConfig(
            eval_batch_size=max(2, mesh.size), compute_bpb=True, dropless_eval=True
        ),
        mp=mp,
    )
    if evaluator is None:
        raise ValueError("no validation caches found")
    missing = components.keys() - evaluator.dataset.tag_to_index.keys()
    if missing:
        raise ValueError(f"missing validation splits: {sorted(missing)}")
    return evaluator
