"""Check independent model initialization with shared, packed validation batches."""

import argparse

import jax
import numpy as np

import architecture
import belay


def check(engine, mesh, options, data):
    trials = architecture.run_candidate(
        engine,
        options,
        mesh,
        data,
        overlap=True,
        strict_training=True,
        extra_seeds=(7,),
        shuffle_seeds=(11,),
    )["trials"]
    # Keep the data fixed even when the standalone initializer uses seed 7.
    cold = architecture.run_candidate(
        engine,
        argparse.Namespace(**(vars(options) | {"seed": 7})),
        mesh,
        data,
        strict_training=True,
    )["trials"][0]
    if trials[0]["loss"] == trials[1]["loss"]:
        raise AssertionError(f"{engine} ignored the new initialization")
    np.testing.assert_allclose(
        trials[1]["validation_losses"],
        cold["validation_losses"],
        rtol=1e-6,
        atol=1e-6,
        equal_nan=False,
        err_msg=f"fresh and reused {engine} disagree",
    )
    # Check the third trial against an independent reorder with the original key.
    order = np.random.default_rng(11).permutation(options.steps)
    shuffled = [data[i] for i in order] + data[options.steps :]
    replay = architecture.run_candidate(
        engine, options, mesh, shuffled, strict_training=True
    )["trials"][0]
    if trials[0]["loss"] == trials[2]["loss"]:
        raise AssertionError(f"{engine} ignored batch order")
    np.testing.assert_allclose(
        trials[2]["validation_losses"],
        replay["validation_losses"],
        rtol=1e-6,
        atol=1e-6,
        equal_nan=False,
        err_msg=f"wrong training order or held-out batches in {engine}",
    )
    return [trial["validation_losses"] for trial in trials]


if __name__ == "__main__":
    options = belay.parse_args(
        "--tiny --batch 16 --steps 4 --warmup 1 --compute fp32 --scan-layers "
        "--link-loss --link-attention --link-embedding".split()
    )
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        data = architecture.batches(options, mesh, source=None, validation_batches=3)
        np.testing.assert_allclose(
            check("jax", mesh, options, data),
            check("erythro", mesh, options, data),
            rtol=1e-6,
            atol=1e-6,
            equal_nan=False,
        )
        print(
            "Fresh and reused trainers agreed across seeds and training orders on three validation batches."
        )
