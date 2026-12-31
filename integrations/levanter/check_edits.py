"""Compare two complete updates after reusing both Belay executables."""

import argparse
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

import belay


def run(mesh, path, value, flags, pair=None):
    options = belay.parse_args([*flags, "--qk-mult", str(value), "--save", str(path)])
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        result = belay.benchmark(options, mesh=mesh, reuse=pair)
    records = [
        json.loads(line) for line in log.getvalue().splitlines() if line.startswith("{")
    ]
    losses = [(row["jax"], row["erythro"]) for row in records if "index" in row]
    print(
        value,
        "reused" if pair else "compiled",
        next(row["init"] for row in records if "init" in row),
        {row["impl"]: row["through_two"] for row in records if "through_two" in row},
        flush=True,
    )
    return result, np.array(losses)


def check(mesh, root, flags):
    pair = None
    initial = None
    for i, value in enumerate((1.0, 1.125, 0.87)):
        base, edit = root / f"static{i}.npz", root / f"dynamic{i}.npz"
        _, expected = run(mesh, base, value, flags)
        prior = pair
        pair, actual = run(mesh, edit, value, [*flags, "--runtime-scale"], prior)
        if prior and (pair.native is not prior.native or pair.blood is not prior.blood):
            raise AssertionError("recompiled an edit")
        if initial is None:
            initial = expected
        elif np.any(np.all(actual == initial, axis=0)):
            raise AssertionError("query scale had no effect on one implementation")
        np.testing.assert_allclose(
            actual, expected, rtol=1e-6, atol=1e-6, equal_nan=False
        )
        with (
            np.load(base, allow_pickle=False) as a,
            np.load(edit, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise AssertionError("inconsistent state keys")
            errors = {}
            for name in a.files:
                if name == "recipe":
                    continue
                x, y = a[name], b[name]
                np.testing.assert_allclose(
                    x, y, rtol=1e-6, atol=1e-7, err_msg=name, equal_nan=False
                )
                errors[name] = float(np.max(abs(x - y)))
            print(
                value,
                len(errors),
                "state arrays, max abs",
                max(errors.values()),
                "loss",
                np.max(abs(actual - expected)),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compute", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with (
        jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)),
        TemporaryDirectory() as tmp,
    ):
        check(
            mesh,
            Path(tmp),
            [
                "--compute",
                args.compute,
                "--seed",
                str(args.seed),
                "--tiny",
                "--batch",
                "16",
                "--steps",
                "2",
                "--warmup",
                "1",
                "--fresh",
            ],
        )
