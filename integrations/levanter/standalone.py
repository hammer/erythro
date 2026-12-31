"""Run small dense research trials from a Blood Training recipe and local data."""

import argparse
import hashlib
import json
import math
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np

from artifact import emit

BATCH = {"tokens", "segments", "weights"}


def parameter(name, shape, seed):
    """Give shared parameters the same initialization across architecture edits."""
    if name.endswith("norm.weight"):
        return np.ones(shape, np.float32)
    if len(shape) == 1 or name.endswith(".attn_gate.weight"):
        return np.zeros(shape, np.float32)
    if ".sconv_" in name:
        taps = np.zeros(shape, np.float32)
        taps[0] = 1
        return taps
    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    rng = np.random.default_rng([seed, key])
    return rng.standard_normal(shape, dtype=np.float32) / np.float32(
        math.sqrt(shape[-1])
    )


def layer_key(name, index):
    return name.replace("model.layers.", f"model.layers.{index}.", 1)


def initial_state(step, seed, scan):
    """Use the compiled input ports to allocate exactly the optimizer state required."""
    state = {}
    for port in step.inputs:
        name = port.name
        if name in BATCH:
            continue
        if name == "step" or name.startswith(("mu/", "nu/")):
            state[name] = np.zeros(port.shape, np.float32)
        elif scan and name.startswith("model.layers."):
            state[name] = np.stack(
                [
                    parameter(layer_key(name, i), port.shape[1:], seed)
                    for i in range(port.shape[0])
                ]
            )
        else:
            state[name] = parameter(name, port.shape, seed)
    return state


def parameters(state, scan):
    """Expose individual layer weights for the forward-only, unrolled scorer."""
    result = {}
    for name, value in state.items():
        if name.startswith(("mu/", "nu/")) or name == "step":
            continue
        if scan and name.startswith("model.layers."):
            for i, row in enumerate(value):
                result[layer_key(name, i)] = row
        else:
            result[name] = value
    return result


def examples(config, steps, seed, files=()):
    """Read separate byte samples or reserve distinct synthetic starting tokens."""
    m = config["model"]
    b, n, vocab = m["batch"], m["length"], m["vocab"]
    if steps < 1 or steps > config["optimizer"]["steps"] or n < 2 or vocab < 2:
        raise ValueError("need 1..optimizer.steps updates, length >= 2 and vocab >= 2")
    if files:
        if vocab < 256:
            raise ValueError("byte streams require model.vocab >= 256")
        train, test = (
            np.fromfile(p, dtype=np.uint8, count=size).astype(np.int32)
            for p, size in zip(files, (steps * b * n, b * n), strict=True)
        )
        if train.size != steps * b * n or test.size != b * n:
            raise ValueError(
                f"need {steps * b * n} training and {b * n} held-out bytes"
            )
        held = {row.tobytes() for row in test.reshape(b, n)}
        if files[0].samefile(files[1]) or any(
            row.tobytes() in held for row in train.reshape(-1, n)
        ):
            raise ValueError("choose distinct training and held-out rows")
        train = train.reshape(steps, b, n)
        test = test.reshape(b, n)
    else:
        rng = np.random.default_rng(seed)
        starts = rng.permutation(vocab)
        split = min(b, max(1, vocab // 4))
        train_start = rng.choice(starts[split:], size=(steps, b, 1))
        test_start = rng.choice(starts[:split], size=(b, 1), replace=split < b)
        train = ((train_start + np.arange(n)) % vocab).astype(np.int32)
        test = ((test_start + np.arange(n)) % vocab).astype(np.int32)
    return train, test


def batch(tokens, microbatches=1, *, segments=True):
    """Each row is a separate sequence. Never predict the wraparound token."""
    if microbatches > 1:
        tokens = tokens.reshape(microbatches, -1, tokens.shape[-1])
    weights = np.ones(tokens.shape, np.float32)
    weights[..., -1] = 0
    feed = dict(tokens=tokens, weights=weights)
    if segments:
        feed["segments"] = np.zeros_like(tokens)
    return feed


def programs(config, spec, backend, plugin, *, workers=None):
    """Build a pair of training and scoring executables for one runtime."""
    linked = any(
        config[k] for k in ("linked_attention", "linked_loss", "linked_embedding")
    )
    bindings = config.get("kernels", [])
    if any(binding.get("ffi") for binding in bindings):
        raise ValueError("use hemax with --allow-ffi for native handler libraries")
    if plugin:
        if linked and not bindings:
            raise ValueError(
                "provide StableHLO kernel bindings for the linked operations"
            )
        from direct import Executable

        if config["fsdp"]:
            raise ValueError("the direct scorer requires replicated model state")
        if workers is None:
            raise ValueError("direct programs need a worker ExitStack")
        step = workers.enter_context(
            Executable(json.loads(emit("train", spec)), plugin, backend=backend)
        )
        score = workers.enter_context(
            Executable(
                json.loads(emit("score", spec)),
                plugin,
                backend=backend,
                partitions=step.partitions,
            )
        )
        return step, score

    from host import Runtime, jit, load_module

    runtime = Runtime(backend=backend)
    if linked and not bindings:
        from reference_kernels import link_reference

        module = link_reference(json.loads(emit("train", spec)), config)
        step = load_module(module, runtime, strict=True)
    else:
        step = jit("train", spec, runtime=runtime, strict=True)
    return step, jit("score", spec, runtime=runtime, strict=True)


def experiment(recipe, steps, seeds, data_seed=0, files=(), backend="cpu", plugin=None):
    """Compile once per candidate and report each independent trajectory."""
    start = perf_counter()
    spec = json.dumps(recipe, allow_nan=False)
    config = json.loads(emit("config", spec))
    if config["runtime_scale"]:
        raise ValueError("standalone requires fixed scaling, remove runtime_scale")
    if config["cudnn_attention"] and (backend != "gpu" or not plugin):
        raise ValueError("cuDNN attention needs --backend gpu and a CUDA --pjrt-plugin")
    if config["axes"] and not plugin:
        raise ValueError("standalone mesh trials require --pjrt-plugin")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("supply distinct initialization seeds")
    train, test = examples(config, steps, data_seed, files)
    with ExitStack() as workers:
        step, score = programs(config, spec, backend, plugin, workers=workers)
        scan = config["scan_layers"]
        segments = not config["cudnn_attention"]
        validation = batch(test, segments=segments)
        prepared = perf_counter()
        trials = []
        for seed in seeds:
            begin = perf_counter()
            state = initial_state(step, seed, scan)
            initial = float(score(parameters(state, scan) | validation)["loss"])
            for tokens in train:
                result = step(
                    state | batch(tokens, config["microbatches"], segments=segments)
                )
                state = {name: result[name] for name in state}
            scored = score(parameters(state, scan) | validation)
            final = float(scored["loss"])
            counts = {
                k: np.asarray(v).tolist()
                for k, v in scored.items()
                if k.endswith(".counts")
            }
            last = float(result["loss"])
            if (
                not all(map(math.isfinite, (initial, final, last)))
                or float(state["step"]) != steps
            ):
                raise ArithmeticError(
                    f"nonfinite loss or incorrect step for initialization {seed}"
                )
            trials.append(
                dict(
                    seed=seed,
                    initial_loss=initial,
                    loss=final,
                    last_train_loss=last,
                    seconds=perf_counter() - begin,
                    **({"expert_counts": counts} if counts else {}),
                )
            )
    return dict(
        config=config,
        backend=backend,
        runtime="pjrt" if plugin else "jax",
        steps=steps,
        trials=trials,
        loss=sum(t["loss"] for t in trials) / len(trials),
        data="bytes" if files else "synthetic",
        data_seed=data_seed,
        train_hash=hashlib.sha256(train).hexdigest(),
        validation_hash=hashlib.sha256(test).hexdigest(),
        prepare_seconds=prepared - start,
        seconds=perf_counter() - start,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=json.loads, default={"compute": "fp32"})
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--data-seed", type=int, default=0)
    parser.add_argument("--files", type=Path, nargs=2, metavar=("TRAIN", "VALIDATION"))
    parser.add_argument(
        "--pjrt-plugin", type=Path, help="trusted standalone PJRT shared library"
    )
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    print(
        json.dumps(
            experiment(
                args.config,
                args.steps,
                args.seed or [0],
                args.data_seed,
                args.files,
                args.backend,
                args.pjrt_plugin,
            ),
            allow_nan=False,
        )
    )
