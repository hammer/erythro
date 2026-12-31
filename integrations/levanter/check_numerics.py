"""Run matching CPU properties, optimizer and scoring checks on either runtime."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from artifact import emit
from standalone import batch, initial_state, parameters
from test_properties import check_cases


def sample(fn):
    rng = np.random.default_rng(47)
    feed = {}
    for p in fn.inputs:
        if p.name == "tokens":
            data = rng.integers(0, 32, size=p.shape, dtype=np.int32)
        elif p.name == "segments":
            data = np.zeros(p.shape, np.int32)
        elif p.name == "weights":
            data = np.ones(p.shape, np.float32)
        elif p.name.startswith(("mu/", "nu/")) or p.name == "step":
            data = np.zeros(p.shape, np.float32)
        else:
            data = rng.normal(0, 0.2, size=p.shape).astype(np.float32)
        feed[p.name] = data
    return feed


def check_schedule(fn):
    feed = sample(fn)
    feed["weights"].fill(0)
    peak = 0.002287682214301563
    for index in (0, 1, 7, 360, 719, 720):
        feed["step"] = np.array(index, np.float32)
        result = fn(feed)
        scale = (
            index / 7
            if index < 7
            else 0.1 + 0.45 * (1 + np.cos(np.pi * (index - 7) / 713))
        )
        np.testing.assert_allclose(result["lr"], peak * scale, rtol=1e-6)
        np.testing.assert_array_equal(
            result["model.norm.weight"], feed["model.norm.weight"]
        )
        name = "model.embed_tokens.weight"
        np.testing.assert_allclose(
            result[name], feed[name] * (1 - 0.1 * peak * scale), rtol=2e-7
        )


def check_score(train, evaluate):
    state = initial_state(train, seed=2, scan=False)
    state["lm_head.weight"].fill(0)
    data = batch(np.arange(16, dtype=np.int32).reshape(2, 8) % 4)
    plain = float(evaluate(parameters(state, False) | data)["loss"])
    penalized = float(train(state | data)["loss"])
    np.testing.assert_allclose(plain, np.log(4), rtol=1e-6)
    np.testing.assert_allclose(penalized, np.log(4) + 0.2 * np.log(4) ** 2, rtol=1e-6)


def run(plugin):
    def compile_graph(name, recipe):
        if plugin:
            from direct import Executable

            return workers.enter_context(
                Executable(json.loads(emit(name, recipe)), plugin)
            )
        from host import jit

        return jit(name, recipe)

    check_cases(0, 4, plugin)
    with ExitStack() as workers:
        check_schedule(compile_graph("train", '{"compute":"fp32"}'))
        spec = '{"compute":"fp32","z_loss":0.2,"model":{"vocab":4}}'
        check_score(compile_graph("train", spec), compile_graph("score", spec))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pjrt-plugin", type=Path)
    run(parser.parse_args().pjrt_plugin)
