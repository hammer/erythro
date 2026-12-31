"""Separate trace, XLA compile and hot execution on the same flat AdamW interface."""

import argparse
import json
import statistics
import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jaxlib import xla_client

from comparisons import cpu_mesh
from decoder import batch, build, objective, state
from host import emit


def timer(f: Callable, count: int) -> float:
    samples = []
    for _ in range(count):
        start = time.perf_counter_ns()
        f()
        samples.append(time.perf_counter_ns() - start)
    return statistics.median(samples) / 1e6


def benchmark(order: str) -> None:
    model = build(42, 2)
    params = model.to_state_dict()
    tx = optax.adamw(1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01)
    template = tx.init(params)
    inputs = batch(17)
    feed = state(params, template) | inputs

    def blood():
        return json.loads(emit("adam"))

    module = blood()
    names = [p["name"] for p in module["inputs"]]
    outputs = [p["name"] for p in module["outputs"]]
    device = jax.devices("cpu")[0]
    buffers = [jax.device_put(feed[key], device) for key in names]
    jax.block_until_ready(buffers)

    def make_jax():
        # Same positional ABI as Blood. This includes rebuilding Levanter's
        # stacked layer representation and unpacking the output state.
        def step(*args):
            data = dict(zip(names, args, strict=True))
            weights = {k: data[k] for k in params}
            batch_data = {k: data[k] for k in inputs}
            moment = template[0]._replace(
                count=data["step"].astype(jnp.int32),
                mu={k: data["mu/" + k] for k in params},
                nu={k: data["nu/" + k] for k in params},
            )

            def loss(p):
                return objective(model.from_state_dict(p), batch_data)

            grads = jax.grad(loss)(weights)
            updates, opt = tx.update(grads, (moment, *template[1:]), weights)
            result = optax.apply_updates(weights, updates)
            result["step"] = opt[0].count.astype(jnp.float32)
            result.update({"mu/" + k: v for k, v in opt[0].mu.items()})
            result.update({"nu/" + k: v for k, v in opt[0].nu.items()})
            return tuple(result[k] for k in outputs)

        return jax.jit(step, keep_unused=True)

    cached = make_jax()
    mlir = {"blood": module["mlir"], "jax": cached.lower(*buffers).as_text()}
    durations = {
        "blood_emit_ms": timer(blood, 21),
        "jax_fresh_lower_ms": timer(lambda: make_jax().lower(*buffers).as_text(), 9),
        "jax_reused_lower_ms": timer(lambda: cached.lower(*buffers).as_text(), 21),
    }
    executables = {}
    for key in order.split(","):
        start = time.perf_counter_ns()
        options = xla_client.CompileOptions()
        options.executable_build_options.use_spmd_partitioning = True
        options.executable_build_options.use_shardy_partitioner = True
        executables[key] = device.client.compile_and_load(mlir[key], [device], options)
        durations[key + "_compile_ms"] = (time.perf_counter_ns() - start) / 1e6

    def run(key):
        return jax.block_until_ready(executables[key].execute(buffers))

    a, b = run("blood"), run("jax")
    for name, x, y in zip(outputs, a, b, strict=True):
        np.testing.assert_allclose(
            x, y, atol=1e-5, rtol=1e-5, err_msg=name, equal_nan=False
        )
    samples = {"blood": [], "jax": []}
    for i in range(111):
        for name in ("blood", "jax") if i % 2 == 0 else ("jax", "blood"):
            start = time.perf_counter_ns()
            run(name)
            if i >= 10:
                samples[name].append((time.perf_counter_ns() - start) / 1e3)
    for key, values in samples.items():
        durations[key + "_hot_us"] = statistics.median(values)
    print(json.dumps(durations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--order", choices=["blood,jax", "jax,blood"], default="blood,jax"
    )
    args = parser.parse_args()
    with jax.set_mesh(cpu_mesh()), jax.default_matmul_precision("highest"):
        benchmark(args.order)
