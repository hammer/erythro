"""Compare consecutive sharded Blood updates with Grug MoEMLP and Optax."""

import argparse
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

from check_experts import batch, grug_reference, grug_transport
from experts import TRANSPORTS, routed_mlp
from host import Runtime, load_module

CAPACITY = 1.05
PARAMETERS = ("router", "gate_up", "down")
OPTIMIZER = dict(lr=0.0002, b1=0.9, b2=0.95, eps=1e-6, decay=0.1)


def predicted_drops(routes, experts, devices, implementation):
    """Count overflows directly from assignment order and transport capacity."""
    if implementation == "ragged_all_to_all":
        # Grug splits each receiver's contiguous expert range into two chunks.
        limit = math.ceil(CAPACITY * routes.size / devices / 2)
        chunks = routes // (experts // (devices * 2))
        totals = np.bincount(chunks.ravel(), minlength=devices * 2)
        return int(np.maximum(totals - limit, 0).sum())
    pool = math.ceil(CAPACITY * routes.size / devices**2)
    per_expert = math.ceil(CAPACITY * routes.size / experts)
    accepted = np.zeros(experts, np.int32)
    for sender in routes.reshape(devices, -1):
        destinations = sender // (experts // devices)
        for target in range(devices):
            sent = sender[destinations == target][:pool]
            accepted += np.bincount(sent, minlength=experts)
    return int(routes.size - np.minimum(accepted, per_expert).sum())


def run(experts, k, transport, activation):
    devices = jax.local_device_count()
    tokens, width, hidden = 96 * devices, 64, 32
    runtime = Runtime(jax.default_backend())
    spec = routed_mlp(
        runtime,
        devices=devices,
        experts=experts,
        k=k,
        tokens=tokens,
        width=width,
        hidden=hidden,
        implementation=transport,
        capacity_factor=CAPACITY,
        compute="bf16",
        activation=activation,
        optimizer=OPTIMIZER | dict(clip=0, warmup=0, min_ratio=1.0),
    )
    step = load_module(spec, runtime, strict=True)
    grug = grug_reference(k, transport, CAPACITY, strict=True)
    tx = optax.adamw(
        learning_rate=OPTIMIZER["lr"],
        b1=OPTIMIZER["b1"],
        b2=OPTIMIZER["b2"],
        eps=OPTIMIZER["eps"],
        weight_decay=OPTIMIZER["decay"],
    )
    initial = batch(tokens, experts, k, width, hidden, activation)
    params = {name: initial[name] for name in PARAMETERS}
    moments = tx.init(params)
    bias = np.zeros(experts, np.float32)
    state = params | {"step": np.asarray(0, np.float32), "bias": bias}
    for prefix in ("mu", "nu"):
        state.update(
            {f"{prefix}/{name}": np.zeros_like(p) for name, p in params.items()}
        )

    @jax.jit(compiler_options={"xla_allow_excess_precision": False})
    def update(p, opt_state, grads):
        changes, next_state = tx.update(grads, opt_state, p)
        return optax.apply_updates(p, changes), next_state

    rng = np.random.default_rng(2026)
    records = []
    replay = {}
    worst = {}
    for i in range(4):
        # Start balanced, skew one sender pool, then restore the original mix
        # with fresh rows. Neither trajectory ever resets the pending bias.
        x = np.roll(initial["x"], 7 * i, axis=0)
        if i == 1:
            x[: tokens // 3] = initial["x"][0]
        x += rng.normal(0, 0.002, x.shape).astype(np.float32)
        feed = dict(
            x=x.astype(jnp.bfloat16),
            cot=np.roll(initial["cot"], 3 * i, axis=0).astype(jnp.bfloat16),
        )
        result = step(state | feed)
        current = jax.device_get(result)
        if i == 2:
            # Replay exactly the first restored batch, changing only its
            # incoming bias. Discard the control's updates.
            control = step(state | feed | {"bias": np.zeros_like(bias)})
            alternative = np.asarray(control["routes"])
            mismatch = np.sort(current["routes"], axis=1) != np.sort(
                alternative, axis=1
            )
            replay = dict(
                step=i + 1,
                zero_bias_drops=int(control["dropped"]),
                tokens_switching_experts=int(
                    np.count_nonzero(np.any(mismatch, axis=1))
                ),
            )
            if (
                predicted_drops(alternative, experts, devices, transport)
                != replay["zero_bias_drops"]
            ):
                raise AssertionError("incorrect capacity on zero-bias replay")
        state = {name: result[name] for name in state}
        model = {name: arr.astype(jnp.bfloat16) for name, arr in params.items()}
        target = jax.device_get(grug(feed | model | {"bias": bias}))
        bias = target["bias"]
        grads = {name: target[f"d{name}"].astype(np.float32) for name in PARAMETERS}
        params, moments = jax.device_get(update(params, moments, grads))
        target.update(params)
        target["step"] = moments[0].count
        for prefix, group in (("mu", moments[0].mu), ("nu", moments[0].nu)):
            target.update({f"{prefix}/{key}": value for key, value in group.items()})

        ids = current["routes"]
        counts = np.bincount(ids.ravel(), minlength=experts)
        np.testing.assert_array_equal(current["counts"], counts)
        drops = predicted_drops(ids, experts, devices, transport)
        if int(current["dropped"]) != drops:
            raise AssertionError(
                f"step {i + 1}: predicted {drops} drops, got {current['dropped']}"
            )
        if current.keys() != target.keys():
            raise AssertionError(current.keys() ^ target.keys())
        for key, value in current.items():
            actual, expected = value.astype(np.float32), target[key].astype(np.float32)
            label = f"step {i + 1} {key}"
            if key in ("step", "routes", "counts", "dropped"):
                np.testing.assert_array_equal(actual, expected, err_msg=label)
            else:
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-5,
                    atol=1e-5,
                    equal_nan=False,
                    err_msg=label,
                )
                worst[key] = max(
                    worst.get(key, 0.0), float(np.max(abs(actual - expected)))
                )
        records.append(
            dict(
                step=i + 1,
                drops=drops,
                load=float(current["load"]),
                max_bias=float(np.max(abs(current["bias"]))),
                objective=float(
                    np.sum(
                        current["output"].astype(np.float32)
                        * feed["cot"].astype(np.float32)
                    )
                ),
            )
        )
    if records[0]["drops"] or not records[1]["drops"]:
        raise AssertionError("expected balanced then overloaded transport")
    for name in PARAMETERS:
        if np.array_equal(current[name], initial[name]):
            raise AssertionError(f"no updates for {name}")
    print(
        json.dumps(
            dict(
                devices=devices,
                backend=runtime.backend,
                experts=experts,
                k=k,
                activation=activation,
                assignments=tokens * k,
                transport=transport,
                reference=grug_transport(transport),
                steps=records,
                replay=replay,
                max_abs=worst,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--implementation",
        choices=TRANSPORTS,
        default="fixed_pooled_wave_all_to_all",
    )
    parser.add_argument("--activation", choices=("relu2", "swiglu"), default="relu2")
    args = parser.parse_args()
    if jax.local_device_count() not in (2, 4, 8):
        parser.error("use 2, 4 or 8 local devices")
    with jax.default_matmul_precision("highest"):
        for e, k in [(128, 4), (384, 8)]:
            run(e, k, args.implementation, args.activation)
