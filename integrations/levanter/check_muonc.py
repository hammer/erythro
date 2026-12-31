"""Compare S7N's first four optimizer steps with the pinned Grug implementation.

Use the CPU environment in BELAY.md with JAX_NUM_CPU_DEVICES=2. The two
optimizers share fixed gradients from a scalar Blood projection. This checks
optimizer state and replay independently of end-to-end training.
"""

import argparse
import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import hyperball
import jax
import numpy as np
import optax
from experiments.grug.fast_track.heuristic import MoeHeuristic
from experiments.grug.fast_track.model import _small_top_k
from experiments.grug.fast_track.qb_balancing import qb_beta_hist
from host import Runtime, jit
from nvfp4_fixture import reference, request
from nvfp4_oracle import oracle

RTOL, ATOL = 1e-6, 1e-10
SEED = 19
STEPS = 10767
HEAD = "output_proj"
ROUTER = "layer.mlp.router"
SHAPES = {"experts": (4, 8, 12), HEAD: (8, 16), ROUTER: (8, 4)}


def recipe():
    """Keep the d512 schedule and S7N_MUONC_ARGS from Grug belay_s7.py."""
    base = MoeHeuristic().build_optimizer_config(
        num_train_steps=STEPS, batch_size=128, seq_len=4096, hidden_dim=512
    )
    config = dataclasses.replace(
        base,
        lr_schedule="cosine",
        muonh_decay_power=0.7,
        muonc_anneal_decay=0.2,
        muonc_anneal_decay_floor_frac=0.05,
        muonc_anneal_decay_lr_steps=145.16257629560624,
        muonc_anneal_air=True,
        muonc_anneal_adamc=12.5,
        adamc_adam_decay=0.3,
    )
    return config, {
        "lr": config.learning_rate,
        "adam_lr": config.adam_lr,
        "warmup": int(config.warmup * STEPS),
        "b1": config.beta1,
        "b2": config.beta2,
        "eps": config.epsilon,
        "momentum": config.momentum,
        "muon_eps": config.muon_epsilon,
        "matrix_decay": config.muonc_anneal_decay
        * config.muonc_anneal_decay_lr_steps
        / (config.learning_rate * STEPS),
        "floor_frac": config.muonc_anneal_decay_floor_frac,
        "head_decay": config.muonc_anneal_adamc,
        "router_decay": config.adamc_adam_decay,
    }


def unpack(params, state):
    groups = state.inner_state.inner_states
    head = groups["adamh"].inner_state[0]
    router = groups["adamc_adam"].inner_state[0]
    return jax.device_get(
        params
        | {
            "mu/experts": groups["muonh"].inner_state[0].momentum_buffer["experts"],
            "mu/" + HEAD: head.adam.mu[HEAD],
            "nu/" + HEAD: head.adam.nu[HEAD],
            "mu/" + ROUTER: router.mu[ROUTER],
            "nu/" + ROUTER: router.nu[ROUTER],
            "radius": head.init_radius[HEAD],
            "step": state.count.astype(np.float32),
        }
    )


@jax.jit
def grug_route(logits, pending):
    bias = -pending + pending.mean()
    selected, ids = _small_top_k(logits + bias, 3)
    margins = jax.sharding.reshard(
        logits - selected[:, -1:], jax.sharding.PartitionSpec("data", None)
    )
    beta, _, _ = qb_beta_hist(
        margins,
        jax.sharding.get_abstract_mesh(),
        target_share=0.5,
        num_experts=4,
        n_bins=10_000,
        batch_axes=("data",),
    )
    return ids[:, :2], beta


def gradients(state, ids, rng, capture):
    """Fixed token activations and cotangents. Each live expert consumes a draw stream."""
    x = rng.normal(size=(len(ids), 8)).astype(np.float32)
    dy = rng.normal(size=(len(ids), 12)).astype(np.float32)
    dw = np.zeros_like(state["experts"])
    draws = state["draws"].copy()
    for expert, weight in enumerate(state["experts"]):
        active = (ids == expert).any(axis=1)
        if not active.any():
            continue
        # Derive randomness from the logical expert and its saved draw count,
        # independent of physical placement and empty experts.
        packet = request(
            x[active],
            weight.T,
            dy[active],
            seed=[int(state["seed"]), expert, int(draws[expert])],
        )
        if capture is not None:
            capture.append(
                dict(
                    length=len(ids),
                    update=int(state["step"]) + 1,
                    expert=expert,
                    assignments=np.argwhere(ids == expert).tolist(),
                    request=packet,
                )
            )
        result = np.asarray(reference(packet)["dw"], np.float32)
        np.testing.assert_array_equal(
            result,
            np.asarray(oracle(packet)["dw"], np.float32),
            err_msg=f"expert {expert} dW",
        )
        dw[expert] = result.reshape(weight.T.shape).T
        draws[expert] += sum(
            len(packet[k]) for k in ("x_draw", "w_draw", "dy_dx_draw", "dy_dw_draw")
        )
    return {
        "experts": dw,
        HEAD: x.T @ rng.normal(size=(len(ids), 16)).astype(np.float32),
        ROUTER: x.T @ rng.normal(size=(len(ids), 4)).astype(np.float32),
    }, draws


def blood_update(step, current, grads):
    feed = current | {"grad/" + k: g for k, g in grads.items()}
    result = jax.device_get(step({port.name: feed[port.name] for port in step.inputs}))
    return current | result


def advance(step, route, current, capture=None):
    length = int(current["length"])
    rng = np.random.default_rng([int(current["seed"]), int(current["step"]), length])
    logits = rng.normal(size=(length, 4)).astype(np.float32)
    if current["step"] == 0:
        logits[:, -1] -= 10
    pending = current["pending"]
    routed = jax.device_get(
        route(
            {
                "logits": logits,
                "bias": -pending + pending.mean(),
                "cot": np.ones((length, 2), np.float32),
            }
        )
    )
    grads, draws = gradients(current, routed["routes"], rng, capture)
    state = blood_update(step, current, grads) | {
        "draws": draws,
        "pending": -routed["bias"],
    }
    return state, grads, logits, routed["routes"]


def differences(expected, got):
    if expected.keys() != got.keys():
        raise AssertionError(expected.keys() ^ got.keys())
    return [
        k
        for k, value in expected.items()
        if value.dtype != got[k].dtype
        or value.shape != got[k].shape
        or value.tobytes() != got[k].tobytes()
    ]


def compare(expected, got):
    """Report bit differences and tolerance failures separately."""
    exact = differences(expected, got)
    failed = []
    for k, v in expected.items():
        if (
            v.shape != got[k].shape
            or not np.isfinite(got[k]).all()
            or not np.allclose(v, got[k], rtol=RTOL, atol=ATOL)
        ):
            failed.append(k)
    report = {"byte_differences": exact, "numerical_failures": failed}
    if exact or failed:
        raise AssertionError(report)
    return report


def save(path, state):
    np.savez(path, **dict(sorted(state.items())))


def restore(path, seed, length, step):
    with np.load(path, allow_pickle=False) as archive:
        state = dict(archive)
    for key, expected in {"seed": seed, "length": length, "step": step}.items():
        if state[key] != expected:
            raise ValueError(f"checkpoint {key} mismatch")
    return state


def programs(spec):
    step = jit("muonc", json.dumps(spec), strict=True)
    moved = jit(
        "muonc", json.dumps(spec), strict=True, runtime=Runtime(device_ids=(1, 0))
    )
    # Confirm that logical experts move along with their optimizer slots.
    for port, original, restored in zip(
        step.inputs, step.input_layouts, moved.input_layouts, strict=True
    ):
        if port.name in ("experts", "mu/experts", "grad/experts"):
            before = original.devices_indices_map(tuple(port.shape))
            after = restored.devices_indices_map(tuple(port.shape))
            if any(before[device] == after[device] for device in before):
                raise AssertionError(f"unchanged expert placement for {port.name}")
    return step, moved


def sample(rng):
    return {k: rng.normal(size=v).astype(np.float32) for k, v in SHAPES.items()}


def initial_parameters(mesh, rng):
    initial = sample(rng)
    params = jax.device_put(
        initial, jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    )
    return initial, params


def grug_optimizer(mesh, config):
    tx = hyperball.reference(config, STEPS, mesh)

    @jax.jit(compiler_options={"xla_allow_excess_precision": False})
    def update(p, s, g):
        delta, s = tx.update(g, s, p)
        return optax.apply_updates(p, delta), s

    return tx.init, update


def check_decay(mesh):
    """Shorten warmup for this control so AdamC head decay clears FP32 roundoff."""
    config, spec = recipe()
    init, update = grug_optimizer(mesh, dataclasses.replace(config, warmup=2))
    step = jit("muonc", json.dumps(spec | {"warmup": 2}), strict=True)
    initial, params = initial_parameters(mesh, np.random.default_rng(SEED))
    state = init(params)
    current = unpack(params, state)
    zeros = {k: np.zeros_like(v) for k, v in initial.items()}
    for _ in range(2):
        params, state = update(params, state, zeros)
        current = blood_update(step, current, zeros)
        compare(unpack(params, state) | jax.device_get(state.hyperparams), current)
    for name, value in initial.items():
        if np.linalg.norm(current[name]) >= np.linalg.norm(value):
            raise AssertionError(f"missing decay with zero gradients for {name}")


def check(mesh, length, folder, capture):
    config, spec = recipe()
    init, update = grug_optimizer(mesh, config)
    step, moved = programs(spec)
    route = jit(
        "router", json.dumps({"tokens": length, "experts": 4, "k": 2}), strict=True
    )
    initial, params = initial_parameters(mesh, np.random.default_rng(SEED))
    state = init(params)
    pending = np.zeros(4, np.float32)
    current = unpack(params, state) | {
        "pending": pending,
        "seed": np.array(SEED),
        "length": np.array(length),
        "draws": np.zeros(4, np.int64),
    }
    once, twice = folder / "once.npz", folder / "twice.npz"
    draws = np.zeros(4, np.int64)
    for i in range(4):
        current, grads, logits, ids = advance(step, route, current, capture)
        routes, pending = jax.device_get(grug_route(logits, pending))
        np.testing.assert_array_equal(routes, ids)
        # Count only occupied rows and the active weights, before any padding.
        counts = np.bincount(routes.ravel(), minlength=4)
        _, width, hidden = SHAPES["experts"]
        draws += counts * (width + 2 * hidden) + (counts > 0) * width * hidden
        params, state = update(params, state, grads)
        expected = (
            unpack(params, state)
            | jax.device_get(state.hyperparams)
            | {"pending": pending, "draws": draws}
        )
        compare(expected, {k: current[k] for k in expected})
        if i == 0:
            compare(initial, {k: current[k] for k in initial})
            if current["draws"][-1] or current["mu/experts"][-1].any():
                raise AssertionError(
                    "idle expert consumed draws or accumulated momentum"
                )
            save(once, current)
            restored = restore(once, SEED, length, 1)
            compare(current, restored)
            swapped = restored["mu/experts"].copy()
            swapped[[0, 1]] = swapped[[1, 0]]
            if differences(current, restored | {"mu/experts": swapped}) != [
                "mu/experts"
            ]:
                raise AssertionError("failed to isolate swapped momentum at zero LR")
        if i == 1:
            first_delta = {
                k: float(np.linalg.norm(current[k] - v)) for k, v in initial.items()
            }
            if not all(first_delta.values()):
                raise AssertionError(f"missing first nonzero update {first_delta}")
            if not current["draws"][-1] or np.array_equal(
                current["experts"][-1], initial["experts"][-1]
            ):
                raise AssertionError("idle expert did not reactivate")
            replay, *_ = advance(moved, route, restored)
            compare(current, replay)
            reset_draws = restored | {"draws": np.zeros_like(restored["draws"])}
            _, changed, *_ = advance(moved, route, reset_draws)
            if np.array_equal(changed["experts"], grads["experts"]):
                raise AssertionError(
                    "resetting rounding counters did not change expert gradients"
                )
            save(twice, current)

    for path, seed, field in [(once, SEED, "step"), (twice, SEED + 1, "seed")]:
        try:
            restore(path, seed, length, 2)
        except ValueError as exc:
            if str(exc) != f"checkpoint {field} mismatch":
                raise
        else:
            raise AssertionError(f"accepted changed {field}")
    replay = restore(twice, SEED, length, 2)
    for _ in range(2):
        replay, *_ = advance(step, route, replay)
    report = compare(current, replay)
    uninterrupted, resumed = folder / "full.npz", folder / "resumed.npz"
    save(uninterrupted, current)
    save(resumed, replay)
    if uninterrupted.read_bytes() != resumed.read_bytes():
        raise AssertionError("checkpoint bytes differ")
    print(
        json.dumps(
            dict(
                length=length,
                steps=4,
                first_delta_l2=first_delta,
                draws=current["draws"].tolist(),
                **report,
                checkpoint_bytes=uninterrupted.stat().st_size,
            )
        )
    )


def stress(mesh):
    """Compare every warmup update on shared synthetic FP32 gradients."""
    config, spec = recipe()
    init, update = grug_optimizer(mesh, config)
    step = jit("muonc", json.dumps(spec), strict=True)
    rng = np.random.default_rng(SEED)
    _, params = initial_parameters(mesh, rng)
    state = init(params)
    current = unpack(params, state)
    first_exact = {}
    first_failure = {}
    maxima = {}
    failed_updates = 0
    for number in range(1, spec["warmup"] + 1):
        grads = sample(rng)
        current = blood_update(step, current, grads)
        params, state = update(params, state, grads)
        expected = unpack(params, state) | jax.device_get(state.hyperparams)
        changed = differences(expected, current)
        failed = False
        for key, target in expected.items():
            result = current[key]
            if target.dtype != result.dtype or target.shape != result.shape:
                raise AssertionError(key)
            if not np.isfinite(result).all() or not np.isfinite(target).all():
                raise AssertionError(f"nonfinite {key} at update {number}")
            if key not in changed:
                continue
            error = np.abs(target - result)
            maxima[key] = max(maxima.get(key, 0.0), float(error.max()))
            unequal = target.view(np.uint32) != result.view(np.uint32)
            out_of_range = ~np.isclose(result, target, rtol=RTOL, atol=ATOL)
            failed |= bool(out_of_range.any())
            for mask, report in ((unequal, first_exact), (out_of_range, first_failure)):
                if key in report or not mask.any():
                    continue
                idx = tuple(int(i) for i in np.argwhere(mask)[0])
                report[key] = {
                    "update": number,
                    "index": idx,
                    "grug": float(target[idx]),
                    "blood": float(result[idx]),
                    "abs_error": float(error[idx]),
                    "tolerance": ATOL + RTOL * abs(float(target[idx])),
                }
        failed_updates += int(failed)
    print(
        json.dumps(
            {
                "backend": jax.default_backend(),
                "jax": jax.__version__,
                "seed": SEED,
                "updates": spec["warmup"],
                "rtol": RTOL,
                "atol": ATOL,
                "max_abs": maxima,
                "first_byte_difference": first_exact,
                "first_tolerance_failure": first_failure,
                "updates_outside_tolerance": failed_updates,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return int(bool(failed_updates))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--export-projections",
        type=Path,
        help="save live expert inputs and draws from the uninterrupted updates",
    )
    modes.add_argument(
        "--stress",
        action="store_true",
        help="run the full d512 warmup on synthetic FP32 gradients",
    )
    args = parser.parse_args()
    mesh = jax.make_mesh(
        (1,),
        ("data",),
        devices=jax.devices()[:1],
        axis_types=(jax.sharding.AxisType.Explicit,),
    )
    with jax.set_mesh(mesh), TemporaryDirectory() as folder:
        if args.stress:
            raise SystemExit(stress(mesh))
        capture = [] if args.export_projections else None
        check_decay(mesh)
        for length in (7, 8):
            check(mesh, length, Path(folder), capture)
        if capture is not None:
            args.export_projections.write_text(json.dumps(capture, allow_nan=False))
