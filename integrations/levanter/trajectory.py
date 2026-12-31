"""Replay changing packed batches through independent Levanter and Erythro optimizers."""

import argparse
import json
from functools import partial

import jax
import numpy as np
import optax

from comparisons import STRICT, Errors, cpu_mesh
from decoder import batch, build, objective, relative, state
from host import jit
from mixed import POLICY

STEPS = 26
STRESS_SEED = 2027
FRESH = range(3000, 3008)


def vector(tensors, keys):
    return np.concatenate(
        [np.ravel(np.asarray(tensors[k], dtype=np.float64)) for k in keys]
    )


def compare(program: str, strict: bool) -> None:
    label = f"{program}/{'strict' if strict else 'default'}"
    fn = jit(program, strict=strict)
    upcast = program == "step-upcast"
    template = build(0, 2, upcast_attn=upcast)
    tx = optax.adamw(1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01)

    @partial(jax.jit, compiler_options=STRICT if strict else {})
    def native(weights, opt, data):
        def loss(params):
            model = template.from_state_dict(params)
            if program != "step":
                model = POLICY.cast_to_compute(model)
            return objective(model, data)

        value, grad = jax.value_and_grad(loss)(weights)
        updates, new_opt = tx.update(grad, opt, weights)
        return value, optax.apply_updates(weights, updates), new_opt

    for seed in [STRESS_SEED, *FRESH]:
        params = build(seed, 2, upcast_attn=upcast).to_state_dict()
        keys = sorted(params)
        origin = vector(params, keys)
        opt = tx.init(params)
        current = state(params, opt)
        losses, ref = [], []
        checkpoints = {}
        for i in range(STEPS):
            # The first batch matches the one-step comparison. After that each
            # seed gets its own stream, shared by all precision policies.
            data = batch(seed + 300 if i == 0 else 100000 + seed * STEPS + i)
            value, params, opt = native(params, opt, data)
            current = fn(current | data)
            losses.append(float(current.pop("loss")))
            ref.append(float(value))
            if i + 1 in (1, 6, STEPS):
                errors = Errors()
                errors.compare(label, current, state(params, opt))
                x, y = vector(current, keys), vector(params, keys)
                checkpoints[i + 1] = dict(
                    parameter_relative_l2=relative(x, y),
                    change_relative_l2=relative(x - origin, y - origin),
                    max_parameter_abs=float(np.max(np.abs(x - y))),
                    max_state_abs=errors.max_abs,
                    outside=errors.outside,
                )
        if not np.isfinite([losses, ref]).all() or float(current["step"]) != STEPS:
            raise ArithmeticError(f"invalid trajectory for {seed}")
        print(
            json.dumps(
                dict(
                    test=label,
                    seed=seed,
                    sample="stress" if seed == STRESS_SEED else "fresh",
                    loss_relative_l2=relative(losses[6:], ref[6:]),
                    max_loss_abs=float(np.max(np.abs(np.subtract(losses, ref)))),
                    checkpoints=checkpoints,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", choices=("step", "step-bf16", "step-upcast"))
    args = parser.parse_args()
    with jax.set_mesh(cpu_mesh()), jax.default_matmul_precision("highest"):
        for strict in (True, False):
            compare(args.program, strict)
