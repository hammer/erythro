"""Compare full decoder gradients under two different BF16 attention policies."""

import argparse
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np

from comparisons import STRICT, Errors, cpu_mesh
from decoder import batch, build, objective, pack, relative
from host import jit

POLICY = jmp.Policy(
    param_dtype=jnp.float32, compute_dtype=jnp.bfloat16, output_dtype=jnp.float32
)


def reference(model, inputs):
    def loss_fn(m):
        return objective(POLICY.cast_to_compute(m), inputs)

    loss, dm = eqx.filter_value_and_grad(loss_fn)(model)
    b = pack(**inputs)
    logits = POLICY.cast_to_compute(model).logits(b.tokens, mask=b.attn_mask)
    return {
        "loss": loss,
        "logits": logits,
        "mask": b.loss_weight,
        **{"grad/" + k: v for k, v in dm.to_state_dict().items()},
    }


def flattened_grads(tensors):
    return np.concatenate(
        [
            np.ravel(np.asarray(tensors[k]))
            for k in sorted(tensors)
            if k.startswith("grad/")
        ]
    )


def check(name: str, strict: bool, start: int, count: int) -> None:
    label = f"{name}/{'strict' if strict else 'default'}"
    fn = jit(name, strict=strict)
    oracle = eqx.filter_jit(reference, compiler_options=STRICT if strict else {})
    metrics = {k: Errors() for k in ("loss", "logits", "mask", "grad")}
    drift = []
    differing_seeds = []
    layer_errors = {}
    for seed in range(start, start + count):
        model = build(seed, 2, upcast_attn=name == "llama-upcast")
        b = batch(seed + 300)
        expected = oracle(model, b)
        got = fn(model.to_state_dict() | b)
        if expected.keys() != got.keys():
            raise KeyError(expected.keys() ^ got.keys())
        for key, value in expected.items():
            category = key.split("/")[0]
            metrics[category].add(f"{seed}/{key}", got[key], value)
            if category == "grad":
                layer_errors.setdefault(key, Errors()).add(str(seed), got[key], value)
        error = relative(flattened_grads(got), flattened_grads(expected))
        if error:
            differing_seeds.append(seed)
        drift.append(error)
    for category, metric in metrics.items():
        metric.report(f"{label}/{category}", diagnostic=category != "mask")
    print(
        json.dumps(
            dict(
                test=label + "/grad-rel-l2",
                median=float(np.median(drift)),
                maximum=max(drift),
                worst_seed=start + int(np.argmax(drift)) if max(drift) else None,
                differing_seeds=differing_seeds,
                differing_elements={
                    k: v.different for k, v in layer_errors.items() if v.different
                },
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=100)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    with jax.set_mesh(cpu_mesh()), jax.default_matmul_precision("highest"):
        for name in ("llama-bf16", "llama-upcast"):
            for strict in (True, False):
                check(name, strict, args.start, args.count)
