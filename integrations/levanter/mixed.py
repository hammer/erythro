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


class ExplicitLayers(eqx.Module):
    """Run the same Levanter blocks in sequence for the unrolling control."""

    blocks: tuple

    def fold(self, hidden, mask, positions):
        for block in self.blocks:
            hidden = block(hidden, mask, positions)
        return hidden


def centered_objective(model, inputs):
    """Keep native activations but replace the loss head with centered FP32 math."""
    b = pack(**inputs)
    hidden = model.activations(b.tokens, mask=b.attn_mask).astype(jnp.float32)
    logits = hidden @ model.get_lm_head().astype(jnp.float32).T
    labels = jnp.roll(b.tokens, -1, axis=1)
    centered = logits - logits.max(axis=-1, keepdims=True)
    mask = jnp.arange(logits.shape[-1]) == labels[..., None]
    target = jnp.where(mask, centered, 0.0).sum(-1)
    per_token = jnp.log(jnp.exp(centered).sum(-1)) - target
    weights = b.loss_weight
    total = weights.sum()
    return (per_token * weights).sum() / jnp.where(total == 0, 1.0, total)


def reference(model, inputs, control):
    def compute(m):
        cast = POLICY.cast_to_compute(m)
        if control in ("unrolled", "both"):
            layers = ExplicitLayers(tuple(cast.layers.unstacked()))
            return eqx.tree_at(lambda x: x.layers, cast, layers)
        return cast

    def loss_fn(m):
        fn = centered_objective if control in ("centered", "both") else objective
        return fn(compute(m), inputs)

    loss, dm = eqx.filter_value_and_grad(loss_fn)(model)
    b = pack(**inputs)
    logits = compute(model).logits(b.tokens, mask=b.attn_mask)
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


def check(name: str, strict: bool, start: int, count: int, control: str) -> None:
    label = f"{control}/{name}/{'strict' if strict else 'default'}"
    fn = jit(name, strict=strict)
    oracle = eqx.filter_jit(reference, compiler_options=STRICT if strict else {})
    metrics = {k: Errors() for k in ("loss", "logits", "mask", "grad")}
    drift = []
    differing_seeds = []
    layer_errors = {}
    for seed in range(start, start + count):
        model = build(seed, 2, upcast_attn=name == "llama-upcast")
        b = batch(seed + 300)
        expected = oracle(model, b, control)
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
    parser.add_argument(
        "--reference",
        choices=("native", "unrolled", "centered", "both"),
        default="native",
        help="Native Levanter by default. Other settings modify the reference only for diagnosis.",
    )
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    with jax.set_mesh(cpu_mesh()), jax.default_matmul_precision("highest"):
        for name in ("llama-bf16", "llama-upcast"):
            for strict in (True, False):
                check(name, strict, args.start, args.count, args.reference)
