"""Hold out fresh batches to test the BF16 attention pullback after tracing changes."""

import argparse

import jax
import jax.numpy as jnp
from levanter.grug.attention import AttentionMask, reference_attention

from comparisons import STRICT, Errors
from host import jit


def check(softmax: str, strict: bool, start: int, count: int) -> int:
    fields = ("output", "dq", "dk", "dv")
    metrics = {key: Errors() for key in fields}
    name = "attention-bf16" if softmax == "fp32" else "attention-narrow"
    dtype = jnp.float32 if softmax == "fp32" else None
    fn = jit(name, strict=strict)

    def objective(q, k, v, cot, segments):
        mask = AttentionMask.causal(sliding_window=20).with_segment_ids(segments)
        y = reference_attention(q, k, v, mask, logits_dtype=dtype)
        return jnp.sum(y * cot), y

    oracle = jax.jit(
        jax.value_and_grad(objective, (0, 1, 2), has_aux=True),
        compiler_options=STRICT if strict else {},
    )
    for seed in range(start, start + count):
        keys = jax.random.split(jax.random.key(seed), 5)
        args = [
            jax.random.normal(key, (2, 64, h, 8)).astype(jnp.bfloat16)
            for key, h in zip(keys[:3], (4, 2, 2), strict=True)
        ]
        cot = jax.random.normal(keys[3], args[0].shape)
        cuts = jax.random.randint(keys[4], (2, 1), minval=1, maxval=64)
        segments = (jnp.arange(64)[None, :] >= cuts).astype(jnp.int32)
        (_, y), gradients = oracle(*args, cot, segments)
        got = fn(dict(q=args[0], k=args[1], v=args[2], cot=cot, segments=segments))
        for key, ref in zip(fields, (y, *gradients), strict=True):
            metrics[key].add(str(seed), got[key], ref)
    for key, err in metrics.items():
        err.report(f"{name}/{'strict' if strict else 'default'}/{key}", diagnostic=True)
    return sum(err.different for err in metrics.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=31)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--softmax", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    with jax.default_matmul_precision("highest"):
        misses = [
            check(args.softmax, strict, args.start, args.count)
            for strict in (True, False)
        ]
    print(f"Unequal elements under strict and default precision: {misses}")
