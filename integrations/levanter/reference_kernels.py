"""Portable JAX implementations of the Blood decoder's linked kernel interfaces."""

from functools import lru_cache
import re

import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir
from jaxlib.mlir import ir

from host import DTYPES
from linker import bind_kernels


@lru_cache(maxsize=16)
def _attention(window, precision):
    def forward(q, k, v, segments):
        b, n, h, d = q.shape
        kv = k.shape[2]
        query = q.reshape(b, n, kv, h // kv, d) * d**-0.5
        scores = jnp.einsum("bqhgd,bkhd->bhgqk", query, k, precision=precision)
        pos = jnp.arange(n)
        distance = pos[:, None] - pos[None, :]
        causal = distance >= 0
        if window:
            causal &= distance < window
        allowed = causal & (segments[:, :, None] == segments[:, None, :])
        masked = jnp.where(allowed[:, None, None], scores.astype(jnp.float32), -1e9)
        probs = jax.nn.softmax(masked, axis=-1).astype(v.dtype)
        out = jnp.einsum("bhgqk,bkhd->bqhgd", probs, v, precision=precision)
        return out.reshape(q.shape)

    def backward(q, k, v, segments, cot):
        _, pullback = jax.vjp(lambda a, b, c: forward(a, b, c, segments), q, k, v)
        return pullback(cot)

    return jax.jit(forward), jax.jit(backward)


@lru_cache(maxsize=8)
def _embedding(shape):
    @jax.jit
    def scatter(ids, cot):
        table = jnp.zeros(shape, jnp.float32)
        return table.at[ids].add(cot.astype(jnp.float32)).astype(cot.dtype)

    return scatter


@lru_cache(maxsize=8)
def _objective(z_loss, vocab_tile, precision):
    """Compute the weighted mean and both pullbacks using vocabulary tiles."""

    def loss(x, head, tokens, weights):
        vocab, width = head.shape
        tile = min(vocab_tile, vocab)
        count = (vocab + tile - 1) // tile
        labels = jnp.roll(tokens, -1, axis=1)
        # Accumulate across vocabulary tiles in FP32 and round gradients only
        # when crossing the boundary back into the decoder.
        x = x.astype(jnp.float32)
        head = head.astype(jnp.float32)
        padded = jnp.pad(head, ((0, count * tile - vocab), (0, 0)))

        def accumulate(state, chunk):
            maximum, denominator, target = state
            start, block = chunk
            ids = start + jnp.arange(tile)
            scores = jnp.matmul(x, block.T, precision=precision)
            scores = jnp.where(ids < vocab, scores, -jnp.inf)
            peak = jnp.maximum(maximum, scores.max(-1))
            total = denominator * jnp.exp(maximum - peak)
            total += jnp.exp(scores - peak[..., None]).sum(-1)
            target += jnp.where(labels[..., None] == ids, scores, 0).sum(-1)
            return (peak, total, target), None

        zeros = jnp.zeros_like(weights)
        state = (jnp.full_like(weights, -jnp.inf), zeros, zeros)
        if count == 1:
            state, _ = accumulate(state, (0, head))
        else:
            blocks = padded.reshape(count, tile, width)
            state, _ = jax.lax.scan(
                jax.checkpoint(accumulate), state, (jnp.arange(count) * tile, blocks)
            )
        peak, total, target = state
        partition = jnp.log(total)
        losses = partition - (target - peak)
        if z_loss:
            losses += z_loss * jnp.square(partition + peak)
        denom = weights.sum()
        return (losses * weights).sum() / jnp.where(denom == 0, 1.0, denom)

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))


def _lower(decl, config):
    """Use the declared shapes, including the actual batch within a scan."""
    name = decl.sym_name.value
    signature = ir.FunctionType(decl.function_type.value)
    inputs = [
        jax.ShapeDtypeStruct(tuple(t.shape), DTYPES[str(t.element_type)])
        for t in signature.inputs
    ]
    precision = jax.lax.Precision[config["precision"]]
    if name == "embedding_vjp":
        fn = _embedding(tuple(signature.results[0].shape))
    elif name == "objective":
        fn = _objective(config["z_loss"], config["vocab_tile"], precision)
    elif match := re.fullmatch(r"packed(?:_window_(\d+))?(_vjp)?", name):
        forward, backward = _attention(int(match[1] or 0), precision)
        fn = backward if match[2] else forward
    else:
        raise ValueError(f"no reference kernel for {name}")
    return fn.lower(*inputs)


def link_reference(spec, config):
    """Link all decoder declarations using the resolved Blood training config."""
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        kernels = {
            op.sym_name.value: _lower(op, config)
            for op in module.body.operations
            if op.operation.name == "func.func" and not op.regions[0].blocks
        }
        return bind_kernels(spec, module, kernels)
