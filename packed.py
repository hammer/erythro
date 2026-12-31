"""Link Grug kernels and their derivatives into a Blood training module."""

from functools import lru_cache

import jax
import jax.numpy as jnp
from experiments.grug.fast_track.model import (
    _CE_BLOCK_SIZES,
    BlockSizes,
    _embedding_gather_bwd,
)
from jax._src.interpreters import mlir
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from jaxlib.mlir import ir
from levanter.grug.attention import (
    AttentionMask,
    gpu_fa4_cute_attention,
    reference_attention,
)
from levanter.grug.loss import fused_linear_softmax_cross_entropy_loss

from host import bytecode


def attention_functions(backend, window=None):
    def forward(q, k, v, segments):
        mask = AttentionMask.causal(sliding_window=window).with_segment_ids(segments)
        if backend == "gpu_fa4_cute":
            return gpu_fa4_cute_attention(q, k, v, mask)
        if backend == "reference":
            return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)
        raise ValueError(backend)

    def backward(q, k, v, segments, cot):
        _, pullback = jax.vjp(lambda x, y, z: forward(x, y, z, segments), q, k, v)
        return pullback(cot)

    return forward, backward


def merge_kernel(module, name, lowered):
    """Replace a typed declaration. Share only the identical named device mesh."""
    kernel = ir.Module.parse(bytecode(lowered.compiler_ir("stablehlo")))
    symbols = ir.SymbolTable(module.operation)
    declaration = symbols[name]
    function = ir.SymbolTable(kernel.operation)["main"]
    if function.attributes["function_type"] != declaration.attributes["function_type"]:
        raise TypeError(f"Grug signature differs at {name}")
    declaration.erase()
    for op in list(kernel.body.operations):
        if op.operation.name != "sdy.mesh":
            continue
        symbol = op.sym_name.value
        if symbol in symbols:
            if symbols[symbol].attributes["mesh"] != op.attributes["mesh"]:
                raise ValueError("incompatible meshes")
            op.operation.erase()
        else:
            module.body.append(op)
    if mlir.merge_mlir_modules(module, name, kernel) != name:
        raise ValueError(f"duplicate linked function {name}")


@lru_cache(maxsize=4)
def _attention_pair(backend, window):
    return tuple(map(jax.jit, attention_functions(backend, window)))


@lru_cache(maxsize=8)
def _objective(z_loss, tile):
    """Compute both trainable partials in the same call as the scalar loss."""

    def loss(x, weight, tokens, scores):
        labels = jnp.pad(tokens[:, 1:], ((0, 0), (0, 1)))
        # A masked zero denominator in Grug's mean can still poison its VJP.
        # Divide the global sum by a safe weight count before differentiation.
        total = fused_linear_softmax_cross_entropy_loss(
            x,
            weight.T,
            labels,
            weight=scores,
            reduction="sum",
            logsumexp_weight=z_loss or None,
            implementation="xla_fast_bwd",
            block_sizes=BlockSizes(
                b_block_size=_CE_BLOCK_SIZES.b_block_size, v_block_size=tile
            ),
        )

        count = scores.sum()
        return total / jnp.where(count == 0, 1.0, count)

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1)))


@lru_cache(maxsize=8)
def _embedding_vjp(vocab, width):
    def scatter(ids, cot):
        # Grug adds in FP32 on each shard and rounds before the collective.
        shape_only = jnp.zeros((0, vocab, width), dtype=cot.dtype)
        return _embedding_gather_bwd((ids, shape_only), cot)[0]

    return jax.jit(scatter)


def link_kernels(spec, config, backend, mesh):
    """Resolve only requested declarations in the training program."""
    shape = config["model"]
    batch = shape["batch"] // config.get("microbatches", 1)
    length = shape["length"]
    width = shape["width"] // shape["heads"]
    dtype = jnp.bfloat16 if config["compute"] == "bf16" else jnp.float32
    layout = NamedSharding(mesh, P("data", None, None, None))
    q = jax.ShapeDtypeStruct(
        (batch, length, shape["heads"], width), dtype, sharding=layout
    )
    k = jax.ShapeDtypeStruct(
        (batch, length, shape["kv_heads"], width), dtype, sharding=layout
    )
    seg = jax.ShapeDtypeStruct(
        (batch, length), jnp.int32, sharding=NamedSharding(mesh, P("data", None))
    )
    kernels = {}
    if config.get("linked_embedding"):
        cot = jax.ShapeDtypeStruct(
            (batch, length, shape["width"]),
            dtype,
            sharding=NamedSharding(mesh, P("data", None, None)),
        )
        kernels["embedding_vjp"] = _embedding_vjp(shape["vocab"], shape["width"]).lower(
            seg, cot
        )
    if config.get("linked_loss"):
        x = jax.ShapeDtypeStruct(
            (batch, length, shape["width"]),
            dtype,
            sharding=NamedSharding(mesh, P("data", None, None)),
        )
        w = jax.ShapeDtypeStruct(
            (shape["vocab"], shape["width"]),
            dtype,
            sharding=NamedSharding(mesh, P(None, None)),
        )
        scores = jax.ShapeDtypeStruct(seg.shape, jnp.float32, sharding=seg.sharding)
        kernels["objective"] = _objective(
            config.get("z_loss", 1e-4),
            config.get("vocab_tile", _CE_BLOCK_SIZES.v_block_size),
        ).lower(x, w, seg, scores)
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        if config.get("linked_attention"):
            symbols = ir.SymbolTable(module.operation)
            window = shape.get("variants", {}).get("sliding_window")
            candidates = {"packed": None}
            if window:
                candidates[f"packed_window_{window}"] = window
            if not any(name in symbols for name in candidates):
                raise ValueError(
                    "missing attention declaration for the requested window"
                )
            for name, size in candidates.items():
                if name in symbols:
                    forward, backward = _attention_pair(backend, size)
                    kernels[name] = forward.lower(q, k, k, seg)
                    kernels[name + "_vjp"] = backward.lower(q, k, k, seg, q)
        for name, lowered in kernels.items():
            merge_kernel(module, name, lowered)
        if not module.operation.verify():
            raise ValueError("invalid linked module")
        return spec | {"mlir": bytecode(module)}
