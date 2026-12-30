"""Link a packed Grug attention forward and VJP into a Blood training module."""

import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir
from jax.sharding import NamedSharding, PartitionSpec as P
from jaxlib.mlir import ir
from levanter.grug.attention import (
    AttentionMask,
    gpu_fa4_cute_attention,
    reference_attention,
)

from host import bytecode


def attention_functions(backend):
    def forward(q, k, v, segments):
        mask = AttentionMask.causal().with_segment_ids(segments)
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


def link_attention(spec, config, backend, mesh):
    """Lower one pair of Grug functions and return a verified module for XLA."""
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
    forward, backward = attention_functions(backend)
    fwd = jax.jit(forward).lower(q, k, k, seg)
    bwd = jax.jit(backward).lower(q, k, k, seg, q)
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        merge_kernel(module, "packed", fwd)
        merge_kernel(module, "packed_vjp", bwd)
        if not module.operation.verify():
            raise ValueError("invalid linked module")
        return spec | {"mlir": bytecode(module)}
