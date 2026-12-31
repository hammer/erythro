"""Compile a sharded Erythro router with Grug's expert bank and custom VJP."""

import json

import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from jaxlib.mlir import ir
from levanter.grug.grug_moe import moe_mlp

from host import Runtime, bytecode, emit
from packed import merge_kernel


def expert_step(mesh, implementation, capacity_factor):
    """Call the selected transport in both directions, sharing dispatch residuals."""

    def step(x, routes, weights, gate_up, down, cot):
        def bank(inputs, scales, up_proj, down_proj):
            y, counts = moe_mlp(
                inputs,
                routes,
                scales,
                up_proj,
                down_proj,
                implementation=implementation,
                mesh=mesh.abstract_mesh,
                capacity_factor=capacity_factor,
                pooled_transport_capacity_factor=capacity_factor,
                report_capacity_overflow=True,
            )
            return y, counts.dropped

        y, backward, dropped = jax.vjp(bank, x, weights, gate_up, down, has_aux=True)
        return y, dropped, *backward(cot)

    return step


def routed_mlp(
    runtime: Runtime,
    *,
    devices: int,
    tokens: int,
    experts: int,
    k: int,
    width: int,
    hidden: int,
    implementation: str,
    capacity_factor: float = 1.05,
):
    """Link one FP32 SwiGLU block on an explicit one-dimensional expert mesh."""
    if implementation not in ("fixed_pooled_wave_all_to_all", "ragged_all_to_all"):
        raise ValueError(f"unsupported expert transport {implementation}")
    if devices < 2 or experts % devices or tokens % devices:
        raise ValueError("tokens and experts must divide across at least two devices")
    model = dict(
        routing=dict(tokens=tokens, experts=experts, k=k, devices=devices),
        width=width,
        hidden=hidden,
    )
    spec = json.loads(emit("routed", json.dumps(model)))
    mesh = Mesh(runtime.devices(devices), ("expert",), axis_types=(AxisType.Explicit,))

    def shard(shape, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(
            shape, dtype, sharding=NamedSharding(mesh, P("expert"))
        )

    step = expert_step(mesh, implementation, capacity_factor)
    with jax.set_mesh(mesh):
        lowered = jax.jit(step).lower(
            shard((tokens, width)),
            shard((tokens, k), jnp.int32),
            shard((tokens, k)),
            shard((experts, width, hidden * 2)),
            shard((experts, hidden, width)),
            shard((tokens, width)),
        )
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        merge_kernel(module, "experts", lowered)
        if not module.operation.verify():
            raise ValueError("invalid linked expert module")
        return spec | {"mlir": bytecode(module)}
