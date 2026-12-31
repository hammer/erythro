"""Compile a sharded Erythro router with Grug's expert bank and custom VJP."""

import json

import jax
import jax.numpy as jnp
from jax._src.interpreters import mlir
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from jaxlib.mlir import ir
from levanter.grug.grug_moe import moe_mlp
from levanter.utils.activation import ActivationFunctionEnum

from host import Runtime, bytecode, emit
from packed import merge_kernel


def expert_step(mesh, implementation, capacity_factor, activation):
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
                activation=activation,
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
    compute: str = "fp32",
    activation: str = "swiglu",
    optimizer: dict | None = None,
    latent: bool = False,
):
    """Link a routed block, optionally carrying FP32 weights and AdamW moments.

    Supply an Adam configuration with clip=0, warmup=0 and min_ratio=1
    for a constant learning rate. Leave optimizer unset for the VJP alone.
    """
    if implementation not in ("fixed_pooled_wave_all_to_all", "ragged_all_to_all"):
        raise ValueError(f"unsupported expert transport {implementation}")
    if devices < 2 or experts % devices or tokens % devices:
        raise ValueError("tokens and experts must divide across at least two devices")
    if not 0 < k < experts or min(tokens, width, hidden, capacity_factor) <= 0:
        raise ValueError("invalid router shape or expert capacity")
    dtype = {"fp32": jnp.float32, "bf16": jnp.bfloat16}[compute]
    nonlinearity = {
        "swiglu": ActivationFunctionEnum.silu,
        "relu2": ActivationFunctionEnum.relu2,
    }[activation]
    up_width = hidden * 2 if activation == "swiglu" else hidden
    model = dict(
        activation=activation,
        compute=compute,
        routing=dict(tokens=tokens, experts=experts, k=k, devices=devices),
        width=width,
        hidden=hidden,
    )
    if optimizer is not None:
        model["optimizer"] = optimizer
    if latent and (width % 2 or compute != "bf16" or optimizer is not None):
        raise ValueError("latent path requires even width, bf16 and no optimizer")
    spec = json.loads(emit("latent" if latent else "routed", json.dumps(model)))
    expert_width = width // 2 if latent else width
    mesh = Mesh(runtime.devices(devices), ("expert",), axis_types=(AxisType.Explicit,))

    def shard(shape, kind=dtype):
        return jax.ShapeDtypeStruct(
            shape, kind, sharding=NamedSharding(mesh, P("expert"))
        )

    step = expert_step(mesh, implementation, capacity_factor, nonlinearity)
    with jax.set_mesh(mesh):
        lowered = jax.jit(step).lower(
            shard((tokens, expert_width)),
            shard((tokens, k), jnp.int32),
            shard((tokens, k)),
            shard((experts, expert_width, up_width)),
            shard((experts, hidden, expert_width)),
            shard((tokens, expert_width)),
        )
    with mlir.make_ir_context(), ir.Location.unknown():
        module = ir.Module.parse(spec["mlir"])
        merge_kernel(module, "experts", lowered)
        if not module.operation.verify():
            raise ValueError("invalid linked expert module")
        return spec | {"mlir": bytecode(module)}
