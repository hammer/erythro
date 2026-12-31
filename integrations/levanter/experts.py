"""Link a Blood router and optimizer to a sharded expert bank and its VJP."""

import json
import math

import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

from host import Runtime, emit
from linker import link_module
from pooled_experts import pooled_bank

TRANSPORTS = ("pooled", "fixed_pooled_wave_all_to_all", "ragged_all_to_all")


def expert_step(bank):
    """Link the forward pass and its pullback as one typed call."""

    def step(x, routes, weights, gate_up, down, cot):
        def routed(inputs, scales, up_proj, down_proj):
            return bank(inputs, routes, scales, up_proj, down_proj)

        y, backward, dropped = jax.vjp(routed, x, weights, gate_up, down, has_aux=True)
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
    implementation: str = "pooled",
    capacity_factor: float = 1.05,
    renorm: float | None = None,
    compute: str = "fp32",
    activation: str = "swiglu",
    optimizer: dict | None = None,
    latent: bool = False,
):
    """Link a routed block, optionally carrying FP32 weights and AdamW moments.

    The pooled transport requires only core dependencies. The named Marin
    transports load the optional Grug adapter on demand.

    Set renorm=1 to match the standalone decoder for top-k with k >= 2.
    The default uses the Blood router's Marin scaling.

    Supply an Adam configuration with clip=0, warmup=0 and min_ratio=1
    for a constant learning rate. Leave optimizer unset for the VJP alone.
    """
    if implementation not in TRANSPORTS:
        raise ValueError(f"unsupported expert transport {implementation}")
    if devices < 2 or experts % devices or tokens % devices:
        raise ValueError("tokens and experts must divide across at least two devices")
    if (
        not 0 < k < experts
        or min(tokens, width, hidden, capacity_factor) <= 0
        or not math.isfinite(capacity_factor)
    ):
        raise ValueError("invalid router shape or expert capacity")
    # The Blood router converts exact counts to FP32, scatters into a
    # flattened 10,000-bin histogram per expert and returns i32 drop counts.
    if tokens > 2**24 or experts * 10_000 >= 2**31 or tokens * k >= 2**31:
        raise ValueError("router counts or histogram exceed the index range")
    if activation not in ("swiglu", "relu2") or compute not in ("fp32", "bf16"):
        raise ValueError("use swiglu or relu2 with fp32 or bf16")
    dtype = {"fp32": jnp.float32, "bf16": jnp.bfloat16}[compute]
    up_width = hidden * 2 if activation == "swiglu" else hidden
    model = dict(
        activation=activation,
        compute=compute,
        routing=dict(tokens=tokens, experts=experts, k=k, devices=devices),
        width=width,
        hidden=hidden,
    )
    if renorm is not None:
        if not math.isfinite(renorm) or renorm <= 0:
            raise ValueError("renorm must be finite and positive")
        model["routing"]["renorm"] = renorm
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

    if implementation == "pooled":
        bank = pooled_bank(mesh, capacity_factor, activation)
    else:
        from grug_experts import grug_bank

        bank = grug_bank(mesh, implementation, capacity_factor, activation)
    step = expert_step(bank)
    with jax.set_mesh(mesh):
        lowered = jax.jit(step).lower(
            shard((tokens, expert_width)),
            shard((tokens, k), jnp.int32),
            shard((tokens, k)),
            shard((experts, expert_width, up_width)),
            shard((experts, hidden, expert_width)),
            shard((tokens, expert_width)),
        )
    return link_module(spec, {"experts": lowered})
