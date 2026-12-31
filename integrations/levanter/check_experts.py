"""Check an expert-parallel routed MLP against local FP32 math or Grug BF16."""

import argparse
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import mlir
from jax.sharding import NamedSharding, PartitionSpec as P
from jaxlib.mlir import ir

from experts import TRANSPORTS, routed_mlp
from host import Runtime, load_module


def batch(tokens, experts, k, width, hidden, activation):
    """Evenly spread distinct groups of K experts across all sending devices."""
    groups = experts // k
    rng = np.random.default_rng(7)

    def sample(shape, scale):
        return rng.normal(0, scale, shape).astype(np.float32)

    x = sample((tokens, width), 0.02)
    x[np.arange(tokens), np.arange(tokens) % groups] += 1
    router = sample((width, experts), 0.02)
    router[np.arange(experts) % groups, np.arange(experts)] += 1
    return dict(
        x=x,
        router=router,
        bias=sample((experts,), 0.02),
        gate_up=sample(
            (experts, width, hidden if activation == "relu2" else hidden * 2), 0.1
        ),
        down=sample((experts, hidden, width), 0.1),
        cot=sample((tokens, width), 0.1),
    )


def dense(feed, keep):
    """Differentiate local FP32 experts with gathered expert parameters."""

    def forward(x, router, gate_up, down, bias, cot, keep):
        k = keep.shape[1]
        logits = x @ router
        _, ids = jax.lax.top_k(logits + bias, k)
        w = jax.nn.sigmoid(jnp.take_along_axis(logits, ids, axis=1))
        w = w * (2.5 / (w.sum(axis=1, keepdims=True) + 1e-9))
        gu = jnp.einsum("td,tkdh->tkh", x, gate_up[ids])
        if gu.shape[-1] == down.shape[1]:
            hidden = jax.nn.relu(gu) ** 2
        else:
            g, u = jnp.split(gu, 2, axis=-1)
            hidden = jax.nn.silu(g) * u
        outputs = jnp.einsum("tkh,tkhd->tkd", hidden, down[ids])
        y = jnp.sum((w * keep)[..., None] * outputs, axis=1)
        return (y * cot).sum(), (y, ids)

    f = jax.jit(jax.value_and_grad(forward, argnums=(0, 1, 2, 3), has_aux=True))
    (_, (y, ids)), (dx, dr, dg, dd) = f(
        feed["x"],
        feed["router"],
        feed["gate_up"],
        feed["down"],
        feed["bias"],
        feed["cot"],
        keep,
    )
    return dict(routes=ids, output=y, dx=dx, drouter=dr, dgate_up=dg, ddown=dd)


def grug_transport(transport):
    """Match the independent one-wave transport to the corresponding Grug path."""
    return "fixed_pooled_wave_all_to_all" if transport == "pooled" else transport


def grug_reference(k, implementation, capacity, *, strict):
    """Compare reduced precision with the actual Grug block and its reductions."""
    # Keep FP32 comparisons available with just the core dependencies.
    from experiments.grug.fast_track.model import (
        GrugModelConfig,
        MoEMLP,
        _BATCH_AXES,
        _small_top_k,
    )
    from experiments.grug.fast_track.router_metrics import reduce_router_stats
    from levanter.grug.grug_moe import MoEExpertMlp
    from levanter.grug.sharding import compact_grug_mesh
    from levanter.utils.activation import ActivationFunctionEnum

    implementation = grug_transport(implementation)
    mesh = compact_grug_mesh(expert_axis_size=jax.local_device_count())

    def forward(x, router, gate_up, down, bias, cot):
        ungated = gate_up.shape[-1] == down.shape[1]
        cfg = GrugModelConfig(
            hidden_dim=x.shape[1],
            intermediate_dim=down.shape[1],
            latent_dim=None,
            num_experts=router.shape[-1],
            num_experts_per_token=k,
            moe_implementation=implementation,
            moe_ungated_relu2=ungated,
            moe_ungated_kernel=ungated,
            capacity_factor=capacity,
            pooled_transport_capacity_factor=capacity,
        )
        gate, up = (None, gate_up) if ungated else jnp.split(gate_up, 2, axis=-1)
        params = MoEExpertMlp(
            w_gate=gate,
            w_up=up,
            w_down=down,
            implementation=implementation,
            activation=ActivationFunctionEnum.relu
            if ungated
            else ActivationFunctionEnum.silu,
            capacity_factor=capacity,
            pooled_transport_capacity_factor=capacity,
        )
        bias = bias.astype(x.dtype)
        block = MoEMLP(router, bias, params, None, None, None, cfg)
        y, stats = block(x[:, None, :])
        ids = _small_top_k((x @ router).astype(jnp.float32) + bias, k + 1)[1][:, :k]
        reduced = reduce_router_stats(
            jax.tree.map(lambda a: a[None, ...], stats),
            num_experts=cfg.num_experts,
            num_experts_per_token=k,
            num_tokens=x.shape[0],
        )
        y = y[:, 0]
        return (y.astype(jnp.float32) * cot).sum(), dict(
            output=y,
            routes=ids,
            bias=-stats["qb_beta"],
            min=stats["margin_min"],
            max=stats["margin_max"],
            counts=reduced["routing_counts"][0],
            load=reduced["load_balancing_loss"][0],
            dropped=stats["capacity_overflow"],
        )

    oracle = jax.jit(
        jax.value_and_grad(forward, argnums=(0, 1, 2, 3), has_aux=True),
        compiler_options={"xla_allow_excess_precision": False} if strict else {},
    )

    def compare(feed):
        with jax.set_mesh(mesh):

            def place(name, spec):
                return jax.device_put(feed[name], NamedSharding(mesh, spec))

            (_, metrics), (dx, dr, dg, dd) = oracle(
                place("x", P(_BATCH_AXES, None)),
                place("router", P(None, None)),
                place("gate_up", P("expert", None, None)),
                place("down", P("expert", None, None)),
                place("bias", P(None)),
                place("cot", P(_BATCH_AXES, None)),
            )
        return dict(**metrics, dx=dx, drouter=dr, dgate_up=dg, ddown=dd)

    return compare


def validate(fn, feed, keep, grug):
    result = jax.device_get(fn(feed))
    dropped = int(np.sum(~keep))
    if int(result["dropped"]) != dropped:
        raise AssertionError(f"expected {dropped} drops, got {result['dropped']}")
    if not all(np.isfinite(value).all() for value in result.values()):
        raise AssertionError("nonfinite result")
    errors = {}
    reference = grug(feed) if grug is not None else dense(feed, keep)
    for key, target in jax.device_get(reference).items():
        value = result[key].astype(np.float32)
        target = target.astype(np.float32)
        if key in ("routes", "dropped", "counts"):
            np.testing.assert_array_equal(value, target)
        else:
            np.testing.assert_allclose(
                value, target, atol=1e-5, rtol=1e-5, equal_nan=False, err_msg=key
            )
        errors[key] = float(np.max(abs(value - target)))
    counts = np.bincount(result["routes"].ravel(), minlength=feed["router"].shape[-1])
    np.testing.assert_array_equal(result["counts"], counts)
    return dict(max_abs=errors, drops=dropped, load=float(result["load"]))


def overloaded_mask(implementation, devices, tokens, experts, k, capacity):
    """Given all tokens choose the first K experts in order, predict surviving slots."""
    row, slot = np.indices((tokens, k))
    if implementation == "ragged_all_to_all":
        # All chosen experts live in the first of two receiver chunks. Within
        # that chunk priority is expert first, then sender and local row.
        limit = math.ceil(capacity * tokens * k / devices / 2)
        return slot * tokens + row < limit
    # The sender packs each destination in row-major order. Receivers then
    # give each expert its own allocation, round-robin over sender ranks.
    local = tokens // devices
    sender = row % local * k + slot
    receiver = row % local * devices + row // local
    return (sender < math.ceil(capacity * local * k / devices)) & (
        receiver < math.ceil(capacity * tokens * k / experts)
    )


def rounding_probe(fn, grug, feed, k):
    """Measure the effect of permitting excess precision on both programs."""
    actual = jax.device_get(fn(feed))
    expected = jax.device_get(grug(feed))
    ids = actual["routes"]
    other = expected["routes"]
    projection = feed["x"].astype(np.float32) @ feed["router"].astype(np.float32)
    bias = feed["bias"].astype(jnp.bfloat16).astype(np.float32)

    def mismatches(logits):
        order = np.argsort(-(logits + bias), axis=1, stable=True)[:, :k]
        return dict(erythro=int(np.sum(ids != order)), grug=int(np.sum(other != order)))

    return dict(
        slot_differences=int(np.sum(ids != other)),
        tokens_with_different_experts=int(
            np.sum(np.any(np.sort(ids) != np.sort(other), axis=1))
        ),
        max_bias_difference=float(np.max(abs(actual["bias"] - expected["bias"]))),
        against_fp32_projection=mismatches(projection),
        against_bf16_projection=mismatches(
            projection.astype(jnp.bfloat16).astype(np.float32)
        ),
    )


def compare(
    experts, k, implementation, lower_only, activation, compute, compare_rounding
):
    devices = jax.local_device_count()
    tokens = 96 * devices
    width, hidden = 64, 32
    runtime = Runtime(jax.default_backend())
    capacity = 1.05
    spec = routed_mlp(
        runtime,
        devices=devices,
        experts=experts,
        k=k,
        tokens=tokens,
        width=width,
        hidden=hidden,
        implementation=implementation,
        capacity_factor=capacity,
        compute=compute,
        activation=activation,
    )
    with mlir.make_ir_context():
        source = str(ir.Module.parse(spec["mlir"]))
    report = dict(
        devices=devices,
        backend=runtime.backend,
        experts=experts,
        k=k,
        tokens=tokens,
        implementation=implementation,
        all_to_all=source.count("stablehlo.all_to_all"),
        ragged_calls=source.count("ragged_all_to_all"),
        manual=source.count("sdy.manual_computation"),
        capacity=capacity,
        lower_only=lower_only,
        compute=compute,
        activation=activation,
    )
    if lower_only:
        print(json.dumps(report), flush=True)
        return

    report["reference"] = (
        grug_transport(implementation) if compute == "bf16" else "dense"
    )
    fn = load_module(spec, runtime, strict=compute == "bf16")
    feed = batch(tokens, experts, k, width, hidden, activation)
    reference = None
    if compute == "bf16":
        feed = {
            name: value if name == "bias" else value.astype(jnp.bfloat16)
            for name, value in feed.items()
        }
        reference = grug_reference(k, implementation, capacity, strict=True)
        if compare_rounding:
            # Drop the guaranteed separation at the top-K boundary. This
            # diagnostic is separate from the fixed-load acceptance fixtures.
            rng = np.random.default_rng(17)
            stress = feed | {
                "router": rng.normal(0, 0.1, (width, experts)).astype(jnp.bfloat16)
            }
            report["strict"] = rounding_probe(fn, reference, stress, k)
            report["defaults"] = rounding_probe(
                load_module(spec, runtime),
                grug_reference(k, implementation, capacity, strict=False),
                stress,
                k,
            )
    report["balanced"] = validate(fn, feed, np.ones((tokens, k), bool), reference)
    feed["bias"][:k] = 10 + 4 * np.arange(k, 0, -1)
    keep = overloaded_mask(implementation, devices, tokens, experts, k, capacity)
    report["overloaded"] = validate(fn, feed, keep, reference)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--implementation",
        choices=TRANSPORTS,
        default="fixed_pooled_wave_all_to_all",
    )
    parser.add_argument("--lower-only", action="store_true")
    parser.add_argument("--activation", choices=("swiglu", "relu2"), default="swiglu")
    parser.add_argument("--compute", choices=("bf16", "fp32"), default="fp32")
    parser.add_argument("--compare-rounding", action="store_true")
    args = parser.parse_args()
    if args.compare_rounding and (args.compute != "bf16" or args.lower_only):
        parser.error("--compare-rounding requires --compute bf16 with execution")
    if jax.local_device_count() not in (2, 4, 8):
        parser.error(
            "use 2, 4 or 8 local devices for the balanced and overloaded fixtures"
        )
    with jax.default_matmul_precision("highest"):
        for experts, k in [(128, 4), (384, 8)]:
            compare(
                experts,
                k,
                args.implementation,
                args.lower_only,
                args.activation,
                args.compute,
                args.compare_rounding,
            )
