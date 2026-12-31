"""Compare a complete latent and shared MoE sublayer with pinned Grug."""

import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.fast_track.model import (
    DenseMLP,
    GrugModelConfig,
    MoEMLP,
    RMSNorm,
    _BATCH_AXES,
    _small_top_k,
    moe_and_shared_fused,
)
from experiments.grug.fast_track.router_metrics import reduce_router_stats
from jax.sharding import NamedSharding, PartitionSpec as P
from levanter.grug.grug_moe import MoEExpertMlp
from levanter.grug.sharding import compact_grug_mesh
from levanter.utils.activation import ActivationFunctionEnum

from check_expert_steps import CAPACITY, predicted_drops
from check_experts import grug_transport
from experts import TRANSPORTS, routed_mlp
from host import DTYPES, Runtime, load_module


def reference(feed, cfg):
    def forward(p, bias, cot):
        n = cfg.num_experts
        k = cfg.num_experts_per_token
        gated = not cfg.shared_ungated_relu2
        x = p["x"]
        router, latent, shared = jnp.split(
            p["projection"], (n, n + cfg.latent_dim), axis=1
        )
        if gated:
            ga, gb, ua, ub = jnp.split(shared, 4, axis=1)
            gate, up = jnp.split(p["gate_up"], 2, axis=2)
        else:
            ga = gb = gate = None
            ua, ub = jnp.split(shared, 2, axis=1)
            up = p["gate_up"]
        da, db = jnp.split(p["shared_down"], 2, axis=0)
        bank = MoEExpertMlp(
            w_gate=gate,
            w_up=up,
            w_down=p["down"],
            implementation=cfg.moe_implementation,
            activation=ActivationFunctionEnum.silu
            if gated
            else ActivationFunctionEnum.relu,
            capacity_factor=CAPACITY,
            pooled_transport_capacity_factor=CAPACITY,
        )
        norm = RMSNorm(p["gain"], cfg.layer_norm_eps)
        block = MoEMLP(
            router, bias.astype(x.dtype), bank, latent, norm, p["latent_up"], cfg
        )
        y, stats = moe_and_shared_fused(
            block, (DenseMLP(ga, ua, da), DenseMLP(gb, ub, db)), x[:, None, :]
        )
        y = y[:, 0]
        ids = _small_top_k(
            (x @ router).astype(jnp.float32) + bias.astype(x.dtype), k + 1
        )[1][:, :k]
        reduced = reduce_router_stats(
            jax.tree.map(lambda a: a[None, ...], stats),
            num_experts=n,
            num_experts_per_token=k,
            num_tokens=x.shape[0],
        )
        return (y.astype(jnp.float32) * cot).sum(), dict(
            output=y,
            routes=ids,
            bias=-stats["qb_beta"],
            counts=reduced["routing_counts"][0],
            min=stats["margin_min"],
            max=stats["margin_max"],
            load=reduced["load_balancing_loss"][0],
            dropped=stats["capacity_overflow"],
        )

    mesh = compact_grug_mesh(expert_axis_size=jax.local_device_count())

    def place(name, value):
        if name in ("x", "cot"):
            axes = P(_BATCH_AXES, None)
        elif name in ("gate_up", "down"):
            axes = P("expert", None, None)
        else:
            axes = P(*([None] * value.ndim))
        return jax.device_put(value, NamedSharding(mesh, axes))

    with jax.set_mesh(mesh):
        data = {key: place(key, value) for key, value in feed.items()}
        oracle = jax.jit(
            jax.value_and_grad(forward, has_aux=True),
            compiler_options={"xla_allow_excess_precision": False},
        )
        bias, cot = data.pop("bias"), data.pop("cot")
        (_, metrics), grads = oracle(data, bias, cot)
    return metrics | {"d" + k: v for k, v in grads.items()}


def check(track, width, tokens_per_device, transport):
    devices = jax.local_device_count()
    runtime = Runtime(jax.default_backend())
    s7 = track == "s7"
    experts, k = (384, 8) if s7 else (128, 4)
    hidden = 3 * width // 4 if s7 else width // 2
    cfg = GrugModelConfig(
        hidden_dim=width,
        latent_dim=width // 2,
        intermediate_dim=hidden,
        num_experts=experts,
        num_experts_per_token=k,
        num_shared_experts=2,
        shared_expert_intermediate_dim=hidden,
        shared_ungated_relu2=s7,
        moe_ungated_relu2=s7,
        moe_ungated_kernel=s7,
        moe_implementation=grug_transport(transport),
        capacity_factor=CAPACITY,
        pooled_transport_capacity_factor=CAPACITY,
    )
    spec = routed_mlp(
        runtime,
        devices=devices,
        tokens=tokens_per_device * devices,
        experts=experts,
        k=k,
        width=width,
        hidden=hidden,
        implementation=transport,
        capacity_factor=CAPACITY,
        compute="bf16",
        activation="relu2" if s7 else "swiglu",
        latent=True,
    )
    fn = load_module(spec, runtime, strict=True)
    rng = np.random.default_rng(317)
    feed = {}
    for port in fn.inputs:
        x = rng.standard_normal(port.shape, dtype=np.float32)
        if port.name == "gain":
            x.fill(1)
        elif port.name == "bias":
            x.fill(0)
        elif port.name not in ("x", "cot"):
            x *= 0.5 / np.sqrt(width)
        feed[port.name] = x.astype(DTYPES[port.dtype])
    actual = jax.device_get(fn(feed))
    target = jax.device_get(reference(feed, cfg))
    assert actual.keys() == target.keys()
    drops = predicted_drops(actual["routes"], experts, devices, transport)
    np.testing.assert_equal(int(actual["dropped"]), drops)
    # Score each constituent projection independently so a large shared
    # projection cannot hide a bad router gradient.
    for outputs in (actual, target):
        values = outputs.pop("dprojection")
        parts = np.split(values, (experts, experts + width // 2), axis=1)
        outputs["drouter"], outputs["dlatent_down"], outputs["dshared_in"] = parts
    errors = {}
    for key, value in actual.items():
        expected = target[key]
        if key in ("routes", "counts", "dropped"):
            np.testing.assert_array_equal(value, expected, err_msg=key)
            continue
        a, b = value.astype(np.float32), expected.astype(np.float32)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise AssertionError(f"invalid shape or nonfinite {key}")
        errors[key] = dict(
            rel=float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b))),
            max_abs=float(np.max(abs(a - b))),
            different=int(np.sum(a != b)),
        )
    print(
        json.dumps(
            dict(
                track=track,
                backend=runtime.backend,
                devices=devices,
                tokens=devices * tokens_per_device,
                width=width,
                latent=width // 2,
                hidden=hidden,
                experts=experts,
                k=k,
                transport=transport,
                reference=cfg.moe_implementation,
                drops=drops,
                errors=errors,
            )
        ),
        flush=True,
    )
    for name, result in errors.items():
        if result["rel"] > 1e-3:
            raise AssertionError(f"{name} relative L2 error exceeds 0.1%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("moe", "s7"), required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--tokens-per-device", type=int, default=96)
    parser.add_argument(
        "--implementation",
        choices=TRANSPORTS,
    )
    args = parser.parse_args()
    if jax.local_device_count() not in (2, 4, 8):
        parser.error("use two, four or eight devices")
    if args.tokens_per_device < 32:
        parser.error("use at least 32 tokens per device for the chunk capacity check")
    transport = args.implementation or (
        "ragged_all_to_all"
        if args.track == "s7" and jax.default_backend() == "gpu"
        else "fixed_pooled_wave_all_to_all"
    )
    with jax.default_matmul_precision("highest"):
        check(args.track, 64 if args.tiny else 512, args.tokens_per_device, transport)
