"""Check full-model losses and every raw gradient against the pinned Grug trainer."""

import argparse
import dataclasses
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
import numpy as np

import belay
import windows
from host import jit

GATES = (
    "--attn-output-gate",
    "--embed-gated-norm",
    "--sublayer-gated-norm",
    "--final-gated-norm",
)


def check(mesh, flags, compute, seed, scan, *, strict=False, layers=2):
    options = belay.parse_args(
        ["--batch", "16", "--tiny", "--fresh", "--seed", str(seed), *flags]
    )
    model = dataclasses.replace(
        belay.configure_variants(belay.vanilla(), options),
        hidden_dim=16,
        head_dim=4,
        intermediate_dim=48,
        num_layers=layers,
        vocab_size=32,
        initializer_std=0.125,
        max_seq_len=8,
        gpu_attention="reference",
    )
    optimizer = belay.AdamConfig(learning_rate=0.001).build(belay.STEPS)
    dtype = jnp.float32 if compute == "fp32" else jnp.bfloat16
    policy = windows.WindowPolicy if options.reference_window_bounds else jmp.Policy
    mp = policy(jnp.float32, dtype, dtype)
    state = jax.jit(
        lambda key: belay.train.initial_state(
            model, optimizer=optimizer, mp=mp, key=key
        )
    )(jax.random.PRNGKey(seed))
    # Grug initializes this matrix to zero. A fresh model alone cannot test a non-unit gate.
    if model.attn_output_gate:
        gate = state.params.stacked_blocks.stacked.attn.attn_gate
        sample = (
            np.random.default_rng(seed).normal(0, 0.15, gate.shape).astype(np.float32)
        )
        state = eqx.tree_at(
            lambda s: s.params.stacked_blocks.stacked.attn.attn_gate,
            state,
            jax.device_put(sample, gate.sharding),
        )

    if model.sconv or model.attn_res:
        # Move the identity taps and zero queries away from initialization.
        rng = np.random.default_rng(seed + 2)

        def perturb(taps):
            noise = rng.normal(0, 0.15, taps.shape).astype(np.float32)
            return taps + jax.device_put(noise, taps.sharding)

        def selected(s):
            layers = s.params.stacked_blocks.stacked
            sites = (layers.sconv_attn, layers.sconv_mlp, layers.attn.sconv_k)
            tensors = tuple(conv.weight for conv in sites if conv is not None)
            if model.attn_res:
                tensors += (
                    layers.attn_res_query_attn,
                    layers.attn_res_query_mlp,
                    s.params.attn_res_query_final,
                )
            return tensors

        state = eqx.tree_at(selected, state, replace_fn=perturb)

    @jax.jit(compiler_options={"xla_allow_excess_precision": False} if strict else None)
    def grug(params, batch):
        (loss, _), grads = belay.train._loss_and_grads(params, batch, mp, 1.0e-4)
        return loss, grads

    batch = next(belay.synthetic_batches(options, model, mesh, 0))
    expected, grads = grug(state.params, batch)
    target = belay.named(jax.device_get(grads), scan)
    feed = belay.unpack(state, scan)
    restored = belay.as_grug_model(state.params, feed, scan)
    for a, b in zip(
        jax.tree.leaves(restored), jax.tree.leaves(state.params), strict=True
    ):
        np.testing.assert_array_equal(a, b)

    # At beta1 = 0 and with clipping disabled, the first moment is the raw gradient.
    config = dict(
        model=dict(
            batch=options.batch,
            hidden=model.intermediate_dim,
            layers=model.num_layers,
            kv_heads=model.num_kv_heads,
            **belay.variant_fields(model),
        ),
        optimizer=dict(b1=0.0, clip=0.0),
        compute=compute,
        scan_layers=scan,
    )
    if mesh.size > 1:
        config.update(
            axes=[dict(name=k, size=v) for k, v in mesh.shape.items()], fsdp=True
        )
    step = jit("train", json.dumps(config), strict=strict)
    actual = jax.device_get(step(feed | belay.batch_inputs(batch, 1)))
    loss_delta = abs(float(actual["loss"]) - float(expected))
    relative = {}
    for key, value in target.items():
        norm = np.linalg.norm(value)
        delta = actual[f"mu/{key}"] - value
        relative[key] = float(np.linalg.norm(delta) / max(norm, 1e-8))
    worst = max(relative, key=relative.get)
    print(
        compute,
        "scan" if scan else "flat",
        "strict" if strict else "default",
        " ".join(flags),
        "loss delta",
        loss_delta,
        "worst gradient relative L2",
        relative[worst],
        worst,
        flush=True,
    )
    # A regression screen for this tiny packed fixture. BF16 reductions can differ
    # by several last-place units. Report the actual error even on success.
    loss_limit, gradient_limit = (1e-5, 1e-5) if compute == "fp32" else (5e-4, 0.025)
    if not loss_delta <= loss_limit:
        raise AssertionError(f"loss mismatch {loss_delta}")
    for name, distance in relative.items():
        if not distance <= gradient_limit:
            raise AssertionError(f"{name} relative gradient error {distance}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="disable excess precision on both compilers",
    )
    parser.add_argument(
        "--stress-mla",
        action="store_true",
        help="isolate interaction of MLA with XSA and perturbed key taps",
    )
    args = parser.parse_args()
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        query = ["--mla-latent", "8", "--mla-norm", "query"]
        if args.stress_mla:
            for compute in ("fp32", "bf16"):
                check(
                    mesh,
                    [*query, "--attn-xsa", "--sconv-sites", "k"],
                    compute,
                    args.seed,
                    False,
                    strict=args.strict,
                )
        else:
            cases = [
                ["--rope", "half", "--attn-xsa", *GATES],
                ["--rope", "none", "--no-qk-norm", *GATES],
                ["--attn-xsa"],
                ["--sconv-sites", "k", "attn", "mlp", "--sconv-kernel", "3"],
                [
                    "--mla-latent",
                    "6",
                    "--mla-key-offset",
                    "--mla-norm",
                    "key",
                    "--rope",
                    "none",
                ],
                query,
                ["--attn-res-blocks", "2"],
            ]
            for i, case in enumerate(cases):
                for compute in ("fp32", "bf16"):
                    check(
                        mesh,
                        case,
                        compute,
                        args.seed,
                        i % 2 == 0 and "--attn-res-blocks" not in case,
                        strict=args.strict,
                    )
