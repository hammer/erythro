"""Run one tiny CPU edit from a fresh Python process. Invoked by edit_workflow.py."""

import argparse
import dataclasses
import json

import jax
import jax.numpy as jnp
import jmp

import belay
from host import jit


def measure(mesh, engine, depth):
    model = dataclasses.replace(
        belay.vanilla(),
        hidden_dim=16,
        head_dim=4,
        intermediate_dim=48,
        num_layers=depth,
        vocab_size=32,
        initializer_std=0.125,
        max_seq_len=8,
        gpu_attention="reference",
    )
    peak = belay.launch.adamw_learning_rate(
        belay.train._compute_match_flops(model_config=belay.vanilla())
        * belay.BATCH
        * belay.STEPS
    )
    optimizer = belay.AdamConfig(learning_rate=peak, beta1=0.9).build(belay.STEPS)
    mp = jmp.Policy(jnp.float32, jnp.float32, jnp.float32)
    state = jax.jit(
        lambda key: belay.train.initial_state(
            model, optimizer=optimizer, mp=mp, key=key
        )
    )(jax.random.PRNGKey(13))
    options = argparse.Namespace(seed=13, steps=3, fresh=True, batch=2)
    first, second, held_out = belay.synthetic_batches(options, model, mesh, 0)
    if engine == "jax":
        leaves, tree = jax.tree.flatten(state)
        step = belay.grug_step(optimizer, mp, 1, tree, False)
        for batch in (first, second):
            leaves, metrics, _ = step(leaves, batch)
            jax.block_until_ready((leaves, metrics))
        trained = tree.unflatten(leaves).params
    else:
        shape = dict(
            batch=2,
            length=model.max_seq_len,
            width=model.hidden_dim,
            layers=model.num_layers,
            hidden=model.intermediate_dim,
            vocab=model.vocab_size,
            heads=model.num_heads,
            kv_heads=model.num_kv_heads,
        )
        config = dict(
            model=shape,
            compute="fp32",
            donate=True,
            scan_layers=True,
            optimizer=dict(lr=peak),
        )
        blood = jit("train", json.dumps(config))
        weights = belay.unpack(state, True)
        for batch in (first, second):
            result = blood(weights | belay.batch_inputs(batch, 1))
            jax.block_until_ready(result)
            weights = {k: result[k] for k in weights}
        trained = belay.as_grug_model(state.params, weights, True)

    @jax.jit
    def evaluate(params, batch):
        return params.next_token_loss(
            batch.tokens, batch.loss_weight, mask=batch.attn_mask, logsumexp_weight=None
        )

    print(json.dumps({"loss": float(evaluate(trained, held_out))}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["jax", "erythro"])
    parser.add_argument("layers", type=int)
    args = parser.parse_args()
    if jax.default_backend() != "cpu" or jax.device_count() != 1:
        parser.error("select one CPU device")
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        measure(mesh, args.engine, args.layers)
