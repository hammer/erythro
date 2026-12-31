"""Map the dense subset of Grug's grouped optimizer to the Blood state."""

import dataclasses

import jax
import optax
from experiments.grug.fast_track.heuristic import MoeHeuristic


def reference(config, steps, mesh):
    """Use replicated matrix stacks on one device to avoid ambiguous contractions.

    Grug's local Newton-Schulz contracts two explicitly sharded axes, even on
    one device. Remove those size-one annotations for the optimizer call and
    restore the original state layout. The multi-device reference is unchanged.
    """
    tx = config.build(steps)
    if mesh.size > 1:
        return tx

    def replicate(x):
        return (
            jax.sharding.reshard(x, jax.sharding.PartitionSpec()) if x.ndim == 3 else x
        )

    def restore(x, previous):
        return (
            jax.sharding.reshard(x, jax.typeof(previous).sharding) if x.ndim == 3 else x
        )

    def update(grads, state, params):
        inputs = jax.tree.map(replicate, (grads, state, params))
        delta, next_state = tx.update(*inputs)
        return jax.tree.map(restore, (delta, next_state), (params, state))

    return optax.GradientTransformation(tx.init, update)


def recipe(steps, batch, length, width, schedule, power):
    """Use the pinned Grug heuristic with the same reference budget across edits."""
    base = MoeHeuristic().build_optimizer_config(
        num_train_steps=steps, batch_size=batch, seq_len=length, hidden_dim=width
    )
    opt = dataclasses.replace(base, lr_schedule=schedule, muonh_decay_power=power)
    return opt, dict(
        lr=opt.learning_rate,
        b1=opt.beta1,
        b2=opt.beta2,
        eps=opt.epsilon,
        decay=0.0,
        clip=0.0,
        steps=steps,
        warmup=int(opt.warmup * steps),
        min_ratio=opt.min_lr_ratio,
        hyperball=dict(
            adam_lr=opt.adam_lr,
            momentum=opt.momentum,
            muon_eps=opt.muon_epsilon,
            gate_decay=opt.gate_router_weight_decay,
            schedule=opt.lr_schedule,
            power=opt.muonh_decay_power or 0.0,
        ),
    )


def moments(state):
    """One momentum buffer for MuonH. Adam and AdamH also need a second moment."""
    groups = state.inner_states
    yield "mu", groups["muonh"].inner_state[0].momentum_buffer
    for group in ("adam", "adamh", "attn_res_query"):
        opt = groups[group].inner_state[0]
        yield "mu", opt.mu
        yield "nu", opt.nu
