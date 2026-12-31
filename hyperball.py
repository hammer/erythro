"""Map the dense subset of Grug's grouped optimizer to the Blood state."""

import dataclasses

from experiments.grug.fast_track.heuristic import MoeHeuristic


def check_mesh(mesh):
    if mesh.size == 1:
        raise ValueError(
            "The pinned Grug MuonH reference needs multiple devices for its "
            "stacked contractions. On CPU set JAX_NUM_CPU_DEVICES=8."
        )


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
    for group in ("adam", "adamh"):
        opt = groups[group].inner_state[0]
        yield "mu", opt.mu
        yield "nu", opt.nu
