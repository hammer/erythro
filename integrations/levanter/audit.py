"""Untimed two-way AdamW replay for dense Belay."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np


def restore_adam(template, values, scan, convert):
    """Copy the Blood parameters and both moments into Grug at the same update."""
    if int(values["step"]) != int(template.step):
        raise ValueError("cannot reuse counters from a different step")
    opt = template.opt_state
    inner = list(opt.inner_state)
    adam = inner[1]
    if int(adam.count) != int(template.step):
        raise ValueError("inconsistent optimizer counters")

    def bank(prefix, target):
        return convert(
            target,
            {
                k.removeprefix(prefix): v
                for k, v in values.items()
                if k.startswith(prefix)
            },
            scan,
        )

    inner[1] = adam._replace(mu=bank("mu/", adam.mu), nu=bank("nu/", adam.nu))
    restored = dataclasses.replace(
        template,
        params=convert(template.params, values, scan),
        opt_state=opt._replace(inner_state=tuple(inner)),
    )
    # The native replay and control donate their leaves separately.
    return [x.copy() for x in jax.tree.leaves(restored)]


@jax.jit
def _embedding_moments(mu, nu):
    return jnp.linalg.norm(mu), jnp.linalg.norm(nu)


def audit_step(state, watch, results, out):
    """Record pre-clip norms and post-update embedding state for both paths."""

    def row(norm, grad, mu, nu):
        norm = float(norm)
        m, v = _embedding_moments(mu, nu)
        stats = dict(
            grad=norm,
            clip=1.0 / max(1.0, norm),
            embedding_grad=float(grad),
            embedding_mu=float(m),
            embedding_nu=float(v),
        )
        if not np.isfinite(tuple(stats.values())).all():
            raise ArithmeticError(stats)
        return stats

    adam = state.opt_state.inner_state[1]
    return dict(
        jax=row(
            watch["grad/norm/total"],
            watch["grad/norm/token_embed"],
            adam.mu.token_embed,
            adam.nu.token_embed,
        ),
        erythro=row(
            *(
                results[out[k]]
                for k in (
                    "grad_norm",
                    "embedding_grad",
                    "mu/model.embed_tokens.weight",
                    "nu/model.embed_tokens.weight",
                )
            )
        ),
    )
