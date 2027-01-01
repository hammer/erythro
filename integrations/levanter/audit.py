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
        hemax=row(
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


def _component_of_leaf(name: str) -> str:
    if "embed" in name:
        return "embedding"
    if "lm_head" in name or "output_proj" in name:
        return "lm_head"
    if "norm" in name:
        return "norm"
    if "self_attn" in name or "attn" in name:
        return "attention"
    if "router" in name or "gate" in name and "experts" not in name and "mlp" in name:
        return "router"
    if "experts" in name or "mlp" in name:
        return "mlp"
    return "other"


def compare_parameter_trees(ref: dict[str, np.ndarray], cand: dict[str, np.ndarray]) -> dict:
    """Rank per-leaf L2 and max-abs differences between two named state dictionaries."""
    leaves = []
    total_sq = 0.0
    ref_sq = 0.0
    for name in sorted(set(ref) & set(cand)):
        a = np.asarray(ref[name], dtype=np.float64)
        b = np.asarray(cand[name], dtype=np.float64)
        diff = b - a
        l2 = float(np.linalg.norm(diff))
        base = float(np.linalg.norm(a))
        max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
        rel = l2 / max(base, 1e-12)
        total_sq += l2 * l2
        ref_sq += base * base
        leaves.append(
            dict(
                name=name,
                component=_component_of_leaf(name),
                l2=l2,
                rel_l2=rel,
                max_abs=max_abs,
            )
        )
    leaves.sort(key=lambda item: item["l2"], reverse=True)
    return dict(
        total_l2=float(np.sqrt(total_sq)),
        rel_l2=float(np.sqrt(total_sq) / max(np.sqrt(ref_sq), 1e-12)),
        top_leaves=leaves[:8],
        first_diverging=leaves[0] if leaves else None,
    )


def localize_bf16_divergence(
    step_default_a,
    step_default_b,
    step_strict_a,
    step_strict_b,
    initial_state: dict[str, np.ndarray],
    batches: list[dict[str, np.ndarray]],
    *,
    trigger_rel_update: float = 0.05,
) -> dict:
    """Localize the first BF16 update where default-XLA trajectories diverge (#2).

    Runs two paired trajectories under default XLA, records per-step grad norm and
    clip scale, and on the first step whose outgoing relative update distance
    exceeds `trigger_rel_update` replays that identical incoming state across all
    four executables (A/B x default/strict) to attribute the jump to excess
    precision versus a graph/kernel mismatch and identify the first diverging leaf.
    """
    state_a = {k: np.array(v, copy=True) for k, v in initial_state.items()}
    state_b = {k: np.array(v, copy=True) for k, v in initial_state.items()}
    history = []
    outlier = None

    for idx, batch in enumerate(batches):
        in_a = {k: np.array(v, copy=True) for k, v in state_a.items()}
        out_a = step_default_a(state_a, batch)
        out_b = step_default_b(state_b, batch)

        params_in = {k: v for k, v in in_a.items() if k.startswith("model.") or k == "lm_head.weight"}
        params_a = {k: out_a["state"][k] for k in params_in}
        params_b = {k: out_b["state"][k] for k in params_in}
        upd_norm = compare_parameter_trees(params_in, params_a)["total_l2"]
        tree_cmp = compare_parameter_trees(params_a, params_b)
        rel_update = tree_cmp["total_l2"] / max(upd_norm, 1e-12) if upd_norm > 0.0 else 0.0

        rec = dict(
            step=idx,
            loss_a=float(out_a["loss"]),
            loss_b=float(out_b["loss"]),
            grad_norm_a=float(out_a["grad_norm"]),
            grad_norm_b=float(out_b["grad_norm"]),
            clip_a=float(1.0 / max(1.0, float(out_a["grad_norm"]))),
            clip_b=float(1.0 / max(1.0, float(out_b["grad_norm"]))),
            update_l2=upd_norm,
            param_diff_l2=tree_cmp["total_l2"],
            rel_update_diff=rel_update,
        )
        history.append(rec)

        if outlier is None and upd_norm > 0.0 and rel_update >= trigger_rel_update:
            # Four-way replay from the exact same incoming state `in_a` (#2 comment 12).
            r_def_a = step_default_a(in_a, batch)
            r_def_b = step_default_b(in_a, batch)
            r_str_a = step_strict_a(in_a, batch)
            r_str_b = step_strict_b(in_a, batch)

            p_da = {k: r_def_a["state"][k] for k in params_in}
            p_db = {k: r_def_b["state"][k] for k in params_in}
            p_sa = {k: r_str_a["state"][k] for k in params_in}
            p_sb = {k: r_str_b["state"][k] for k in params_in}

            def_cmp = compare_parameter_trees(p_da, p_db)
            str_cmp = compare_parameter_trees(p_sa, p_sb)
            pol_cmp = compare_parameter_trees(p_da, p_sa)
            excess_precision_driven = (
                def_cmp["total_l2"] > 0.0
                and str_cmp["total_l2"] < 0.25 * def_cmp["total_l2"]
                and pol_cmp["total_l2"] >= 0.5 * def_cmp["total_l2"]
            )
            outlier = dict(
                step=idx,
                default_ab=def_cmp,
                strict_ab=str_cmp,
                policy_a_default_vs_strict=pol_cmp,
                excess_precision_driven=excess_precision_driven,
                first_diverging_leaf=def_cmp["first_diverging"],
            )

        state_a = out_a["state"]
        state_b = out_b["state"]

    return dict(steps=len(batches), history=history, outlier=outlier)
