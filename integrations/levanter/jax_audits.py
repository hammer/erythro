"""Direct JAX-side pre-launch audits for Marin Levanter and Grug models (#33).

Provides zero-allocation and CPU-only audits that wrap Marin's actual JAX PyTrees
and modules directly:
- `audit_jax_pytree_slots`: uses `jax.eval_shape` to catch BF16 stored parameters
  (`marin#11687`), 4D/3D stacked expert banks routed away from Muon/MuonH
  (`marin#11535`, `marin#11639`, `marin#12526`), and norms/biases/embeddings/routers
  misrouted to Muon/MuonH (`marin#5639`, `marin#9451`, `marin#11858`).
- `check_jax_moe_remat_routes`: injects near-tie router logits on CPU to verify that
  a JAX/Grug MoE block's `remat` policy preserves top-k `selected_experts` routes
  instead of recomputing them in backward (`marin#12475`, `marin#12476`).
- `capture_step_for_hemax` + `verify_belay_step_and_schedule`: drop-in Grug capture
  helper and FP64 oracle checks for step-2 LR schedule transitions and Belay block ops
  (GatedNorm, attention output gate, causal depthwise SConv; `marin#13695`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

_NON_ORTHO_TOKENS = (
    "norm",
    "layernorm",
    "rmsnorm",
    "attn_gated_norm",
    "bias",
    "embed",
    "lm_head",
    "router",
    "mlp.gate.weight",
    "mlp/gate/weight",
    "e_score_correction_bias",
    "a_log",
    "dt_bias",
)

_EXPERT_TOKENS = (
    "experts",
    "w_gate",
    "w_up",
    "w_down",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _flatten_pytree_paths(tree: Any) -> list[tuple[str, tuple[int, ...], str]]:
    """Flatten a JAX PyTree (or nested dict/list/dataclass) into `(path, shape, dtype)` tuples."""
    try:
        import jax
        import jax.tree_util as jtu

        leaves_with_path, _ = jtu.tree_flatten_with_path(tree)
        out: list[tuple[str, tuple[int, ...], str]] = []
        for key_path, leaf in leaves_with_path:
            parts = []
            for k in key_path:
                if hasattr(k, "key"):
                    parts.append(str(k.key))
                elif hasattr(k, "name"):
                    parts.append(str(k.name))
                elif hasattr(k, "idx"):
                    parts.append(str(k.idx))
                else:
                    parts.append(str(k))
            path = ".".join(parts)
            if hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
                out.append((path, tuple(int(d) for d in leaf.shape), str(np.dtype(leaf.dtype))))
        return out
    except ImportError:
        out = []

        def _walk(node: Any, prefix: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    _walk(v, f"{prefix}.{k}" if prefix else str(k))
            elif isinstance(node, (list, tuple)):
                for i, v in enumerate(node):
                    _walk(v, f"{prefix}.{i}" if prefix else str(i))
            elif hasattr(node, "shape") and hasattr(node, "dtype"):
                out.append((prefix, tuple(int(d) for d in node.shape), str(np.dtype(node.dtype))))

        _walk(tree, "")
        return out


def _is_non_ortho_leaf(path: str) -> bool:
    p = path.lower()
    if any(tok in p for tok in _NON_ORTHO_TOKENS):
        return True
    # SwiGLU w_gate / gate_proj matrices belong to Muon/MuonH, not scalar/router gate exceptions.
    if "w_gate" in p or "gate_proj" in p:
        return False
    # Top-level zero-init gate scalars/vectors (marin#9451) must not go to MuonH.
    if p.endswith(".gate") or p.endswith("_gate") or p.endswith(".gate.weight"):
        return True
    return False


def _is_stacked_expert_leaf(path: str, ndim: int) -> bool:
    p = path.lower()
    if ndim < 3:
        return False
    if _is_non_ortho_leaf(p):
        return False
    return any(tok in p for tok in _EXPERT_TOKENS)


def audit_jax_pytree_slots(
    params_or_init_fn: Any,
    *init_args: Any,
    optimizer_partition_fn: Callable[[str, tuple[int, ...], str], str] | None = None,
    expected_param_dtype: str = "float32",
    require_4d_expert_orthogonal: bool = True,
) -> dict[str, Any]:
    """Audit parameter storage dtypes and optimizer partition routing with zero GPU allocations.

    When `params_or_init_fn` is callable, runs `jax.eval_shape(params_or_init_fn, *init_args)`
    so even 67B+ stacked-block models are audited instantaneously in host RAM.
    """
    if callable(params_or_init_fn):
        import jax

        tree = jax.eval_shape(params_or_init_fn, *init_args)
    else:
        tree = params_or_init_fn

    leaves = _flatten_pytree_paths(tree)
    errors: list[str] = []
    slots: dict[str, dict[str, Any]] = {}
    total_params = 0

    for path, shape, dtype in leaves:
        size = int(np.prod(shape)) if shape else 1
        total_params += size
        group = optimizer_partition_fn(path, shape, dtype) if optimizer_partition_fn is not None else "unspecified"
        slots[path] = {"shape": list(shape), "dtype": dtype, "group": group}

        # Catch BF16/FP16 stored master parameters (marin#11687).
        if expected_param_dtype and dtype in ("bfloat16", "float16") and expected_param_dtype == "float32":
            errors.append(f"stored parameter '{path}' has low-precision dtype '{dtype}' (expected '{expected_param_dtype}')")

        if optimizer_partition_fn is not None:
            g = str(group).lower()
            is_muon = any(m in g for m in ("muon", "hyperball_matrix", "ortho"))
            is_adam = any(a in g for a in ("adam", "scalar", "embed", "skip"))
            if not is_muon and not is_adam:
                errors.append(f"leaf '{path}' received unrecognized optimizer group '{group}'")
                continue

            if _is_non_ortho_leaf(path) and is_muon:
                errors.append(
                    f"non-matrix leaf '{path}' (shape={list(shape)}) routed to orthogonal optimizer '{group}'; expected Adam/AdamH"
                )
            elif len(shape) == 1 and is_muon:
                errors.append(
                    f"1D parameter '{path}' (shape={list(shape)}) routed to orthogonal optimizer '{group}'; expected Adam/AdamH"
                )
            elif require_4d_expert_orthogonal and _is_stacked_expert_leaf(path, len(shape)) and not is_muon:
                errors.append(
                    f"stacked {len(shape)}D expert bank '{path}' (shape={list(shape)}) routed to '{group}' instead of Muon/MuonH"
                )

    return {
        "passed": len(errors) == 0,
        "total_leaves": len(leaves),
        "total_params": total_params,
        "slots": slots,
        "errors": errors,
    }


def check_jax_moe_remat_routes(
    forward_fn: Callable[[Any, Any, bool], Any],
    params: Any,
    x: Any,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Compare unrolled vs rematerialized JAX MoE block outputs and gradients on CPU.

    `forward_fn(params, x, use_remat)` must return a scalar loss (or `(loss, aux)`).
    Supply `x` / router weights with near-tie router logits so any `save_moe` policy
    that recomputes top-k `selected_experts` in backward diverges immediately (`marin#12475`).
    """
    import jax

    def _loss_only(p: Any, inp: Any, remat: bool) -> Any:
        out = forward_fn(p, inp, remat)
        return out[0] if isinstance(out, tuple) else out

    val_ref, (g_p_ref, g_x_ref) = jax.value_and_grad(lambda p, inp: _loss_only(p, inp, False), argnums=(0, 1))(params, x)
    val_rem, (g_p_rem, g_x_rem) = jax.value_and_grad(lambda p, inp: _loss_only(p, inp, True), argnums=(0, 1))(params, x)

    loss_diff = float(abs(float(val_rem) - float(val_ref)))
    dx_a = np.asarray(g_x_ref, dtype=np.float64)
    dx_b = np.asarray(g_x_rem, dtype=np.float64)
    dx_max = float(np.max(np.abs(dx_b - dx_a))) if dx_a.size else 0.0
    dx_rel = float(np.linalg.norm(dx_b - dx_a) / max(float(np.linalg.norm(dx_a)), 1e-12))

    errors: list[str] = []
    if not np.isfinite(loss_diff) or loss_diff > atol + rtol * abs(float(val_ref)):
        errors.append(f"remat forward loss diverged: ref={float(val_ref):.6g} remat={float(val_rem):.6g} diff={loss_diff:.3e}")
    if not np.isfinite(dx_max) or dx_max > atol + rtol * float(np.max(np.abs(dx_a)) if dx_a.size else 0.0):
        errors.append(f"remat input gradient dx diverged: max_abs={dx_max:.3e}, rel_l2={dx_rel:.3e}")

    ref_leaves = _flatten_pytree_paths(g_p_ref)
    rem_leaves = _flatten_pytree_paths(g_p_rem)
    ref_flat = jax.tree_util.tree_leaves(g_p_ref)
    rem_flat = jax.tree_util.tree_leaves(g_p_rem)

    worst_leaf = ""
    worst_rel = 0.0
    worst_max = 0.0
    for (path, _, _), a_arr, b_arr in zip(ref_leaves, ref_flat, rem_flat, strict=True):
        a = np.asarray(a_arr, dtype=np.float64)
        b = np.asarray(b_arr, dtype=np.float64)
        if not np.isfinite(b).all():
            errors.append(f"remat gradient for '{path}' contains nonfinite values")
            continue
        ma = float(np.max(np.abs(b - a))) if a.size else 0.0
        rl = float(np.linalg.norm(b - a) / max(float(np.linalg.norm(a)), 1e-12))
        if ma > worst_max:
            worst_max = ma
            worst_rel = rl
            worst_leaf = path
        if ma > atol + rtol * float(np.max(np.abs(a)) if a.size else 0.0):
            errors.append(f"remat gradient mismatch on '{path}': max_abs={ma:.3e}, rel_l2={rl:.3e}")

    return {
        "passed": len(errors) == 0,
        "loss_ref": float(val_ref),
        "loss_remat": float(val_rem),
        "loss_diff": loss_diff,
        "dx_max_abs": dx_max,
        "dx_rel_l2": dx_rel,
        "worst_param": worst_leaf,
        "worst_param_max_abs": worst_max,
        "worst_param_rel_l2": worst_rel,
        "errors": errors,
    }


def capture_step_for_hemax(
    step: int,
    *,
    x: np.ndarray,
    w: np.ndarray,
    dy: np.ndarray,
    x_draw: np.ndarray | list[int],
    w_draw: np.ndarray | list[int],
    dy_dx_draw: np.ndarray | list[int],
    dy_dw_draw: np.ndarray | list[int],
    observed: dict[str, Any],
    kind: str = "routed",
    expert: int = 0,
    unit: bool = False,
) -> dict[str, Any]:
    """Package one live Grug NVFP4/MXFP8 projection step into `replay_nvfp4.py`'s record format."""
    x_arr = np.asarray(x, dtype=np.float32)
    w_arr = np.asarray(w, dtype=np.float32)
    dy_arr = np.asarray(dy, dtype=np.float32)
    if x_arr.ndim != 2 or w_arr.ndim != 2 or dy_arr.ndim != 2:
        raise ValueError("capture_step_for_hemax expects 2D arrays: x[rows, width], w[hidden, width], dy[rows, hidden]")
    rows, width = x_arr.shape
    hidden, w_width = w_arr.shape
    if w_width != width or dy_arr.shape != (rows, hidden):
        raise ValueError(f"incompatible shapes: x={x_arr.shape}, w={w_arr.shape}, dy={dy_arr.shape}")

    def _serialize(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, dict):
            return {k: _serialize(val) for k, val in v.items()}
        if isinstance(v, (list, tuple)):
            return [_serialize(val) for val in v]
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    return {
        "step": int(step),
        "kind": kind,
        "expert": int(expert),
        "request": {
            "rows": int(rows),
            "width": int(width),
            "hidden": int(hidden),
            "unit": bool(unit),
            "x": x_arr.ravel().tolist(),
            "w": w_arr.ravel().tolist(),
            "dy": dy_arr.ravel().tolist(),
            "x_draw": [int(d) for d in np.asarray(x_draw).ravel().tolist()],
            "w_draw": [int(d) for d in np.asarray(w_draw).ravel().tolist()],
            "dy_dx_draw": [int(d) for d in np.asarray(dy_dx_draw).ravel().tolist()],
            "dy_dw_draw": [int(d) for d in np.asarray(dy_dw_draw).ravel().tolist()],
        },
        "observed": _serialize(observed),
    }


def _sigmoid_f64(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def verify_belay_step_and_schedule(
    *,
    schedule: dict[str, Any] | None = None,
    belay_ops: dict[str, Any] | None = None,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Verify Belay step-0/1/2 LR schedule transitions and block ops against an FP64 oracle (`marin#13695`)."""
    errors: list[str] = []
    checked: list[str] = []

    if schedule is not None:
        checked.append("schedule")
        obs_lrs = [float(v) for v in schedule["observed_lrs"]]
        peak_lr = float(schedule["peak_lr"])
        warmup_steps = int(schedule["warmup_steps"])
        total_steps = int(schedule.get("total_steps", max(warmup_steps + 1, len(obs_lrs))))
        min_ratio = float(schedule.get("min_lr_ratio", 0.1))
        for step_idx, obs_lr in enumerate(obs_lrs):
            if warmup_steps > 0 and step_idx < warmup_steps:
                expected_lr = peak_lr * (step_idx / warmup_steps)
            else:
                decay_steps = max(1, total_steps - warmup_steps)
                progress = min(1.0, max(0.0, (step_idx - warmup_steps) / decay_steps))
                expected_lr = peak_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + np.cos(np.pi * progress)))
            if not np.isfinite(obs_lr) or abs(obs_lr - expected_lr) > max(tol * max(peak_lr, 1.0), 1e-9):
                errors.append(
                    f"LR schedule mismatch at step {step_idx}: observed={obs_lr:.8g} expected={expected_lr:.8g}"
                )

    if belay_ops is not None:
        if "gated_norm" in belay_ops:
            checked.append("gated_norm")
            gn = belay_ops["gated_norm"]
            x = np.asarray(gn["x"], dtype=np.float64)
            w = np.asarray(gn["weight"], dtype=np.float64)
            g = np.asarray(gn["gate"], dtype=np.float64)
            eps = float(gn.get("eps", 1e-6))
            rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
            expected = (x / rms) * w * _sigmoid_f64(g)
            obs = np.asarray(gn["observed"], dtype=np.float64)
            ma = float(np.max(np.abs(obs - expected)))
            if not np.isfinite(obs).all() or ma > tol:
                errors.append(f"Belay GatedNorm mismatch: max_abs={ma:.3e} > tol={tol:.3e}")

        if "attn_output_gate" in belay_ops:
            checked.append("attn_output_gate")
            ag = belay_ops["attn_output_gate"]
            y = np.asarray(ag["attn_out"], dtype=np.float64)
            g = np.asarray(ag["gate"], dtype=np.float64)
            expected = y * _sigmoid_f64(g)
            obs = np.asarray(ag["observed"], dtype=np.float64)
            ma = float(np.max(np.abs(obs - expected)))
            if not np.isfinite(obs).all() or ma > tol:
                errors.append(f"Belay attn_output_gate mismatch: max_abs={ma:.3e} > tol={tol:.3e}")

        if "sconv" in belay_ops:
            checked.append("sconv")
            sc = belay_ops["sconv"]
            x = np.asarray(sc["x"], dtype=np.float64)  # [B, T, D]
            k = np.asarray(sc["kernel"], dtype=np.float64)  # [K, D]
            K = k.shape[0]
            padded = np.pad(x, ((0, 0), (K - 1, 0), (0, 0)), mode="constant")
            expected = np.zeros_like(x)
            for j in range(K):
                expected += padded[:, j : j + x.shape[1], :] * k[j][None, None, :]
            obs = np.asarray(sc["observed"], dtype=np.float64)
            ma = float(np.max(np.abs(obs - expected)))
            if not np.isfinite(obs).all() or ma > tol:
                errors.append(f"Belay causal SConv mismatch: max_abs={ma:.3e} > tol={tol:.3e}")

    return {"passed": len(errors) == 0, "checked": checked, "errors": errors}
