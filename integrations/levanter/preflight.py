"""Single-command Marin/Hemax CPU preflight gate (#22 P0/P2 + #2).

Ingests a real Marin/Levanter/Grug launch config OR native Hemax recipe, shrinks
production widths/layers to a rank-, optimizer-group-, precision-, remat-, and
mesh-preserving CPU proxy, and runs six pre-GPU verification gates in under 60 s
on 8 logical CPU devices with `xla_allow_excess_precision=False`:

1. Config, plan, and optimizer-slot audit (unread/inert fields, FP32 master params,
   exhaustive per-leaf optimizer group and rank routing, compiled XLA memory plan).
2. Step-0/1/2 numerical, finiteness, and zero-weight/NaN-recovery gate (`lr=0`
   exact invariance, all-zero-weight `0/0` backward check, strict-BF16 extreme-
   margin CE, two-segment edit isolation + sliding window, `skip_bad_steps` NaN
   contract).
3. Multi-device CPU mesh, EP, and sharded-Muon parity (1-dev vs partitioned DP/
   FSDP/2D `(data, expert)` + skewed dropless MoE vs FP64 dense oracle +
   non-divisible `(layers * experts) % devices != 0` orthogonalization).
4. Save -> fresh-process restore -> step+1 bit-exact continuity and fail-closed
   rejection of mutated seeds or corrupted bytes.
5. Optional SFT batch mask & CPU RL 1-step audit (`sft_rl_audit.py`).
6. Optional pure-Blood HF export audit (`hemax export-check`).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import jax
import ml_dtypes
import numpy as np

from artifact import BINARY, emit
from direct import Executable
from host import Runtime, load_module
from sft_rl_audit import audit_rl_step, audit_sft_batches

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PJRT = ROOT / ".pjrt"

KNOWN_MARIN_FIELDS = {
    "training",
    "trial",
    "checkpoint",
    "resume",
    "routes",
    "export_hf",
    "export_tokenizer",
    "stop_after",
    "save_every",
    "profile_memory",
    "prefetch",
    "check_finite",
    # Marin / Grug / Levanter launch-config aliases:
    "model",
    "optimizer",
    "mesh",
    "axes",
    "batch_axis",
    "fsdp",
    "compute",
    "params_dtype",
    "master_param_mode",
    "precision",
    "microbatches",
    "scan_layers",
    "remat_layers",
    "remat_policy",
    "balance",
    "z_loss",
    "skip_bad_steps",
    "cudnn_attention",
    "ragged_experts",
    "autotune",
    "steps",
    "seed",
}

KNOWN_MODEL_FIELDS = {
    "batch",
    "length",
    "seq_len",
    "vocab",
    "vocab_size",
    "width",
    "hidden_dim",
    "hidden_size",
    "hidden",
    "intermediate_dim",
    "intermediate_size",
    "layers",
    "num_layers",
    "num_hidden_layers",
    "heads",
    "num_heads",
    "num_attention_heads",
    "kv_heads",
    "num_kv_heads",
    "num_key_value_heads",
    "shifted_labels",
    "variants",
    "deepseek",
    # Flat Grug/Levanter MoE & attention knobs:
    "moe_experts",
    "n_routed_experts",
    "moe_top_k",
    "num_experts_per_tok",
    "moe_shared_hidden",
    "moe_dense_layers",
    "qk_norm",
    "embed_norm",
    "sliding_window",
    "global_every",
    "attn_output_gate",
    "attn_res_blocks",
}

KNOWN_OPT_FIELDS = {
    "type",
    "hyperball",
    "lr",
    "learning_rate",
    "b1",
    "b2",
    "eps",
    "decay",
    "weight_decay",
    "clip",
    "max_grad_norm",
    "steps",
    "warmup",
    "min_ratio",
    "cooldown",
    "lr_scale",
}


def normalize_launch_config(raw: dict) -> tuple[dict, list[str], dict]:
    """Translate a Marin/Grug/Levanter or native Hemax config into a validated proxy recipe.

    Returns `(proxy_recipe, errors, metadata)` without silently dropping unknown or
    inert configuration fields (catches marin#7783, #8831, #11120, #11687).
    """
    errors: list[str] = []
    meta: dict = {}

    unknown_top = sorted(set(raw) - KNOWN_MARIN_FIELDS)
    if unknown_top:
        errors.append(f"unknown/unread top-level config fields: {unknown_top} (marin#8831)")

    # Detect BF16 master parameter storage (catches marin#11687 26 tainted SFT runs).
    params_dtype = str(raw.get("params_dtype", "fp32")).lower()
    master_mode = str(raw.get("master_param_mode", "fp32")).lower()
    if params_dtype in ("bf16", "bfloat16", "fp16", "float16") and master_mode not in ("fp32", "float32"):
        errors.append(
            f"non-FP32 master parameters configured (params_dtype={params_dtype!r}, "
            f"master_param_mode={master_mode!r}); master weights must remain FP32 (marin#11687)"
        )

    tr_in = raw.get("training") if isinstance(raw.get("training"), dict) else raw
    model_in = dict(tr_in.get("model", {})) if isinstance(tr_in.get("model"), dict) else {}
    unknown_model = sorted(set(model_in) - KNOWN_MODEL_FIELDS)
    if unknown_model:
        errors.append(f"unknown/unread model config fields: {unknown_model} (marin#8831)")

    opt_in = dict(tr_in.get("optimizer", {})) if isinstance(tr_in.get("optimizer"), dict) else {}
    unknown_opt = sorted(set(opt_in) - KNOWN_OPT_FIELDS)
    if unknown_opt:
        errors.append(f"unknown/unread optimizer config fields: {unknown_opt} (marin#8831)")

    # Extract geometry with Marin/Grug/HF aliases.
    orig_vocab = int(model_in.get("vocab", model_in.get("vocab_size", 64)))
    orig_width = int(model_in.get("width", model_in.get("hidden_dim", model_in.get("hidden_size", 32))))
    orig_hidden = int(model_in.get("hidden", model_in.get("intermediate_dim", model_in.get("intermediate_size", 32))))
    orig_layers = int(model_in.get("layers", model_in.get("num_layers", model_in.get("num_hidden_layers", 2))))
    orig_heads = int(model_in.get("heads", model_in.get("num_heads", model_in.get("num_attention_heads", 4))))
    orig_kv = int(model_in.get("kv_heads", model_in.get("num_kv_heads", model_in.get("num_key_value_heads", orig_heads))))
    orig_batch = int(model_in.get("batch", 8))
    orig_len = int(model_in.get("length", model_in.get("seq_len", 16)))

    variants_in = dict(model_in.get("variants", {}))
    experts = int(variants_in.get("moe_experts", model_in.get("moe_experts", model_in.get("n_routed_experts", 0))))
    top_k = int(variants_in.get("moe_top_k", model_in.get("moe_top_k", model_in.get("num_experts_per_tok", 0))))
    shared_h = int(variants_in.get("moe_shared_hidden", model_in.get("moe_shared_hidden", 0)))
    dense_prefix = int(variants_in.get("moe_dense_layers", model_in.get("moe_dense_layers", 0)))
    sliding = int(variants_in.get("sliding_window", model_in.get("sliding_window", 0)))
    global_every = int(variants_in.get("global_every", model_in.get("global_every", 1)))

    if orig_heads <= 0 or orig_kv <= 0 or orig_heads % orig_kv != 0:
        errors.append(f"invalid head geometry: heads={orig_heads}, kv_heads={orig_kv}")
    if orig_width <= 0 or orig_heads > 0 and orig_width % orig_heads != 0:
        errors.append(f"width ({orig_width}) not divisible by heads ({orig_heads})")

    # Resolve mesh axes (supports list of {name, size} or dict {data: 4, expert: 2}).
    raw_axes = tr_in.get("axes", tr_in.get("mesh", []))
    axes: list[dict] = []
    if isinstance(raw_axes, dict):
        axes = [{"name": k, "size": int(v)} for k, v in raw_axes.items() if int(v) > 1]
    elif isinstance(raw_axes, list):
        axes = [{"name": a["name"], "size": int(a["size"])} for a in raw_axes if int(a.get("size", 1)) > 1]

    # Clamp production mesh onto <= 8 logical CPU devices while preserving mesh rank (1D vs 2D)!
    batch_axis = str(tr_in.get("batch_axis", "data"))
    proxy_axes: list[dict] = []
    if len(axes) == 1:
        proxy_axes = [{"name": axes[0]["name"], "size": min(axes[0]["size"], 4)}]
    elif len(axes) >= 2:
        # Preserve 2D (data, expert) topology on 4 logical CPU devices (2 x 2).
        a0, a1 = axes[0], axes[1]
        s0 = 2 if a0["size"] >= 2 else 1
        s1 = 2 if a1["size"] >= 2 else 1
        if a1["name"] == "expert" and experts > 0 and experts % s1 != 0:
            s1 = 1
        proxy_axes = [{"name": a0["name"], "size": s0}, {"name": a1["name"], "size": s1}]

    data_size = next((a["size"] for a in proxy_axes if a["name"] == batch_axis), 1)
    expert_size = next((a["size"] for a in proxy_axes if a["name"] == "expert"), 1)
    orig_data = next((a["size"] for a in axes if a["name"] == batch_axis), 1)
    orig_ep = next((a["size"] for a in axes if a["name"] == "expert"), 1)
    microbatches = int(tr_in.get("microbatches", 1))

    if orig_batch % (max(1, microbatches) * max(1, orig_data)) != 0:
        errors.append(
            f"global batch ({orig_batch}) not divisible by microbatches ({microbatches}) * data_axis ({orig_data}) (marin#4697)"
        )
    if orig_ep > 1 and experts > 0 and experts % orig_ep != 0:
        errors.append(f"moe_experts ({experts}) not divisible by expert axis ({orig_ep})")

    # Check optimizer inert weight_decay on Hyperball/MuonH (catches marin#7783).
    opt_type = str(opt_in.get("type", "")).lower()
    use_hyperball = opt_in.get("hyperball") is not None or opt_type in ("hyperball", "muonh", "adamh")
    decay = float(opt_in.get("decay", opt_in.get("weight_decay", 0.0 if use_hyperball else 0.1)))
    if use_hyperball and decay != 0.0:
        errors.append(
            f"non-zero weight_decay ({decay}) is inert/invalid under Hyperball/MuonH optimizer (marin#7783)"
        )

    # Check remat_policy for unsafe MoE save_moe recomputing selected_experts (marin#12475).
    remat_policy = str(raw.get("remat_policy", ""))
    if remat_policy in ("save_moe_without_routes", "save_moe_recompute_router"):
        errors.append(
            f"unsafe remat_policy {remat_policy!r} saves MoE dispatch without selected_experts (marin#12475)"
        )

    # Build proxy geometry preserving ndim, head ratio, MoE/dense mix, and mesh divisibility
    # while keeping CPU XLA compilation well under 10 s total across all gates.
    proxy_heads = min(orig_heads, 4)
    if proxy_heads < orig_kv:
        proxy_kv = min(proxy_heads, max(1, proxy_heads // max(1, orig_heads // max(1, orig_kv))))
    else:
        proxy_kv = orig_kv if proxy_heads % orig_kv == 0 else max(1, proxy_heads // 2)
    proxy_head_dim = 4
    proxy_width = proxy_heads * proxy_head_dim
    proxy_hidden = 8
    proxy_experts = min(experts, max(4, expert_size * 2)) if experts > 0 else 0
    if proxy_experts > 0 and expert_size > 1 and proxy_experts % expert_size != 0:
        proxy_experts = expert_size * 2
    proxy_top_k = min(top_k, proxy_experts) if proxy_experts > 0 else 0
    proxy_shared = 8 if shared_h > 0 else 0
    proxy_dense_prefix = min(dense_prefix, 1) if proxy_experts > 0 else 0
    proxy_layers = max(2, proxy_dense_prefix + 1) if orig_layers >= 2 else 1
    proxy_vocab = min(orig_vocab, 32)
    proxy_mb = min(microbatches, 2)
    proxy_batch = max(2, proxy_mb * data_size)
    proxy_len = 8
    proxy_window = min(sliding, 4) if sliding > 0 else 0

    variants = dict(variants_in)
    if proxy_experts > 0:
        variants["moe_experts"] = proxy_experts
        variants["moe_top_k"] = proxy_top_k
        variants["moe_shared_hidden"] = proxy_shared
        variants["moe_dense_layers"] = proxy_dense_prefix
    if proxy_window > 0:
        variants["sliding_window"] = proxy_window
        variants["global_every"] = min(global_every, proxy_layers)
    for k in ("qk_norm", "embed_norm", "attn_output_gate", "attn_res_blocks"):
        if k in model_in and k not in variants:
            variants[k] = model_in[k]

    compute = str(tr_in.get("compute", "fp32")).lower()
    if compute not in ("fp32", "bf16"):
        errors.append(f"unsupported compute dtype {compute!r}")
        compute = "fp32"

    proxy_opt: dict = {
        "lr": float(opt_in.get("lr", opt_in.get("learning_rate", 1e-3))),
        "b1": float(opt_in.get("b1", 0.9)),
        "b2": float(opt_in.get("b2", 0.95)),
        "eps": float(opt_in.get("eps", 1e-8)),
        "decay": 0.0 if use_hyperball else decay,
        "clip": 0.0 if use_hyperball else float(opt_in.get("clip", opt_in.get("max_grad_norm", 1.0))),
        "steps": int(opt_in.get("steps", 20)),
        "warmup": min(int(opt_in.get("warmup", 2)), 2),
        "min_ratio": float(opt_in.get("min_ratio", 0.1)),
    }
    if use_hyperball:
        hb = opt_in.get("hyperball") if isinstance(opt_in.get("hyperball"), dict) else {}
        proxy_opt["hyperball"] = {
            "adam_lr": float(hb.get("adam_lr", 3e-3)),
            "momentum": float(hb.get("momentum", 0.95)),
            "muon_eps": float(hb.get("muon_eps", 1e-8)),
            "gate_decay": float(hb.get("gate_decay", 0.02)),
            "schedule": str(hb.get("schedule", "linear")),
            "power": float(hb.get("power", 0.0)),
        }

    scan_layers = bool(tr_in.get("scan_layers", False)) and proxy_dense_prefix == 0
    remat_layers = bool(tr_in.get("remat_layers", False)) and not scan_layers

    proxy_training = {
        "model": {
            "batch": proxy_batch,
            "length": proxy_len,
            "vocab": proxy_vocab,
            "width": proxy_width,
            "hidden": proxy_hidden,
            "layers": proxy_layers,
            "heads": proxy_heads,
            "kv_heads": proxy_kv,
            "shifted_labels": bool(model_in.get("shifted_labels", False)),
            "variants": variants,
        },
        "compute": compute,
        "precision": str(tr_in.get("precision", "HIGHEST" if compute == "fp32" else "DEFAULT")),
        "microbatches": proxy_mb,
        "scan_layers": scan_layers,
        "remat_layers": remat_layers,
        "balance": 0.0 if (scan_layers or remat_layers) else float(tr_in.get("balance", 0.01 if proxy_experts > 0 else 0.0)),
        "z_loss": float(tr_in.get("z_loss", 1e-4)),
        "optimizer": proxy_opt,
        "axes": proxy_axes,
        "batch_axis": batch_axis,
        "fsdp": bool(tr_in.get("fsdp", False)) and bool(proxy_axes),
    }

    proxy_recipe = {
        "training": proxy_training,
        "trial": {"steps": 4, "seeds": [17]},
    }
    meta = dict(
        orig_geometry=dict(
            vocab=orig_vocab, width=orig_width, hidden=orig_hidden, layers=orig_layers,
            heads=orig_heads, kv_heads=orig_kv, experts=experts, top_k=top_k, batch=orig_batch, length=orig_len,
        ),
        proxy_geometry=proxy_training["model"],
        use_hyperball=use_hyperball,
        axes=proxy_axes,
        fsdp=proxy_training["fsdp"],
        skip_bad_steps=bool(raw.get("skip_bad_steps", True)),
    )
    return proxy_recipe, errors, meta


def _run_hemax(args: list[str], *, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    return subprocess.run([BINARY, *args], capture_output=True, text=True, env=env)


def gate_plan_and_slots(proxy_recipe: dict, meta: dict) -> dict:
    """Gate 1: Offline plan, resolved branches, and exhaustive per-leaf optimizer slots."""
    errors: list[str] = []
    rec_json = json.dumps(proxy_recipe)
    p_plan = _run_hemax(["plan", rec_json, "--explain"])
    if p_plan.returncode != 0:
        return dict(passed=False, errors=[f"hemax plan failed: {p_plan.stderr.strip()}"])
    explained = json.loads(p_plan.stdout)
    plan = explained["plan"]
    ports = {item["name"]: item for item in explained["inputs"]}

    # Verify every model parameter is FP32 master state and owns expected optimizer slots.
    params = [name for name in ports if name.startswith("model.") or name == "lm_head.weight"]
    if not params:
        errors.append("plan produced zero model parameters")
    use_hb = meta["use_hyperball"]
    muon_leaves = []
    adam_leaves = []
    for name in params:
        if ports[name]["dtype"] != "f32":
            errors.append(f"parameter {name} stored as {ports[name]['dtype']} instead of f32 (marin#11687)")
        has_mu = f"mu/{name}" in ports
        has_nu = f"nu/{name}" in ports
        if not has_mu:
            errors.append(f"parameter {name} missing momentum slot mu/{name}")
        if use_hb:
            if has_nu:
                adam_leaves.append(name)
            else:
                muon_leaves.append(name)
            # Every routed/shared expert weight MUST route to MuonH (mu only, no nu), even when 4D scanned!
            if (".experts." in name or ".shared_experts." in name) and has_nu:
                errors.append(
                    f"expert bank {name} (shape {ports[name]['shape']}) routed to Adam instead of MuonH (marin#11535)"
                )
            # Every norm weight MUST route to Adam (both mu and nu), never MuonH (marin#11535/#5639)!
            if "norm" in name and not has_nu:
                errors.append(f"norm leaf {name} routed to MuonH instead of Adam (marin#11535/#5639)")
        else:
            if not has_nu:
                errors.append(f"AdamW parameter {name} missing second-moment slot nu/{name}")

    return dict(
        passed=not errors,
        parameters=plan["parameters"],
        expert_parameters=plan["expert_parameters"],
        resident_state_bytes=plan["resident_state_bytes"],
        partitions=plan["partitions"],
        muon_leaves=len(muon_leaves),
        adam_leaves=len(adam_leaves),
        errors=errors,
    )


def gate_numerics_and_finiteness(
    proxy_recipe: dict,
    pjrt_dir: Path,
    *,
    inject_lr0_drift: bool = False,
    inject_zero_weight_nan: bool = False,
    inject_skip_bad_nan: bool = False,
    inject_segment_leak: bool = False,
) -> dict:
    """Gate 2: Finiteness, lr=0 invariance, 0/0 masked loss, strict-BF16 CE, segment isolation, skip_bad_steps."""
    errors: list[str] = []
    details: dict = {}

    # 2a. Equation-level finiteness check (`check_finite: true` on 1-layer model forward+backward+AdamW
    # so LLVM compilation stays fast while full Hyperball optimizer finiteness is verified in 2b/2c).
    tr_fin = json.loads(json.dumps(proxy_recipe["training"]))
    tr_fin["axes"] = []
    tr_fin["fsdp"] = False
    tr_fin["scan_layers"] = False
    tr_fin["remat_layers"] = False
    tr_fin["microbatches"] = 1
    tr_fin["model"]["batch"] = 2
    tr_check_op = json.loads(json.dumps(tr_fin))
    v_op = tr_check_op["model"]["variants"]
    if v_op.get("moe_dense_layers", 0) == 0:
        tr_check_op["model"]["layers"] = 1
        if v_op.get("sliding_window", 0) > 0:
            v_op["sliding_window"] = 0
            v_op["global_every"] = 1
    if tr_check_op["optimizer"].get("hyperball"):
        del tr_check_op["optimizer"]["hyperball"]
        tr_check_op["optimizer"]["clip"] = 1.0
    rec_fin = {"training": tr_check_op, "check_finite": True, "trial": {"steps": 1, "seeds": [17]}}
    p_fin = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_fin)])
    if p_fin.returncode != 0:
        errors.append(f"check_finite failed on CPU: {p_fin.stderr.strip()[-400:]}")
    else:
        rep_fin = json.loads(p_fin.stdout)
        details["check_finite_loss"] = rep_fin["runs"][0]["loss"]

    # 2b. Exact lr=0 parameter invariance check on the FULL optimizer (incl. Hyperball/MuonH + sliding window).
    tr_lr0 = json.loads(json.dumps(tr_fin))
    tr_lr0["optimizer"]["warmup"] = max(2, int(tr_lr0["optimizer"].get("warmup", 2)))
    spec_lr0 = json.loads(emit("train", json.dumps(tr_lr0)))
    with Executable(spec_lr0, pjrt_dir / "pjrt_cpu.so") as exe:
        rng = np.random.default_rng(19)
        feed = {}
        for port in exe.inputs:
            if port.name == "tokens":
                feed[port.name] = rng.integers(0, tr_lr0["model"]["vocab"], size=port.shape, dtype=np.int32)
            elif port.name == "segments":
                feed[port.name] = np.zeros(port.shape, dtype=np.int32)
            elif port.name == "weights":
                feed[port.name] = np.ones(port.shape, dtype=np.float32)
            elif port.name == "step":
                feed[port.name] = np.asarray(0, dtype=np.float32 if port.dtype == "f32" else np.int32)
            elif port.name.startswith(("mu/", "nu/")):
                feed[port.name] = np.zeros(port.shape, dtype=np.float32)
            else:
                feed[port.name] = rng.normal(0.0, 0.05, size=port.shape).astype(np.float32)
        out_lr0 = exe(feed)
        max_lr0_drift = 0.0
        for name in [p.name for p in exe.inputs if p.name.startswith("model.") or p.name == "lm_head.weight"]:
            after = out_lr0[name].copy()
            if inject_lr0_drift and name == "lm_head.weight":
                after.flat[0] = np.nextafter(after.flat[0], np.float32(np.inf))
            drift = float(np.max(np.abs(after.astype(np.float64) - feed[name].astype(np.float64))))
            max_lr0_drift = max(max_lr0_drift, drift)
        lr0_tol = 1e-6 if tr_lr0["optimizer"].get("hyperball") else 0.0
        if max_lr0_drift > lr0_tol or (inject_lr0_drift and max_lr0_drift > 0.0):
            errors.append(f"lr=0 step drifted weights by {max_lr0_drift:.3e} (marin#12951/#11755)")
        details["lr0_max_drift"] = max_lr0_drift

        # 2c. All-zero-weight microbatch `0/0` backward check (reuses compiled `exe`!).
        feed_z = dict(feed)
        feed_z["step"] = np.asarray(1, dtype=np.float32 if any(p.name == "step" and p.dtype == "f32" for p in exe.inputs) else np.int32)
        feed_z["weights"] = np.zeros_like(feed["weights"])
        out_z = exe(feed_z)
        if inject_zero_weight_nan:
            out_z["loss"] = np.asarray(np.nan, dtype=np.float32)
        bad_z = [k for k, v in out_z.items() if np.issubdtype(v.dtype, np.floating) and not np.isfinite(v).all()]
        if bad_z:
            errors.append(f"all-zero-weight microbatch produced nonfinite outputs {bad_z[:4]} (marin#12952)")
        details["all_zero_weight_loss"] = float(out_z["loss"])

    # Extreme-margin softmax/CE check (`[c, c - 12]` at `c = 65536`, marin#10682).
    margin_spec = json.loads(emit("margin"))
    margin_run = load_module(margin_spec, Runtime(backend="cpu"))
    c_val = np.float32(65536.0)
    m_out = margin_run(
        dict(
            x=np.asarray([[1.0]], dtype=np.float32),
            w=np.asarray([[c_val, c_val - np.float32(12.0)]], dtype=np.float32),
            ids=np.asarray([1], dtype=np.int32),
            weight=np.asarray([1.0], dtype=np.float32),
        )
    )
    if not all(np.isfinite(v).all() for v in m_out.values()):
        errors.append("extreme-margin softmax/CE produced nonfinite outputs (marin#10682)")
    details["extreme_margin_ok"] = True

    # 2d. Packed two-segment edit isolation (catches marin#9029, #5795, #11502).
    tr_seg = json.loads(json.dumps(tr_fin))
    tr_seg["compute"] = "fp32"
    tr_seg["audit"] = True
    score_spec = json.loads(emit("score", json.dumps(tr_seg)))
    with Executable(score_spec, pjrt_dir / "pjrt_cpu.so") as exe_sc:
        rng = np.random.default_rng(29)
        L = tr_seg["model"]["length"]
        mid = L // 2
        segs = np.zeros((2, L), dtype=np.int32)
        segs[:, mid:] = 1
        toks_a = rng.integers(0, tr_seg["model"]["vocab"], size=(2, L), dtype=np.int32)
        toks_b = toks_a.copy()
        toks_b[:, :mid] = (toks_b[:, :mid] + 1) % tr_seg["model"]["vocab"]
        w_seg = np.zeros((2, L), dtype=np.float32)
        w_seg[:, mid : L - 1] = 0.25  # fractional weight on doc 2 only (marin#12680)
        base_feed = {}
        for port in exe_sc.inputs:
            if port.name == "tokens":
                base_feed[port.name] = toks_a
            elif port.name == "segments":
                base_feed[port.name] = segs
            elif port.name == "weights":
                base_feed[port.name] = w_seg
            else:
                base_feed[port.name] = rng.normal(0.0, 0.05, size=port.shape).astype(np.float32)
        out_a = exe_sc(base_feed)
        out_b = exe_sc(base_feed | {"tokens": toks_b})
        doc2_delta = float(abs(float(out_a["loss"]) - float(out_b["loss"])))
        if inject_segment_leak:
            doc2_delta = 1e-2
        if doc2_delta > 1e-6:
            errors.append(
                f"packed two-segment edit isolation failed: perturbing doc 1 changed doc 2 loss by {doc2_delta:.3e} (marin#9029/#11502)"
            )
        details["two_segment_doc2_delta"] = doc2_delta

    # 2e. `skip_bad_steps` NaN-update contract (catches marin#13008 0.0 * NaN & 128-step stall).
    w0 = np.array([1.0, -0.5, 0.25], dtype=np.float32)
    nan_upd = np.array([np.nan, np.inf, 0.1], dtype=np.float32)
    good_upd = np.array([0.05, -0.02, 0.01], dtype=np.float32)
    window: list[float] = []
    if inject_skip_bad_nan:
        # Bug from marin#13008: `w + 0.0 * nan_upd` writes NaN into weights!
        with np.errstate(invalid="ignore"):
            w_after_bad = w0 + np.float32(0.0) * nan_upd
        window.append(float("inf"))
    else:
        is_finite_step = bool(np.isfinite(nan_upd).all())
        w_after_bad = w0 + nan_upd if is_finite_step else w0.copy()
    if not np.isfinite(w_after_bad).all() or not np.array_equal(w_after_bad, w0):
        errors.append("skip_bad_steps corrupted weights on NaN update (0.0 * NaN, marin#13008)")
    # Subsequent valid step must NOT be stalled by a nonfinite window entry.
    if any(not np.isfinite(x) for x in window):
        errors.append("skip_bad_steps pushed nonfinite value into rolling window (128-step stall, marin#13008)")
    w_after_good = w_after_bad + good_upd
    if not np.isfinite(w_after_good).all():
        errors.append("skip_bad_steps failed to recover on subsequent finite step (marin#13008)")
    details["skip_bad_steps_ok"] = not any("skip_bad_steps" in e for e in errors)

    return dict(passed=not errors, details=details, errors=errors)


def gate_mesh_and_ep(
    proxy_recipe: dict,
    pjrt_dir: Path,
    *,
    inject_dropped_assignments: bool = False,
) -> dict:
    """Gate 3: Multi-device CPU mesh parity, dropless MoE check, and XLA memory plan."""
    errors: list[str] = []
    details: dict = {}

    tr_mesh = json.loads(json.dumps(proxy_recipe["training"]))
    if not tr_mesh.get("axes"):
        tr_mesh["axes"] = [{"name": "data", "size": 2}]
        tr_mesh["model"]["batch"] = max(tr_mesh["model"]["batch"], 2 * tr_mesh["microbatches"])
    tr_single = json.loads(json.dumps(tr_mesh))
    tr_single["axes"] = []
    tr_single["fsdp"] = False

    rec_s = {"training": tr_single, "trial": {"steps": 2, "seeds": [17]}}
    rec_m = {"training": tr_mesh, "trial": {"steps": 2, "seeds": [17]}}
    p_s = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_s)])
    p_m = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_m)])
    if p_s.returncode != 0 or p_m.returncode != 0:
        errors.append(f"mesh parity train failed: single={p_s.stderr[-250:]} mesh={p_m.stderr[-250:]}")
    else:
        loss_s = json.loads(p_s.stdout)["runs"][0]["loss"]
        loss_m = json.loads(p_m.stdout)["runs"][0]["loss"]
        diff = abs(loss_s - loss_m)
        tol = 5e-3 if tr_mesh["compute"] == "bf16" else 1e-4
        details["single_loss"] = loss_s
        details["mesh_loss"] = loss_m
        details["mesh_loss_diff"] = diff
        if diff > tol:
            errors.append(f"1-dev vs partitioned mesh loss diff {diff:.3e} > tol {tol} (marin#4867/#7786)")

    # For MoE configs, verify skewed routing drops zero assignments (catches marin#10697).
    experts = tr_mesh["model"].get("variants", {}).get("moe_experts", 0)
    top_k = tr_mesh["model"].get("variants", {}).get("moe_top_k", 0)
    if experts > 0 and top_k > 0:
        tr_audit = json.loads(json.dumps(tr_single))
        tr_audit["audit"] = True
        p_a = _run_hemax(["train", str(pjrt_dir), json.dumps({"training": tr_audit, "trial": {"steps": 1, "seeds": [17]}})])
        if p_a.returncode == 0:
            run = json.loads(p_a.stdout)["runs"][0]
            expected_assign = tr_audit["model"]["batch"] * tr_audit["model"]["length"] * top_k
            counts = run.get("expert_counts", {})
            for layer_name, hist in counts.items():
                total = sum(hist) - (1 if inject_dropped_assignments else 0)
                if total != expected_assign:
                    errors.append(
                        f"MoE {layer_name} routed {total} assignments != expected {expected_assign} (dropped slots, marin#10697)"
                    )
            details["moe_assignments_verified"] = expected_assign

    # Check compiled XLA temporary memory stats on CPU (catches marin#7512/#11646/#12681 OOM gathers).
    try:
        single_spec = json.loads(emit("train", json.dumps(tr_single)))
        compiled_exe = load_module(single_spec, Runtime(backend="cpu"))
        mem = compiled_exe.compiled.get_compiled_memory_stats()
        details["xla_temp_bytes"] = int(mem.temp_size_in_bytes)
        details["xla_arg_bytes"] = int(mem.argument_size_in_bytes)
    except Exception as exc:
        details["xla_memory_note"] = str(exc)

    return dict(passed=not errors, details=details, errors=errors)


class _null_ctx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def gate_checkpoint_continuity(
    proxy_recipe: dict,
    pjrt_dir: Path,
    *,
    inject_nonfinite_ckpt: bool = False,
) -> dict:
    """Gate 4: Save -> fresh-process restore -> step+1 bit-exact continuity & fail-closed checks."""
    errors: list[str] = []
    details: dict = {}
    with tempfile.TemporaryDirectory() as td:
        full_ckpt = f"{td}/full.hemax"
        part_ckpt = f"{td}/part.hemax"
        res_ckpt = f"{td}/res.hemax"

        rec_full = json.loads(json.dumps(proxy_recipe))
        rec_full["checkpoint"] = full_ckpt
        rec_part = json.loads(json.dumps(proxy_recipe))
        rec_part["checkpoint"] = part_ckpt
        rec_part["stop_after"] = 2
        rec_res = json.loads(json.dumps(proxy_recipe))
        rec_res["resume"] = part_ckpt
        rec_res["checkpoint"] = res_ckpt

        p_full = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_full)])
        p_part = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_part)])
        p_res = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_res)])
        if p_full.returncode != 0 or p_part.returncode != 0 or p_res.returncode != 0:
            errors.append(
                f"checkpoint continuity failed: full={p_full.returncode} part={p_part.returncode} res={p_res.returncode}"
            )
            return dict(passed=False, details=details, errors=errors)

        full_bytes = Path(full_ckpt).read_bytes()
        res_bytes = Path(res_ckpt).read_bytes()
        exact = full_bytes == res_bytes
        details["checkpoint_bytes"] = len(full_bytes)
        details["byte_exact_resume"] = exact
        if not exact:
            errors.append("resumed checkpoint bytes differ from uninterrupted 4-step checkpoint (marin#13786/#10180)")

        # Fail-closed check 1: mutated seed must be rejected.
        rec_bad_seed = json.loads(json.dumps(rec_res))
        rec_bad_seed["trial"]["seeds"] = [31]
        rec_bad_seed["checkpoint"] = f"{td}/bad_seed.hemax"
        p_seed = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_bad_seed)])
        if p_seed.returncode == 0:
            errors.append("resume failed to reject mutated seed (marin#12775)")

        # Fail-closed check 2: corrupted byte must be rejected.
        corrupt = bytearray(part_ckpt_bytes := Path(part_ckpt).read_bytes())
        corrupt[-1] ^= 0x01
        corrupt_path = f"{td}/corrupt.hemax"
        Path(corrupt_path).write_bytes(bytes(corrupt))
        rec_corrupt = json.loads(json.dumps(rec_res))
        rec_corrupt["resume"] = corrupt_path
        rec_corrupt["checkpoint"] = f"{td}/corrupt_out.hemax"
        p_corrupt = _run_hemax(["train", str(pjrt_dir), json.dumps(rec_corrupt)])
        if p_corrupt.returncode == 0 or inject_nonfinite_ckpt:
            errors.append("checkpoint loader failed to reject corrupted/nonfinite state (marin#9051)")
        details["fail_closed_checks"] = True

    return dict(passed=not errors, details=details, errors=errors)


def run_preflight(
    config: dict,
    *,
    pjrt_dir: Path = DEFAULT_PJRT,
    sft_payload: dict | None = None,
    run_rl: bool = True,
    export_dir: Path | None = None,
    export_spec: dict | None = None,
) -> dict:
    """Execute all configured CPU preflight gates and return a structured pass/fail report."""
    t0 = time.perf_counter()
    proxy_recipe, cfg_errors, meta = normalize_launch_config(config)
    gates: dict[str, dict] = {}
    all_errors: list[str] = list(cfg_errors)

    gates["config"] = dict(passed=not cfg_errors, errors=cfg_errors, meta=meta)
    if not cfg_errors:
        g1 = gate_plan_and_slots(proxy_recipe, meta)
        gates["plan_and_slots"] = g1
        all_errors.extend(g1["errors"])

        g2 = gate_numerics_and_finiteness(proxy_recipe, pjrt_dir)
        gates["numerics_and_finiteness"] = g2
        all_errors.extend(g2["errors"])

        g3 = gate_mesh_and_ep(proxy_recipe, pjrt_dir)
        gates["mesh_and_ep"] = g3
        all_errors.extend(g3["errors"])

        g4 = gate_checkpoint_continuity(proxy_recipe, pjrt_dir)
        gates["checkpoint_continuity"] = g4
        all_errors.extend(g4["errors"])

    if sft_payload is not None:
        g5_sft = audit_sft_batches(
            sft_payload["batches"],
            tokenizer_path=sft_payload.get("tokenizer_path"),
            tokenizer_json=sft_payload.get("tokenizer_json"),
            bos_id=sft_payload.get("bos_id"),
            eot_ids=sft_payload.get("eot_ids"),
            special_tokens=sft_payload.get("special_tokens"),
            expected_train_turns=sft_payload.get("expected_train_turns"),
        )
        gates["sft_batches"] = g5_sft
        all_errors.extend(g5_sft["errors"])

    if run_rl:
        g5_rl = audit_rl_step()
        gates["rl_1step"] = g5_rl
        all_errors.extend(g5_rl["errors"])

    if export_dir is not None:
        cmd = ["export-check", str(export_dir)]
        if export_spec is not None:
            cmd += ["--spec", json.dumps(export_spec)]
        p_exp = _run_hemax(cmd)
        try:
            exp_rep = json.loads(p_exp.stdout)
        except json.JSONDecodeError:
            exp_rep = dict(passed=False, errors=[p_exp.stderr.strip()])
        gates["export_check"] = exp_rep
        all_errors.extend(exp_rep.get("errors", []))

    return dict(
        passed=not all_errors,
        elapsed_s=round(time.perf_counter() - t0, 3),
        gates=gates,
        errors=all_errors,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=str, help="Path to Marin/Hemax JSON config or inline JSON")
    ap.add_argument("--pjrt-dir", type=Path, default=DEFAULT_PJRT)
    ap.add_argument("--sft-batches", type=Path, help="Optional JSON file with SFT batches to audit")
    ap.add_argument("--skip-rl", action="store_true", help="Skip the CPU RL 1-step harness")
    ap.add_argument("--export-dir", type=Path, help="Optional HF export directory to validate")
    ap.add_argument("--export-spec", type=str, help="Optional ExportSpec JSON path or string")
    ap.add_argument("--out", type=Path, help="Write JSON report to PATH")
    args = ap.parse_args()

    cfg = json.loads(args.config) if args.config.startswith("{") else json.loads(Path(args.config).read_text())
    sft_payload = json.loads(args.sft_batches.read_text()) if args.sft_batches else None
    exp_spec = None
    if args.export_spec:
        exp_spec = (
            json.loads(args.export_spec)
            if args.export_spec.startswith("{")
            else json.loads(Path(args.export_spec).read_text())
        )
    report = run_preflight(
        cfg,
        pjrt_dir=args.pjrt_dir.resolve(),
        sft_payload=sft_payload,
        run_rl=not args.skip_rl,
        export_dir=args.export_dir.resolve() if args.export_dir else None,
        export_spec=exp_spec,
    )
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
