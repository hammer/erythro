"""Translate real Marin, Levanter, and Grug launch configs into Hemax preflight and export-check specs (#29).

Supports:
- Levanter YAML/JSON training configs (`model: {type: llama|qwen|deepseek|grug, ...}`,
  `trainer: {mp: "p=f32,c=bfloat16", train_batch_size, num_train_steps, ...}`,
  `optimizer: {type, learning_rate, weight_decay, warmup, min_lr_ratio, beta1, beta2, max_grad_norm}`).
- Marin/Grug Python config dicts (including `GrugModelConfig`, `LlamaConfig`, `QwenConfig`,
  `DeepseekConfig`, SFT/RL launch configs).
- Generating `hemax export-check --spec` JSON directly from a Marin/Levanter config (with
  optional `--marin-upload` model-card and `generation_config.json` enforcement).
- Packaging a live Grug NVFP4/MXFP8 step capture into `replay_nvfp4.py`'s JSON capture schema.
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in ("null", "None", "~"):
        return None
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [] if not inner else [_parse_scalar(p) for p in inner.split(",")]
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a Levanter/Marin JSON or YAML config file without requiring PyYAML."""
    p = Path(path)
    text = p.read_text()
    if p.suffix.lower() == ".json" or text.lstrip().startswith("{"):
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {path}")
        return data
    try:
        import yaml  # type: ignore[import-not-found]

        class _DraccusLoader(yaml.SafeLoader):
            pass

        def _construct_include(loader: yaml.Loader, node: yaml.Node) -> Any:
            inc_rel = str(loader.construct_scalar(node)).strip()
            inc_path = p.parent / inc_rel
            if inc_path.is_file():
                return load_config_file(inc_path)
            return {"_include": inc_rel}

        _DraccusLoader.add_constructor("!include", _construct_include)
        data = yaml.load(text, Loader=_DraccusLoader)
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {path}")
        return data
    except ImportError:
        return _parse_simple_yaml(text)


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Minimal indentation-based YAML subset parser for Levanter configs when PyYAML is absent."""
    root: dict[str, Any] = {}
    stack: list[tuple[int, Any]] = [(-1, root)]
    lines = []
    for raw_line in text.splitlines():
        stripped = raw_line.split("#", 1)[0].rstrip()
        if stripped.strip():
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            lines.append((indent, stripped.strip()))

    for idx, (indent, content) in enumerate(lines):
        if content.startswith("- "):
            while len(stack) > 1 and (
                indent < stack[-1][0]
                or (indent == stack[-1][0] and not isinstance(stack[-1][1], list))
            ):
                stack.pop()
        else:
            while len(stack) > 1 and indent <= stack[-1][0]:
                stack.pop()
        parent = stack[-1][1]

        if content.startswith("- "):
            item_raw = content[2:].strip()
            if not isinstance(parent, list):
                raise ValueError(f"Unexpected YAML list item at indent {indent}: {content}")
            if ":" in item_raw and not item_raw.startswith(("http://", "https://", "gs://", "s3://")):
                k, _, v = item_raw.partition(":")
                obj: dict[str, Any] = {}
                if v.strip():
                    obj[k.strip()] = _parse_scalar(v)
                else:
                    nxt_is_list = idx + 1 < len(lines) and lines[idx + 1][0] >= indent and lines[idx + 1][1].startswith("- ")
                    obj[k.strip()] = [] if nxt_is_list else {}
                parent.append(obj)
                stack.append((indent + 1, obj))
            else:
                parent.append(_parse_scalar(item_raw))
            continue

        if ":" not in content:
            continue
        key, _, rest = content.partition(":")
        key = key.strip()
        val_str = rest.strip()
        if not isinstance(parent, dict):
            raise ValueError(f"Expected YAML dict parent for key {key}")
        if not val_str:
            nxt_is_list = idx + 1 < len(lines) and lines[idx + 1][0] >= indent and lines[idx + 1][1].startswith("- ")
            child: Any = [] if nxt_is_list else {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_scalar(val_str)

    return root


def _dtype_token(dt: Any) -> str:
    if dt is None:
        return "fp32"
    name = getattr(dt, "__name__", None) or getattr(dt, "name", None) or str(dt)
    s = str(name).strip().lower()
    if "bf16" in s or "bfloat16" in s:
        return "bf16"
    if "f16" in s or "float16" in s:
        return "fp16"
    return "fp32"


def _parse_jmp_policy(mp: Any) -> tuple[str, str]:
    """Parse a Levanter/JMP mixed-precision policy like `p=f32,c=bfloat16`, dict, or `jmp.Policy`."""
    if not mp:
        return "fp32", "bf16"
    if isinstance(mp, Mapping):
        params = _dtype_token(mp.get("param_dtype", mp.get("params", mp.get("p", "fp32"))))
        compute = _dtype_token(mp.get("compute_dtype", mp.get("compute", mp.get("c", "bf16"))))
        return params, compute
    if hasattr(mp, "param_dtype") and hasattr(mp, "compute_dtype"):
        return _dtype_token(mp.param_dtype), _dtype_token(mp.compute_dtype)
    s = str(mp).strip().lower()
    params = "fp32"
    compute = "bf16"
    if "=" not in s:
        if "bf16" in s or "bfloat16" in s:
            return "bf16", "bf16"
        if "f16" in s or "float16" in s:
            return "fp16", "fp16"
        return "fp32", "fp32"
    for part in s.split(","):
        k, _, v = part.strip().partition("=")
        norm = _dtype_token(v)
        if k.strip() in ("p", "params", "param"):
            params = norm
        elif k.strip() in ("c", "compute"):
            compute = norm
    return params, compute


def _extract_rope_theta(model_cfg: dict[str, Any]) -> float:
    rope = model_cfg.get("rope")
    if isinstance(rope, dict):
        for k in ("theta", "rope_theta", "base"):
            if rope.get(k) is not None:
                return float(rope[k])
    if model_cfg.get("rope_theta") is not None:
        return float(model_cfg["rope_theta"])
    mtype = str(model_cfg.get("type", "llama")).lower()
    if mtype in ("qwen", "qwen2", "qwen3"):
        return 1_000_000.0
    if mtype == "llama":
        return 500_000.0
    return 10_000.0


def levanter_to_preflight_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Translate a real Marin/Levanter/Grug config dict into `preflight.py` input format.

    Preserves precision traps (e.g., `trainer.mp: p=bfloat16,c=bfloat16` or
    `weight_decay > 0` with Muon/Hyperball) so `preflight.py` catches them instead of
    silently fixing them.
    """
    if "training" in raw and isinstance(raw["training"], dict):
        return dict(raw)

    model_in = raw.get("model", {}) if isinstance(raw.get("model"), dict) else {}
    trainer_in = raw.get("trainer", {}) if isinstance(raw.get("trainer"), dict) else {}
    opt_in = raw.get("optimizer", {}) if isinstance(raw.get("optimizer"), dict) else {}

    mtype = str(model_in.get("type", "llama")).lower()
    seq_len = int(
        raw.get("train_seq_len")
        or model_in.get("seq_len")
        or model_in.get("max_seq_len")
        or model_in.get("max_position_embeddings")
        or 2048
    )
    hidden = int(model_in.get("hidden_dim") or model_in.get("hidden_size") or model_in.get("width") or 768)
    inter = int(
        model_in.get("intermediate_dim")
        or model_in.get("intermediate_size")
        or model_in.get("hidden")
        or (hidden * 4)
    )
    layers = int(model_in.get("num_layers") or model_in.get("num_hidden_layers") or model_in.get("layers") or 12)
    heads = int(model_in.get("num_heads") or model_in.get("num_attention_heads") or model_in.get("heads") or 12)
    kv_heads = int(
        model_in.get("num_kv_heads")
        or model_in.get("num_key_value_heads")
        or model_in.get("kv_heads")
        or heads
    )
    vocab = int(model_in.get("vocab_size") or model_in.get("vocab") or 32000)

    batch_raw = trainer_in.get("train_batch_size") or raw.get("batch") or 8
    if isinstance(batch_raw, list) and batch_raw:
        first_item = batch_raw[0]
        batch_val = int(first_item.get("value", 8)) if isinstance(first_item, dict) else int(first_item)
    else:
        batch_val = int(batch_raw)

    model_out: dict[str, Any] = {
        "batch": batch_val,
        "length": seq_len,
        "vocab": vocab,
        "width": hidden,
        "hidden": inter,
        "layers": layers,
        "heads": heads,
        "kv_heads": kv_heads,
    }
    if model_in.get("use_qk_norm") or model_in.get("qk_norm"):
        model_out["qk_norm"] = True
    if model_in.get("use_sliding_window") and model_in.get("sliding_window"):
        model_out["sliding_window"] = int(model_in["sliding_window"])
    elif model_in.get("sliding_window"):
        model_out["sliding_window"] = int(model_in["sliding_window"])

    moe_experts = model_in.get("n_routed_experts") or model_in.get("num_experts") or model_in.get("moe_experts")
    if moe_experts:
        model_out["moe_experts"] = int(moe_experts)
        model_out["moe_top_k"] = int(
            model_in.get("num_experts_per_tok") or model_in.get("moe_top_k") or 2
        )
        if model_in.get("n_shared_experts") and model_in.get("moe_intermediate_size"):
            model_out["moe_shared_hidden"] = int(model_in["n_shared_experts"]) * int(model_in["moe_intermediate_size"])
        elif model_in.get("moe_shared_hidden"):
            model_out["moe_shared_hidden"] = int(model_in["moe_shared_hidden"])

    params_dtype, compute_dtype = _parse_jmp_policy(trainer_in.get("mp"))
    if raw.get("params_dtype"):
        params_dtype = str(raw["params_dtype"])
    if raw.get("compute"):
        compute_dtype = str(raw["compute"])

    opt_type = str(opt_in.get("type", "adam")).lower()
    steps = int(trainer_in.get("num_train_steps") or raw.get("steps") or 1000)
    warmup_raw = opt_in.get("warmup", 0.01)
    if isinstance(warmup_raw, float) and 0.0 < warmup_raw < 1.0:
        warmup = max(1, int(round(warmup_raw * steps)))
    else:
        warmup = int(warmup_raw or 0)

    opt_out: dict[str, Any] = {
        "lr": float(opt_in.get("learning_rate", opt_in.get("lr", 1e-3))),
        "b1": float(opt_in.get("beta1", opt_in.get("b1", 0.9))),
        "b2": float(opt_in.get("beta2", opt_in.get("b2", 0.95))),
        "eps": float(opt_in.get("epsilon", opt_in.get("eps", 1e-8))),
        "decay": float(opt_in.get("weight_decay", opt_in.get("decay", 0.1))),
        "clip": float(opt_in.get("max_grad_norm", opt_in.get("clip", 1.0))),
        "steps": steps,
        "warmup": warmup,
        "min_ratio": float(opt_in.get("min_lr_ratio", opt_in.get("min_ratio", 0.1))),
    }
    if any(k in opt_type for k in ("muonh", "hyperball", "adamh")):
        opt_out["hyperball"] = {
            "adam_lr": float(opt_in.get("adam_lr", opt_out["lr"])),
            "momentum": float(opt_in.get("momentum", 0.95)),
        }
        # Deliberately keep decay/clip from the Marin config so preflight catches
        # non-zero decay or clip misconfigurations with Hyperball/MuonH!

    out: dict[str, Any] = {
        "model": model_out,
        "optimizer": opt_out,
        "compute": compute_dtype,
        "params_dtype": params_dtype,
        "steps": steps,
        "scan_layers": bool(model_in.get("scan_layers", True)),
        "remat_layers": bool(model_in.get("gradient_checkpointing", False)),
        "z_loss": float(raw.get("z_loss_weight", raw.get("z_loss", 0.0))),
    }
    if mtype in ("deepseek", "deepseek_v2") and not moe_experts:
        out["model"]["moe_experts"] = 64
        out["model"]["moe_top_k"] = 6
    if raw.get("master_param_mode") is not None:
        out["master_param_mode"] = raw["master_param_mode"]
    elif params_dtype != "fp32":
        out["master_param_mode"] = params_dtype
    if raw.get("skip_bad_steps") is not None:
        out["skip_bad_steps"] = bool(raw["skip_bad_steps"])
    if trainer_in.get("seed") is not None:
        out["seed"] = int(trainer_in["seed"])
    return out


def levanter_to_export_spec(
    raw: dict[str, Any],
    *,
    marin_upload: bool = False,
    expected_dtype: str | None = None,
    vocab_size: int | None = None,
    expected_stop_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Derive a `hemax export-check --spec` JSON object from a Marin/Levanter config."""
    model_in = raw.get("model", {}) if isinstance(raw.get("model"), dict) else {}
    mtype = str(model_in.get("type", "llama")).lower()
    arch_map = {
        "llama": ("llama", ["LlamaForCausalLM"]),
        "qwen": ("qwen2", ["Qwen2ForCausalLM"]),
        "qwen2": ("qwen2", ["Qwen2ForCausalLM"]),
        "qwen3": ("qwen3", ["Qwen3ForCausalLM"]),
        "deepseek": ("deepseek_v2", ["DeepseekV2ForCausalLM"]),
        "deepseek_v2": ("deepseek_v2", ["DeepseekV2ForCausalLM"]),
        "mixtral": ("mixtral", ["MixtralForCausalLM"]),
        "gemma": ("gemma2", ["Gemma2ForCausalLM"]),
    }
    hf_type, hf_arch = arch_map.get(mtype, ("llama", ["LlamaForCausalLM"]))

    spec: dict[str, Any] = {
        "model_type": hf_type,
        "architectures": hf_arch,
        "max_position_embeddings": int(
            model_in.get("max_seq_len")
            or model_in.get("seq_len")
            or model_in.get("max_position_embeddings")
            or raw.get("train_seq_len")
            or 0
        ),
        "rope_theta": _extract_rope_theta(model_in),
        "require_tokenizer": True,
        "require_generation_config": True,
        "marin_upload": bool(marin_upload),
    }
    vs = vocab_size or model_in.get("vocab_size") or model_in.get("vocab")
    if vs:
        spec["vocab_size"] = int(vs)
    if expected_dtype:
        spec["expected_dtype"] = expected_dtype
    elif raw.get("hf_save_dtype"):
        spec["expected_dtype"] = str(raw["hf_save_dtype"])
    if model_in.get("use_sliding_window") and model_in.get("sliding_window"):
        spec["sliding_window"] = int(model_in["sliding_window"])
    if model_in.get("num_experts_per_tok") or model_in.get("moe_top_k"):
        spec["num_experts_per_tok"] = int(
            model_in.get("num_experts_per_tok") or model_in.get("moe_top_k")
        )
    if expected_stop_tokens:
        spec["expected_stop_tokens"] = list(expected_stop_tokens)
    return spec


def _normalize_python_obj(obj: Any) -> Any:
    """Convert live Python dataclasses, enums, JMP policies, and mappings to plain dicts/scalars."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    # Check JMP Policy before dataclass because `jmp.Policy` is itself a frozen dataclass.
    if hasattr(obj, "param_dtype") and hasattr(obj, "compute_dtype"):
        return f"p={_dtype_token(obj.param_dtype)},c={_dtype_token(obj.compute_dtype)}"
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        out: dict[str, Any] = {}
        cls_name = type(obj).__name__.lower()
        for f in dataclasses.fields(obj):
            val = getattr(obj, f.name)
            out[f.name] = _normalize_python_obj(val)
        if "type" not in out:
            for key in ("qwen3", "qwen2", "qwen", "deepseek", "mixtral", "gemma", "llama", "gpt2", "grug"):
                if key in cls_name:
                    out["type"] = key
                    break
        return out
    if isinstance(obj, Mapping):
        return {str(k): _normalize_python_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_python_obj(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return str(obj)


def from_python_config(cfg: Any) -> dict[str, Any]:
    """Convert a live Marin, Levanter, or Grug Python config object into a plain dict."""
    norm = _normalize_python_obj(cfg)
    if not isinstance(norm, dict):
        raise TypeError(f"Expected a dataclass or mapping config; got {type(cfg).__name__}")
    # If caller passed a bare model config (e.g., LlamaConfig / QwenConfig), wrap under `model`.
    if "model" not in norm and any(k in norm for k in ("hidden_dim", "hidden_size", "num_layers", "num_hidden_layers")):
        return {"model": norm}
    return norm


def from_levanter_config(cfg: Any) -> dict[str, Any]:
    """Translate a live Python Levanter `TrainLmConfig` or `LmConfig` directly to `preflight.py` format."""
    return levanter_to_preflight_config(from_python_config(cfg))


def from_grug_config(cfg: Any) -> dict[str, Any]:
    """Translate a live Python Grug config dataclass directly to `preflight.py` format."""
    return levanter_to_preflight_config(from_python_config(cfg))


def _resolve_hemax_bin(hemax_binary: str | Path | None = None) -> Path:
    if hemax_binary is not None:
        p = Path(hemax_binary)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Configured hemax binary not found: {p}")
    env_bin = os.environ.get("HEMAX_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"HEMAX_BIN not found: {p}")
    parents = Path(__file__).resolve().parents
    if len(parents) > 2:
        repo_bin = parents[2] / "hemax"
        if repo_bin.is_file():
            return repo_bin
    found = shutil.which("hemax")
    if found is not None:
        return Path(found).resolve()
    raise FileNotFoundError("hemax binary not found; build `./hemax` or install via scripts/install_hemax.sh")


def verify_remote_hf_export_headers(
    remote_dir: str,
    *,
    spec: dict[str, Any] | None = None,
    marin_upload: bool = False,
    hemax_binary: str | Path | None = None,
    fs: Any | None = None,
) -> dict[str, Any]:
    """Audit a remote `gs://`, `s3://`, or local HF export by downloading only metadata + safetensors JSON headers.

    Avoids copying multi-GB weight payloads: for every `.safetensors` shard, only the
    8-byte header length and JSON header prefix are fetched via range reads, then verified
    locally with `hemax export-check --headers-only`.
    """
    if fs is None:
        try:
            import fsspec  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("verify_remote_hf_export_headers requires fsspec when no custom fs is provided") from exc
        fs, base_path = fsspec.core.url_to_fs(remote_dir)
    else:
        base_path = remote_dir.rstrip("/")

    base_path = str(base_path).rstrip("/")
    bytes_downloaded = 0

    def _join(name: str) -> str:
        return f"{base_path}/{name}"

    def _copy_small(name: str, dst_dir: Path) -> bool:
        nonlocal bytes_downloaded
        src = _join(name)
        if not fs.exists(src):
            return False
        with fs.open(src, "rb") as fh:
            data = fh.read()
        bytes_downloaded += len(data)
        (dst_dir / name).write_bytes(data)
        return True

    def _copy_safetensors_header(name: str, dst_dir: Path) -> bool:
        nonlocal bytes_downloaded
        src = _join(name)
        if not fs.exists(src):
            return False
        with fs.open(src, "rb") as fh:
            prefix = fh.read(8)
            bytes_downloaded += len(prefix)
            if len(prefix) < 8:
                (dst_dir / name).write_bytes(prefix)
                return True
            hdr_len = struct.unpack("<Q", prefix)[0]
            if hdr_len > 67_108_864:
                (dst_dir / name).write_bytes(prefix)
                return True
            hdr = fh.read(hdr_len)
            bytes_downloaded += len(hdr)
            (dst_dir / name).write_bytes(prefix + hdr)
        return True

    binary = _resolve_hemax_bin(hemax_binary)
    with tempfile.TemporaryDirectory(prefix="hemax_remote_hdr_") as td:
        tmp = Path(td)
        meta_files = [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "generation_config.json",
            "model.safetensors.index.json",
        ]
        if marin_upload or (spec and spec.get("marin_upload")):
            meta_files.extend(["LICENSE", "README.md"])
        for mf in meta_files:
            _copy_small(mf, tmp)

        idx_file = tmp / "model.safetensors.index.json"
        if idx_file.is_file():
            try:
                idx = json.loads(idx_file.read_text())
                wmap = idx.get("weight_map", {}) if isinstance(idx, dict) else {}
                shards = sorted({str(v) for v in wmap.values() if isinstance(v, str)})
                for sname in shards:
                    if "/" in sname or "\\" in sname or not sname.endswith(".safetensors"):
                        continue
                    _copy_safetensors_header(sname, tmp)
            except json.JSONDecodeError:
                pass
        else:
            _copy_safetensors_header("model.safetensors", tmp)

        cmd = [str(binary), "export-check", str(tmp), "--headers-only"]
        if spec is not None:
            cmd.extend(["--spec", json.dumps(spec, separators=(",", ":"))])
        if marin_upload:
            cmd.append("--marin-upload")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        stdout = proc.stdout.strip()
        if not stdout:
            raise RuntimeError(f"hemax export-check exited {proc.returncode}: {proc.stderr.strip()}")
        report = json.loads(stdout)
        report["remote_dir"] = remote_dir
        report["bytes_downloaded"] = bytes_downloaded
        return report


def package_grug_nvfp4_capture(
    *,
    projections: list[dict[str, Any]],
    optimizer_probe_config: dict[str, Any],
    optimizer_initial_state: dict[str, Any],
    optimizer_steps: list[dict[str, Any]],
    repeat_spread: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Serialize live Grug NVFP4/MXFP8 arrays into `replay_nvfp4.py`'s JSON capture packet."""

    def _to_list(val: Any) -> Any:
        if isinstance(val, np.ndarray):
            return val.tolist()
        if isinstance(val, dict):
            return {k: _to_list(v) for k, v in val.items()}
        if isinstance(val, (list, tuple)):
            return [_to_list(v) for v in val]
        if isinstance(val, (np.floating, np.integer)):
            return val.item()
        return val

    return {
        "repeat_spread": dict(repeat_spread or {}),
        "projections": [_to_list(p) for p in projections],
        "optimizer": {
            "probe_config": dict(optimizer_probe_config),
            "initial_state": _to_list(optimizer_initial_state),
            "steps": [_to_list(s) for s in optimizer_steps],
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", help="Path to a Marin/Levanter YAML/JSON config, or remote HF dir with --remote-export-check")
    ap.add_argument("--export-spec", action="store_true", help="Emit `hemax export-check --spec` JSON")
    ap.add_argument("--marin-upload", action="store_true", help="Enable Marin HF upload card/license checks in export spec")
    ap.add_argument("--run-preflight", action="store_true", help="Run integrations/levanter/preflight.py on the translated config")
    ap.add_argument("--remote-export-check", action="store_true", help="Run header-only export-check over a remote gs:// or s3:// HF directory")
    ap.add_argument("--hemax-binary", default=None, help="Optional path to native hemax binary")
    ap.add_argument("--pjrt-dir", default=None, help="PJRT plugin directory for --run-preflight")
    args = ap.parse_args(argv)

    if args.remote_export_check:
        report = verify_remote_hf_export_headers(
            args.config,
            marin_upload=args.marin_upload,
            hemax_binary=args.hemax_binary,
        )
        print(json.dumps(report, indent=2))
        return 0 if report.get("passed") else 1

    raw = load_config_file(args.config)
    if args.export_spec:
        print(json.dumps(levanter_to_export_spec(raw, marin_upload=args.marin_upload), indent=2))
        return 0

    translated = levanter_to_preflight_config(raw)
    if args.run_preflight:
        from preflight import DEFAULT_PJRT, run_preflight

        pdir = Path(args.pjrt_dir) if args.pjrt_dir else DEFAULT_PJRT
        report = run_preflight(translated, pjrt_dir=pdir)
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    print(json.dumps(translated, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
