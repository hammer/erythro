"""Tests for the Marin/Levanter config adapter, remote export check, and JAX audits (#29, #33)."""

from dataclasses import dataclass
import enum
import io
import json
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import jax
import jax.ad_checkpoint
import jax.numpy as jnp
import numpy as np

from artifact import BINARY
from jax_audits import (
    audit_jax_pytree_slots,
    capture_step_for_hemax,
    check_jax_moe_remat_routes,
    verify_belay_step_and_schedule,
)
from marin_adapter import (
    _parse_simple_yaml,
    from_grug_config,
    from_levanter_config,
    levanter_to_export_spec,
    levanter_to_preflight_config,
    load_config_file,
    package_grug_nvfp4_capture,
    verify_remote_hf_export_headers,
)
from preflight import normalize_launch_config
from replay_nvfp4 import replay_capture_packet

SAMPLE_LEVANTER_YAML = """
data:
  tokenizer: meta-llama/Meta-Llama-3-8B
  components:
    main:
      source:
        train_urls:
        - gs://example/train-0.jsonl.gz
        - gs://example/train-1.jsonl.gz
model:
  type: llama
  hidden_dim: 768
  intermediate_dim: 2048
  num_heads: 12
  num_kv_heads: 4
  num_layers: 12
  max_seq_len: 1024
  gradient_checkpointing: true
  use_qk_norm: true
train_seq_len: 1024
trainer:
  tracker:
  - type: wandb
    project: marin
  mp: p=f32,c=bfloat16
  train_batch_size: 256
  num_train_steps: 20000
  seed: 17
optimizer:
  type: adam
  learning_rate: 1E-3
  weight_decay: 0.1
  warmup: 0.01
  min_lr_ratio: 0.1
"""


class MarinAdapterTests(unittest.TestCase):
    def test_simple_yaml_and_levanter_to_preflight_clean(self):
        parsed = _parse_simple_yaml(SAMPLE_LEVANTER_YAML)
        self.assertEqual(parsed["model"]["hidden_dim"], 768)
        self.assertEqual(parsed["trainer"]["tracker"][0]["type"], "wandb")
        self.assertEqual(len(parsed["data"]["components"]["main"]["source"]["train_urls"]), 2)

        preflight_cfg = levanter_to_preflight_config(parsed)
        norm, errors, meta = normalize_launch_config(preflight_cfg)
        self.assertEqual(errors, [])
        self.assertEqual(preflight_cfg["model"]["width"], 768)
        self.assertTrue(preflight_cfg["remat_layers"])
        self.assertEqual(preflight_cfg["optimizer"]["warmup"], 200)
        self.assertEqual(norm["training"]["compute"], "bf16")
        self.assertTrue(norm["training"]["scan_layers"])
        self.assertTrue(norm["training"]["model"]["variants"]["qk_norm"])

    def test_adapter_preserves_bf16_param_and_muon_decay_traps_for_preflight(self):
        bf16_params_yaml = SAMPLE_LEVANTER_YAML.replace("mp: p=f32,c=bfloat16", "mp: p=bfloat16,c=bfloat16")
        cfg = levanter_to_preflight_config(_parse_simple_yaml(bf16_params_yaml))
        _, errors, _ = normalize_launch_config(cfg)
        self.assertTrue(any("FP32" in e for e in errors), errors)

        muon_bad = SAMPLE_LEVANTER_YAML.replace("type: adam", "type: muonh")
        cfg_muon = levanter_to_preflight_config(_parse_simple_yaml(muon_bad))
        _, errors_muon, _ = normalize_launch_config(cfg_muon)
        self.assertTrue(any("weight_decay" in e for e in errors_muon), errors_muon)

    def test_levanter_to_export_spec_and_marin_upload_cli(self):
        raw = _parse_simple_yaml(SAMPLE_LEVANTER_YAML)
        spec = levanter_to_export_spec(
            raw,
            marin_upload=True,
            expected_dtype="bfloat16",
            vocab_size=128256,
            expected_stop_tokens=["<|eot_id|>"],
        )
        self.assertEqual(spec["model_type"], "llama")
        self.assertEqual(spec["architectures"], ["LlamaForCausalLM"])
        self.assertEqual(spec["max_position_embeddings"], 1024)
        self.assertEqual(spec["rope_theta"], 500000.0)
        self.assertTrue(spec["marin_upload"])

        # Also check Qwen sliding-window + DeepSeek MoE specs
        qwen_spec = levanter_to_export_spec(
            {"model": {"type": "qwen3", "max_seq_len": 4096, "use_sliding_window": True, "sliding_window": 1024}}
        )
        self.assertEqual(qwen_spec["model_type"], "qwen3")
        self.assertEqual(qwen_spec["sliding_window"], 1024)
        self.assertEqual(qwen_spec["rope_theta"], 1_000_000.0)

        # Verify load_config_file works on disk YAML/JSON
        with tempfile.TemporaryDirectory() as td:
            ypath = Path(td) / "train.yaml"
            ypath.write_text(SAMPLE_LEVANTER_YAML)
            loaded = load_config_file(ypath)
            self.assertEqual(loaded["model"]["num_layers"], 12)

            # Smoke test `hemax export-check --marin-upload` CLI flag on missing-card failure
            if BINARY.is_file():
                p = subprocess.run(
                    [str(BINARY), "export-check", td, "--marin-upload"],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("missing LICENSE", p.stderr)

    def test_package_grug_nvfp4_capture_serializes_arrays_to_json(self):
        pkt = package_grug_nvfp4_capture(
            projections=[{"name": "routed", "x": np.ones((2, 4), dtype=np.float32)}],
            optimizer_probe_config={"experts": 2, "width": 4, "hidden": 4},
            optimizer_initial_state={"step": np.int32(0), "w": np.zeros((2, 4), dtype=np.float32)},
            optimizer_steps=[{"lr": np.float32(0.0)}],
        )
        encoded = json.dumps(pkt)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["projections"][0]["x"], [[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
        self.assertEqual(decoded["optimizer"]["initial_state"]["step"], 0)

    def test_from_levanter_and_grug_python_dataclasses(self):
        class OptKind(enum.Enum):
            MUONH = "muonh"

        @dataclass(frozen=True)
        class FakeJmpPolicy:
            param_dtype: object
            compute_dtype: object

        @dataclass
        class Qwen3ModelConfig:
            hidden_dim: int = 1024
            intermediate_dim: int = 2816
            num_heads: int = 8
            num_kv_heads: int = 2
            num_layers: int = 16
            max_seq_len: int = 4096
            use_qk_norm: bool = True
            use_sliding_window: bool = True
            sliding_window: int = 512

        @dataclass
        class TrainerConfig:
            mp: FakeJmpPolicy
            train_batch_size: int = 128
            num_train_steps: int = 5000
            seed: int = 42

        @dataclass
        class OptimizerConfig:
            type: OptKind
            learning_rate: float = 3e-3
            weight_decay: float = 0.0
            max_grad_norm: float = 0.0
            warmup: float = 0.02

        @dataclass
        class TrainLmConfig:
            model: Qwen3ModelConfig
            trainer: TrainerConfig
            optimizer: OptimizerConfig

        clean_obj = TrainLmConfig(
            model=Qwen3ModelConfig(),
            trainer=TrainerConfig(mp=FakeJmpPolicy("float32", "bfloat16")),
            optimizer=OptimizerConfig(type=OptKind.MUONH),
        )
        translated = from_levanter_config(clean_obj)
        norm, errors, _ = normalize_launch_config(translated)
        self.assertEqual(errors, [])
        self.assertEqual(translated["model"]["width"], 1024)
        self.assertEqual(translated["model"]["sliding_window"], 512)
        self.assertEqual(translated["optimizer"]["warmup"], 100)
        self.assertEqual(norm["training"]["compute"], "bf16")

        # Bare model dataclass via from_grug_config
        @dataclass
        class GrugModelConfig:
            hidden_dim: int = 512
            intermediate_dim: int = 1024
            num_heads: int = 8
            num_kv_heads: int = 4
            num_layers: int = 6
            num_experts: int = 16
            num_experts_per_tok: int = 2

        grug_translated = from_grug_config(GrugModelConfig())
        self.assertEqual(grug_translated["model"]["moe_experts"], 16)
        self.assertEqual(grug_translated["model"]["moe_top_k"], 2)

        # BF16 stored parameter JMP policy must be preserved so preflight fails closed
        bad_obj = TrainLmConfig(
            model=Qwen3ModelConfig(),
            trainer=TrainerConfig(mp=FakeJmpPolicy("bfloat16", "bfloat16")),
            optimizer=OptimizerConfig(type=OptKind.MUONH),
        )
        _, bad_errors, _ = normalize_launch_config(from_levanter_config(bad_obj))
        self.assertTrue(any("FP32" in e for e in bad_errors), bad_errors)

    def test_verify_remote_hf_export_headers_downloads_only_headers(self):
        if not BINARY.is_file():
            self.skipTest("native hemax binary not built")

        def _make_shard(header_obj: dict, payload_bytes: int) -> bytes:
            hdr = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
            return struct.pack("<Q", len(hdr)) + hdr + (b"\x00" * payload_bytes)

        class FakeRemoteFs:
            def __init__(self, files: dict[str, bytes]):
                self.files = files

            def exists(self, path: str) -> bool:
                return path in self.files

            def open(self, path: str, mode: str = "rb"):
                return io.BytesIO(self.files[path])

        vocab = 16
        hidden = 8
        emb_bytes = vocab * hidden * 2  # BF16
        # Pad each shard with 2 MiB of zeros after the declared tensor to verify range-read skipping.
        shard0 = _make_shard(
            {
                "model.embed_tokens.weight": {
                    "dtype": "BF16",
                    "shape": [vocab, hidden],
                    "data_offsets": [0, emb_bytes],
                },
            },
            payload_bytes=2 * 1024 * 1024,
        )
        shard1_clean = _make_shard(
            {
                "lm_head.weight": {
                    "dtype": "BF16",
                    "shape": [vocab, hidden],
                    "data_offsets": [0, emb_bytes],
                },
                "model.layers.0.mlp.gate.e_score_correction_bias": {
                    "dtype": "F32",
                    "shape": [4],
                    "data_offsets": [emb_bytes, emb_bytes + 16],
                },
            },
            payload_bytes=2 * 1024 * 1024,
        )
        base = "gs://fake-marin-bucket/exports/run-01"
        tmpl = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
        files = {
            f"{base}/config.json": json.dumps(
                {
                    "model_type": "qwen2",
                    "architectures": ["Qwen2ForCausalLM"],
                    "vocab_size": vocab,
                    "hidden_size": hidden,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 2,
                    "torch_dtype": "bfloat16",
                    "max_position_embeddings": 4096,
                    "rope_theta": 1000000.0,
                    "tie_word_embeddings": False,
                }
            ).encode(),
            f"{base}/tokenizer.json": json.dumps(
                {
                    "model": {"vocab": {"<|im_start|>": 0, "<|im_end|>": 1, "hi": 2}},
                    "added_tokens": [
                        {"id": 0, "content": "<|im_start|>"},
                        {"id": 1, "content": "<|im_end|>"},
                    ],
                }
            ).encode(),
            f"{base}/tokenizer_config.json": json.dumps({"chat_template": tmpl}).encode(),
            f"{base}/chat_template.jinja": tmpl.encode(),
            f"{base}/generation_config.json": json.dumps({"eos_token_id": [1]}).encode(),
            f"{base}/model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                        "lm_head.weight": "model-00002-of-00002.safetensors",
                        "model.layers.0.mlp.gate.e_score_correction_bias": "model-00002-of-00002.safetensors",
                    }
                }
            ).encode(),
            f"{base}/model-00001-of-00002.safetensors": shard0,
            f"{base}/model-00002-of-00002.safetensors": shard1_clean,
        }

        report = verify_remote_hf_export_headers(base, fs=FakeRemoteFs(files), hemax_binary=BINARY)
        self.assertTrue(report["passed"], report)
        # Total fake shard size is > 4 MiB; header-only check must transfer only a couple KB.
        self.assertLess(report["bytes_downloaded"], 8192)

        # Flip MoE router bias to BF16 -> must fail closed
        bad_files = dict(files)
        bad_files[f"{base}/model-00002-of-00002.safetensors"] = _make_shard(
            {
                "lm_head.weight": {
                    "dtype": "BF16",
                    "shape": [vocab, hidden],
                    "data_offsets": [0, emb_bytes],
                },
                "model.layers.0.mlp.gate.e_score_correction_bias": {
                    "dtype": "BF16",
                    "shape": [4],
                    "data_offsets": [emb_bytes, emb_bytes + 8],
                },
            },
            payload_bytes=2 * 1024 * 1024,
        )
        bad_report = verify_remote_hf_export_headers(base, fs=FakeRemoteFs(bad_files), hemax_binary=BINARY)
        self.assertFalse(bad_report["passed"])
        self.assertTrue(any("e_score_correction_bias" in e for e in bad_report["errors"]), bad_report["errors"])

        # Mismatched chat_template.jinja -> must fail closed
        bad_tmpl_files = dict(files)
        bad_tmpl_files[f"{base}/chat_template.jinja"] = b"{{ messages }}"
        bad_tmpl_report = verify_remote_hf_export_headers(base, fs=FakeRemoteFs(bad_tmpl_files), hemax_binary=BINARY)
        self.assertFalse(bad_tmpl_report["passed"])
        self.assertTrue(any("chat_template.jinja" in e for e in bad_tmpl_report["errors"]), bad_tmpl_report["errors"])

    def test_audit_jax_pytree_slots_eval_shape_catches_marin_bugs(self):
        # Huge logical 4D stacked expert bank (~128B elements) runs instantaneously via jax.eval_shape!
        def init_clean():
            return {
                "embed_tokens": jnp.zeros((131072, 4096), dtype=jnp.float32),
                "layers": {
                    "attn_gated_norm": jnp.ones((64, 4096), dtype=jnp.float32),
                    "mlp": {
                        "router": jnp.zeros((64, 4096, 128), dtype=jnp.float32),
                        "e_score_correction_bias": jnp.zeros((64, 128), dtype=jnp.float32),
                        "experts_w_gate": jnp.zeros((64, 128, 4096, 2048), dtype=jnp.float32),
                        "experts_w_down": jnp.zeros((64, 128, 2048, 4096), dtype=jnp.float32),
                    },
                    "output_gate": jnp.zeros((64, 4096), dtype=jnp.float32),
                },
                "lm_head": jnp.zeros((131072, 4096), dtype=jnp.float32),
            }

        def good_partition(path: str, shape: tuple[int, ...], _dtype: str) -> str:
            p = path.lower()
            if any(k in p for k in ("embed", "lm_head", "norm", "router", "bias", "_gate")):
                if "experts_w_gate" not in p:
                    return "adamh"
            return "muonh" if len(shape) >= 2 else "adamh"

        clean = audit_jax_pytree_slots(init_clean, optimizer_partition_fn=good_partition)
        self.assertTrue(clean["passed"], clean["errors"])
        self.assertGreater(clean["total_params"], 100_000_000_000)

        # Bug 1: BF16 stored parameter (marin#11687)
        def init_bf16():
            tree = init_clean()
            tree["layers"]["mlp"]["experts_w_down"] = jnp.zeros((64, 128, 2048, 4096), dtype=jnp.bfloat16)
            return tree

        r_bf16 = audit_jax_pytree_slots(init_bf16, optimizer_partition_fn=good_partition)
        self.assertFalse(r_bf16["passed"])
        self.assertTrue(any("bfloat16" in e for e in r_bf16["errors"]), r_bf16["errors"])

        # Bug 2: 4D stacked expert bank routed to Adam (marin#11535 / #12526)
        def bad_2d_only_partition(path: str, shape: tuple[int, ...], _dtype: str) -> str:
            if any(k in path.lower() for k in ("embed", "lm_head", "norm", "router", "bias", "output_gate")):
                return "adamh"
            return "muonh" if len(shape) == 2 else "adamh"

        r_4d = audit_jax_pytree_slots(init_clean, optimizer_partition_fn=bad_2d_only_partition)
        self.assertFalse(r_4d["passed"])
        self.assertTrue(any("stacked 4D expert bank" in e for e in r_4d["errors"]), r_4d["errors"])

        # Bug 3: 2D stacked attn_gated_norm routed to MuonH (marin#5639 / #9451)
        def bad_norm_partition(path: str, shape: tuple[int, ...], _dtype: str) -> str:
            if any(k in path.lower() for k in ("embed", "lm_head", "router", "bias", "output_gate")):
                return "adamh"
            return "muonh" if len(shape) >= 2 else "adamh"

        r_norm = audit_jax_pytree_slots(init_clean, optimizer_partition_fn=bad_norm_partition)
        self.assertFalse(r_norm["passed"])
        self.assertTrue(any("attn_gated_norm" in e for e in r_norm["errors"]), r_norm["errors"])

    def test_check_jax_moe_remat_routes_catches_route_flip_on_near_ties(self):
        # Construct near-tie router logits across 4 experts so any backward route recomputation flips top-1.
        params = {
            "router": jnp.array(
                [
                    [1.0, 0.9999, -1.0, -1.0],
                    [0.0, 0.0, 1.0, 0.9999],
                ],
                dtype=jnp.float32,
            ),
            "experts": jnp.array(
                [
                    [[1.5, 0.2], [-0.3, 1.1]],
                    [[-1.2, 0.8], [0.9, -0.7]],
                    [[0.4, -1.4], [1.3, 0.5]],
                    [[-0.6, 1.7], [-1.1, 0.3]],
                ],
                dtype=jnp.float32,
            ),
        }
        x = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)

        def moe_block_clean(p, inp, use_remat: bool):
            def body(p_, inp_):
                logits = inp_ @ p_["router"]
                idx = jnp.argmax(logits, axis=-1)
                idx = jax.ad_checkpoint.checkpoint_name(idx, "selected_experts")
                weights = jax.nn.softmax(logits, axis=-1)
                sel_w = jnp.take_along_axis(weights, idx[:, None], axis=-1)
                exp_mats = p_["experts"][idx]
                y = jnp.einsum("bi,bij->bj", inp_, exp_mats) * sel_w
                return jnp.sum(y * y)

            if use_remat:
                pol = jax.checkpoint_policies.save_only_these_names("selected_experts")
                return jax.checkpoint(body, policy=pol)(p, inp)
            return body(p, inp)

        clean_res = check_jax_moe_remat_routes(moe_block_clean, params, x)
        self.assertTrue(clean_res["passed"], clean_res)
        self.assertAlmostEqual(clean_res["dx_max_abs"], 0.0, places=6)

        # Buggy remat: backward recomputes router with a tiny tie-breaking perturbation (bf16 cast / non-determinism)
        @jax.custom_vjp
        def buggy_remat_moe(router, experts, inp):
            logits = inp @ router
            idx = jnp.argmax(logits, axis=-1)
            weights = jax.nn.softmax(logits, axis=-1)
            sel_w = jnp.take_along_axis(weights, idx[:, None], axis=-1)
            y = jnp.einsum("bi,bij->bj", inp, experts[idx]) * sel_w
            return jnp.sum(y * y)

        def _fwd(router, experts, inp):
            return buggy_remat_moe(router, experts, inp), (router, experts, inp)

        def _bwd(res, g):
            router, experts, inp = res
            # Simulate unsaved route recomputation flipping near-tie logits on backward pass
            pert = jnp.array([[0.0, 2e-4, 0.0, 0.0], [0.0, 0.0, 0.0, 2e-4]], dtype=jnp.float32)

            def _recomputed(r_, e_, x_):
                logits = x_ @ r_
                idx = jnp.argmax(logits + pert, axis=-1)
                weights = jax.nn.softmax(logits, axis=-1)
                sel_w = jnp.take_along_axis(weights, idx[:, None], axis=-1)
                y = jnp.einsum("bi,bij->bj", x_, e_[idx]) * sel_w
                return jnp.sum(y * y)

            gr, ge, gx = jax.grad(_recomputed, argnums=(0, 1, 2))(router, experts, inp)
            return (gr * g, ge * g, gx * g)

        buggy_remat_moe.defvjp(_fwd, _bwd)

        def moe_block_buggy(p, inp, use_remat: bool):
            if use_remat:
                return buggy_remat_moe(p["router"], p["experts"], inp)
            return moe_block_clean(p, inp, False)

        buggy_res = check_jax_moe_remat_routes(moe_block_buggy, params, x)
        self.assertFalse(buggy_res["passed"])
        self.assertIn(buggy_res["worst_param"], ("experts", "router"))
        self.assertTrue(any("experts" in e for e in buggy_res["errors"]), buggy_res["errors"])

    def test_capture_step_for_hemax_and_belay_schedule_verification(self):
        rec = capture_step_for_hemax(
            step=1,
            x=np.ones((2, 4), dtype=np.float32),
            w=np.ones((3, 4), dtype=np.float32),
            dy=np.ones((2, 3), dtype=np.float32),
            x_draw=np.zeros((2, 4), dtype=np.uint16),
            w_draw=np.zeros((3, 4), dtype=np.uint16),
            dy_dx_draw=np.zeros((2, 3), dtype=np.uint16),
            dy_dw_draw=np.zeros((2, 3), dtype=np.uint16),
            observed={"y": np.zeros((2, 3), dtype=np.float32)},
        )
        self.assertEqual(rec["request"]["rows"], 2)
        self.assertEqual(rec["request"]["width"], 4)
        self.assertEqual(rec["request"]["hidden"], 3)

        # Build clean Belay step-0/1/2 schedule + GatedNorm + attn_output_gate + causal SConv
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 5, 4)).astype(np.float64)
        w = rng.uniform(0.5, 1.5, size=(4,))
        g = rng.standard_normal((2, 5, 4))
        sig_g = 1.0 / (1.0 + np.exp(-g))
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        gn_out = (x / rms) * w * sig_g
        ag_out = x * sig_g
        kern = rng.standard_normal((3, 4))
        padded = np.pad(x, ((0, 0), (2, 0), (0, 0)), mode="constant")
        sc_out = sum(padded[:, j : j + 5, :] * kern[j][None, None, :] for j in range(3))

        # Warmup=2, peak=1e-3, total=10 -> step 0: 0.0, step 1: 5e-4, step 2: 1e-3
        schedule = {
            "peak_lr": 1e-3,
            "warmup_steps": 2,
            "total_steps": 10,
            "min_lr_ratio": 0.1,
            "observed_lrs": [0.0, 5e-4, 1e-3],
        }
        belay_ops = {
            "gated_norm": {"x": x, "weight": w, "gate": g, "eps": 1e-6, "observed": gn_out},
            "attn_output_gate": {"attn_out": x, "gate": g, "observed": ag_out},
            "sconv": {"x": x, "kernel": kern, "observed": sc_out},
        }
        clean = verify_belay_step_and_schedule(schedule=schedule, belay_ops=belay_ops)
        self.assertTrue(clean["passed"], clean)

        # Replay packet hook passes clean schedule + belay_ops
        pkt_res = replay_capture_packet({"projections": [], "schedule": schedule, "belay_ops": belay_ops})
        self.assertTrue(pkt_res["passed"], pkt_res)

        # Corrupt step-2 LR and leak future token in SConv -> both caught
        bad_sched = dict(schedule, observed_lrs=[0.0, 5e-4, 5e-4])
        bad_sc = sc_out.copy()
        bad_sc[:, 0, :] += x[:, 1, :] * 0.5
        bad_ops = dict(belay_ops, sconv={"x": x, "kernel": kern, "observed": bad_sc})
        bad_res = replay_capture_packet({"projections": [], "schedule": bad_sched, "belay_ops": bad_ops})
        self.assertFalse(bad_res["passed"])
        errs = bad_res["first_failure"]["errors"]
        self.assertTrue(any("step 2" in e for e in errs), errs)
        self.assertTrue(any("SConv" in e for e in errs), errs)


if __name__ == "__main__":
    unittest.main()
