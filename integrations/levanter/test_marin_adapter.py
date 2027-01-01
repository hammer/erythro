"""Tests for the Marin/Levanter config adapter, export-spec generator, and Grug capture packager (#29)."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from artifact import BINARY
from marin_adapter import (
    _parse_simple_yaml,
    levanter_to_export_spec,
    levanter_to_preflight_config,
    load_config_file,
    package_grug_nvfp4_capture,
)
from preflight import normalize_launch_config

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


if __name__ == "__main__":
    unittest.main()
