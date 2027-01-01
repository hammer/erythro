"""Unit and fault-injection tests for preflight.py, sft_rl_audit.py, and audit.py (#22, #2)."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

import numpy as np

from audit import localize_bf16_divergence
from preflight import (
    DEFAULT_PJRT,
    gate_checkpoint_continuity,
    gate_mesh_and_ep,
    gate_numerics_and_finiteness,
    gate_plan_and_slots,
    normalize_launch_config,
    run_preflight,
)
from sft_rl_audit import audit_rl_step, audit_sft_batches


class PreflightTests(unittest.TestCase):
    def test_normalize_rejects_marin_config_traps(self):
        # marin#8831: unknown/unread fields
        _, errs, _ = normalize_launch_config({"bogus_knob": 1})
        self.assertTrue(any("unknown/unread" in e for e in errs), errs)

        # marin#11687: BF16 stored master parameters
        _, errs, _ = normalize_launch_config(
            {"params_dtype": "bfloat16", "master_param_mode": "device", "model": {"batch": 8}}
        )
        self.assertTrue(any("non-FP32 master parameters" in e for e in errs), errs)

        # marin#7783: inert non-zero weight_decay with Hyperball/MuonH
        _, errs, _ = normalize_launch_config(
            {"optimizer": {"type": "muonh", "weight_decay": 0.1}, "model": {"batch": 8}}
        )
        self.assertTrue(any("weight_decay" in e for e in errs), errs)

        # marin#4697: batch not divisible by microbatches * data_axis
        _, errs, _ = normalize_launch_config(
            {"model": {"batch": 10}, "microbatches": 2, "mesh": {"data": 4}}
        )
        self.assertTrue(any("not divisible" in e for e in errs), errs)

        # marin#12475: unsafe save_moe remat policy recomputing selected_experts
        _, errs, _ = normalize_launch_config({"remat_policy": "save_moe_without_routes"})
        self.assertTrue(any("save_moe" in e for e in errs), errs)

    def test_plan_and_slots_checks_4d_scanned_moe_hyperball(self):
        marin_cfg = {
            "compute": "bf16",
            "scan_layers": True,
            "mesh": {"data": 8, "expert": 4},
            "fsdp": True,
            "model": {
                "batch": 128,
                "seq_len": 4096,
                "vocab_size": 128256,
                "hidden_dim": 2048,
                "intermediate_dim": 1408,
                "num_layers": 24,
                "num_heads": 16,
                "num_kv_heads": 4,
                "n_routed_experts": 64,
                "num_experts_per_tok": 6,
                "moe_shared_hidden": 1408,
            },
            "optimizer": {"type": "muonh", "lr": 1e-3, "weight_decay": 0.0},
        }
        proxy, errs, meta = normalize_launch_config(marin_cfg)
        self.assertEqual(errs, [])
        g1 = gate_plan_and_slots(proxy, meta)
        self.assertTrue(g1["passed"], g1)
        self.assertGreater(g1["muon_leaves"], 0)
        self.assertGreater(g1["adam_leaves"], 0)

    def test_preflight_end_to_end_and_fault_injections(self):
        if not (DEFAULT_PJRT / "pjrt_cpu.so").is_file():
            self.skipTest("CPU PJRT plugin not installed at .pjrt/pjrt_cpu.so")
        cfg = {
            "compute": "bf16",
            "mesh": {"data": 4, "expert": 2},
            "fsdp": True,
            "microbatches": 2,
            "model": {
                "batch": 64,
                "seq_len": 1024,
                "vocab_size": 16384,
                "hidden_dim": 512,
                "intermediate_dim": 512,
                "num_layers": 6,
                "num_heads": 8,
                "num_kv_heads": 4,
                "n_routed_experts": 8,
                "num_experts_per_tok": 2,
                "moe_shared_hidden": 512,
                "sliding_window": 4,
                "global_every": 2,
            },
            "optimizer": {"type": "muonh", "lr": 1e-3, "weight_decay": 0.0},
        }
        import tempfile
        with tempfile.TemporaryDirectory() as cache_dir:
            os.chmod(cache_dir, 0o700)
            prev_cache = os.environ.get("HEMAX_PJRT_CACHE_DIR")
            os.environ["HEMAX_PJRT_CACHE_DIR"] = cache_dir
            try:
                rep = run_preflight(cfg, pjrt_dir=DEFAULT_PJRT)
                self.assertTrue(rep["passed"], rep)
                self.assertLess(rep["elapsed_s"], 60.0)

                proxy, errs, _ = normalize_launch_config(cfg)
                self.assertEqual(errs, [])

                # Injected regressions for open Marin bugs from #22:
                g_lr0 = gate_numerics_and_finiteness(proxy, DEFAULT_PJRT, inject_lr0_drift=True)
                self.assertFalse(g_lr0["passed"])
                self.assertTrue(any("marin#12951" in e for e in g_lr0["errors"]))

                g_zero = gate_numerics_and_finiteness(proxy, DEFAULT_PJRT, inject_zero_weight_nan=True)
                self.assertFalse(g_zero["passed"])
                self.assertTrue(any("marin#12952" in e for e in g_zero["errors"]))

                g_skip = gate_numerics_and_finiteness(proxy, DEFAULT_PJRT, inject_skip_bad_nan=True)
                self.assertFalse(g_skip["passed"])
                self.assertTrue(any("marin#13008" in e for e in g_skip["errors"]))

                g_seg = gate_numerics_and_finiteness(proxy, DEFAULT_PJRT, inject_segment_leak=True)
                self.assertFalse(g_seg["passed"])
                self.assertTrue(any("marin#9029" in e for e in g_seg["errors"]))

                g_drop = gate_mesh_and_ep(proxy, DEFAULT_PJRT, inject_dropped_assignments=True)
                self.assertFalse(g_drop["passed"])
                self.assertTrue(any("marin#10697" in e for e in g_drop["errors"]))

                g_ckpt = gate_checkpoint_continuity(proxy, DEFAULT_PJRT, inject_nonfinite_ckpt=True)
                self.assertFalse(g_ckpt["passed"])
                self.assertTrue(any("marin#9051" in e for e in g_ckpt["errors"]))
            finally:
                if prev_cache is None:
                    os.environ.pop("HEMAX_PJRT_CACHE_DIR", None)
                else:
                    os.environ["HEMAX_PJRT_CACHE_DIR"] = prev_cache


class SftAndRlAuditTests(unittest.TestCase):
    def test_sft_auditor_clean_and_all_fault_classes(self):
        tok_json = {
            "added_tokens": [
                {"id": 0, "content": "<|begin_of_text|>", "special": True},
                {"id": 2, "content": "<|eot_id|>", "special": True},
                {"id": 3, "content": "<think>", "special": True},
            ],
            "model": {"vocab": {"hello": 4, "world": 5}},
        }
        clean_batch = {
            # Two packed docs: doc 0 (positions 0..3) and doc 1 (positions 4..7).
            # Assistant tokens predicted at positions 1, 2 (doc 0) and 5, 6 (doc 1).
            # Cross-doc position 3 has mask=0; post-EOT position 4 is new segment.
            "tokens": [[0, 4, 5, 2, 0, 5, 4, 2]],
            "loss_mask": [[0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0]],
            "segment_ids": [[0, 0, 0, 0, 1, 1, 1, 1]],
            "turn_ids": [[0, 0, 0, 0, 1, 1, 1, 1]],
        }
        ok = audit_sft_batches(
            [clean_batch],
            tokenizer_json=tok_json,
            bos_id=0,
            eot_ids=[2],
            special_tokens=["<think>", "<|eot_id|>"],
            expected_train_turns=2,
        )
        self.assertTrue(ok["passed"], ok)

        # marin#7237: all-zero assistant mask
        zero_mask = dict(clean_batch, loss_mask=[[0.0] * 8])
        r = audit_sft_batches([zero_mask])
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#7237" in e for e in r["errors"]))

        # marin#3896: split special token
        r = audit_sft_batches([clean_batch], tokenizer_json=tok_json, special_tokens=["<unregistered_think>"])
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#3896" in e for e in r["errors"]))

        # marin#9067: duplicate BOS
        dup_bos = dict(clean_batch, tokens=[[0, 0, 5, 2, 0, 5, 4, 2]])
        r = audit_sft_batches([dup_bos], bos_id=0)
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#9067" in e for e in r["errors"]))

        # marin#11845: duplicate EOT inside tool history
        dup_eot = dict(clean_batch, tokens=[[0, 4, 2, 2, 0, 5, 4, 2]])
        r = audit_sft_batches([dup_eot], eot_ids=[2])
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#11845" in e for e in r["errors"]))

        # logbooks#49: supervised post-EOT newline within same turn/document
        post_eot = {
            "tokens": [[0, 4, 2, 5, 0, 5, 4, 2]],
            "loss_mask": [[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]],
            "segment_ids": [[0, 0, 0, 0, 1, 1, 1, 1]],
            "turn_ids": [[0, 0, 0, 0, 1, 1, 1, 1]],
        }
        r = audit_sft_batches([post_eot], eot_ids=[2])
        self.assertFalse(r["passed"])
        self.assertTrue(any("logbooks#49" in e for e in r["errors"]))

        # marin#12784: cross-document supervised boundary
        cross_doc = dict(clean_batch, loss_mask=[[0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]])
        r = audit_sft_batches([cross_doc])
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#12784" in e for e in r["errors"]))

        # marin#12929: ignored train_turns
        r = audit_sft_batches([clean_batch], expected_train_turns=3)
        self.assertFalse(r["passed"])
        self.assertTrue(any("marin#12929" in e for e in r["errors"]))

    def test_rl_harness_clean_and_all_fault_classes(self):
        clean = audit_rl_step()
        self.assertTrue(clean["passed"], clean)

        faults = [
            ("truncate_stepwise_to_last", "marin#12953"),
            ("include_masked_in_baseline", "marin#10710"),
            ("asymmetric_timeout_mask", "marin#13681"),
            ("disable_tis", "marin#7786"),
            ("mutate_frozen_router_bias", "marin#7786"),
            ("inject_sentinel_route", "marin#6655"),
            ("stale_restore_step", "marin#1829"),
        ]
        for flag, tag in faults:
            rep = audit_rl_step(**{flag: True})
            self.assertFalse(rep["passed"], flag)
            self.assertTrue(any(tag in e for e in rep["errors"]), (flag, rep["errors"]))


class Bf16DivergenceLocalizerTests(unittest.TestCase):
    def test_localize_bf16_divergence_attributes_excess_precision_and_leaf(self):
        init = {
            "model.embed_tokens.weight": np.ones((4, 4), dtype=np.float32),
            "model.layers.0.self_attn.q_proj.weight": np.ones((4, 4), dtype=np.float32),
            "lm_head.weight": np.ones((4, 4), dtype=np.float32),
        }
        batches = [{"step_id": i} for i in range(4)]

        def make_step(bump_embed_at_2: bool):
            def fn(state, batch):
                nxt = {k: v - np.float32(0.01) for k, v in state.items()}
                gn = 0.1
                if bump_embed_at_2 and batch["step_id"] == 2:
                    nxt["model.embed_tokens.weight"] = nxt["model.embed_tokens.weight"] - np.float32(0.25)
                    gn = 0.92
                return dict(state=nxt, loss=1.0, grad_norm=gn)

            return fn

        rep = localize_bf16_divergence(
            make_step(True),   # default A (diverges under excess precision at step 2)
            make_step(False),  # default B
            make_step(False),  # strict A (matches strict B!)
            make_step(False),  # strict B
            init,
            batches,
            trigger_rel_update=0.2,
        )
        self.assertIsNotNone(rep["outlier"])
        out = rep["outlier"]
        self.assertEqual(out["step"], 2)
        self.assertTrue(out["excess_precision_driven"])
        self.assertEqual(out["first_diverging_leaf"]["name"], "model.embed_tokens.weight")
        self.assertEqual(out["first_diverging_leaf"]["component"], "embedding")


if __name__ == "__main__":
    unittest.main()
