"""Check that cheap diagnostics describe the model that will actually run."""

import json
import subprocess
import sys
import unittest

from query import ROOT, graph, symbol


class QueryTests(unittest.TestCase):
    def test_parameter_count_follows_blood_architecture(self):
        base = graph({})
        changes = dict(model=dict(variants=dict(layer_scale=True)))
        edited = graph(changes)
        self.assertNotEqual(edited["graph_id"], base["graph_id"])
        self.assertEqual(
            edited["parameters"] - base["parameters"],
            2 * base["model"]["width"] * base["model"]["layers"],
        )
        self.assertEqual(
            edited["parameters"], graph(changes | dict(scan_layers=True))["parameters"]
        )

    def test_expert_footprint_counts_each_layer_once(self):
        edits = dict(moe_experts=4, moe_top_k=2, moe_shared_hidden=8)
        recipe = dict(model=dict(variants=edits, hidden=8))
        flat = graph(recipe)["moe"]
        self.assertEqual(flat, graph(recipe | dict(scan_layers=True))["moe"])
        self.assertEqual(flat["active_ffn_width"], 24)
        # Two routed layers, four experts, three SwiGLU projections of 16 by 8.
        self.assertEqual(flat["bank_parameters"], 2 * 4 * 3 * 16 * 8)
        edits["moe_dense_layers"] = 1
        mixed = graph(recipe)["moe"]
        self.assertEqual(mixed["routed_layers"], 1)
        self.assertEqual(mixed["selected_bank_parameters_per_token"], 2 * 3 * 16 * 8)

    def test_report_invalid_graph_before_any_device_run(self):
        process = subprocess.run(
            [
                sys.executable,
                "tools/query.py",
                "--config",
                '{"model":{"variants":{"layr_scale":true}}}',
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("model.variants.layer_scale", json.loads(process.stderr)["error"])
        with self.assertRaisesRegex(ValueError, "kv_heads"):
            graph(dict(model=dict(kv_heads=3)))

    def test_call_sites_follow_the_resolved_method_not_the_function_header(self):
        result = symbol("Tensor.along", 16)
        calls = next(
            entry
            for entry in result["callers"]
            if entry["name"] == "hemax.Tensor.softmax"
        )
        self.assertEqual(len(calls["sites"]), 2)
        for site in calls["sites"]:
            path, line, column = site.split(":")
            text = (ROOT / path).read_text().splitlines()[int(line) - 1]
            self.assertTrue(text[int(column) - 1 :].startswith("along("))
            self.assertNotEqual(f"{path}:{line}", calls["definition"])

    def test_documented_functions_report_all_repeated_call_sites(self):
        result = symbol("train_seed", 10)
        calls = next(
            entry
            for entry in result["callers"]
            if entry["name"] == "hemax_train.compare"
        )
        self.assertEqual(len(set(calls["sites"])), 4)
