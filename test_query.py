"""Check that cheap diagnostics describe the model that will actually run."""

import json
import subprocess
import sys
import unittest

from query import graph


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

    def test_report_invalid_graph_before_any_device_run(self):
        process = subprocess.run(
            [
                sys.executable,
                "query.py",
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
