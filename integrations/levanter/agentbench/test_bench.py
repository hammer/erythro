"""Regression checks for judging edits and accounting for incomplete trials."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from . import bench


class AgentBenchTests(unittest.TestCase):
    def test_heldout_derivatives_match_analytic_attention_projection(self):
        inputs = np.random.default_rng(11).normal(size=(3, *bench.SHAPE))
        x, y, cot = inputs
        _, dx, dy = bench.expected("residual", inputs)
        dot = (x * y).sum(-1, keepdims=True)
        norm = (y * y).sum(-1, keepdims=True) + 1e-4
        t = (cot * y).sum(-1, keepdims=True)
        np.testing.assert_allclose(dx, cot - y * t / norm, atol=1e-8)
        np.testing.assert_allclose(
            dy, -(dot * cot + t * x) / norm + 2 * y * dot * t / norm**2, atol=1e-8
        )

    def test_modified_blood_host_invalidates_workspace(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "candidate"
            bench.prepare(folder, "blood", "blend")
            host = folder / "integrations/levanter/host.py"
            host.write_text(host.read_text() + "\n# modified\n")
            with self.assertRaisesRegex(ValueError, "verification harness"):
                bench.workspace(folder)

    def test_correct_forward_wrong_gradient_then_repair(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "candidate"
            bench.prepare(folder, "jax", "center")
            candidate = folder / "edit.py"
            solution = bench.JAX.replace("x + y", "(x - x.mean(-1, keepdims=True)) * y")
            candidate.write_text(solution.replace("* y", "* jax.lax.stop_gradient(y)"))
            cmd = [sys.executable, bench.__file__, "check", folder]
            rejected = subprocess.run(cmd, text=True, capture_output=True)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("case 0 dy", rejected.stderr)
            candidate.write_text(solution)
            subprocess.run(cmd, check=True, capture_output=True)
            row = bench.trial(folder)
            self.assertEqual(row["failures"], 1)
            self.assertTrue(row["passed"])
            with self.assertRaisesRegex(ValueError, "pair Blood"):
                bench.report([folder])
            candidate.write_text(bench.JAX)
            with self.assertRaisesRegex(ValueError, "changed"):
                bench.trial(folder)

    def test_early_successful_exit_and_missing_submission_are_both_failures(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "candidate"
            bench.prepare(folder, "jax", "center")
            candidate = folder / "edit.py"
            candidate.write_text(
                bench.JAX.replace("return x + y", "raise SystemExit(0)")
            )
            command = [sys.executable, bench.__file__, "check", folder]
            exited = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(exited.returncode, 0)
            self.assertIn("without completing all cases", exited.stderr)
            candidate.unlink()
            missing = subprocess.run(command, text=True, capture_output=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("missing submission", missing.stderr)
            row = bench.trial(folder)
            self.assertFalse(row["passed"])
            self.assertEqual(row["failures"], 2)

    def test_cost_per_pass_charges_failed_trials(self):
        a = dict(
            elapsed=3.0, verification=1.0, failures=2, passed=False, usage=dict(usd=1.5)
        )
        b = dict(
            elapsed=7.0,
            verification=2.0,
            failures=0,
            passed=True,
            usage=dict(usd=0.5, tool_calls=3),
        )
        self.assertIsNone(bench.summary([a])["usd_per_pass"])
        report = bench.summary([a, b])
        self.assertEqual(report["usd_per_pass"], 2)
        self.assertEqual(report["elapsed_per_pass"], 10)
        self.assertIsNone(report["tool_calls"])
