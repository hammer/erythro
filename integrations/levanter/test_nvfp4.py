"""Saved and recomputed NVFP4 operands, independently of the production packer."""

import subprocess
import unittest

import numpy as np

from native_fp4 import validate_capture
from nvfp4_fixture import reference, request
from nvfp4_oracle import compare_packets, oracle


class SavedOperandTests(unittest.TestCase):
    def test_original_operand_gives_wrong_pullback(self):
        for i, j, weight, rounded in ((0, 0, 1.125, 1.0), (1, 2, 1.625, 1.5)):
            with self.subTest(i=i, j=j):
                x, w, dy = np.zeros((3, 32, 32), np.float32)
                x[0, i], w[j, i], dy[0, j] = 1.125, weight, 1
                req = request(x, w, dy, seed=19, unit=True)
                y, dx, dw = np.zeros_like([x, w, dy])
                y[0, j], dx[0, i], dw[j, i] = rounded, rounded, 1
                for recompute in (False, True):
                    actual = reference(dict(req, recompute=recompute))
                    compare_packets(actual, oracle(req))
                    for name, expected in (("y", y), ("dx", dx), ("dw", dw)):
                        np.testing.assert_array_equal(actual[name], expected.ravel())
                self.assertEqual((dy @ w)[0, i], weight)
                self.assertNotEqual((dy @ w)[0, i], dx[0, i])
                self.assertEqual((dy.T @ x)[j, i], 1.125)
                self.assertNotEqual((dy.T @ x)[j, i], dw[j, i])

    def test_independent_halfwords_change_only_their_own_pullback(self):
        x, w = np.ones((2, 1, 1), np.float32)
        dy = np.full_like(x, 1.0625)
        req = request(x, w, dy, seed=37, unit=True)
        req.update(dy_dx_draw=[32767], dy_dw_draw=[32768])
        result = reference(req)
        self.assertEqual((result["dx"], result["dw"]), ([1], [1.125]))
        req.update(dy_dx_draw=[32768])
        other = reference(req)
        self.assertEqual(other["dx"], [1.125])
        for key in ("y", "dw", "dy_dw", "x4", "w4"):
            self.assertEqual(other[key], result[key])

    def test_scaled_packets_survive_recomputation(self):
        rng = np.random.default_rng(19)
        for m, k, n in ((0, 17, 33), (1, 16, 1), (33, 15, 31), (97, 17, 33)):
            with self.subTest(m=m, k=k, n=n):
                x, w, dy = (
                    rng.normal(size=shape) for shape in ((m, k), (n, k), (m, n))
                )
                if m:
                    x[0, 0] = -0.0
                req = request(x, w, dy, seed=19)
                expected = oracle(req)
                for recompute in (False, True):
                    compare_packets(reference(dict(req, recompute=recompute)), expected)

    def test_zero_lane_with_tiny_outer_scale(self):
        x = np.array([[2**-126, 0]], np.float32)
        req = request(x, x, np.ones((1, 1)), seed=19)
        req.update(x_outer=[2**-126], w_outer=[2**-126])
        result = reference(req)
        self.assertEqual(result["x4"]["codes"][1], 0)
        compare_packets(result, oracle(req))

    def test_overflow_is_rejected_before_json_serialization(self):
        x = np.array([[1e20, 0]], np.float32)
        req = request(x, x, np.ones((1, 1)), seed=19)
        req.update(x_outer=[1e20], w_outer=[1e20])
        with self.assertRaises(subprocess.CalledProcessError) as failure:
            reference(req)
        self.assertIn(b"erythro.Usage", failure.exception.stderr)

    def test_subnormal_draw_uses_low_bits(self):
        x = np.ones((1, 1), np.float32)
        req = request(x, x, x * 2**-25, seed=19, unit=True)
        req.update(dy_dx_draw=[65534], dy_dw_draw=[65535])
        result = reference(req)
        self.assertEqual(result["dy_dx"]["codes"], [0])
        self.assertEqual(result["dy_dw"]["codes"], [1])


class CaptureTests(unittest.TestCase):
    def test_omitted_expert_and_repeated_assignment(self):
        capture = [
            dict(
                length=n,
                update=step,
                expert=slot,
                assignments=[[i, slot] for i in range(n)],
                request=dict(rows=n),
            )
            for n in (7, 8)
            for step in range(1, 5)
            for slot in (0, 1)
        ]
        validate_capture(capture)
        with self.assertRaisesRegex(ValueError, "missing assignment"):
            validate_capture(capture[1:])
        capture[0]["assignments"][0] = [1, 0]
        with self.assertRaisesRegex(ValueError, "repeated assignment"):
            validate_capture(capture)
