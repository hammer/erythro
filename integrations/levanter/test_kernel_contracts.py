"""CPU tests for the kernel boundary contract suite and zero-dK blind-fixture rejection (#6)."""

from __future__ import annotations

import unittest

import numpy as np

from check_kernel_contracts import (
    DEFAULT_PJRT,
    check_ptx_zero_spills,
    dense_attention_oracle,
    run_kernel_contracts,
    verify_attention_outputs,
)


class KernelContractTests(unittest.TestCase):
    def test_zero_dk_blind_fixture_is_explicitly_rejected(self):
        rng = np.random.default_rng(7)
        q = rng.normal(0.0, 0.5, size=(1, 8, 2, 4)).astype(np.float32)
        k = rng.normal(0.0, 0.5, size=(1, 8, 1, 4)).astype(np.float32)
        v = rng.normal(0.0, 0.5, size=(1, 8, 1, 4)).astype(np.float32)
        cot = rng.normal(0.0, 0.5, size=(1, 8, 2, 4)).astype(np.float32)
        segs = np.zeros((1, 8), dtype=np.int32)
        expected = dense_attention_oracle(q, k, v, segs, cot)
        # Clean oracle matches itself.
        verify_attention_outputs(expected, expected, atol=1e-6, rtol=1e-6, label="clean")
        # Broken kernel returning zero dK MUST be rejected loudly!
        broken = dict(expected, dk=np.zeros_like(expected["dk"]))
        with self.assertRaisesRegex(AssertionError, "zero dk"):
            verify_attention_outputs(broken, expected, atol=1e-6, rtol=1e-6, label="zero_dk")

    def test_ptx_emission_and_contracts_on_cpu(self):
        ptx_rep = check_ptx_zero_spills(arch="sm_90")
        self.assertTrue(ptx_rep["passed"])
        self.assertGreater(ptx_rep["ptx_bytes"], 1000)

        if not (DEFAULT_PJRT / "pjrt_cpu.so").is_file():
            self.skipTest("CPU PJRT plugin not installed at .pjrt/pjrt_cpu.so")
        rep = run_kernel_contracts(DEFAULT_PJRT, cuda=False)
        self.assertTrue(rep["passed"], rep)


if __name__ == "__main__":
    unittest.main()
