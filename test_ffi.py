"""Compile CPU handlers against the installed jaxlib. Requires C++17."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from host import jit, register_ffi_target


class ForeignCallTests(unittest.TestCase):
    def test_masked_gate_and_parameter_pullback(self):
        with tempfile.TemporaryDirectory() as root:
            library = Path(root) / "libgate.so"
            subprocess.run(
                [
                    *shlex.split(os.environ.get("CXX", "c++")),
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-isystem",
                    jax.ffi.include_dir(),
                    str(Path(__file__).with_name("ffi_gate.cc")),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            for target in ("erythro_gate", "erythro_norm2"):
                register_ffi_target(library, target)
                register_ffi_target(library, f"{target}_vjp")

        def reference(x, weight, mask):
            z = jnp.where(mask[:, None] == 2, 0.75 * jax.nn.relu(x) ** 2 * weight, 0)
            y = x + 0.5 * z**2
            return jnp.sum(y**2), y

        rng = np.random.default_rng(42)
        functions = [jit("ffi"), jit("ffi-remat")]
        for rows in ([2, 2, 1, 3, 2, 0, 2], [0] * 7, [2] * 7):
            mask = np.asarray(rows, dtype=np.int32)
            x = rng.standard_normal((7, 5), dtype=np.float32)
            cot = rng.standard_normal((), dtype=np.float32)
            weight = rng.standard_normal(5, dtype=np.float32)
            loss, backward, y = jax.vjp(reference, x, weight, mask, has_aux=True)
            dx, dw, _ = backward(cot)
            for fn in functions:
                actual = fn(dict(x=x, weight=weight, mask=mask, cot=cot))
                for key, target in dict(output=y, loss=loss, dx=dx, dweight=dw).items():
                    np.testing.assert_allclose(
                        actual[key], target, atol=1e-6, rtol=1e-6, err_msg=key
                    )
