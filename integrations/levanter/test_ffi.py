"""Exercise CPU or CUDA handlers for a Blood gate and its pullback."""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from artifact import ROOT
from host import Runtime, jit, register_ffi_target


def check_gate(library: Path, runtime: Runtime):
    """Compare both Blood programs against an independent JAX VJP."""
    platform = {"cpu": "cpu", "gpu": "CUDA"}[runtime.backend]
    for target in ("hemax_gate", "hemax_norm2"):
        register_ffi_target(library, target, platform=platform)
        register_ffi_target(library, f"{target}_vjp", platform=platform)

    def reference(x, weight, mask):
        z = jnp.where(mask[:, None] == 2, 0.75 * jax.nn.relu(x) ** 2 * weight, 0)
        y = x + 0.5 * z**2
        return jnp.sum(y**2), y

    rng = np.random.default_rng(42)
    functions = [jit(name, runtime=runtime) for name in ("ffi", "ffi-remat")]
    errors = {}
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
                value = np.asarray(actual[key])
                target = np.asarray(target)
                errors[key] = max(
                    errors.get(key, 0.0), float(np.max(abs(value - target)))
                )
                np.testing.assert_allclose(
                    value, target, atol=1e-6, rtol=1e-6, equal_nan=False, err_msg=key
                )
    return errors


class ForeignCallTests(unittest.TestCase):
    def test_masked_gate_and_parameter_pullback(self):
        prebuilt = os.environ.get("HEMAX_FFI_GATE_LIB")
        if prebuilt and Path(prebuilt).is_file():
            check_gate(Path(prebuilt), Runtime())
            return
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
                    str(ROOT / "examples/ffi/ffi_gate.cc"),
                    "-o",
                    str(library),
                ],
                check=True,
            )
            check_gate(library, Runtime())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the CUDA gate and pullbacks")
    parser.add_argument("--cuda-library", type=Path, required=True)
    library = parser.parse_args().cuda_library
    runtime = Runtime("gpu")
    errors = check_gate(library, runtime)
    print(json.dumps(dict(device=runtime.devices(1)[0].device_kind, max_abs=errors)))
