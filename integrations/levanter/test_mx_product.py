"""Numerical checks of MXFP8 projections and both operand pullbacks."""

import unittest

import numpy as np

from host import DTYPES, jit
from test_mxfp8 import quantize


def _rounded(x, axis):
    """Round along a contraction axis, padding only the final block of 32."""
    n = x.shape[axis]
    padding = [(0, 0)] * x.ndim
    padding[axis] = (0, -n % 32)
    values, scales = quantize(np.pad(x.astype(np.float32), padding), axis)
    decoded = values.astype(np.float32) * np.repeat(scales.astype(np.float32), 32, axis)
    return decoded.take(np.arange(n), axis=axis)


def _expected(x, weight, bank, cot):
    # The two backward products each quantize along their own reduction axis.
    # For the shared weight, quantize per example before flattening the batch.
    xr = _rounded(x, -1)
    yr = _rounded(cot, -1)
    xc = _rounded(x, -2).swapaxes(-1, -2)
    yc = _rounded(cot, -2)

    def product(a, b):
        return (a @ b).astype(x.dtype)

    return dict(
        output=product(xr, _rounded(weight, -2)) + product(xr, _rounded(bank, -2)),
        dx=product(yr, _rounded(weight.T, -2))
        + product(yr, _rounded(bank.swapaxes(-1, -2), -2)),
        dw=product(
            xc.transpose(1, 0, 2).reshape(weight.shape[0], -1),
            yc.reshape(-1, weight.shape[1]),
        ),
        dbank=product(xc, yc),
    )


class ProductTests(unittest.TestCase):
    def test_mixed_experts_and_shared_projection(self):
        for name in ("mx-linear", "mx-linear-bf16"):
            fn = jit(name, strict=True)
            for seed in (19, 41):
                with self.subTest(program=name, seed=seed):
                    rng = np.random.default_rng(seed)
                    data = {
                        port.name: rng.integers(-63, 64, size=port.shape).astype(
                            DTYPES[port.dtype]
                        )
                        for port in fn.inputs
                    }
                    if seed == 19:
                        data["x"][:, :32, :32] = 0
                    else:
                        # A small entry survives rounding along just one axis.
                        # Reusing the forward encoding for dw erases it.
                        x = data["x"]
                        x.fill(0)
                        x[:, 0, 0] = 1
                        x[:, 0, 1] = x[:, 1, 0] = 2**-19
                    actual = fn(data)
                    for key, ref in _expected(**data).items():
                        np.testing.assert_array_equal(actual[key], ref, err_msg=key)
