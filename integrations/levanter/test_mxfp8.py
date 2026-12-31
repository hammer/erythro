"""Check microscaling and physical byte addresses without a GPU or Marin."""

import unittest

import ml_dtypes
import numpy as np

from host import jit


def quantize(x, axis):
    moved = np.moveaxis(x, axis, -1)
    blocks = moved.reshape(*moved.shape[:-1], -1, 32)
    peak = np.max(np.abs(blocks), axis=-1).astype(np.float64)
    # The target holds normalized values up to 448. Evaluate with extra
    # precision to distinguish an exact boundary from the next FP32 value.
    exponent = np.ceil(np.log2(np.where(peak > 0, peak / 448.0, 1.0)))
    scale = np.exp2(np.clip(exponent, -126, 127)).astype(np.float32)
    encoded = (blocks / scale[..., None]).astype(ml_dtypes.float8_e4m3fn)
    return (
        np.moveaxis(encoded.reshape(moved.shape), -1, axis),
        np.moveaxis(scale.astype(ml_dtypes.float8_e8m0fnu), -1, axis),
    )


def atoms(scales):
    groups, rows, columns = scales.shape
    expected = np.zeros(
        (groups, (rows + 127) // 128, (columns + 3) // 4, 32, 4, 4), np.uint8
    )
    for i in range(rows):
        for j in range(columns):
            expected[:, i // 128, j // 4, i % 32, i // 32 % 4, j % 4] = scales[:, i, j]
    return expected


def grouped(scales, offsets):
    rows, width = scales.shape
    tiles = (rows + 127) // 128 + len(offsets) - 2
    padded = np.zeros((1, tiles * 128, width), np.uint8)
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        first = (i + start // 128) * 128
        padded[0, first : first + end - start] = scales[start:end]
    return atoms(padded)


class MicroscalingTests(unittest.TestCase):
    def test_expert_tiles_and_transport(self):
        fn = jit("mx-tiles")
        x = np.random.default_rng(7).standard_normal(
            fn.inputs[0].shape, dtype=np.float32
        )
        x[..., :32] = 0
        x[0, :, 32::32] = 448
        x[1, :, 32::32] = np.nextafter(np.float32(448), np.float32(500))
        x[0, 0, 33:37] = [1.0625, 1.1875, -1.0625, -1.1875]
        row, rows = quantize(x, 2)
        col, cols = quantize(x, 1)
        rb = rows.view(np.uint8)
        cb = cols.view(np.uint8)
        expected = dict(
            row=row.view(np.uint8),
            row_scale=rb,
            col=col.view(np.uint8),
            col_scale=cb,
            packed=np.concatenate((row.view(np.uint8), rb), axis=-1),
            row_blocked=atoms(rb),
            col_blocked=atoms(cb.swapaxes(1, 2)),
        )
        for boundaries in (
            [0, 0, 0, 0, 0, 0],
            [0, 0, 128, 129, 129, 278],
            [0, 1, 3, 31, 127, 320],
            [0, 30, 150, 280, 320, 320],
        ):
            offsets = np.array(boundaries, np.int32)
            actual = fn(dict(x=x, offsets=offsets))
            expected["padded"] = grouped(rb.reshape(-1, rb.shape[-1]), offsets)
            for key, target in expected.items():
                value = np.asarray(actual[key]).view(np.uint8)
                np.testing.assert_array_equal(value, target, err_msg=key)
