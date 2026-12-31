"""Independent NumPy expectations for the nvfp4-reference projection packets."""

import ml_dtypes
import numpy as np


_E4_VALUES = (
    np.arange(127, dtype=np.uint8).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
)


def _blocks(matrix, size):
    rows, width = matrix.shape
    count = (width + size - 1) // size
    padded = np.pad(matrix, ((0, 0), (0, size * count - width)))
    return padded.reshape(rows, count, size)


def _packet(values, scales, decoded):
    return {
        "codes": values.view(np.uint8).ravel().tolist(),
        "scales": scales.view(np.uint8).ravel().tolist(),
        "decoded": decoded.ravel().tolist(),
    }


def _nvfp4(matrix, outer, unit):
    blocks = _blocks(matrix, 16)
    outer = np.asarray(outer, np.float32)[:, None]

    def candidate(scale):
        encoded = np.minimum(scale, 448).astype(ml_dtypes.float8_e4m3fn)
        factor = (encoded.astype(np.float32) * outer)[..., None]
        with np.errstate(over="ignore"):
            inverse = np.reciprocal(
                factor, out=np.zeros_like(factor), where=factor != 0
            )
        tiny = np.isinf(inverse)
        normalized = np.where(factor == 0, 0, blocks * np.where(tiny, 0, inverse))
        np.divide(blocks, factor, where=tiny, out=normalized)
        codes = normalized.astype(ml_dtypes.float4_e2m1fn)
        decoded = codes.astype(np.float32) * factor
        # Accumulate in lane order. Pairwise summation can break a scale tie.
        error = np.cumsum(np.square(blocks - decoded), axis=-1)[..., -1]
        return error, encoded, codes, decoded

    if unit:
        _, scales, codes, decoded = candidate(np.ones(blocks.shape[:2], np.float32))
    else:
        peak = np.abs(blocks).max(axis=-1) / outer
        err6, scales6, codes6, values6 = candidate(peak / 6)
        err4, scales4, codes4, values4 = candidate(peak / 4)
        use4 = err4 < err6
        scales = np.where(use4, scales4, scales6)
        codes = np.where(use4[..., None], codes4, codes6)
        decoded = np.where(use4[..., None], values4, values6)

    padded_shape = (matrix.shape[0], blocks.shape[1] * 16)
    codes = codes.reshape(padded_shape)[:, : matrix.shape[1]]
    decoded = decoded.reshape(padded_shape)[:, : matrix.shape[1]]
    return _packet(codes, scales, decoded), decoded


def _mxfp8(matrix, draws, axis, unit):
    # Scales follow the contraction axis. Draws and codes keep storage order.
    groups = _blocks(np.moveaxis(matrix, axis, -1), 32)
    peak = np.abs(groups).max(axis=-1).astype(np.float64)
    if unit:
        scales = np.ones_like(peak, np.float32)
    else:
        exponent = np.ceil(np.log2(np.where(peak == 0, 1, peak / 448)))
        scales = np.exp2(exponent.clip(-126, 127)).astype(np.float32)
    factor = np.moveaxis(scales.repeat(32, axis=-1), -1, axis)[
        : matrix.shape[0], : matrix.shape[1]
    ]
    magnitude = np.minimum(np.abs(matrix) / factor, 448)
    upper = np.searchsorted(_E4_VALUES, magnitude).clip(1, 126)
    low = _E4_VALUES[upper - 1]
    # Count the uint16 draws that choose the upper endpoint of each interval.
    up_count = np.floor((magnitude - low) * 65536 / (_E4_VALUES[upper] - low))
    words = np.asarray(draws, np.uint16).reshape(matrix.shape)
    indices = np.where(words + up_count >= 65536, upper, upper - 1)
    rounded = np.copysign(_E4_VALUES[indices], matrix)
    codes = rounded.astype(ml_dtypes.float8_e4m3fn)
    decoded = rounded * factor
    return _packet(codes, scales.astype(ml_dtypes.float8_e8m0fnu), decoded), decoded


def _product(a, b):
    # Preserve the scalar FP32 order independently of BLAS tiling and FMA.
    out = np.zeros((a.shape[0], b.shape[1]), np.float32)
    for column, row in zip(a.T, b, strict=True):
        out += np.outer(column, row)
    return out.ravel().tolist()


def oracle(req):
    """Compute all six packets and three products for one expert with W[out, in]."""
    rows, width, hidden = req["rows"], req["width"], req["hidden"]
    unit = req.get("unit", False)
    x = np.asarray(req["x"], np.float32).reshape(rows, width)
    w = np.asarray(req["w"], np.float32).reshape(hidden, width)
    dy = np.asarray(req["dy"], np.float32).reshape(rows, hidden)
    result = {}
    result["x4"], x4 = _nvfp4(x, req["x_outer"], unit)
    result["w4"], w4 = _nvfp4(w, req["w_outer"], unit)
    result["x8"], x8 = _mxfp8(x4, req["x_draw"], 0, unit)
    result["w8"], w8 = _mxfp8(w4, req["w_draw"], 0, unit)
    result["dy_dx"], dy_dx = _mxfp8(dy, req["dy_dx_draw"], 1, unit)
    result["dy_dw"], dy_dw = _mxfp8(dy, req["dy_dw_draw"], 0, unit)
    result["y"] = _product(x4, w4.T)
    result["dx"] = _product(dy_dx, w8)
    result["dw"] = _product(dy_dw.T, x8)
    return result


def compare_packets(actual, expected):
    """Check storage exactly before comparing decoded floats and contractions."""
    for name in ("x4", "w4", "x8", "w8", "dy_dx", "dy_dw"):
        for key in ("codes", "scales", "decoded"):
            dtype = np.float32 if key == "decoded" else np.uint8
            a = np.asarray(actual[name][key], dtype)
            b = np.asarray(expected[name][key], dtype)
            np.testing.assert_array_equal(
                a.view(np.uint8), b.view(np.uint8), err_msg=f"{name}.{key}"
            )
    for name in ("y", "dx", "dw"):
        np.testing.assert_array_equal(
            np.asarray(actual[name], np.float32),
            np.asarray(expected[name], np.float32),
            err_msg=name,
        )
