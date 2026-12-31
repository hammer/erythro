"""Check packed NVFP4 and MXFP8 products with cuBLASLt on Blackwell.

Run python integrations/levanter/native_fp4.py with NumPy and PyTorch 2.9.1
built for CUDA 12.8 or newer. Add --hemax ./hemax to replay the Blood
reference's forward and backward packets.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np


def _blocked(scales):
    """Lay out 128-row by 4-block scale tiles for cuBLASLt."""
    rows, blocks = scales.shape
    padded = np.pad(scales, ((0, -rows % 128), (0, -blocks % 4)))
    tiles = padded.reshape(padded.shape[0] // 128, 4, 32, -1, 4)
    return tiles.transpose(0, 3, 2, 1, 4).flatten()


def scaled_mm(fmt, a, b, scale_a, scale_b):
    """Return A @ B.T as a CPU float32 array using the native CUDA product.

    Supply uint8 matrices with the contraction dimension last. For 'nvfp4'
    pack even E2M1 elements into the low nibble, odd into the high nibble.
    Each row has one E4M3 scale byte per 16 elements. For 'mxfp8' supply
    E4M3 bytes with one E8M0 scale byte per 32 elements. Pass logical scales
    in row order. Apply any tensor-wide multipliers outside this product.
    """
    import torch

    if fmt == "nvfp4":
        dtype, scale_dtype = torch.float4_e2m1fn_x2, torch.float8_e4m3fn
        bytes_per_block = 8
    elif fmt == "mxfp8":
        dtype, scale_dtype = torch.float8_e4m3fn, torch.float8_e8m0fnu
        bytes_per_block = 32
    else:
        raise ValueError(f"unknown format {fmt}")

    for array in (a, b, scale_a, scale_b):
        if array.ndim != 2 or array.dtype != np.uint8 or not array.size:
            raise ValueError("expected nonempty uint8 matrices")
    if a.shape[1] != b.shape[1] or a.shape[1] % bytes_per_block:
        raise ValueError("A and B need the same number of complete blocks")
    blocks = a.shape[1] // bytes_per_block
    if scale_a.shape != (len(a), blocks) or scale_b.shape != (len(b), blocks):
        raise ValueError("expected one scale per block per row")

    def cuda(array, kind):
        return torch.from_numpy(np.ascontiguousarray(array)).cuda().view(kind)

    result = torch._scaled_mm(
        cuda(a, dtype),
        cuda(b, dtype).t(),
        cuda(_blocked(scale_a), scale_dtype),
        cuda(_blocked(scale_b), scale_dtype),
        out_dtype=torch.float32,
        use_fast_accum=False,
    )
    return result.cpu().numpy()


def _packet(packet, shape, block, *, columns=False):
    # Blood keeps the codes in their original order even when the scales
    # group columns. Orient both arrays along the current reduction axis.
    codes = np.asarray(packet["codes"], np.uint8).reshape(shape)
    if columns:
        codes = codes.T
    rows, width = codes.shape
    scales = np.asarray(packet["scales"], np.uint8).reshape(
        rows, (width + block - 1) // block
    )
    # Use whole tiles on device. Padding is outside the logical packet and
    # consumes no draws, including for an expert with no tokens.
    m = 128 * max(1, (rows + 127) // 128)
    k = 128 * max(1, (width + 127) // 128)
    payload = np.zeros((m, k), np.uint8)
    payload[:rows, :width] = codes
    factors = np.full((m, k // block), 56 if block == 16 else 127, np.uint8)
    factors[:rows, : scales.shape[1]] = scales
    if block == 16:
        if np.any(codes > 15):
            raise ValueError("expected one E2M1 code per element")
        payload = payload[:, ::2] | (payload[:, 1::2] << 4)
    return payload, factors


def replay_projection(request, result):
    """Replay the three products from Blood's nvfp4-reference JSON packets.

    Return float32 matrices in the logical shapes of Y, dX and dW. The weight
    bank stores W and dW as [hidden, width]. The reference's decoded arrays
    and expected products are deliberately excluded from the CUDA inputs.
    """
    m, k, n = request["rows"], request["width"], request["hidden"]
    x, sx = _packet(result["x4"], (m, k), 16)
    w, sw = _packet(result["w4"], (n, k), 16)
    y = scaled_mm("nvfp4", x, w, sx, sw)[:m, :n]
    y *= np.asarray(request["x_outer"], np.float32)[:, None]
    y *= np.asarray(request["w_outer"], np.float32)[None, :]

    dy, sd = _packet(result["dy_dx"], (m, n), 32)
    wt, swt = _packet(result["w8"], (n, k), 32, columns=True)
    dx = scaled_mm("mxfp8", dy, wt, sd, swt)[:m, :k]

    dyt, sdt = _packet(result["dy_dw"], (m, n), 32, columns=True)
    xt, sxt = _packet(result["x8"], (m, k), 32, columns=True)
    dw = scaled_mm("mxfp8", dyt, xt, sdt, sxt)[:n, :k]
    return dict(y=y, dx=dx, dw=dw)


def _operand(rng, fmt, varied):
    # Dyadic values keep every partial sum exact, even with different
    # accumulation orders. Include every magnitude, both signs and zeros.
    index = rng.integers(0, 8, (128, 128), dtype=np.uint8)
    sign = rng.integers(0, 2, index.shape, dtype=np.uint8)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)[index]
    values[sign != 0] *= -1
    block = 16 if fmt == "nvfp4" else 32
    exponent = np.zeros((128, 128 // block), np.int16)
    if varied:
        exponent = rng.integers(-1, 2, exponent.shape, dtype=np.int16)
    decoded = np.ldexp(values, exponent.repeat(block, axis=1))
    if fmt == "nvfp4":
        codes = index | (sign << 3)
        payload = codes[:, ::2] | (codes[:, 1::2] << 4)
        scales = (exponent + 7) << 3
    else:
        e4m3 = np.array([0, 48, 56, 60, 64, 68, 72, 76], np.uint8)
        payload = e4m3[index] | (sign << 7)
        scales = exponent + 127
    return payload, scales.astype(np.uint8), decoded


def _projection_cases():
    for name, i, j, weight, rounded in (
        ("diagonal", 0, 0, 1.125, 1.0),
        ("off_diagonal", 1, 2, 1.625, 1.5),
    ):
        x, w, dy = np.zeros((3, 32, 32), np.float32)
        x[0, i], w[j, i], dy[0, j] = 1.125, weight, 1
        y, dx, dw = np.zeros_like([x, w, dy])
        y[0, j], dx[0, i], dw[j, i] = rounded, rounded, 1
        yield name, x, w, dy, dict(y=y, dx=dx, dw=dw)

    rng = np.random.default_rng(19)
    for name, m, k, n in (("partial", 97, 17, 33), ("dense", 128, 128, 128)):
        x = rng.integers(-14, 15, (m, k)) / 8
        w = rng.integers(-14, 15, (n, k)) / 8
        dy = rng.integers(-14, 15, (m, n)) / 8
        yield name, x, w, dy, None


def check_projections(binary):
    """Check exact sparse witnesses and replay seeded non-unit products."""
    rng = np.random.default_rng(37)
    for name, x, w, dy, witness in _projection_cases():
        m, k = x.shape
        n = len(w)
        unit = witness is not None
        request = dict(
            rows=m,
            width=k,
            hidden=n,
            x=x.ravel().tolist(),
            w=w.ravel().tolist(),
            dy=dy.ravel().tolist(),
            x_outer=[1.0 if unit else 0.5] * m,
            w_outer=[1.0 if unit else 0.25] * n,
            x_draw=rng.integers(65536, size=x.size).tolist(),
            w_draw=rng.integers(65536, size=w.size).tolist(),
            dy_dx_draw=rng.integers(65536, size=dy.size).tolist(),
            dy_dw_draw=rng.integers(65536, size=dy.size).tolist(),
            unit=unit,
        )
        result = json.loads(
            subprocess.check_output(
                [binary, "probe", "nvfp4-reference"], input=json.dumps(request), text=True
            )
        )
        actual = replay_projection(request, result)
        errors = {}
        for key, shape in (("y", dy.shape), ("dx", x.shape), ("dw", w.shape)):
            expected = np.asarray(result[key], np.float32).reshape(shape)
            if unit:
                np.testing.assert_array_equal(
                    expected, witness[key], err_msg=f"Blood {name} {key}"
                )
            np.testing.assert_array_equal(
                actual[key], expected, err_msg=f"CUDA {name} {key}"
            )
            errors[key] = float(np.max(np.abs(actual[key] - expected)))
        print(
            json.dumps(dict(case=name, shape_mkn=[m, k, n], max_error=errors)),
            flush=True,
        )


def compare_repeats(binary):
    """Isolate the first difference on identical packets, with FP64 as a third sum."""
    rng = np.random.default_rng(19)
    m, k, n = 97, 17, 33
    x, w, dy = (
        rng.standard_normal(shape, dtype=np.float32)
        for shape in ((m, k), (n, k), (m, n))
    )
    request = dict(
        rows=m,
        width=k,
        hidden=n,
        x=x.ravel().tolist(),
        w=w.ravel().tolist(),
        dy=dy.ravel().tolist(),
        x_outer=[1 / 256] * m,
        w_outer=[1 / 256] * n,
    )
    for key, array in (("x", x), ("w", w), ("dy_dx", dy), ("dy_dw", dy)):
        request[key + "_draw"] = rng.integers(65536, size=array.size).tolist()
    packets = json.loads(
        subprocess.check_output(
            [binary, "probe", "nvfp4-reference"], input=json.dumps(request).encode()
        )
    )
    runs = [replay_projection(request, packets) for _ in range(3)]
    for key in ("y", "dx", "dw"):
        value = runs[0][key]
        for repeat in runs[1:]:
            np.testing.assert_array_equal(
                value.view(np.uint32), repeat[key].view(np.uint32)
            )
        expected = np.asarray(packets[key], np.float32).reshape(value.shape)
        diff = value != expected
        report = dict(
            case="normal",
            product=key,
            repeats=len(runs),
            differences=int(diff.sum()),
            max_error=float(np.abs(value - expected).max()),
        )
        if diff.any():
            i, j = np.argwhere(diff)[0].tolist()
            report.update(
                index=[i, j], cuda=float(value[i, j]), blood=float(expected[i, j])
            )
            if key == "dw":
                # Replay just dY[:, i] and X[:, j] with their original block
                # scales. All other rows in the 128 x 128 tile are zero.
                a, sa = _packet(packets["dy_dw"], (m, n), 32, columns=True)
                b, sb = _packet(packets["x8"], (m, k), 32, columns=True)
                a[np.arange(len(a)) != i] = 0
                b[np.arange(len(b)) != j] = 0
                isolated = scaled_mm("mxfp8", a, b, sa, sb)[i, j]
                np.testing.assert_equal(isolated, value[i, j])
                lhs = np.asarray(packets["dy_dw"]["decoded"], np.float32).reshape(m, n)[
                    :, i
                ]
                rhs = np.asarray(packets["x8"]["decoded"], np.float32).reshape(m, k)[
                    :, j
                ]
                report.update(
                    isolated=float(isolated), fp64=float(lhs.astype(np.float64) @ rhs)
                )
        print(json.dumps(report), flush=True)


def validate_capture(capture):
    """Require each token and top-two slot exactly once in each update."""
    seen = set()
    remaining = {
        (n, step, token, slot)
        for n in (7, 8)
        for step in range(1, 5)
        for token in range(n)
        for slot in range(2)
    }
    for item in capture:
        n, step, expert = item["length"], item["update"], item["expert"]
        label = (n, step, expert)
        if (
            label in seen
            or expert not in range(4)
            or not item["assignments"]
            or len(item["assignments"]) != item["request"]["rows"]
        ):
            raise ValueError(f"inconsistent projection {label}")
        seen.add(label)
        for token, slot in item["assignments"]:
            key = (n, step, token, slot)
            if key not in remaining:
                raise ValueError(f"invalid or repeated assignment {key}")
            remaining.remove(key)
    if remaining:
        raise ValueError(f"missing assignment {min(remaining)}")


def check_capture(binary, path):
    """Replay all live experts from check_muonc on identical inputs and draws."""
    payload = path.read_bytes()
    capture = json.loads(payload)
    validate_capture(capture)
    for item in capture:
        req = item["request"]
        label = (item["length"], item["update"], item["expert"])
        packets = json.loads(
            subprocess.check_output(
                [binary, "probe", "nvfp4-reference"],
                input=json.dumps(req, allow_nan=False).encode(),
            )
        )
        for key, value in replay_projection(req, packets).items():
            expected = np.asarray(packets[key], np.float32).reshape(value.shape)
            np.testing.assert_array_equal(value, expected, err_msg=f"{label} {key}")
    print(
        json.dumps(
            dict(
                projections=len(capture),
                products=3 * len(capture),
                sha256=hashlib.sha256(payload).hexdigest(),
                max_error=0,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hemax", help="Blood executable for projection replay")
    parser.add_argument(
        "--projections", type=Path, help="JSON from check_muonc --export-projections"
    )
    args = parser.parse_args()
    if args.projections and not args.hemax:
        parser.error("--projections requires --hemax")

    import torch

    rng = np.random.default_rng(19)
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                capability=torch.cuda.get_device_capability(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
            )
        ),
        flush=True,
    )
    for fmt in ("nvfp4", "mxfp8"):
        for varied in (False, True):
            a, sa, x = _operand(rng, fmt, varied)
            b, sb, w = _operand(rng, fmt, varied)
            expected = x @ w.T
            actual = scaled_mm(fmt, a, b, sa, sb)
            np.testing.assert_array_equal(actual, expected, err_msg=fmt)
            print(
                json.dumps(
                    dict(
                        format=fmt,
                        scales="varied" if varied else "unit",
                        shape=actual.shape,
                        max_error=float(np.max(np.abs(actual - expected))),
                    )
                ),
                flush=True,
            )
    if args.hemax:
        check_projections(args.hemax)
        compare_repeats(args.hemax)
        if args.projections:
            check_capture(args.hemax, args.projections)


if __name__ == "__main__":
    main()
