"""Compare Blackwell conversion bytes with ./hemax probe nvfp4-reference.

Run from the workspace root with NumPy, nvcc and an SM100 GPU. The CUDA
kernel receives full words and the scalar reference receives lane draws.
"""

import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def cases():
    """Exercise every halfword in each lane for each sign, with BF16 inputs."""
    rng = np.random.default_rng(19)
    lo, hi = (rng.permutation(65536).astype(np.uint32) for _ in range(2))
    words = lo | (hi << 16)
    # Include the region where a discarded low byte changes rounding to zero.
    fraction = 1 + rng.integers(128, size=(len(words), 4)) / 128
    exponent = rng.integers(-26, 10, size=fraction.shape)
    x = np.ldexp(fraction, exponent).astype(np.float32)
    # E2M1 midpoint ties and E4M3 saturation, subnormals and exact endpoints.
    x[:4] = [
        [0, 0.25, 0.75, 1.25],
        [1.75, 2.5, 3.5, 5],
        [6, 448, 512, 1.0625],
        [2**-26, 2**-25, 2**-10, 2**-9],
    ]
    return np.concatenate((x, -x)), np.tile(words, 2)


def lane_draws(words):
    """Expand a word into low, reversed low, high and reversed high."""
    halves = words.view("<u2")
    reverse = np.zeros_like(halves)
    for bit in range(16):
        reverse |= ((halves >> bit) & 1) << (15 - bit)
    return np.stack((halves, reverse), axis=1).reshape(-1, 4)


def hardware(x, words):
    source = Path(__file__).with_name("native_rounding.cu")
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "convert"
        subprocess.run(
            [
                "nvcc",
                "-O2",
                "-gencode=arch=compute_100a,code=sm_100a",
                source,
                "-o",
                binary,
            ],
            check=True,
        )
        payload = len(words).to_bytes(4, "little") + x.tobytes() + words.tobytes()
        raw = subprocess.check_output([binary], input=payload)
    packed = np.frombuffer(raw, np.uint8, count=2 * len(words))
    e2 = np.stack((packed & 15, packed >> 4), axis=1)
    e4 = np.frombuffer(raw, np.uint8, offset=2 * len(words))
    return e2.reshape(x.shape), e4.reshape(x.shape)


def reference(x, draws):
    # Unit scales isolate conversion. Both dy packets see identical values,
    # one with the actual draws and one with the low eight bits cleared.
    values = x.ravel().tolist()
    request = dict(
        rows=len(x),
        width=4,
        hidden=4,
        unit=True,
        x=values,
        w=[0] * 16,
        dy=values,
        x_outer=[1] * len(x),
        w_outer=[1] * 4,
        x_draw=[0] * x.size,
        w_draw=[0] * 16,
        dy_dx_draw=draws.ravel().tolist(),
        dy_dw_draw=(draws & 0xFF00).ravel().tolist(),
    )
    raw = subprocess.check_output(
        ["./hemax", "probe", "nvfp4-reference"], input=json.dumps(request).encode()
    )
    packets = json.loads(raw)
    return np.stack(
        [
            np.asarray(packets[key]["codes"], np.uint8).reshape(x.shape)
            for key in ("x4", "dy_dx", "dy_dw")
        ]
    )


def main():
    x, words = cases()
    draws = lane_draws(words)
    e2, e4 = hardware(x, words)
    # Bound the projection request size and peak host memory.
    chunks = [
        reference(x[i : i + 8192], draws[i : i + 8192]) for i in range(0, len(x), 8192)
    ]
    expected2, expected4, truncated4 = np.concatenate(chunks, axis=1)
    failures = []
    for name, actual, expected in (
        ("E2M1 RN", e2, expected2),
        ("E4M3 SR", e4, expected4),
        ("E4M3 SR high-byte control", e4, truncated4),
    ):
        mismatch = actual != expected
        print(
            f"{name} differences {mismatch.sum()}/{x.size} by lane {mismatch.sum(axis=0)}"
        )
        if expected is truncated4:
            if not mismatch.any():
                failures.append("High-byte control failed to distinguish the draws")
        elif mismatch.any():
            i, j = np.argwhere(mismatch)[0]
            failures.append(
                f"{name} x={x[i, j]} word={words[i]:#010x} lane={j} "
                f"draw={draws[i, j]} CUDA={actual[i, j]} Blood={expected[i, j]}"
            )
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
