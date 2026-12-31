"""Inputs for one expert in the optional Belay comparisons."""

import json
import subprocess

import numpy as np

from artifact import BINARY


def request(x, w, dy, *, seed, unit=False):
    """Use [out, in] weights and separate, reproducible draws per operand."""
    rows, width = x.shape
    hidden = w.shape[0]
    if w.shape != (hidden, width) or dy.shape != (rows, hidden):
        raise ValueError("inconsistent projection dimensions")
    rng = np.random.default_rng(seed)
    outer = 1.0 if unit else 1 / 256

    def words(size):
        return rng.integers(0, 65536, size=size, dtype=np.uint16).tolist()

    return dict(
        rows=rows,
        width=width,
        hidden=hidden,
        x=x.astype(np.float32).ravel().tolist(),
        w=w.astype(np.float32).ravel().tolist(),
        dy=dy.astype(np.float32).ravel().tolist(),
        x_outer=[outer] * rows,
        w_outer=[outer] * hidden,
        x_draw=words(x.size),
        w_draw=words(w.size),
        dy_dx_draw=words(dy.size),
        dy_dw_draw=words(dy.size),
        unit=unit,
    )


def reference(req):
    """Run the standalone scalar Blood implementation."""
    return json.loads(
        subprocess.check_output(
            [BINARY, "probe", "nvfp4-reference"],
            input=json.dumps(req, allow_nan=False).encode(),
            stderr=subprocess.PIPE,
        )
    )
