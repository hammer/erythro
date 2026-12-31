"""Check MXFP8 payloads and simulated GEMMs against the pinned Grug recipe."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh
from levanter.grug.mxfp8 import (
    mx_batched,
    mx_dense,
    mx_pack_rows,
    mx_quantize_cols,
    mx_quantize_dequantize,
    mx_quantize_rows,
)

from levanter.grug.mxfp8_pallas import mx_quantize_rows_cols_pallas

from host import DTYPES, Runtime, jit


def tile_reference(x):
    row, row_scale = mx_quantize_rows(x)
    col, col_scale = mx_quantize_cols(x)
    return dict(
        row=row.view(jnp.uint8),
        row_scale=row_scale,
        row_decoded=mx_quantize_dequantize(x, -1),
        packed=mx_pack_rows(x),
        col=col.view(jnp.uint8),
        col_scale=col_scale,
        col_decoded=mx_quantize_dequantize(x, -2),
    )


def check_tiles(runtime):
    fn = jit("mx-tiles", runtime=runtime)
    reference = jax.jit(tile_reference)
    rng = np.random.default_rng(4242)
    for trial in range(4):
        x = rng.standard_normal(fn.inputs[0].shape, dtype=np.float32)
        if trial == 1:
            x.fill(0)
            x[:, ::2, ::2] = -0.0
        elif trial == 2:
            x = x.astype(jnp.bfloat16).astype(np.float32)
            x[..., ::32] *= 8192
        elif trial == 3:
            x[..., 0::32] = 448
            x[..., 32::64] = np.nextafter(np.float32(448), np.float32(500))
            x[0, 0, :32] = np.float32(2**-124)
        actual = jax.device_get(
            fn(dict(x=x, offsets=np.array([0, 0, 64, 86, 278, 300], np.int32)))
        )
        if trial == 2:
            # The fused device quantizer requires a 128-column multiple.
            tile = jnp.asarray(x.reshape(320, 192)[:, :128], dtype=jnp.bfloat16)
            fused = mx_quantize_rows_cols_pallas(
                tile, interpret=runtime.backend == "cpu"
            )
            for side, (values, scales) in zip(("row", "col"), fused, strict=True):
                for key, payload in ((side, values), (f"{side}_scale", scales)):
                    data = actual[key].reshape(payload.shape[0], -1)[
                        :, : payload.shape[1]
                    ]
                    np.testing.assert_array_equal(
                        data.view(np.uint8),
                        np.asarray(payload).view(np.uint8),
                        err_msg=f"Pallas {key}",
                    )
        expected = jax.device_get(reference(x))
        for name, target in expected.items():
            value = actual[name]
            if target.dtype == np.uint8:
                value = value.view(np.uint8)
            np.testing.assert_array_equal(
                value, target, err_msg=f"{name} trial {trial}"
            )
    print(
        json.dumps(
            dict(
                backend=runtime.backend,
                tiles=x.shape,
                trials=4,
                pallas_shape=(320, 128),
                byte_errors=0,
            )
        )
    )


def linear_reference(x, weight, bank, cot):
    def apply(a, w, b):
        return mx_dense(a, w) + mx_batched(a, b)

    y, backward = jax.vjp(apply, x, weight, bank)
    dx, dw, dbank = backward(cot)
    return dict(output=y, dx=dx, dw=dw, dbank=dbank)


def check_linear(runtime, name):
    options = {"xla_allow_excess_precision": False}
    reference = jax.jit(linear_reference, compiler_options=options)
    fn = jit(name, runtime=runtime, strict=True)
    rng = np.random.default_rng(83)
    errors = {}
    for trial in range(4):
        values = {
            port.name: rng.standard_normal(port.shape, dtype=np.float32).astype(
                DTYPES[port.dtype]
            )
            for port in fn.inputs
        }
        values["x"][:, :32, :32] = 0
        actual = jax.device_get(fn(values))
        expected = jax.device_get(reference(**values))
        for key, target in expected.items():
            value = actual[key].astype(np.float32)
            target = target.astype(np.float32)
            np.testing.assert_allclose(
                value,
                target,
                rtol=1e-5,
                atol=1e-5,
                equal_nan=False,
                err_msg=f"{name} {key} trial {trial}",
            )
            errors[key] = max(errors.get(key, 0), float(np.max(abs(value - target))))
    print(
        json.dumps(
            dict(backend=runtime.backend, program=name, max_abs=errors, trials=4)
        )
    )


if __name__ == "__main__":
    runtime = Runtime(jax.default_backend())
    check_tiles(runtime)
    mesh = Mesh(np.array(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
        check_linear(runtime, "mx-linear")
        check_linear(runtime, "mx-linear-bf16")
