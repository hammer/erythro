"""Compare band creation and packed attention pullbacks against pinned Grug."""

import jax
import jax.numpy as jnp
import numpy as np
from experiments.grug.fast_track.model import InklingRelPos
from levanter.grug.attention import AttentionMask, reference_attention
from levanter.grug.attention._inkling_relpos import dense_rel_bias
from levanter.grug.sharding import compact_grug_mesh

from host import jit


def reference(x, r_proj, proj, q, k, v, segments, cot, band_cot):
    mask = AttentionMask.causal().with_segment_ids(segments)

    def project(x, r_proj, proj):
        return InklingRelPos(r_proj, proj, proj.shape[0])(x)

    def forward(x, r_proj, proj, q, k, v):
        band = project(x, r_proj, proj)
        y = reference_attention(q, k, v, mask, logits_dtype=jnp.float32, rel_bias=band)
        return y, band

    y, backward, band = jax.vjp(forward, x, r_proj, proj, q, k, v, has_aux=True)
    dx, dr_proj, dproj, dq, dk, dv = backward(cot)
    _, band_backward = jax.vjp(project, x, r_proj, proj)
    band_cot = jax.sharding.reshard(band_cot, jax.typeof(band).sharding)
    band_dx, band_dr_proj, band_dproj = band_backward(band_cot)
    bias = dense_rel_bias(band, q.shape[1], k.shape[1])
    return dict(
        band=band,
        bias=bias,
        band_dx=band_dx,
        band_dr_proj=band_dr_proj,
        band_dproj=band_dproj,
        y=y,
        dx=dx,
        dr_proj=dr_proj,
        dproj=dproj,
        dq=dq,
        dk=dk,
        dv=dv,
    )


def check(program, dtype):
    step = jit(program, strict=True)
    oracle = jax.jit(reference, compiler_options={"xla_allow_excess_precision": False})
    rng = np.random.default_rng(31)
    rows = np.arange(384)
    segments = np.stack(
        [
            np.zeros_like(rows),
            np.searchsorted([1, 44, 127, 129, 260, 383], rows, side="right"),
        ]
    ).astype(np.int32)
    feed = {}
    for port in step.inputs:
        if port.name == "segments":
            feed[port.name] = segments
        elif port.name in ("r_proj", "proj"):
            feed[port.name] = rng.normal(0, port.shape[0] ** -0.5, port.shape).astype(
                np.float32
            )
        else:
            feed[port.name] = rng.normal(size=port.shape).astype(dtype)
    actual = jax.device_get(step(feed))
    # Match the standalone Blood executable on one CPU. Grug still requires
    # explicit names for the batch and model axes of its band.
    grug = compact_grug_mesh(replica_axis_size=1)
    mesh = jax.sharding.Mesh(
        grug.devices.flat[:1].reshape((1,) * len(grug.axis_names)),
        grug.axis_names,
        axis_types=grug.axis_types,
    )
    with jax.set_mesh(mesh):
        layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
        expected = jax.device_get(oracle(**jax.device_put(feed, layout)))
    # The projection itself emits zeros outside the distance band. Attention
    # masks the separate causal and document boundaries after adding the bias.
    distance = rows[:, None] - rows[None, :]
    outside = (distance < 0) | (distance >= feed["proj"].shape[1])
    np.testing.assert_array_equal(actual["bias"][:, :, outside], 0)
    for name, target in expected.items():
        if actual[name].shape != target.shape or actual[name].dtype != target.dtype:
            raise AssertionError(f"unexpected shape or dtype for {name}")
        y = actual[name].astype(np.float32)
        target = target.astype(np.float32)
        err = np.linalg.norm(y - target) / np.linalg.norm(target)
        print(program, name, "relative L2", float(err), flush=True)
        if not err < (1e-5 if dtype == jnp.float32 else 0.001):
            raise AssertionError((name, err))


if __name__ == "__main__":
    check("inkling", jnp.float32)
    check("inkling-bf16", jnp.bfloat16)
