"""Check the independent oracle for local attention and the full layer schedule."""

import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug.attention import (
    AttentionMask,
    fa4_cute_segment_bounds,
    reference_attention,
)

import belay
from check_attention import dense
from check_variants import check
from windows import BoundedMask


def check_pullback(ids, window, pinned, bounded):
    rng = np.random.default_rng(83)
    feed = {"segments": ids}
    for key, heads in (("q", 2), ("k", 1), ("v", 1), ("cot", 2)):
        feed[key] = rng.standard_normal((*ids.shape, heads, 4), dtype=np.float32)
    expected = dense(feed, window)

    def outputs(mask):
        def forward(q, k, v):
            return reference_attention(q, k, v, mask, logits_dtype=jnp.float32)

        y, backward = jax.vjp(forward, *(jnp.asarray(feed[k]) for k in ("q", "k", "v")))
        dq, dk, dv = backward(jnp.asarray(feed["cot"]))
        return dict(y=y, dq=dq, dk=dk, dv=dv)

    original = outputs(pinned)
    actual = outputs(bounded)
    for key, target in expected.items():
        error = float(np.max(np.abs(original[key] - target)))
        print("unmodified scanned mask", key, "maximum error", error, flush=True)
        np.testing.assert_allclose(
            actual[key], target, atol=1e-6, rtol=1e-5, err_msg=key
        )


def check_bounds():
    # With zero query and key, each output is a uniform mean of visible positions.
    ids = np.asarray([[0, 0, 0, 0, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]], np.int32)
    batch, length = ids.shape
    q = jnp.zeros((batch, length, 1, 2), jnp.float32)
    v = jnp.broadcast_to(
        jnp.arange(length, dtype=q.dtype)[None, :, None, None], q.shape
    )
    causal = AttentionMask.causal().with_segment_ids(jnp.asarray(ids))

    def output(mask):
        return np.asarray(reference_attention(q, q, v, mask, logits_dtype=jnp.float32))[
            ..., 0, 0
        ]

    for window in (1, 2, 3, length):
        short = causal.with_sliding_window(window)
        bounds = fa4_cute_segment_bounds(
            short, batch_size=batch, seq_len=length, sliding_window=window
        )
        pinned = causal.with_fa4_bounds(*bounds)
        bounded = BoundedMask(
            is_causal=True, segment_ids=causal.segment_ids, fa4_bounds=bounds
        )
        if window == 2:
            check_pullback(ids, window, pinned, bounded)
        expected = np.empty((batch, length))
        for b, row in enumerate(ids):
            for t in range(length):
                positions = range(max(0, t + 1 - window), t + 1)
                expected[b, t] = np.mean([k for k in positions if row[k] == row[t]])
        native_delta = np.max(np.abs(output(pinned) - expected))
        print(
            "window",
            window,
            "unmodified scanned mask maximum error",
            native_delta,
            flush=True,
        )
        np.testing.assert_allclose(output(short), expected, atol=1e-6)
        np.testing.assert_allclose(output(bounded), expected, atol=1e-6)


if __name__ == "__main__":
    check_bounds()
    flags = [
        "--sliding-window",
        "2",
        "--reference-window-bounds",
        "--global-every",
        "3",
        "--local-kv-heads",
        "1",
        "--rope",
        "local-half",
    ]
    with jax.set_mesh(mesh := belay.compact_grug_mesh(replica_axis_size=1)):
        # The third and fifth layers must be global. The latter exercises the forced final layer.
        check(mesh, flags, "fp32", 17, False, layers=5)
        check(mesh, flags, "bf16", 17, False)
