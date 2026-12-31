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
from check_variants import check
from windows import BoundedMask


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
