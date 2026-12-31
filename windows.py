"""Expose Grug's scanned FA4 bounds to the reference attention path on request."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import jmp
from experiments.grug.fast_track.model import CausalSelfAttention
from levanter.grug.attention import AttentionMask


class BoundedMask(AttentionMask):
    """Apply the per-token lower bound selected by the layer scan."""

    def materialize_mask(self, q_len, k_len):
        lower, _valid = self.fa4_bounds
        keep = jnp.arange(k_len) >= lower[..., None]
        return super().materialize_mask(q_len, k_len) & keep


class BoundedAttention(CausalSelfAttention):
    def __call__(self, x, mask, **kwargs):
        bounded = BoundedMask(
            is_causal=mask.is_causal,
            segment_ids=mask.segment_ids,
            fa4_bounds=mask.fa4_bounds,
        )
        return super().__call__(x, bounded, **kwargs)


class WindowPolicy(jmp.Policy):
    """Substitute the reference mask only on Grug's transient compute copy."""

    def cast_to_compute(self, model):
        compute = super().cast_to_compute(model)
        attn = compute.stacked_blocks.stacked.attn
        attrs = {f.name: getattr(attn, f.name) for f in dataclasses.fields(attn)}
        return eqx.tree_at(
            lambda m: m.stacked_blocks.stacked.attn, compute, BoundedAttention(**attrs)
        )


def add_arguments(parser):
    parser.add_argument(
        "--sliding-window",
        type=int,
        help="local context length including the current token",
    )
    parser.add_argument(
        "--global-every",
        type=int,
        help="use global context every N layers and at the final layer (default 4 with a window)",
    )
    parser.add_argument(
        "--local-kv-heads",
        type=int,
        help="use a prefix of stored GQA heads on local layers",
    )
    parser.add_argument(
        "--reference-window-bounds",
        action="store_true",
        help="explicitly materialize Grug's FA4 window bounds in the reference attention kernel",
    )
    parser.add_argument(
        "--rope",
        choices=("full", "half", "none", "local-half", "local-full"),
        default="full",
    )


def validate(parser, options):
    if options.sliding_window is None:
        if (
            options.global_every is not None
            or options.local_kv_heads is not None
            or options.reference_window_bounds
            or options.rope.startswith("local-")
        ):
            parser.error("local layer options require --sliding-window")
        return
    if options.sliding_window < 1 or (
        options.global_every is not None and options.global_every < 2
    ):
        parser.error(
            "local context must be positive and the global interval at least two"
        )
    if options.rope == "none":
        parser.error(
            "Grug local layers require RoPE. Use local-half or local-full for unrotated global layers"
        )
    if options.local_kv_heads is not None and (
        options.local_kv_heads < 1 or options.mla_latent is not None
    ):
        parser.error("--local-kv-heads requires a positive count and GQA")
    if options.scan_layers or options.link_attention or options.replay == "attention":
        parser.error("windowed candidates require unrolled, materialized attention")
    if (
        options.attention != "reference"
        and jax.default_backend() != "gpu"
        and not options.compile_only
    ):
        parser.error("a paired FA4 window run requires a GPU")
    if options.reference_window_bounds and options.attention != "reference":
        parser.error("--reference-window-bounds applies only to reference attention")
    if (
        options.attention == "reference"
        and not options.reference_window_bounds
        and not options.compile_only
    ):
        parser.error(
            "pinned Grug reference attention ignores scanned FA4 bounds. Pass --reference-window-bounds for a matched comparison"
        )
