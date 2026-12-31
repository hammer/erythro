# Check MXFP8 numerics and expert layouts

[Blood's MXFP8 implementation](../../core/mxfp8.blood) produces E4M3FN values, E8M0FNU scales and packed byte rows. Its matrix products simulate block scaling on ordinary FP32 or BF16 dots. This lets a CPU catch rounding, layout and gradient mistakes before testing a fused kernel on a GB200. [Issue #8](https://github.com/hammer/erythro/issues/8) tracks SM100 GEMMs and end-to-end throughput separately.

## Reproduce

Run from the Erythro repository root. Use the [basic CPU installation](VALIDATION.md#install-the-jax-cpu-environment) for the independent NumPy test. For the Grug comparison, follow [the Belay installation](BELAY.md#install) including the pinned Marin checkout.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -m unittest discover -s integrations/levanter -p test_mxfp8.py
JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_mxfp8.py
```

- [The NumPy check](test_mxfp8.py) compares raw bytes at exact scale changes and rounding ties, including empty groups, partially filled groups, unused rows and atom padding. It computes each tile address independently.
- [The Grug check](check_mxfp8.py) compares row and column encodings, decoded values and packed transport against [Grug](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/lib/levanter/src/levanter/grug/mxfp8.py). It also checks a 320 × 128 BF16 slice against Grug's fused Pallas quantizer, using the interpreter on CPU. The last two records compare a shared projection plus a per-expert projection, including gradients for the input and both sets of weights. The 41-token axis exercises partial blocks in both weight gradients.

## Use in a Blood trace

```blood
let x = input("x", [3, 41, 64], .BF16)
let w = input("w", [3, 64, 96], .BF16)
let y = x.mx_dot(w)
let grads = vjp(y, input("cot", y.shape(), .BF16), [x, w])
```

`mx_dot` rounds each operand along the contraction axis for each of the three products. In this example the forward pass groups 64 input channels, the input gradient groups 96 output channels and the weight gradient groups 41 tokens. A trailing partial block gets zero padding. Rank-two weights are shared across leading input dimensions. Higher-rank weights require matching batch dimensions. Use the explicit first-order reverse rule through `mx_dot` when training.

Use `x.mx_blocks(axis)` for finite inputs with the selected axis divisible by 32. Each group uses the smallest normal power-of-two scale that fits its peak in 448, with scale 1 for all-zero groups. The returned `values` and `scales` tensors are storage formats. `decode()` produces FP32. `pack_rows()` appends exponent bytes to each row of value bytes.

For weights stored as `[experts, K, N]`, `w.mx_blocks(1).blocked_scales()` lays out the scale bytes in 512-byte atoms without changing the stored weight order. For a two-dimensional activation matrix, `x.mx_blocks(1).padded_scales(offsets)` places each expert at a tile boundary. Supply monotone I32 offsets starting at zero and ending at the number of live rows. Equal neighboring offsets represent empty experts. The layout follows [Grug's QuACK adapter](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/lib/levanter/src/levanter/grug/_moe/quack_mxfp8.py). The checks here do not execute a QuACK kernel.

## Check optimizer offload separately

[The memory placement check](check_offload.py) moves two Adam moment buffers of a small dense down projection to pinned host memory. It brings the values onto the device before the update and returns the new moments to the host. This tests transfer boundaries and donation independently of low-precision matrix products.

```sh
JAX_PLATFORMS=cpu .venv/bin/python integrations/levanter/check_offload.py
XLA_FLAGS="--xla_gpu_enable_host_memory_offloading=true" JAX_PLATFORMS=cuda,cpu .venv/bin/python integrations/levanter/check_offload.py
```

The check compares every result against an otherwise identical resident program for three steps. Inspect both host and device arguments, outputs, aliases and temporary bytes. Moving persistent state to the host can increase the temporary allocation. Measure total device memory and synchronized step time on a realistic workload before adopting the layout. Full expert-state offload and split backward remain open in [issue #8](https://github.com/hammer/erythro/issues/8).
