# Check a dense Belay candidate

Run these commands from the Erythro repository root in the [pinned Belay environment](BELAY.md#install). Each command starts Grug and Erythro from independent copies of the same weights and optimizer state. Start by changing one setting on the same stream. Add combinations after checking each edit.

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --steps 10 --warmup 1 --fresh --compute fp32 --scan-layers
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --steps 10 --warmup 1 --fresh --compute fp32 --scan-layers --attn-xsa
.venv/bin/python integrations/levanter/check_variants.py
```

The defaults retain the vanilla model with global attention in every layer. Each architecture change builds a new graph and requires a new checkpoint.

| Flag | What changes |
| --- | --- |
| `--kv-heads 1`, `--hidden 32` | Choose a divisor of the query head count for KV heads and a positive MLP intermediate width. These example sizes are for the tiny fixture. |
| `--mla-latent 6` | Share a normalized six-channel latent between the key and value projections. Each query head gets its own expanded K/V pair. This replaces `--kv-heads`. |
| `--mla-key-offset`, `--mla-norm key` or `--mla-norm query` | In MLA, shift the first half of each key by one position within its document or normalize just one projection. The shift precedes normalization and rotary embedding. |
| `--attn-xsa` | Subtract the component of each attention result parallel to that token's value. |
| `--attn-output-gate` | Multiply each head's result by twice a learned sigmoid gate. Its initial scale is one. |
| `--rope half`, `--rope none`, `--no-qk-norm` | Rotate the first half of each head or skip rotary embedding. QK normalization is independent. |
| `--embed-gated-norm`, `--sublayer-gated-norm`, `--final-gated-norm` | Add Grug's rank-128 gate after the corresponding normalization. |
| `--sconv-sites k attn mlp --sconv-kernel 3` | Apply a causal convolution at any subset of keys, attention output and MLP output. Segments bound the taps. The key width must divide evenly over devices. |

[The gradient check](check_variants.py) changes initially neutral gates and taps, then compares loss, the recovered Grug parameters and every raw gradient on a packed batch. It covers selected scanned and unrolled configurations in FP32 and BF16. Small arithmetic differences can accumulate over many independent updates. Use `--replay` to measure one matched incoming step separately.

### Mix local and global layers

```sh
.venv/bin/python integrations/levanter/check_windows.py
.venv/bin/python integrations/levanter/check_attention.py --length 31 --sliding-window 3
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --compute fp32 --steps 3 --warmup 1 --fresh \
  --sliding-window 2 --global-every 3 --local-kv-heads 1 --rope local-half --reference-window-bounds
```

The window counts the current token. Every third layer in this example and always the last layer see all preceding tokens in the same document. The default interval with a window is four. Local GQA can use a prefix of the stored KV heads. Its count must divide the stored count. `--rope local-half` and `--rope local-full` rotate only local layers. Windowed schedules currently use unrolled layers. Add `--link-attention` to link separate local and global kernels and their pullbacks, or `--replay attention` to compare both paths from the same state.

The [pinned Grug scan](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/model.py#L1984-L1998) passes a full mask plus per-token FA4 lower bounds. The [reference kernel](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/lib/levanter/src/levanter/grug/attention/_core.py#L103-L144) ignores those bounds. For uniform attention over positions 0 through 3 and a window of two it returns 1.5. The correct answer is the mean of 2 and 3, or 2.5.

For matched reference runs, explicitly pass `--reference-window-bounds`. This [policy](windows.py) applies the scan's selected bounds during reference computation and evaluation. The checks compare this policy and a static local mask to independent means for four windows, compare the outputs and all three gradients to NumPy, then test the full model with a periodic and a forced final global layer. FA4 consumes the bounds directly and runs unchanged. Use contiguous packed documents with distinct segment IDs within each row.

### Test Inkling relative positions

Run `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=1 .venv/bin/python integrations/levanter/check_inkling.py` in the pinned environment. [The standalone projection](../../rill/model/inkling.blood) constructs position bands for a 384-token example with 128-token blocks and extent 128. The [comparison](check_inkling.py) checks the band pullback and a grouped-query attention pass on both contiguous and packed documents in FP32 and BF16. The reference attention computation expands the band into a quadratic bias. Integration with the full decoder and linked FA4 remains open.

### Reproduce an MLA precision discrepancy

```sh
.venv/bin/python integrations/levanter/check_variants.py --stress-mla --strict
.venv/bin/python integrations/levanter/check_variants.py --stress-mla
```

The second command exposes a known failure on eight logical CPU devices with seed 17. Combining query-normalized MLA with XSA and perturbed convolution taps gave 2.84% relative gradient error on one input norm, above the 2.5% screen. The same batch with excess precision disabled on both compilers gave 0.68% worst error. FP32 passed both. This isolates sensitivity to compilation settings. It leaves the exact source of the drift open. The normal training driver uses the compiler defaults.

## Test grouped updates

```sh
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=8
.venv/bin/python integrations/levanter/check_hyperball.py
JAX_NUM_CPU_DEVICES=1 .venv/bin/python integrations/levanter/check_hyperball.py
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --steps 10 --warmup 1 --fresh --compute fp32 \
  --optimizer muonh --scan-layers --replay
.venv/bin/python integrations/levanter/belay.py --tiny --batch 16 --steps 10 --warmup 1 --fresh --compute bf16 \
  --optimizer muonh --muonh-schedule cosine --muonh-decay-power 2 \
  --attn-xsa --attn-output-gate --sconv-sites k attn --sublayer-gated-norm --link-attention --replay
```

AdamW stays the default. `--optimizer muonh` applies the [pinned Grug heuristic](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/heuristic.py) at the same d512 reference budget across edits. The tiny model keeps the full 720-update schedule. `--warmup` excludes early measurements from timings only. The first learning rate is zero, so relative error as a fraction of that update can be unstable.

- MuonH updates attention, MLP and GatedNorm matrices using momentum and five BF16 Newton–Schulz iterations. AdamH updates the language model head. Both preserve the Frobenius norm of each matrix within floating-point error, including each layer in a stack.
- Adam updates embeddings, norm gains, convolution taps and attention output gates. The gates also receive annealed weight decay.
- The learning rates decay linearly by default. `--muonh-schedule cosine` switches both schedules to cosine. A positive `--muonh-decay-power` overrides the decay of MuonH and AdamH only.

[The independent optimizer test](check_hyperball.py) supplies the same gradients to both implementations for 12 updates per schedule. It checks first and second moments, both learning rates, projected norms and weight errors. Erythro uses ordinary batched matrix operations. Grug can bucket and redistribute matrices across devices. On one device Grug's [local matrix contraction](https://github.com/marin-community/marin/blob/1cc084d40a63918dadf813c4db8e530d4309bbd5/experiments/grug/fast_track/grugmuon_stacked.py#L325) rejects its own size-one partition annotations. The driver marks matrix stacks as replicated for that optimizer call, restores their original layout and reports `replicated_grug_stacks`. With multiple devices the driver calls Grug unchanged.

Treat these as numerical tests. Synthetic batches and logical CPU devices cannot establish which candidate wins on held-out data or a GPU time budget.
