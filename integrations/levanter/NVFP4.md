# Replay one NVFP4 expert projection

[Marin’s backward audit](https://github.com/marin-community/marin/issues/13695#issuecomment-7892293451) found that a projection could produce the expected forward result while differentiating with the original inputs. [Erythro #19](https://github.com/hammer/erythro/issues/19) checks where the first difference appears, from the saved operands to the first nonzero update. The [MXFP8-only controls](MXFP8.md) remain separate.

## CPU reference and grouped products

Use [Blood 0.0.28 and Clang 18](../../docs/VALIDATION.md) on Linux x86-64. Run from the repository root.

```sh
blood check && blood lint && blood test
blood build erythro.main --release -o erythro
uv venv --python 3.12 .venv-pjrt
uv pip install --python .venv-pjrt/bin/python -r integrations/levanter/pjrt-requirements.txt
.venv-pjrt/bin/python -m unittest discover -s integrations/levanter -p test_nvfp4.py
./scripts/pjrt/build_native.sh .pjrt
.venv-pjrt/bin/python integrations/levanter/check_nvfp4.py .pjrt
```

The [scalar Blood program](../../cli/nvfp4_reference.blood) reads one JSON request on stdin per expert. [The fixture](nvfp4_fixture.py) supplies flat FP32 values, positive outer multipliers and explicit unsigned 16-bit draws. Store weights and their gradients in bank order `[output, input]`. The products are `X @ W.T`, `dY @ W` and `dY.T @ X`.

* NVFP4 groups 16 features per row. Try the block maximum absolute value divided by the outer multiplier and then by 6 or 4. Round each scale to E4M3, multiply by the outer multiplier, then multiply each input by the reciprocal and round to nearest-even E2M1. Choose the smaller sequential FP32 squared error, preferring 6 on ties. The choice of outer multipliers and the order of the error reduction are explicit fixture assumptions.
* The backward pass decodes saved codes and scales or recomputes them. Both must reproduce the forward operands bitwise before MX rounding. The 32-value MXFP8 blocks follow each reduction axis. Each expert starts a new token block for the weight gradient. Missing lanes count as zero and consume no draws. Each direction has its own rounded cotangent.
* [The NumPy oracle](nvfp4_oracle.py) uses ml_dtypes and padded arrays. It checks codes and scale bytes, decoded FP32 bits and the three products. With unit scales, the off-diagonal witness gives 1.5 for the input gradient and 1 for the weight gradient. Reusing the original weight or input gives 1.625 and 1.125 respectively.

[The PJRT check](check_nvfp4.py) passes decoded operands to the [grouped and linked StableHLO products](../../cli/nvfp4_products.blood). Both paths sort 194 assignments from 97 tokens, bypassing the small-bank gather. The fixture checks six expert loads of 1, 31, 32, 33, 97 and 0, widths 15, 16 and 17 and an output width of 33. Each activation draw address is the sorted row times the number of 16-lane tiles plus the tile index. The host checks those addresses against the draw table independently. A within-expert row swap followed by the inverse swap preserves the products but fails the trace check. Shifting a counter must also fail.

This replay checks sorting, the linker, the two pullbacks and capture on already quantized inputs. The compiled graph uses FP32 products. The host checks codes and scales. The graph reports the draw addresses implied by its sort order. Verifying which random words the production packer actually consumed requires a device capture.

## CPU optimizer and restart

Follow the [Belay installation](BELAY.md#install) for the pinned Marin checkout at `1cc084d40a63918dadf813c4db8e530d4309bbd5`, the Python environment and `PYTHONPATH`.

```sh
blood build rill.main --release -o rill/run
export JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2
.venv/bin/python integrations/levanter/check_muonc.py --export-projections /tmp/experts.json
.venv/bin/python integrations/levanter/check_muonc.py --stress
.venv-pjrt/bin/python scripts/rill/check_observations.py .pjrt
```

[The optimizer check](check_muonc.py) uses the d512 warmup schedule with four 8 × 12 matrices, synthetic logits, inputs and cotangents. Grug and Blood receive identical gradients. The expert gradients come from the scalar projection and are checked against NumPy. The CPU check compares router assignments and the per-expert thresholds derived from the routing histogram, per-expert draw counts, rates, momentum, Adam moments and parameters. The draw counts index fixture streams by logical expert. The router and output projection receive synthetic gradients.

At lengths 7 and 8, save after the zero-rate update, reverse the placement of two logical CPU devices and reawaken the idle expert. Swapping momentum must fail before any weight moves. Restore again after update two on the original layout and compare final checkpoint bytes after update four. At both lengths, `first_delta_l2.experts` reports the size of the first nonzero change at update two. Expect empty `byte_differences` and `numerical_failures` lists.

The separate stress check compares all 107 warmup updates on synthetic FP32 gradients. It fails on out-of-tolerance differences. For byte equality also check that `first_byte_difference` is empty.

[The four-update Rill regression](../../rill/README.md#compare-two-builds-across-four-updates) uses the stock tiny DeepSeek AdamW workload. Build the clean executable in a separate checkout before editing the candidate.

```sh
baseline=$(mktemp -d)
git worktree add --detach "$baseline" 0958026ba5c585984610051fc3a5c20a44c7c9b1
(cd "$baseline" && blood build rill.main --release -o rill/run)
blood build rill.main --release -o rill/run
.venv-pjrt/bin/python scripts/rill/check_regression.py .pjrt --baseline "$baseline/rill/run" --candidate rill/run --require-exact
git worktree remove "$baseline"
```

## Native Blackwell checks

Use an SM100 GPU, CUDA 13.0 nvcc on PATH and the saved CPU fixture. Run the conversion and matrix checks separately. On a fresh host, build the same Erythro binary or copy the Linux x86-64 executable along with the scripts, CUDA source and fixture.

```sh
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python numpy==2.3.5 torch==2.9.1
.venv-gpu/bin/python integrations/levanter/check_rounding.py
.venv-gpu/bin/python integrations/levanter/native_fp4.py --erythro ./erythro --projections /tmp/experts.json
```

[The CUDA probe](native_rounding.cu) converts four FP32 lanes at a time. For stochastic E4M3, the CPU uses the low halfword, its bit reversal, the high halfword and its bit reversal, following [Marin’s device replay](https://github.com/marin-community/marin/issues/13695#issuecomment-7877221178). The [matrix check](native_fp4.py) packs Blood’s codes and scale bytes into cuBLASLt tiles. It uses FP32 output and disables fast accumulation. The normal-input case reports differences without applying a tolerance threshold. It repeats the same packets three times and isolates the first differing weight-gradient dot product.

### Measurements

CPU PJRT 0.117.2 returned exact products on all six grouped and linked cases. Capture preserved the product bytes. The separate Rill observation check preserved all 82 slots on one and two devices. JAX 0.11.1 matched the reduced optimizer state byte for byte through four updates at both lengths, including both restarts. The 107-update test also matched after preserving Grug’s learning-rate evaluation order and scalar Adam bias-correction reciprocals. The frozen-build comparison passed all 12 cases, including eight byte-identical restarts, eight rejected seeds and four rejected stale stages.

One Nebius NVIDIA B200 ran driver 580.196.07, nvcc 13.0.88, PyTorch 2.9.1+cu128 and cuBLAS 12.8.4.1. The seed-19 optimizer fixture had SHA-256 `0f3310200e111b9c38f65b3eff855b94f49d37ad3e00646dcec8c0d7a428e3de`.

| B200 check | Observed result |
| --- | --- |
| E2M1 nearest-even and E4M3 stochastic conversion | 0 differences in 524,288 lanes per format. Dropping the low eight draw bits changed 256 E4M3 bytes. |
| Unit and varied scale tiles | All four 128 × 128 products matched exactly. |
| Two 32 × 32 witnesses, partial tiles and dense projection | All 12 forward and backward products matched exactly. |
| Reduced optimizer inputs | All 90 products across 30 live expert projections matched exactly. The updates themselves ran on CPU. |
| Seed-19 normal inputs, 97 rows, 17 inputs, 33 outputs | Forward and input gradients matched. One of 561 weight gradients differed by one FP32 unit in the last place on each repeat. |

The isolated 97-term dot at `dW[27, 8]` reproduced the B200 result of −17.156808853149414. Sequential FP32 in Blood gave −17.156810760498047. The FP64 result of −17.15680980682373 lies exactly halfway between them. This example distinguishes accumulation from an operand mismatch.

The B200 run preceded two scalar guard changes for tiny scales and nonfinite results, and a check for missing or duplicate assignments. A CPU replay of all 51 requests from the GPU checks produced byte-identical JSON with the original and final Blood executables.

## Next check on GB200

Start with one routed expert and one shared expert from the same Grug step. Record the live inputs, incoming gradients, routes, physical row order, keys, rounding draws, codes and scales. Compare the deterministic encodings exactly and check decoded values separately. Replay the same batch after restoring the zero-rate checkpoint and changing expert ownership. Compare the first nonzero update by logical expert ID.

For numerical differences, use [Marin’s fixed-state repeat test](https://github.com/marin-community/marin/issues/13695#issuecomment-7890429835). Require exact agreement wherever Grug repeats agree. Elsewhere compare the L2 and maximum errors against twice the corresponding spread across Grug repeats. These probes do not measure training throughput or validation loss. The CUDA checks run standalone and introduce no native checkpoint handler.
