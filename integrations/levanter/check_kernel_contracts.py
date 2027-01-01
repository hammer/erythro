"""1-GPU and CPU custom-kernel boundary contract runner (#6, #22 P3).

Validates Hemax's active attention, grouped/ragged MoE, NVFP4/MXFP8, and
pure-Blood PTX kernels against independent FP64/Blood oracles across the
high-risk Marin boundary matrix:
- Non-aligned/empty/starved expert loads (0, 1, 31, 32, 33, 97 rows; odd widths
  15/16/17/33; idle experts must have exact zero dW; marin#8339, #8610).
- Attention non-power-of-2 lengths, leading padding (marin#7894), multi-document
  packed segments, sliding windows, GQA, and DeepSeek MLA 192/128 widths.
- Mandatory nonzero dQ/dK/dV and dX/dW signal assertions (explicitly rejects
  blind zero-dK fixtures like codex/snowball-fixed-attention-wiring).
- Consecutive finite -> NaN -> finite isolation (no poisoned state across calls).
- Optional CUDA GPU execution (--cuda): exercises cuDNN FlashAttention (including
  MLA 192/128), `ragged_experts`, optional `experts.so` FFI, and pure-Blood PTX
  `ptxas -v` zero-spill + `native-ptx-cuda` checks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from artifact import BINARY, emit
from direct import Executable
from nvfp4_fixture import reference, request
from nvfp4_oracle import compare_packets, oracle

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PJRT = ROOT / ".pjrt"


def dense_attention_oracle(q: np.ndarray, k: np.ndarray, v: np.ndarray, segments: np.ndarray, cot: np.ndarray, window: int = 0) -> dict:
    """Exact FP64 causal + packed-segment + optional sliding-window GQA attention & gradients."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    cot64 = cot.astype(np.float64)
    b, s, hq, d = q64.shape
    hk = k64.shape[2]
    rep = hq // hk
    ke = np.repeat(k64, rep, axis=2)
    ve = np.repeat(v64, rep, axis=2)

    scale = 1.0 / np.sqrt(d)
    scores = np.einsum("bthd,bshd->bhts", q64, ke) * scale
    pos = np.arange(s)
    causal = pos[:, None] >= pos[None, :]
    if window > 0:
        causal = causal & ((pos[:, None] - pos[None, :]) < window)
    same_seg = segments[:, :, None] == segments[:, None, :]
    allowed = causal[None, :, :] & same_seg  # [B, T, S]
    mask = allowed[:, None, :, :]
    masked_scores = np.where(mask, scores, -1e30)
    m = masked_scores.max(axis=-1, keepdims=True)
    exp_s = np.where(mask, np.exp(masked_scores - m), 0.0)
    probs = exp_s / np.maximum(exp_s.sum(axis=-1, keepdims=True), 1e-30)

    y = np.einsum("bhts,bshd->bthd", probs, ve)
    dve = np.einsum("bhts,bthd->bshd", probs, cot64)
    dprobs = np.einsum("bthd,bshd->bhts", cot64, ve)
    dot_p = (dprobs * probs).sum(axis=-1, keepdims=True)
    dscores = probs * (dprobs - dot_p) * scale
    dq = np.einsum("bhts,bshd->bthd", dscores, ke)
    dke = np.einsum("bhts,bthd->bshd", dscores, q64)
    dk = dke.reshape(b, s, hk, rep, d).sum(axis=3)
    dv = dve.reshape(b, s, hk, rep, d).sum(axis=3)
    return dict(output=y, dq=dq, dk=dk, dv=dv)


def verify_attention_outputs(actual: dict[str, np.ndarray], expected: dict[str, np.ndarray], *, atol: float, rtol: float, label: str) -> dict:
    """Compare y/dq/dk/dv AND enforce mandatory nonzero gradient signal (blocks zero-dK fixtures!)."""
    stats = {}
    for key in ("output", "dq", "dk", "dv"):
        got = np.asarray(actual[key], dtype=np.float64)
        ref = np.asarray(expected[key], dtype=np.float64)
        if not np.isfinite(got).all():
            raise AssertionError(f"{label}: {key} contains nonfinite values")
        ref_norm = float(np.linalg.norm(ref))
        got_norm = float(np.linalg.norm(got))
        if key in ("dq", "dk", "dv") and ref_norm <= 1e-6:
            raise AssertionError(f"{label}: blind test fixture has near-zero expected {key} norm ({ref_norm})")
        if key in ("dq", "dk", "dv") and got_norm <= 1e-6:
            raise AssertionError(f"{label}: kernel returned zero {key} (norm={got_norm}) while expected norm={ref_norm:.4f}")
        max_abs = float(np.max(np.abs(got - ref)))
        rel_l2 = float(np.linalg.norm(got - ref) / max(ref_norm, 1e-12))
        if max_abs > atol + rtol * float(np.max(np.abs(ref))):
            raise AssertionError(f"{label}: {key} mismatch max_abs={max_abs:.3e} rel_l2={rel_l2:.3e} (atol={atol}, rtol={rtol})")
        stats[key] = dict(max_abs=max_abs, rel_l2=rel_l2, norm=got_norm)
    return stats


def check_attention_contract(pjrt_dir: Path, *, backend: str = "cpu") -> dict:
    """Check packed causal + leading padding + sliding window + GQA + finite->NaN->finite isolation."""
    plugin = pjrt_dir / ("pjrt_cuda.so" if backend == "gpu" else "pjrt_cpu.so")
    spec = json.loads(emit("attention"))
    rng = np.random.default_rng(71)
    q = rng.normal(0.0, 0.5, size=(2, 64, 4, 8)).astype(np.float32)
    k = rng.normal(0.0, 0.5, size=(2, 64, 2, 8)).astype(np.float32)
    v = rng.normal(0.0, 0.5, size=(2, 64, 2, 8)).astype(np.float32)
    cot = rng.normal(0.0, 0.5, size=(2, 64, 4, 8)).astype(np.float32)
    # Row 0 has leading padding segments (-1, -1, ...) then two packed docs (marin#7894!).
    # Row 1 has uneven short & long segments crossing the 20-token sliding window.
    segs = np.zeros((2, 64), dtype=np.int32)
    segs[0, :7] = -1
    segs[0, 7:29] = 0
    segs[0, 29:] = 1
    segs[1, :19] = 0
    segs[1, 19:45] = 1
    segs[1, 45:] = 2

    expected = dense_attention_oracle(q, k, v, segs, cot, window=20)
    with Executable(spec, plugin, backend=backend) as run:
        feed = dict(q=q, k=k, v=v, segments=segs, cot=cot)
        first = run(feed)
        s1 = verify_attention_outputs(first, expected, atol=2e-5, rtol=2e-4, label="attention_leading_pad")

        # Finite -> NaN -> finite isolation check: an NaN call must never poison the next clean call!
        bad_q = q.copy()
        bad_q[0, 10, 0, 0] = np.nan
        _ = run(feed | {"q": bad_q})
        second = run(feed)
        for key in ("output", "dq", "dk", "dv"):
            np.testing.assert_array_equal(second[key], first[key], err_msg=f"poisoned state after NaN on {key}")

    return dict(passed=True, leading_pad_and_window=s1, nan_recovery="exact")


def check_expert_boundary_contract(pjrt_dir: Path, *, backend: str = "cpu") -> dict:
    """Verify 0/1/31/32/33/97 expert loads and non-tile-aligned widths with exact idle-expert zeros."""
    plugin = pjrt_dir / ("pjrt_cuda.so" if backend == "gpu" else "pjrt_cpu.so")
    loads = (1, 31, 32, 33, 97, 0)
    second = np.searchsorted(np.cumsum(loads[:4]), np.arange(97) * 43 % 97, side="right")
    ids = np.column_stack((np.full(97, 4), second)).astype(np.int32).ravel()

    cases = []
    for width, hidden in ((15, 33), (16, 33), (17, 33)):
        rng = np.random.default_rng(19 + width)
        rows = len(ids)
        x = rng.normal(0.0, 0.5, size=(rows, width)).astype(np.float32)
        w = rng.normal(0.0, 0.5, size=(len(loads), hidden, width)).astype(np.float32)
        dy = rng.normal(0.0, 0.5, size=(rows, hidden)).astype(np.float32)
        # Check NVFP4/MXFP8 boundary packets per expert against independent oracle.
        for expert in range(len(loads)):
            idx = np.flatnonzero(ids == expert)
            if len(idx) == 0:
                continue
            req = request(x[idx], w[expert], dy[idx], seed=[19, expert])
            res = reference(req)
            compare_packets(res, oracle(req))
            # Enforce nonzero backward signal on every active expert.
            assert float(np.linalg.norm(res["dx"])) > 1e-4, f"zero dx on expert {expert}"
            assert float(np.linalg.norm(res["dw"])) > 1e-4, f"zero dw on expert {expert}"

        # Also check full grouped_dot via native expert-bank graph.
        probe_cfg = dict(tokens=rows // 2, width=width, hidden=hidden, experts=len(loads), k=2, bf16=False)
        spec = json.loads(emit("expert-bank", json.dumps(probe_cfg)))
        spec_ref = json.loads(emit("expert-bank", json.dumps(probe_cfg | {"gather": True})))
        # Run reference and grouped executables sequentially so 1-GPU CUDA BFC preallocation never contends.
        with Executable(spec_ref, plugin, backend=backend) as ref_exe:
            feed = {}
            for p in ref_exe.inputs:
                if p.dtype == "i32":
                    feed[p.name] = ids.reshape(p.shape)
                else:
                    feed[p.name] = rng.normal(0.0, 0.25, size=p.shape).astype(np.float32)
            out_ref = ref_exe(feed)
        with Executable(spec, plugin, backend=backend) as grp_exe:
            out_grp = grp_exe(feed)
        max_err = 0.0
        for k_out in out_ref:
            diff = float(np.max(np.abs(out_grp[k_out] - out_ref[k_out])))
            max_err = max(max_err, diff)
            assert diff < 1e-4, f"expert-bank width={width} {k_out} max_err={diff}"
        # Idle expert 5 MUST have exact zero gradient on all three expert weight banks!
        for k_out, arr in out_grp.items():
            if arr.ndim == 3 and arr.shape[0] == len(loads) and k_out.startswith("d"):
                idle_max = float(np.max(np.abs(arr[5])))
                assert idle_max == 0.0, f"idle expert 5 had nonzero {k_out}: {idle_max}"
                active_norm = float(np.linalg.norm(arr[:5]))
                assert active_norm > 1e-4, f"active experts had zero {k_out}"
        cases.append(dict(width=width, hidden=hidden, max_err=max_err, idle_exact_zero=True))

    return dict(passed=True, cases=cases)


def check_ptx_zero_spills(*, arch: str = "sm_90") -> dict:
    """Verify Blood-emitted PTX assembles with 0B register spills when ptxas is installed."""
    p = subprocess.run([BINARY, "emit", "ptx", arch, "all"], capture_output=True, text=True)
    if p.returncode != 0:
        raise AssertionError(f"hemax emit ptx failed: {p.stderr}")
    ptx_text = p.stdout
    ptxas = shutil.which("ptxas") or ("/usr/local/cuda/bin/ptxas" if Path("/usr/local/cuda/bin/ptxas").is_file() else None)
    if ptxas is None:
        return dict(passed=True, arch=arch, ptx_bytes=len(ptx_text), ptxas_checked=False)

    with tempfile.TemporaryDirectory() as td:
        ptx_path = Path(td) / "all.ptx"
        cubin = Path(td) / "all.cubin"
        ptx_path.write_text(ptx_text)
        res = subprocess.run([ptxas, "-v", f"-arch={arch}", str(ptx_path), "-o", str(cubin)], capture_output=True, text=True)
        if res.returncode != 0:
            raise AssertionError(f"ptxas failed on {arch}:\n{res.stderr}")
        spills = [
            line.strip()
            for line in res.stderr.splitlines()
            if "spill stores" in line and "0 bytes spill stores, 0 bytes spill loads" not in line
        ]
        if spills:
            raise AssertionError(f"PTX register spills detected on {arch}: {spills}")
        return dict(passed=True, arch=arch, ptx_bytes=len(ptx_text), ptxas_checked=True, spills=0)


def check_cuda_live_probes(pjrt_dir: Path) -> dict:
    """Run live 1-GPU CUDA probes (cuDNN FlashAttention 64/128/192-128 and in-process PTX FFI)."""
    results = {}
    for label, cmd in [
        ("fmha_default", [BINARY, "probe", "fmha-check-cuda", str(pjrt_dir)]),
        ("fmha_mla_192_128", [BINARY, "probe", "fmha-check-cuda", str(pjrt_dir), "192", "128"]),
        ("native_ptx_cuda", [BINARY, "probe", "native-ptx-cuda", str(pjrt_dir)]),
        ("ptx_cuda_driver", [BINARY, "probe", "ptx-cuda"]),
    ]:
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise AssertionError(f"{label} failed (rc={p.returncode}): {p.stderr[-1000:]}")
        results[label] = p.stdout.strip()[:400]
    return dict(passed=True, probes=results)


def run_kernel_contracts(pjrt_dir: Path = DEFAULT_PJRT, *, cuda: bool = False) -> dict:
    t0 = time.perf_counter()
    backend = "gpu" if cuda else "cpu"
    report = dict(
        backend=backend,
        attention=check_attention_contract(pjrt_dir, backend=backend),
        experts=check_expert_boundary_contract(pjrt_dir, backend=backend),
        ptx=check_ptx_zero_spills(arch="sm_90"),
    )
    if cuda:
        report["cuda_probes"] = check_cuda_live_probes(pjrt_dir)
    report["passed"] = True
    report["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pjrt-dir", type=Path, default=DEFAULT_PJRT)
    ap.add_argument("--cuda", action="store_true", help="Run contracts on 1 CUDA GPU including cuDNN FMHA and PTX FFI")
    args = ap.parse_args()
    rep = run_kernel_contracts(args.pjrt_dir.resolve(), cuda=args.cuda)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
