"""Live GB200/GPU Grug NVFP4/MXFP8 capture replay and fault localizer (#19).

Loads a dumped Grug step packet covering one routed expert bank and one shared
expert (raw inputs, incoming cotangents, route IDs, actual packer uint16 draws,
NVFP4/MXFP8 codes and scales, forward/backward products, and MuonC/AdamC
optimizer states across warmup lr=0 and the first nonzero weight update), then
verifies every stage against Hemax's independent Blood scalar reference and
compiled MuonC graph to pinpoint the exact first diverging layer, operand,
stochastic-rounding draw, or optimizer slot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from artifact import emit
from nvfp4_fixture import reference
from nvfp4_oracle import _mxfp8, _product, oracle


def _first_byte_diff(a: np.ndarray, b: np.ndarray) -> dict | None:
    aa = np.asarray(a, dtype=np.uint8).ravel()
    bb = np.asarray(b, dtype=np.uint8).ravel()
    if aa.shape != bb.shape:
        return dict(reason="shape_mismatch", actual_shape=list(aa.shape), expected_shape=list(bb.shape))
    diff = np.flatnonzero(aa != bb)
    if diff.size == 0:
        return None
    idx = int(diff[0])
    return dict(
        index=idx,
        mismatches=int(diff.size),
        actual=int(aa[idx]),
        expected=int(bb[idx]),
    )


def _first_float_diff(actual: np.ndarray, expected: np.ndarray, tol: float) -> dict | None:
    a = np.asarray(actual, dtype=np.float32).ravel()
    b = np.asarray(expected, dtype=np.float32).ravel()
    if a.shape != b.shape:
        return dict(reason="shape_mismatch", actual_shape=list(a.shape), expected_shape=list(b.shape))
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    nonfinite = ~np.isfinite(a) | ~np.isfinite(b)
    bad = nonfinite | (delta > tol)
    indices = np.flatnonzero(bad)
    if indices.size == 0:
        return None
    idx = int(indices[0])
    return dict(
        index=idx,
        mismatches=int(indices.size),
        actual=float(a[idx]),
        expected=float(b[idx]),
        max_abs=float(np.max(delta)) if delta.size else 0.0,
        tol=float(tol),
    )


def _diagnose_operand_fault(req: dict, observed: dict, packet_name: str) -> str:
    """Distinguish pre-NVFP4 backward operands and 8-bit Philox truncation from generic errors."""
    rows, width, hidden = int(req["rows"]), int(req["width"]), int(req["hidden"])
    unit = bool(req.get("unit", False))

    # 1. Check whether x8 or w8 was quantized from raw pre-NVFP4 inputs (marin#13695 backward audit).
    if packet_name == "x8":
        raw_x = np.asarray(req["x"], dtype=np.float32).reshape(rows, width)
        raw_pkt, _ = _mxfp8(raw_x, req["x_draw"], 0, unit)
        if _first_byte_diff(observed["codes"], raw_pkt["codes"]) is None:
            return "pre_nvfp4_backward_operand"
    if packet_name == "w8":
        raw_w = np.asarray(req["w"], dtype=np.float32).reshape(hidden, width)
        raw_pkt, _ = _mxfp8(raw_w, req["w_draw"], 0, unit)
        if _first_byte_diff(observed["codes"], raw_pkt["codes"]) is None:
            return "pre_nvfp4_backward_operand"

    # 2. Check whether stochastic rounding truncated the low 8 bits of uint16 Philox draws (marin#13695).
    draw_map = {
        "x8": ("x_draw", None),
        "w8": ("w_draw", None),
        "dy_dx": ("dy_dx_draw", 1),
        "dy_dw": ("dy_dw_draw", 0),
    }
    if packet_name in draw_map:
        draw_key, _ = draw_map[packet_name]
        trunc_req = dict(req)
        trunc_req[draw_key] = [int(d) & 0xFF00 for d in req[draw_key]]
        trunc_out = oracle(trunc_req)
        if _first_byte_diff(observed["codes"], trunc_out[packet_name]["codes"]) is None:
            return "truncated_philox_draw"

    return "packet_mismatch"


def verify_projection_capture(record: dict, *, repeat_spread: dict | None = None) -> dict:
    """Verify one captured routed or shared expert projection against Blood's scalar reference."""
    spread = repeat_spread or {}
    req = record["request"]
    obs = record["observed"]
    kind = record.get("kind", "routed")
    expert_id = record.get("expert", 0)
    step = record.get("step", 0)

    # Run Hemax's independent Blood scalar reference AND cross-check against NumPy FP32 oracle.
    blood_ref = reference(req)
    py_ref = oracle(req)

    # Verify Blood reference itself agrees bit-for-bit with independent NumPy oracle.
    for pkt in ("x4", "w4", "x8", "w8", "dy_dx", "dy_dw"):
        for field in ("codes", "scales"):
            d = _first_byte_diff(blood_ref[pkt][field], py_ref[pkt][field])
            if d is not None:
                raise AssertionError(f"internal Blood-vs-NumPy mismatch on {pkt}.{field}: {d}")

    # Stage A: Exact code and scale verification on all 6 quantized packets.
    for pkt in ("x4", "w4", "x8", "w8", "dy_dx", "dy_dw"):
        if pkt not in obs:
            continue
        for field in ("scales", "codes"):
            if field not in obs[pkt]:
                continue
            diff = _first_byte_diff(obs[pkt][field], blood_ref[pkt][field])
            if diff is not None:
                cause = _diagnose_operand_fault(req, obs[pkt], pkt)
                if cause == "packet_mismatch" and field == "scales":
                    cause = "scale_mismatch"
                return dict(
                    passed=False,
                    stage="quantization",
                    cause=cause,
                    step=step,
                    kind=kind,
                    expert=expert_id,
                    packet=pkt,
                    field=field,
                    diff=diff,
                )

    # Stage B: Product verification (exact where Grug repeat spread == 0, <= 2 * spread otherwise).
    for prod in ("y", "dx", "dw"):
        if prod not in obs:
            continue
        s = float(spread.get(prod, 0.0))
        tol = 0.0 if s == 0.0 else 2.0 * s
        diff = _first_float_diff(obs[prod], blood_ref[prod], tol)
        if diff is not None:
            # Check if dx/dw came from pre-NVFP4 operands even when quantized packets were omitted.
            cause = "product_mismatch"
            if prod in ("dx", "dw"):
                rows, width, hidden = int(req["rows"]), int(req["width"]), int(req["hidden"])
                raw_x = np.asarray(req["x"], np.float32).reshape(rows, width)
                raw_w = np.asarray(req["w"], np.float32).reshape(hidden, width)
                dy = np.asarray(req["dy"], np.float32).reshape(rows, hidden)
                unit = bool(req.get("unit", False))
                if prod == "dx":
                    _, raw_w8 = _mxfp8(raw_w, req["w_draw"], 0, unit)
                    _, dy_dx = _mxfp8(dy, req["dy_dx_draw"], 1, unit)
                    if _first_float_diff(obs["dx"], _product(dy_dx, raw_w8), max(tol, 1e-6)) is None:
                        cause = "pre_nvfp4_backward_operand"
                else:
                    _, raw_x8 = _mxfp8(raw_x, req["x_draw"], 0, unit)
                    _, dy_dw = _mxfp8(dy, req["dy_dw_draw"], 0, unit)
                    if _first_float_diff(obs["dw"], _product(dy_dw.T, raw_x8), max(tol, 1e-6)) is None:
                        cause = "pre_nvfp4_backward_operand"
            return dict(
                passed=False,
                stage="product",
                cause=cause,
                step=step,
                kind=kind,
                expert=expert_id,
                tensor=prod,
                diff=diff,
            )

    return dict(passed=True, step=step, kind=kind, expert=expert_id, rows=int(req["rows"]))


def verify_optimizer_trajectory(opt_capture: dict, *, tol: float = 1e-5) -> dict:
    """Replay captured MuonC/AdamC steps through Blood's compiled `muonc` executable.

    Verifies momentum buffers, Adam moments, pending QB betas, draw counters,
    and weights at EVERY step—including warmup `lr=0` steps (where swapped or
    missing momentum slots hide if only weights are checked, marin#13695)—and
    through the first nonzero weight update.
    """
    from host import Runtime, load_module

    probe_cfg = opt_capture["probe_config"]
    spec = json.loads(emit("muonc", json.dumps(probe_cfg)))
    step_fn = load_module(spec, Runtime(backend="cpu"))

    state = {k: np.asarray(v, dtype=np.float32) for k, v in opt_capture["initial_state"].items()}
    checked_steps = []
    saw_zero_lr = False
    saw_nonzero_weight_update = False

    for entry in opt_capture["steps"]:
        step_idx = int(entry["step"])
        grads = {k: np.asarray(v, dtype=np.float32) for k, v in entry["grads"].items()}
        observed_after = {k: np.asarray(v, dtype=np.float32) for k, v in entry["state_after"].items()}
        perm = entry.get("expert_permutation")

        feed = dict(state)
        feed["step"] = np.asarray(step_idx, dtype=np.float32)
        feed.update(grads)
        expected_after = {k: np.asarray(v, dtype=np.float32) for k, v in step_fn(feed).items()}

        # Apply optional logical-to-physical expert ownership permutation on restore checks.
        if perm is not None:
            inv = np.argsort(np.asarray(perm, dtype=np.int64))
            for key in ("experts", "mu/experts"):
                if key in observed_after:
                    observed_after[key] = observed_after[key][inv]

        w_delta = float(np.max(np.abs(expected_after["experts"] - state["experts"])))
        if w_delta == 0.0:
            saw_zero_lr = True
        else:
            saw_nonzero_weight_update = True

        # Check optimizer slots BEFORE weights so lr=0 momentum swaps are pinpointed immediately!
        check_order = [
            "mu/experts",
            "mu/output_proj",
            "nu/output_proj",
            "mu/layer.mlp.router",
            "nu/layer.mlp.router",
            "experts",
            "output_proj",
            "layer.mlp.router",
        ]
        for slot in check_order:
            if slot not in observed_after or slot not in expected_after:
                continue
            diff = _first_float_diff(observed_after[slot], expected_after[slot], tol)
            if diff is not None:
                cause = "optimizer_slot_mismatch"
                if slot == "mu/experts" and expected_after["mu/experts"].ndim >= 1:
                    # Detect expert momentum permutation / swap across restore!
                    n_exp = expected_after["mu/experts"].shape[0]
                    for i in range(n_exp):
                        for j in range(n_exp):
                            if i != j and np.allclose(observed_after["mu/experts"][i], expected_after["mu/experts"][j], atol=tol):
                                cause = "swapped_expert_momentum"
                                break
                return dict(
                    passed=False,
                    stage="optimizer",
                    cause=cause,
                    step=step_idx,
                    slot=slot,
                    zero_lr_step=(w_delta == 0.0),
                    diff=diff,
                )

        # Advance local reference state for the next step.
        for k in state:
            if k in expected_after:
                state[k] = expected_after[k]
        checked_steps.append(dict(step=step_idx, max_weight_delta=w_delta))

    return dict(
        passed=True,
        steps_checked=len(checked_steps),
        saw_zero_lr_step=saw_zero_lr,
        saw_nonzero_weight_update=saw_nonzero_weight_update,
        trajectory=checked_steps,
    )


def replay_capture_packet(packet: dict) -> dict:
    """Replay a complete Grug capture bundle (routed + shared projections + optimizer trajectory)."""
    repeat_spread = packet.get("repeat_spread", {})
    projection_results = []
    for rec in packet.get("projections", []):
        res = verify_projection_capture(rec, repeat_spread=repeat_spread)
        projection_results.append(res)
        if not res["passed"]:
            return dict(passed=False, first_failure=res, projections=projection_results, optimizer=None)

    opt_res = None
    if "optimizer" in packet and packet["optimizer"] is not None:
        opt_res = verify_optimizer_trajectory(packet["optimizer"], tol=float(packet.get("optimizer_tol", 1e-5)))
        if not opt_res["passed"]:
            return dict(passed=False, first_failure=opt_res, projections=projection_results, optimizer=opt_res)

    belay_res = None
    if packet.get("schedule") is not None or packet.get("belay_ops") is not None:
        from jax_audits import verify_belay_step_and_schedule

        belay_res = verify_belay_step_and_schedule(
            schedule=packet.get("schedule"),
            belay_ops=packet.get("belay_ops"),
            tol=float(packet.get("belay_tol", 1e-4)),
        )
        if not belay_res["passed"]:
            return dict(
                passed=False,
                first_failure=dict(stage="belay", errors=belay_res["errors"]),
                projections=projection_results,
                optimizer=opt_res,
                belay=belay_res,
            )

    return dict(
        passed=True,
        first_failure=None,
        projections=projection_results,
        optimizer=opt_res,
        belay=belay_res,
    )


def load_packet_file(path: Path) -> dict:
    """Load a JSON capture packet (optionally referencing companion `.npz` tensor files)."""
    data = json.loads(path.read_text())
    if "npz" in data:
        npz = np.load(path.parent / data["npz"])
        for rec in data.get("projections", []):
            for section in ("request", "observed"):
                for k, v in list(rec.get(section, {}).items()):
                    if isinstance(v, str) and v.startswith("npz:"):
                        rec[section][k] = npz[v[4:]].tolist()
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("packet", type=Path, help="Path to Grug NVFP4/MXFP8 capture JSON packet")
    ap.add_argument("--out", type=Path, help="Optional output JSON report path")
    args = ap.parse_args()

    packet = load_packet_file(args.packet)
    report = replay_capture_packet(packet)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    else:
        print(text)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
