"""Tests for live Grug NVFP4/MXFP8 capture replay and fault pinpointing (#19)."""

from __future__ import annotations

import copy
import json
import unittest

import numpy as np

from artifact import emit
from host import Runtime, load_module
from nvfp4_fixture import reference, request
from nvfp4_oracle import _mxfp8, _product
from replay_nvfp4 import replay_capture_packet


def _build_clean_capture_packet() -> dict:
    """Build a realistic routed + shared expert + MuonC/AdamC capture across lr=0 and nonzero update."""
    rng = np.random.default_rng(19)
    projections = []

    # 1. Routed expert projection (non-power-of-2 load: 33 rows, width 17, hidden 33)
    x_r = rng.normal(0.0, 1.0, size=(33, 17)).astype(np.float32)
    w_r = rng.normal(0.0, 0.5, size=(33, 17)).astype(np.float32)
    dy_r = rng.normal(0.0, 0.5, size=(33, 33)).astype(np.float32)
    req_r = request(x_r, w_r, dy_r, seed=[19, 0])
    ref_r = reference(req_r)
    projections.append(dict(step=0, kind="routed", expert=0, request=req_r, observed=ref_r))

    # 2. Shared expert projection (all 32 rows, width 32, hidden 16)
    x_s = rng.normal(0.0, 1.0, size=(32, 32)).astype(np.float32)
    w_s = rng.normal(0.0, 0.5, size=(16, 32)).astype(np.float32)
    dy_s = rng.normal(0.0, 0.5, size=(32, 16)).astype(np.float32)
    req_s = request(x_s, w_s, dy_s, seed=[19, 99])
    ref_s = reference(req_s)
    projections.append(dict(step=0, kind="shared", expert=-1, request=req_s, observed=ref_s))

    # 3. Two-step MuonC/AdamC trajectory: step 0 (lr=0 warmup) -> restore with permuted experts -> step 1 (first nonzero weight update!)
    probe_cfg = dict(
        warmup=1,
        lr=1e-2,
        adam_lr=1e-2,
        b1=0.9,
        b2=0.95,
        eps=1e-8,
        momentum=0.95,
        muon_eps=1e-7,
        matrix_decay=0.05,
        floor_frac=0.05,
        head_decay=0.1,
        router_decay=0.1,
    )
    spec = json.loads(emit("muonc", json.dumps(probe_cfg)))
    step_fn = load_module(spec, Runtime(backend="cpu"))

    init_state = {}
    for port in spec["inputs"]:
        name = port["name"]
        if name == "step" or name.startswith("grad/"):
            continue
        if name.startswith(("mu/", "nu/")):
            init_state[name] = np.zeros(port["shape"], dtype=np.float32)
        elif name == "radius":
            init_state[name] = np.ones(port["shape"], dtype=np.float32)
        else:
            init_state[name] = rng.normal(0.0, 0.25, size=port["shape"]).astype(np.float32)

    cur = {k: v.copy() for k, v in init_state.items()}
    steps_log = []
    for step_idx in (0, 1):
        grads = {
            port["name"]: rng.normal(0.0, 0.2, size=port["shape"]).astype(np.float32)
            for port in spec["inputs"]
            if port["name"].startswith("grad/")
        }
        # On step 0 (lr=0), leave expert 3 idle so step 1 reactivates it.
        if step_idx == 0:
            grads["grad/experts"][3] = 0.0
        feed = dict(cur)
        feed["step"] = np.asarray(step_idx, dtype=np.float32)
        feed.update(grads)
        after = {k: np.asarray(v, dtype=np.float32) for k, v in step_fn(feed).items()}
        entry = dict(
            step=step_idx,
            grads={k: v.tolist() for k, v in grads.items()},
            state_after={k: v.tolist() for k, v in after.items()},
        )
        # Permute expert ownership on step 1 restore to verify logical-ID tracking.
        if step_idx == 1:
            perm = [3, 2, 1, 0]
            entry["expert_permutation"] = perm
            entry["state_after"]["experts"] = after["experts"][perm].tolist()
            entry["state_after"]["mu/experts"] = after["mu/experts"][perm].tolist()
        steps_log.append(entry)
        for k in cur:
            if k in after:
                cur[k] = after[k]

    return dict(
        repeat_spread={},
        projections=projections,
        optimizer=dict(
            probe_config=probe_cfg,
            initial_state={k: v.tolist() for k, v in init_state.items()},
            steps=steps_log,
        ),
    )


class Nvfp4CaptureReplayTests(unittest.TestCase):
    def test_clean_capture_passes_and_all_four_injected_faults_are_pinpointed(self):
        import jax
        if len(jax.devices("cpu")) < 2:
            self.skipTest("use JAX_NUM_CPU_DEVICES=2 or more")
        clean = _build_clean_capture_packet()
        rep = replay_capture_packet(clean)
        self.assertTrue(rep["passed"], rep)
        self.assertTrue(rep["optimizer"]["saw_zero_lr_step"])
        self.assertTrue(rep["optimizer"]["saw_nonzero_weight_update"])

        # Fault 1: Pre-NVFP4 raw activation used for backward x8 (marin#13695 backward audit).
        f1 = copy.deepcopy(clean)
        req_r = f1["projections"][0]["request"]
        raw_x = np.asarray(req_r["x"], np.float32).reshape(req_r["rows"], req_r["width"])
        raw_x8, _ = _mxfp8(raw_x, req_r["x_draw"], 0, False)
        f1["projections"][0]["observed"]["x8"] = raw_x8
        r1 = replay_capture_packet(f1)
        self.assertFalse(r1["passed"])
        self.assertEqual(r1["first_failure"]["cause"], "pre_nvfp4_backward_operand")
        self.assertEqual(r1["first_failure"]["kind"], "routed")
        self.assertEqual(r1["first_failure"]["packet"], "x8")

        # Fault 2: Low 8 bits dropped from Philox stochastic-rounding draws (marin#13695 emulator bug).
        f2 = copy.deepcopy(clean)
        req_s = f2["projections"][1]["request"]
        dy_s = np.asarray(req_s["dy"], np.float32).reshape(req_s["rows"], req_s["hidden"])
        trunc_draws = [int(d) & 0xFF00 for d in req_s["dy_dx_draw"]]
        trunc_pkt, _ = _mxfp8(dy_s, trunc_draws, 1, False)
        f2["projections"][1]["observed"]["dy_dx"] = trunc_pkt
        r2 = replay_capture_packet(f2)
        self.assertFalse(r2["passed"])
        self.assertEqual(r2["first_failure"]["cause"], "truncated_philox_draw")
        self.assertEqual(r2["first_failure"]["kind"], "shared")
        self.assertEqual(r2["first_failure"]["packet"], "dy_dx")

        # Fault 3: Swapped expert momentum buffer on lr=0 warmup step (BEFORE weights differ!).
        f3 = copy.deepcopy(clean)
        mu0 = np.asarray(f3["optimizer"]["steps"][0]["state_after"]["mu/experts"], np.float32)
        mu0[[0, 1]] = mu0[[1, 0]]
        f3["optimizer"]["steps"][0]["state_after"]["mu/experts"] = mu0.tolist()
        r3 = replay_capture_packet(f3)
        self.assertFalse(r3["passed"])
        self.assertEqual(r3["first_failure"]["stage"], "optimizer")
        self.assertEqual(r3["first_failure"]["cause"], "swapped_expert_momentum")
        self.assertEqual(r3["first_failure"]["step"], 0)
        self.assertTrue(r3["first_failure"]["zero_lr_step"])
        self.assertEqual(r3["first_failure"]["slot"], "mu/experts")

        # Fault 4: Scale exponent off-by-one on shared expert w4.
        f4 = copy.deepcopy(clean)
        f4["projections"][1]["observed"]["w4"]["scales"][0] ^= 1
        r4 = replay_capture_packet(f4)
        self.assertFalse(r4["passed"])
        self.assertEqual(r4["first_failure"]["cause"], "scale_mismatch")
        self.assertEqual(r4["first_failure"]["packet"], "w4")
        self.assertEqual(r4["first_failure"]["field"], "scales")


if __name__ == "__main__":
    unittest.main()
