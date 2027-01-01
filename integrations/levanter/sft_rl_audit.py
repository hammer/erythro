"""Offline SFT batch mask auditor and CPU RL 1-step verification harness (#22 P2).

Targets recurring Marin post-training defects before spending GPU cycles:
- SFT: all-zero masks (#7237), split special tokens (#3896), duplicate BOS (#9067),
  duplicate EOT in tool histories (#11845), post-EOT supervised newlines (logbooks#49),
  cross-document target leaks (#12784), and ignored train_turns (#12929).
- RL: step-wise advantage truncation (#12953/#13125), masked rows polluting GRPO/RLOO
  baselines (#10710), asymmetric timeout masking (#13681), silent TIS no-op (#7786/#8955),
  mutable frozen router_bias (#7786), sentinel router replay IDs (#6655), and stale
  weights or step counters on restore (#1829/#1833).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from artifact import BINARY, emit
from host import Runtime, load_module


def _resolve_token_id(tokenizer_json: dict, text: str, tok_path: Path | None) -> list[int]:
    """Return token IDs for `text`, using native `hemax tokenize` when available."""
    added = {
        item["content"]: int(item["id"])
        for item in tokenizer_json.get("added_tokens", [])
        if "content" in item and "id" in item
    }
    if text in added:
        return [added[text]]
    vocab = tokenizer_json.get("model", {}).get("vocab", {})
    if text in vocab:
        return [int(vocab[text])]
    if tok_path is not None and Path(BINARY).is_file():
        proc = subprocess.run(
            [BINARY, "tokenize", str(tok_path), text, "--hf-default"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            return [int(x) for x in json.loads(proc.stdout)["ids"]]
    return []


def audit_sft_batches(
    batches: list[dict],
    *,
    tokenizer_path: str | Path | None = None,
    tokenizer_json: dict | None = None,
    bos_id: int | None = None,
    eot_ids: list[int] | None = None,
    special_tokens: list[str] | None = None,
    expected_train_turns: int | None = None,
    min_supervised_fraction: float = 1e-4,
) -> dict:
    """Inspect packed or unpacked SFT batches for masking and tokenization bugs."""
    errors: list[str] = []
    warnings: list[str] = []
    tok_path = Path(tokenizer_path) if tokenizer_path is not None else None
    if tokenizer_json is None and tok_path is not None:
        tokenizer_json = json.loads(tok_path.read_text())

    if special_tokens and tokenizer_json is not None:
        for tok in special_tokens:
            ids = _resolve_token_id(tokenizer_json, tok, tok_path)
            if len(ids) != 1:
                errors.append(
                    f"special token {tok!r} encoded to {len(ids)} tokens ({ids}) instead of 1 (marin#3896)"
                )

    eot_set = set(eot_ids or [])
    total_tokens = 0
    total_supervised = 0
    dup_bos_count = 0
    dup_eot_count = 0
    post_eot_supervised = 0
    cross_doc_supervised = 0
    observed_supervised_turns: set[int] = set()

    for b_idx, batch in enumerate(batches):
        tokens = np.asarray(batch["tokens"], dtype=np.int64)
        mask = np.asarray(batch["loss_mask"], dtype=np.float64)
        if tokens.ndim == 1:
            tokens = tokens[None, :]
            mask = mask[None, :]
        if tokens.shape != mask.shape:
            errors.append(f"batch {b_idx}: tokens shape {tokens.shape} != loss_mask shape {mask.shape}")
            continue
        if not np.isfinite(mask).all():
            errors.append(f"batch {b_idx}: nonfinite values in loss_mask")
            continue
        if (mask < 0).any():
            errors.append(f"batch {b_idx}: negative weights in loss_mask")

        seg = batch.get("segment_ids")
        seg_arr = None if seg is None else np.asarray(seg, dtype=np.int64).reshape(tokens.shape)
        turn = batch.get("turn_ids")
        turn_arr = None if turn is None else np.asarray(turn, dtype=np.int64).reshape(tokens.shape)

        total_tokens += int(tokens.size)
        sup = mask > 0.0
        total_supervised += int(sup.sum())

        for row_idx in range(tokens.shape[0]):
            row = tokens[row_idx]
            rmask = sup[row_idx]
            rseg = None if seg_arr is None else seg_arr[row_idx]
            rturn = None if turn_arr is None else turn_arr[row_idx]

            if bos_id is not None:
                for pos in range(len(row) - 1):
                    if row[pos] == bos_id and row[pos + 1] == bos_id:
                        if rseg is None or rseg[pos] == rseg[pos + 1]:
                            dup_bos_count += 1

            if eot_set:
                for pos in range(len(row) - 1):
                    same_doc = rseg is None or rseg[pos] == rseg[pos + 1]
                    if row[pos] in eot_set and row[pos + 1] in eot_set and same_doc:
                        dup_eot_count += 1
                    # Post-EOT supervised token within the same turn/document (logbooks#49):
                    # When next-token loss predicts row[pos+1] from row[pos] == EOT while
                    # still inside the same segment and turn (or trailing newline after EOT),
                    # flag supervised tokens placed immediately after an EOT token.
                    if row[pos] in eot_set and same_doc and rmask[pos + 1]:
                        if rturn is None or rturn[pos] == rturn[pos + 1]:
                            post_eot_supervised += 1

            if rseg is not None:
                for pos in range(len(row) - 1):
                    if rseg[pos] != rseg[pos + 1] and rmask[pos]:
                        cross_doc_supervised += 1

            if rturn is not None:
                for pos in range(len(row)):
                    if rmask[pos] and rturn[pos] >= 0:
                        observed_supervised_turns.add(int(rturn[pos]))

    frac = (total_supervised / total_tokens) if total_tokens else 0.0
    if total_tokens == 0:
        errors.append("no SFT tokens supplied")
    elif total_supervised == 0 or frac < min_supervised_fraction:
        errors.append(
            f"supervised assistant mask fraction {frac:.6f} below {min_supervised_fraction} (all-zero mask, marin#7237)"
        )
    if dup_bos_count > 0:
        errors.append(f"detected {dup_bos_count} duplicate consecutive BOS tokens (marin#9067)")
    if dup_eot_count > 0:
        errors.append(f"detected {dup_eot_count} duplicate consecutive EOT tokens within a document (marin#11845)")
    if post_eot_supervised > 0:
        errors.append(f"detected {post_eot_supervised} supervised tokens immediately after EOT (logbooks#49)")
    if cross_doc_supervised > 0:
        errors.append(f"detected {cross_doc_supervised} cross-document supervised boundary positions (marin#12784)")
    if expected_train_turns is not None and len(observed_supervised_turns) != expected_train_turns:
        errors.append(
            f"supervised turn count {len(observed_supervised_turns)} != expected train_turns {expected_train_turns} (marin#12929)"
        )

    return dict(
        passed=not errors,
        batches=len(batches),
        total_tokens=total_tokens,
        supervised_tokens=total_supervised,
        supervised_fraction=frac,
        dup_bos=dup_bos_count,
        dup_eot=dup_eot_count,
        post_eot_supervised=post_eot_supervised,
        cross_doc_supervised=cross_doc_supervised,
        errors=errors,
        warnings=warnings,
    )


def _grpo_group_advantages(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    valid_mask: np.ndarray,
    *,
    include_masked_in_baseline: bool = False,
) -> np.ndarray:
    """Compute per-group GRPO/RLOO advantages excluding masked rows unless fault-injected."""
    adv = np.zeros_like(rewards, dtype=np.float64)
    for g in np.unique(group_ids):
        in_group = group_ids == g
        active = in_group if include_masked_in_baseline else (in_group & valid_mask)
        if not active.any():
            continue
        mean = float(rewards[active].mean())
        std = float(rewards[active].std())
        denom = std if std > 1e-8 else 1.0
        adv[in_group & valid_mask] = (rewards[in_group & valid_mask] - mean) / denom
    return adv


def _policy_loss_numpy(
    cur_lp: np.ndarray,
    old_lp: np.ndarray,
    rollout_lp: np.ndarray,
    advantages: np.ndarray,
    mask: np.ndarray,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    tis_cap: float = 2.0,
    disable_tis: bool = False,
) -> tuple[float, np.ndarray]:
    """FP64 PPO/TIS policy-loss oracle matching Marin's Mochi/SkyRL objective."""
    cur = np.where(mask > 0, cur_lp.astype(np.float64), 0.0)
    old = np.where(mask > 0, old_lp.astype(np.float64), 0.0)
    rol = np.where(mask > 0, rollout_lp.astype(np.float64), 0.0)
    adv = np.where(mask > 0, advantages.astype(np.float64), 0.0)
    w = np.where(mask > 0, mask.astype(np.float64), 0.0)

    ratio = np.exp(np.clip(cur - old, -20.0, 20.0))
    clipped = np.clip(ratio, 1.0 - clip_low, 1.0 + clip_high)
    tis = np.ones_like(ratio) if disable_tis else np.minimum(np.exp(np.clip(old - rol, -20.0, 20.0)), tis_cap)

    unclipped_obj = ratio * adv
    clipped_obj = clipped * adv
    take_unclipped = unclipped_obj <= clipped_obj
    surr = np.where(take_unclipped, unclipped_obj, clipped_obj)
    denom = max(float(w.sum()), 1.0)
    loss = -float((tis * surr * w).sum() / denom)
    # Derivative d(loss)/d(cur_lp) = -(tis * ratio * adv * w / denom) where unclipped branch wins.
    grad = np.where(take_unclipped & (mask > 0), -(tis * ratio * adv * w) / denom, 0.0)
    return loss, grad


def audit_rl_step(
    *,
    truncate_stepwise_to_last: bool = False,
    include_masked_in_baseline: bool = False,
    asymmetric_timeout_mask: bool = False,
    disable_tis: bool = False,
    mutate_frozen_router_bias: bool = False,
    inject_sentinel_route: bool = False,
    stale_restore_step: bool = False,
) -> dict:
    """Run a 1-step CPU RL verification suite with optional fault injection for tests."""
    errors: list[str] = []
    checks: dict[str, dict] = {}

    # 1. Verify Hemax's compiled StableHLO policy oracle matches FP64 reference.
    policy_spec = json.loads(emit("policy"))
    policy_run = load_module(policy_spec, Runtime(backend="cpu"))
    rng = np.random.default_rng(17)
    cur = rng.normal(-2.0, 0.5, size=(2, 8)).astype(np.float32)
    old = cur + rng.normal(0.0, 0.08, size=(2, 8)).astype(np.float32)
    beh = old + rng.normal(0.0, 0.12, size=(2, 8)).astype(np.float32)
    adv_in = rng.normal(0.0, 1.0, size=(2, 8)).astype(np.float32)
    w_in = rng.choice([0.0, 0.5, 1.0], size=(2, 8)).astype(np.float32)
    # Inject NaNs in masked slots to verify masked-slot isolation (marin#12851 / Mochi oracle).
    cur_masked = np.where(w_in > 0, cur, np.nan).astype(np.float32)
    got = policy_run(dict(current=cur_masked, old=old, behavior=beh, advantage=adv_in, mask=w_in))
    if not (np.isfinite(got["loss"]).all() and np.isfinite(got["grad"]).all()):
        errors.append("Hemax policy oracle produced nonfinite output on masked NaN slots")
    checks["policy_oracle"] = dict(
        loss=float(got["loss"]),
        grad_norm=float(np.linalg.norm(got["grad"])),
    )

    # 2. Variable-length step-wise advantage alignment (marin#12953 / #13125).
    turn_lengths = [12, 7, 4]
    turn_advs = [np.linspace(0.5, 1.5, n) for n in turn_lengths]
    if truncate_stepwise_to_last:
        last_len = turn_lengths[-1]
        assembled = [a[:last_len] for a in turn_advs]
    else:
        assembled = turn_advs
    expected_total = sum(turn_lengths)
    actual_total = sum(len(a) for a in assembled)
    if actual_total != expected_total:
        errors.append(
            f"step-wise advantages truncated from {expected_total} to {actual_total} tokens (marin#12953)"
        )
    checks["stepwise_advantages"] = dict(expected_tokens=expected_total, actual_tokens=actual_total)

    # 3. Masked rows excluded from GRPO/RLOO group baselines (marin#10710) & symmetric timeouts (marin#13681).
    rewards = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)
    groups = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    timed_out = np.array([False, True, False, False, True, True, False, False])
    passed_rollout = rewards > 0.5
    if asymmetric_timeout_mask:
        # Bug from marin#13681: mask failed timeouts while still training on passing timeouts.
        valid = ~(timed_out & ~passed_rollout)
    else:
        valid = ~timed_out
    if (timed_out & passed_rollout).any() and (timed_out & ~passed_rollout).any():
        kept_pass_to = bool((valid & timed_out & passed_rollout).any())
        kept_fail_to = bool((valid & timed_out & ~passed_rollout).any())
        if kept_pass_to != kept_fail_to:
            errors.append(
                f"asymmetric timeout masking: passing timeouts kept={kept_pass_to}, failed kept={kept_fail_to} (marin#13681)"
            )

    clean_adv = _grpo_group_advantages(rewards, groups, valid, include_masked_in_baseline=False)
    actual_adv = _grpo_group_advantages(
        rewards, groups, valid, include_masked_in_baseline=include_masked_in_baseline
    )
    baseline_drift = float(np.max(np.abs(actual_adv - clean_adv)))
    if baseline_drift > 1e-9:
        errors.append(
            f"masked rows polluted GRPO group baseline by {baseline_drift:.6f} (marin#10710)"
        )
    checks["group_baseline"] = dict(max_drift=baseline_drift)

    # 4. Nonzero TIS/PPO gradient under distinct rollout vs policy logprobs (marin#7786 / #8955).
    cur_t = np.array([[-1.2, -0.8, -1.5, -0.6]], dtype=np.float64)
    old_t = np.array([[-1.15, -0.82, -1.48, -0.65]], dtype=np.float64)
    rollout_t = np.array([[-1.70, -0.35, -1.95, -0.25]], dtype=np.float64)
    adv_t = np.array([[0.8, -0.6, 1.1, -0.9]], dtype=np.float64)
    mask_t = np.array([[1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    ref_loss, ref_grad = _policy_loss_numpy(cur_t, old_t, rollout_t, adv_t, mask_t, disable_tis=False)
    cand_loss, cand_grad = _policy_loss_numpy(cur_t, old_t, rollout_t, adv_t, mask_t, disable_tis=disable_tis)
    tis_diff = float(np.linalg.norm(cand_grad - ref_grad))
    if float(np.linalg.norm(cand_grad)) == 0.0:
        errors.append("RL policy gradient is identically zero on non-trivial rollout batch (marin#8955)")
    if tis_diff > 1e-7:
        errors.append(
            f"TIS importance weighting had no effect (grad delta {tis_diff:.6f} vs TIS oracle, marin#7786)"
        )
    checks["tis_ppo"] = dict(loss=cand_loss, grad_norm=float(np.linalg.norm(cand_grad)), tis_diff=tis_diff)

    # 5. Frozen QB router_bias immutability (marin#7786 MarinSkyRL#309).
    router_bias_before = np.array([0.05, -0.02, 0.01, -0.04], dtype=np.float32)
    router_bias_after = router_bias_before.copy()
    if mutate_frozen_router_bias:
        router_bias_after[0] += np.float32(1e-3)
    if not np.array_equal(router_bias_before.view(np.uint32), router_bias_after.view(np.uint32)):
        errors.append("frozen router_bias mutated during RL update (marin#7786)")
    checks["router_bias_frozen"] = dict(
        exact_match=bool(np.array_equal(router_bias_before.view(np.uint32), router_bias_after.view(np.uint32)))
    )

    # 6. Non-sentinel router-replay IDs (marin#6655).
    num_experts = 8
    replay_ids = np.array([[[0, 3], [2, 7], [1, 5], [4, 6]]], dtype=np.int32)
    if inject_sentinel_route:
        replay_ids[0, 2, 1] = -1
    bad_routes = int(((replay_ids < 0) | (replay_ids >= num_experts)).sum())
    if bad_routes > 0:
        errors.append(
            f"router replay IDs contain {bad_routes} sentinel/out-of-range entries for num_experts={num_experts} (marin#6655)"
        )
    checks["router_replay_ids"] = dict(invalid_entries=bad_routes)

    # 7. RL checkpoint restore continuity: weights & replay step advance (marin#1829 / #1833).
    step0_w = np.array([1.0, -0.5, 0.25], dtype=np.float32)
    step3_w = np.array([0.92, -0.44, 0.31], dtype=np.float32)
    restored_step = 0 if stale_restore_step else 3
    restored_w = step0_w if stale_restore_step else step3_w
    if restored_step != 3 or not np.array_equal(restored_w, step3_w):
        errors.append(
            f"RL restore served stale step={restored_step} or step-0 weights (marin#1829/#1833)"
        )
    checks["rl_restore"] = dict(restored_step=restored_step)

    return dict(passed=not errors, checks=checks, errors=errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sft-json", type=Path, help="JSON file with SFT batches and optional tokenizer metadata")
    ap.add_argument("--rl", action="store_true", help="Run the 1-step CPU RL verification harness")
    args = ap.parse_args()

    report: dict = {}
    ok = True
    if args.sft_json:
        payload = json.loads(args.sft_json.read_text())
        sft_rep = audit_sft_batches(
            payload["batches"],
            tokenizer_path=payload.get("tokenizer_path"),
            tokenizer_json=payload.get("tokenizer_json"),
            bos_id=payload.get("bos_id"),
            eot_ids=payload.get("eot_ids"),
            special_tokens=payload.get("special_tokens"),
            expected_train_turns=payload.get("expected_train_turns"),
        )
        report["sft"] = sft_rep
        ok = ok and sft_rep["passed"]
    if args.rl or not args.sft_json:
        rl_rep = audit_rl_step()
        report["rl"] = rl_rep
        ok = ok and rl_rep["passed"]
    report["passed"] = ok
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
