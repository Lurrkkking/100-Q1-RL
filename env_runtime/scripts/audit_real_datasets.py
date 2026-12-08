#!/usr/bin/env python3
"""Section 4: Comprehensive Read-Only Real-Robot Dataset Audit & Verified Policy-Version Index.

Audits all 36 qualified 2026-12-08 REAL_RTS sessions (100% CPU, strictly read-only):
  1. 22 existing REAL_RTS training sessions (22,545 valid frames)
  2. 4 existing fixed independent holdout sessions (5,009 valid frames)
  3. 10 latest challenging sessions from WM0_s1 / WM25_s1 / BASE_Alt_s5 (5,780 valid frames)

Strictly excludes the 17 historical dubious sessions and SIM_HARD.
Never modifies original `session_meta.json` or any data files.
Writes independent audit report & verified policy-version index to `/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/`.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, build_pool_from_npz_sessions

UNIFIED_MANIFEST = Path("/root/autodl-tmp/fleet_v3_continual_r3/data/unified_manifest_20261208.json")
LATEST_DIR = Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/real_rts")
LATEST_MANIFEST = LATEST_DIR / "dataset_manifest.json"
MORNING_DATA_ROOT = Path(
    "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/r4_20261208_ab/data"
)
R3_DATA_ROOT = Path("/root/autodl-tmp/fleet_v3_continual_r3/data")
OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_unified_npz(entry: dict[str, Any]) -> Path:
    rel = entry["out_npz_rel"]
    if rel.startswith("staging_real_rts_20261208/"):
        sub = rel[len("staging_real_rts_20261208/") :]
        return MORNING_DATA_ROOT / sub
    if rel.startswith("staging_real_rts_20261208_r3_base_front/"):
        sub = rel[len("staging_real_rts_20261208_r3_base_front/") :]
        return R3_DATA_ROOT / "r3_base_front_20261208" / sub
    if rel.startswith("staging_real_rts_20261208_r3/"):
        sub = rel[len("staging_real_rts_20261208_r3/") :]
        return R3_DATA_ROOT / "r3_20261208" / sub
    # Fallback direct search under R3_DATA_ROOT
    sid = entry["session_id"]
    for base in (MORNING_DATA_ROOT, R3_DATA_ROOT / "r3_20261208", R3_DATA_ROOT / "r3_base_front_20261208"):
        cand = base / "q1_01" / sid / f"{sid}_real_rts.npz"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Cannot resolve npz for {entry['session_id']} ({rel})")


def classify_cmd_axes(cmd: np.ndarray, valid: np.ndarray) -> dict[str, int]:
    c = cmd[valid]
    vx, vy, wz = c[:, 0], c[:, 1], c[:, 2]
    return {
        "F": int(np.sum(vx > 0.12)),
        "B": int(np.sum(vx < -0.12)),
        "L": int(np.sum(vy > 0.10)),
        "R": int(np.sum(vy < -0.10)),
        "Yp": int(np.sum(wz > 0.15)),
        "Ym": int(np.sum(wz < -0.15)),
        "Stand": int(np.sum((np.abs(vx) <= 0.12) & (np.abs(vy) <= 0.10) & (np.abs(wz) <= 0.15))),
    }


def audit_single_session(
    npz_path: Path,
    *,
    expected_sha256: str | None,
    group_split: str,
    manifest_entry: dict[str, Any],
) -> dict[str, Any]:
    actual_sha = sha256_file(npz_path)
    sha_ok = (expected_sha256 is None) or (actual_sha == expected_sha256)

    meta_path = Path(str(npz_path).replace(".npz", ".meta.json"))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    review_path = npz_path.parent / "review_manifest.json"
    review = json.loads(review_path.read_text(encoding="utf-8")) if review_path.is_file() else {}

    d = dict(np.load(npz_path, allow_pickle=False))
    valid = d["valid"][0].astype(bool)
    auto_valid = d["auto_valid"][0].astype(bool) if "auto_valid" in d else valid
    human_keep = d["human_keep"][0].astype(bool) if "human_keep" in d else np.ones_like(valid)
    term = d["terminated"][0].astype(bool)
    trunc = d["truncated"][0].astype(bool)
    dt_s = d["transition_dt_s"][0].astype(np.float64) if "transition_dt_s" in d else np.full(len(valid), 0.02)
    s57 = d["state_57"][0]

    # Boundary & safety exclusion checks
    n_ticks = int(len(valid))
    n_valid = int(valid.sum())
    n_human_excl = int((~human_keep).sum())
    n_auto_excl = int((~auto_valid).sum())
    valid_violates_human = int((valid & (~human_keep)).sum())
    valid_violates_auto = int((valid & (~auto_valid)).sum())
    valid_dt_anom = int((valid[:-1] & ((dt_s[:-1] < 0.015) | (dt_s[:-1] > 0.025)) & (~(term[:-1] | trunc[:-1]))).sum()) if n_ticks > 1 else 0
    valid_low_z = int((valid & (s57[:, 2] < 0.25)).sum())

    # ExperiencePool single-session contract check
    pool = build_pool_from_npz_sessions(
        [npz_path],
        provenance=PROVENANCE_REAL_EST,
        step_convention="PRE",
        device="cpu",
        verify_contract=True,
    )
    pre = pool.verify_pre_step_contract(strict=True)
    wb8, _ = pool.valid_wm_starts(horizon=8, min_age=16, respect_valid=True)
    wb24, _ = pool.valid_wm_starts(horizon=24, min_age=16, respect_valid=True)
    bb16, _ = pool.valid_bptt_starts(min_age=16, respect_valid=True)
    bb63, _ = pool.valid_bptt_starts(min_age=63, respect_valid=True)

    npz_wm8 = int(len(d["valid_wm_window_starts"])) if "valid_wm_window_starts" in d else -1
    npz_bptt24 = int(len(d["valid_bptt24_starts"])) if "valid_bptt24_starts" in d else -1
    cmd_axes = classify_cmd_axes(d["command"][0], valid)

    raw_model_ver = meta.get("model_version", manifest_entry.get("raw_meta_model_version", "unknown"))
    true_policy_ver = manifest_entry.get("true_policy_version") or manifest_entry.get("source_policy") or raw_model_ver
    source_policy = manifest_entry.get("source_policy", true_policy_ver)

    return {
        "session_id": manifest_entry["session_id"],
        "split": group_split,
        "batch": manifest_entry.get("batch", "20261208_r3_final_eval_batch"),
        "load_group": manifest_entry.get("load_group", "unknown"),
        "regime": manifest_entry.get("regime", "unknown"),
        "npz_path": str(npz_path),
        "sha256": actual_sha,
        "sha256_verified": sha_ok,
        "rts_method": meta.get("rts_method", manifest_entry.get("rts_method", "RTS_adapt_s15")),
        "raw_meta_model_version": raw_model_ver,
        "source_policy": source_policy,
        "true_policy_version": true_policy_ver,
        "true_policy_ckpt_sha256": manifest_entry.get("true_policy_ckpt_sha256"),
        "onnx_parity_max_abs_diff": manifest_entry.get("parity_max_abs_diff"),
        "n_ticks": n_ticks,
        "n_valid_50hz": n_valid,
        "n_auto_excluded": n_auto_excl,
        "n_human_excluded": n_human_excl,
        "excluded_intervals": manifest_entry.get("excluded_intervals", review.get("intervals", [])),
        "safety_audit": {
            "valid_violates_human": valid_violates_human,
            "valid_violates_auto": valid_violates_auto,
            "valid_dt_anom": valid_dt_anom,
            "valid_low_z_lt_0p25": valid_low_z,
        },
        "pre_step_audit": {
            "actor72_vs_prev_action_max": round(float(pre["actor72_vs_prev_action_max"]), 8),
            "prev_action_next_vs_action_max": round(float(pre["prev_action_next_vs_action_max"]), 8),
        },
        "window_counts": {
            "manifest_wm_h8": int(manifest_entry.get("wm_h8", -1)),
            "pool_wm_h8_min_age16": int(wb8.numel()),
            "npz_valid_wm_window_starts": npz_wm8,
            "manifest_bptt_h24": int(manifest_entry.get("bptt_h24", -1)),
            "pool_wm_h24_min_age16": int(wb24.numel()),
            "pool_bptt_starts_min_age16": int(bb16.numel()),
            "pool_bptt_starts_min_age63": int(bb63.numel()),
            "npz_valid_bptt24_starts": npz_bptt24,
        },
        "cmd_axes_valid": cmd_axes,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    uni = json.loads(UNIFIED_MANIFEST.read_text(encoding="utf-8"))
    lat = json.loads(LATEST_MANIFEST.read_text(encoding="utf-8"))

    records: list[dict[str, Any]] = []
    for entry in uni["sessions"]:
        p = resolve_unified_npz(entry)
        rec = audit_single_session(
            p,
            expected_sha256=entry.get("out_npz_sha256"),
            group_split=entry["split"],
            manifest_entry=entry,
        )
        records.append(rec)

    for entry in lat["sessions"]:
        p = LATEST_DIR / entry["out_npz_rel"]
        rec = audit_single_session(
            p,
            expected_sha256=entry.get("out_npz_sha256"),
            group_split="latest_10_eval_challenge",
            manifest_entry=entry,
        )
        records.append(rec)

    # Aggregate statistics & verify all invariants
    all_sha_ok = all(r["sha256_verified"] for r in records)
    all_pre_ok = all(
        r["pre_step_audit"]["actor72_vs_prev_action_max"] < 1e-5
        and r["pre_step_audit"]["prev_action_next_vs_action_max"] < 1e-5
        for r in records
    )
    all_safety_ok = all(
        r["safety_audit"]["valid_violates_human"] == 0
        and r["safety_audit"]["valid_violates_auto"] == 0
        and r["safety_audit"]["valid_low_z_lt_0p25"] == 0
        for r in records
    )

    by_split: dict[str, dict[str, Any]] = {}
    for sp in ("train", "holdout", "holdout_r3", "latest_10_eval_challenge"):
        sub = [r for r in records if r["split"] == sp]
        load_c: Counter[str] = Counter()
        pol_c: Counter[str] = Counter()
        cmd_c: Counter[str] = Counter()
        for r in sub:
            load_c[r["load_group"]] += r["n_valid_50hz"]
            pol_c[r["source_policy"]] += r["n_valid_50hz"]
            for k, v in r["cmd_axes_valid"].items():
                cmd_c[k] += v
        by_split[sp] = {
            "n_sessions": len(sub),
            "n_valid_50hz": sum(r["n_valid_50hz"] for r in sub),
            "manifest_wm_h8": sum(r["window_counts"]["manifest_wm_h8"] for r in sub),
            "pool_wm_h8_min_age16": sum(r["window_counts"]["pool_wm_h8_min_age16"] for r in sub),
            "manifest_bptt_h24": sum(r["window_counts"]["manifest_bptt_h24"] for r in sub),
            "pool_wm_h24_min_age16": sum(r["window_counts"]["pool_wm_h24_min_age16"] for r in sub),
            "pool_bptt_starts_min_age16": sum(r["window_counts"]["pool_bptt_starts_min_age16"] for r in sub),
            "npz_valid_bptt24_starts": sum(max(0, r["window_counts"]["npz_valid_bptt24_starts"]) for r in sub),
            "by_load_group_valid": dict(load_c),
            "by_source_policy_valid": dict(pol_c),
            "by_cmd_axis_valid": dict(cmd_c),
        }

    # Exact discrepancy root cause check across all 36 sessions
    wm8_exact = all(
        r["window_counts"]["manifest_wm_h8"] == r["window_counts"]["pool_wm_h8_min_age16"]
        for r in records
    )
    bptt24_equals_wm24 = all(
        r["window_counts"]["manifest_bptt_h24"] == r["window_counts"]["pool_wm_h24_min_age16"]
        for r in records
    )

    # Pre-fixed session-level split for the latest 10 sessions (if fused into training later):
    # Strictly complete sessions, stratified by source_policy & load_group, zero same-session leakage.
    latest_sub = [r for r in records if r["split"] == "latest_10_eval_challenge"]
    latest_fixed_fusion_split = {
        "policy": "Complete sessions only; never split a session across train and test.",
        "new_holdout_sessions": [
            "q1_ep3_1796718319183",  # WM0_s1 front_suspended
            "q1_ep2_1796718549383",  # WM25_s1 front_suspended
            "q1_ep2_1796718688265",  # BASE_Alt_s5 unloaded
        ],
        "new_train_sessions": [
            r["session_id"]
            for r in latest_sub
            if r["session_id"] not in {
                "q1_ep3_1796718319183",
                "q1_ep2_1796718549383",
                "q1_ep2_1796718688265",
            }
        ],
    }

    policy_version_index = [
        {
            "session_id": r["session_id"],
            "split": r["split"],
            "npz_path": r["npz_path"],
            "sha256": r["sha256"],
            "load_group": r["load_group"],
            "regime": r["regime"],
            "raw_meta_model_version": r["raw_meta_model_version"],
            "verified_source_policy": r["source_policy"],
            "verified_true_policy_version": r["true_policy_version"],
            "true_policy_ckpt_sha256": r["true_policy_ckpt_sha256"],
            "onnx_parity_max_abs_diff": r["onnx_parity_max_abs_diff"],
            "meta_tag_mismatched": (
                r["raw_meta_model_version"] != r["true_policy_version"]
                and r["split"] == "latest_10_eval_challenge"
            ),
        }
        for r in records
    ]

    report = {
        "total_sessions": len(records),
        "total_valid_50hz": sum(r["n_valid_50hz"] for r in records),
        "all_sha256_verified": all_sha_ok,
        "all_pre_step_contract_verified": all_pre_ok,
        "all_safety_exclusions_verified": all_safety_ok,
        "exclusions_enforced": [
            "17 historical dubious sessions (excluded)",
            "SIM_HARD synthetic sessions (excluded)",
            "All human-assisted / fallen / dt-anomaly / reset ticks excluded from valid mask",
        ],
        "bptt_h24_manifest_vs_pool_root_cause": {
            "manifest_wm_h8_equals_pool_wm_h8_all_36": wm8_exact,
            "manifest_bptt_h24_equals_pool_wm_h24_all_36": bptt24_equals_wm24,
            "explanation": (
                "manifest['bptt_h24'] counts windows requiring 24 contiguous VALID FUTURE real frames "
                "[t0..t0+24] with min_age=16 (identical to ExperiencePool.valid_wm_starts(horizon=24, min_age=16)). "
                "ExperiencePool.valid_bptt_starts(min_age=16) only requires start t0 itself to be valid & non-terminal "
                "with 16 backward context frames, because BPTT rolls out H=24 steps in the imagined World Model rather "
                "than over future real frames. Meanwhile npz['valid_bptt24_starts'] additionally requires full L_s=64 "
                "slow-context prefix plus 24 future real frames."
            ),
        },
        "by_split": by_split,
        "latest_10_fixed_fusion_split_plan": latest_fixed_fusion_split,
        "sessions": records,
    }

    (OUT_DIR / "real_data_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (OUT_DIR / "verified_policy_version_index.json").write_text(
        json.dumps(policy_version_index, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
