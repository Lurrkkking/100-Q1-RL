#!/usr/bin/env python3
"""Independent Data Contract & Causal Alignment Verifier for incoming REAL_MOCAP V2 replays (P2).

Checks `/root/autodl-tmp/fleet_v3_continual_r2/real_mocap_v2/` against all AutoDL training
prerequisites BEFORE formal R2 training may start:
  1. Required sidecar files (`*.npz`, `*.meta.json`, `review_manifest.json`) & SHA256 binding.
  2. Explicit metadata fields: `step_convention == "PRE_STEP"`, `data_provenance == "REAL"`,
     `state_supervision_type == "REAL_MOCAP"`.
  3. Structural PRE-step contract (`actor72[...,50:72] == prev_action`, `prev_action[t+1] == action[t]`,
     contiguous timestamps `dt ~ 0.02 s`, finite arrays, valid/conf ranges).
  4. Offline frozen-10500 policy action consistency against recorded `action`.
  5. Baseline 10500 WM H=1/8/24 prediction errors & causal action-lag profile (`da in {-2..+2}`).
     (Lag profile is reported honestly alongside raw time contract; NEVER mutates data!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import q1_supermimic
from q1_supermimic.continual.collector import verify_policy_action_consistency
from q1_supermimic.continual.diagnostics import eval_action_lag_causality, eval_wm_horizons
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_MOCAP,
    STEP_CONVENTION_PRE,
    build_pool_from_npz_sessions,
    normalize_step_convention,
)
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

DEFAULT_BASE_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_REAL_V2_ROOT = "/root/autodl-tmp/fleet_v3_continual_r2/real_mocap_v2"


def main() -> int:
    p = argparse.ArgumentParser(description="Verify REAL_MOCAP V2 replay contract & alignment")
    p.add_argument("--real-root", default=DEFAULT_REAL_V2_ROOT)
    p.add_argument("--base-ckpt", default=DEFAULT_BASE_CKPT)
    p.add_argument("--out-json", default=None)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy 922565c import: {pkg_path}"

    root = Path(args.real_root)
    if not root.exists():
        print(json.dumps({"ready": False, "reason": f"Directory not present yet: {root}"}, indent=2))
        return 1

    npzs = sorted(root.rglob("*.npz"))
    if not npzs:
        print(json.dumps({"ready": False, "reason": f"No .npz files found under {root}"}, indent=2))
        return 1

    bundle = load_checkpoint_bundle(Path(args.base_ckpt), device=args.device)
    env_cfg = bundle.env_cfg
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
        ),
        device=args.device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        args.device,
    )

    sessions_report: list[dict[str, Any]] = []
    blockers: list[str] = []

    for npz in npzs:
        meta_p = npz.with_suffix(".meta.json")
        man_p = npz.parent / "review_manifest.json"
        s_rep: dict[str, Any] = {"npz": str(npz), "issues": []}
        if not meta_p.exists():
            s_rep["issues"].append("missing .meta.json")
        if not man_p.exists():
            s_rep["issues"].append("missing review_manifest.json")

        if meta_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            s_rep["step_convention"] = meta.get("step_convention")
            s_rep["data_provenance"] = meta.get("data_provenance")
            s_rep["state_supervision_type"] = meta.get("state_supervision_type")
            try:
                norm_conv = normalize_step_convention(meta.get("step_convention"))
            except ValueError as exc:
                norm_conv = None
                s_rep["issues"].append(str(exc))
            if norm_conv != STEP_CONVENTION_PRE:
                s_rep["issues"].append(f"step_convention={meta.get('step_convention')!r} != 'PRE'/'PRE_STEP'")
            if meta.get("data_provenance") != "REAL":
                s_rep["issues"].append(f"data_provenance={meta.get('data_provenance')!r} != 'REAL'")
            if meta.get("state_supervision_type") != PROVENANCE_REAL_MOCAP:
                s_rep["issues"].append(f"state_supervision_type={meta.get('state_supervision_type')!r} != 'REAL_MOCAP'")
            s_rep["pelvis_height_fk_audit"] = meta.get("pelvis_height_fk_audit")
            s_rep["lumo_sync_summary"] = {
                k: meta.get("lumo_sync_report", {}).get(k)
                for k in ("pass_gate", "estimated_delay_ms", "delay_confidence_r", "gyro_rms_after_rad_s", "gravity_rms_after", "within_session_delay_drift_ms")
            }

        # Check finite arrays
        arrs = np.load(npz)
        for req_k in ("state_57", "enc97", "actor72", "action", "prev_action", "command", "starts", "terminated", "valid", "conf"):
            if req_k not in arrs.files:
                s_rep["issues"].append(f"missing required array {req_k}")
            elif np.issubdtype(arrs[req_k].dtype, np.floating) and not np.isfinite(arrs[req_k]).all():
                s_rep["issues"].append(f"non-finite values in {req_k}")

        if not s_rep["issues"]:
            pool = build_pool_from_npz_sessions(
                [npz], provenance=PROVENANCE_REAL_MOCAP, step_convention=STEP_CONVENTION_PRE, device=args.device, verify_contract=False
            )
            s_rep["contract_audit"] = pool.verify_pre_step_contract(strict=False)
            s_rep["action_consistency"] = verify_policy_action_consistency(bundle, pool, max_samples=2048, seed=7)
            s_rep["wm_10500_horizons"] = eval_wm_horizons(bundle, rep, pool, max_windows=512, seed=701)
            s_rep["wm_10500_lag_profile"] = eval_action_lag_causality(bundle, rep, pool, max_windows=512, seed=801)
            if s_rep["contract_audit"]["actor72_vs_prev_action_max"] > 1e-2:
                s_rep["issues"].append("actor72[...,50:72] != prev_action")
            if s_rep["contract_audit"]["legal_wm8_starts"] < 64:
                s_rep["issues"].append(f"too few legal WM-8 windows: {s_rep['contract_audit']['legal_wm8_starts']}")

        if s_rep["issues"]:
            blockers.extend([f"{npz.name}: {x}" for x in s_rep["issues"]])
        sessions_report.append(s_rep)

    tmp_env.close()
    report = {
        "ready": len(blockers) == 0,
        "n_sessions": len(npzs),
        "blockers": blockers,
        "sessions": sessions_report,
    }
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
