#!/usr/bin/env python3
"""Collect Real-Style SIM Paired Datasets (GT / E1 / RTS / Comp) & Run Original SIM_REAL Data Realism Audit.

Directly imports the exact audit functions from `audit_1_2_3_4_physics_timing_rts.py` and
`audit_5_6_identifiability_coverage.py` so every metric is 100% apples-to-apples with
`SIM_REAL_DYNAMICS_DATA_AUDIT.md`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

import audit_1_2_3_4_physics_timing_rts as aud1
import audit_5_6_identifiability_coverage as aud2

from q1_supermimic.continual.realstyle_sim import (
    IDEAL_SIM_CFG,
    RealStyleSimCfg,
    collect_realstyle_paired_dataset,
    eval_policy_realstyle_closed_loop,
    load_real_command_sequences,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.complementary_imu import COMP_RTS_IMU_FC1P5_LP15_CFG
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG

DGROUP_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")


def _pool_dict_to_audit_trajs(pool_dict: dict[str, Any]) -> list[dict[str, np.ndarray]]:
    """Convert padded `(B, T_max, ...)` pool dict into per-session unpadded audit trajectory dicts."""
    s57 = pool_dict["state_57"].numpy().astype(np.float64)
    act = pool_dict["action"].numpy().astype(np.float64)
    enc97 = pool_dict["enc97"].numpy().astype(np.float64)
    cmd = pool_dict["command"].numpy().astype(np.float64)
    term = pool_dict["terminated"].numpy().astype(bool)
    trunc = pool_dict["truncated"].numpy().astype(bool)
    valid = pool_dict["valid"].numpy().astype(bool)
    cp = pool_dict["est_contact_prob"].numpy().astype(np.float64)
    slip = pool_dict["est_slip"].numpy().astype(bool)
    lengths = pool_dict["session_lengths"]
    sids = pool_dict["session_ids"]

    trajs = []
    for b, L in enumerate(lengths):
        trajs.append(
            {
                "id": str(sids[b]),
                "state_57": s57[b, :L],
                "action": act[b, :L],
                "prev_action": enc97[b, :L, 50:72],
                "enc97": enc97[b, :L],
                "motor_torque": enc97[b, :L, 72:94],
                "imu_accel": enc97[b, :L, 94:97],
                "command": cmd[b, :L],
                "terminated": term[b, :L],
                "truncated": trunc[b, :L],
                "valid": valid[b, :L],
                "est_contact_prob": cp[b, :L],
                "est_slip": slip[b, :L],
            }
        )
    return trajs


def _mask_short_segments(trajs: list[dict[str, np.ndarray]], min_len: int = 24) -> list[dict[str, np.ndarray]]:
    """Mark contiguous valid segments shorter than `min_len` as invalid so H1/H8 align cleanly."""
    out = []
    for tr in trajs:
        tr2 = dict(tr)
        v = tr["valid"].copy()
        segs = aud2.get_valid_segments(tr, min_len=min_len)
        keep = np.zeros_like(v, dtype=bool)
        for s, e in segs:
            keep[s:e] = True
        tr2["valid"] = v & keep
        out.append(tr2)
    return out


def _extract_vel_cross_gt_w_cos(
    est_tr: list[dict[str, np.ndarray]],
    est_te: list[dict[str, np.ndarray]],
    gt_tr: list[dict[str, np.ndarray]],
    gt_te: list[dict[str, np.ndarray]],
) -> dict[str, float]:
    """Compute Cross-GT B R^2 and Action Jacobian cosine W_act vs W_GT (matching recalibration report)."""
    s_tr_e = aud2.build_regression_samples(est_tr, horizon=1)
    s_te_e = aud2.build_regression_samples(est_te, horizon=1)
    s_tr_g = aud2.build_regression_samples(gt_tr, horizon=1)
    s_te_g = aud2.build_regression_samples(gt_te, horizon=1)

    X_tr_e = np.concatenate([s_tr_e["X_sh"], s_tr_e["X_pa"], s_tr_e["X_a"]], axis=1)
    X_te_e = np.concatenate([s_te_e["X_sh"], s_te_e["X_pa"], s_te_e["X_a"]], axis=1)
    X_tr_g = np.concatenate([s_tr_g["X_sh"], s_tr_g["X_pa"], s_tr_g["X_a"]], axis=1)

    Y_tr_e = s_tr_e["Y"][:, :3]  # dv_xyz
    Y_tr_g = s_tr_g["Y"][:, :3]
    Y_te_g = s_te_g["Y"][:, :3]

    W_e, mu_e, sd_e, muy_e = aud2.fit_ridge(X_tr_e, Y_tr_e, alpha=50.0)
    W_g, mu_g, sd_g, muy_g = aud2.fit_ridge(X_tr_g, Y_tr_g, alpha=50.0)

    Wa_e = W_e[-22:, :]
    Wa_g = W_g[-22:, :]

    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        return float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))

    n_te = min(len(X_te_e), len(Y_te_g))
    pred_on_gt = aud2.pred_ridge(X_te_e[:n_te], W_e, mu_e, sd_e, muy_e)
    yt = Y_te_g[:n_te]
    r2_vx = 1.0 - float(np.mean((yt[:, 0] - pred_on_gt[:, 0]) ** 2) / max(np.var(yt[:, 0]), 1e-12))
    r2_vy = 1.0 - float(np.mean((yt[:, 1] - pred_on_gt[:, 1]) ** 2) / max(np.var(yt[:, 1]), 1e-12))
    rmse_vxy = float(np.sqrt(np.mean((yt[:, :2] - pred_on_gt[:, :2]) ** 2)))
    return {
        "W_act_cos_vx": round(_cos(Wa_e[:, 0], Wa_g[:, 0]), 4),
        "W_act_cos_vy": round(_cos(Wa_e[:, 1], Wa_g[:, 1]), 4),
        "W_act_cos_vz": round(_cos(Wa_e[:, 2], Wa_g[:, 2]), 4),
        "cross_gt_r2_dvx": round(r2_vx, 4),
        "cross_gt_r2_dvy": round(r2_vy, 4),
        "cross_gt_rmse_dvxy": round(rmse_vxy, 5),
    }


def run_full_realism_audit(
    train_pools: dict[str, dict[str, Any]],
    holdout_pools: dict[str, dict[str, Any]],
    *,
    label: str,
    out_json: Path,
    include_mlp: bool = False,
) -> dict[str, Any]:
    """Run complete Section 4 Data Realism Acceptance Audit comparing GT / E1 / RTS / Comp vs REAL & h6_rts."""
    print(f"\n=== [Data Realism Audit: {label}] ===", flush=True)
    mj_fk = aud1.build_mujoco_fk()

    tr_trajs = {k: _pool_dict_to_audit_trajs(v) for k, v in train_pools.items()}
    ho_trajs = {k: _pool_dict_to_audit_trajs(v) for k, v in holdout_pools.items()}

    # 1. 50 Hz physics, actuator transfer function, IMU consistency, standing & stance-foot residual
    phys_rts = aud1.compute_dataset_physics_and_timing_50hz(f"{label}_rts", tr_trajs["sim_rts"], mj_fk)
    phys_comp = aud1.compute_dataset_physics_and_timing_50hz(f"{label}_comp", tr_trajs["sim_comp"], mj_fk)
    phys_gt = aud1.compute_dataset_physics_and_timing_50hz(f"{label}_gt", tr_trajs["sim_gt"], mj_fk)

    # 2. Estimator velocity error & transient fidelity vs independent GT (on train + holdout combined)
    vel_vs_gt = {}
    for est_k in ("sim_e1", "sim_rts", "sim_comp"):
        vel_vs_gt[est_k] = aud1.compare_vel_pair(
            tr_trajs["sim_gt"] + ho_trajs["sim_gt"],
            tr_trajs[est_k] + ho_trajs[est_k],
            f"{label}_{est_k}_vs_gt",
        )
    vel_comp_vs_rts = aud1.compare_vel_pair(
        tr_trajs["sim_rts"] + ho_trajs["sim_rts"],
        tr_trajs["sim_comp"] + ho_trajs["sim_comp"],
        f"{label}_comp_vs_rts",
    )

    # 3. Action identifiability (strict full-session holdout: train -> holdout4)
    ident = {}
    cross_gt_w = {}
    tr_trajs_id = {k: _mask_short_segments(v, min_len=24) for k, v in tr_trajs.items()}
    ho_trajs_id = {k: _mask_short_segments(v, min_len=24) for k, v in ho_trajs.items()}
    for k in ("sim_gt", "sim_e1", "sim_rts", "sim_comp"):
        ident[k] = aud2.run_identifiability_suite(
            f"{label}_{k}",
            tr_trajs_id[k],
            ho_trajs_id[k],
            run_mlp=include_mlp,
            save_prefix=None,
        )
        if k != "sim_gt":
            cross_gt_w[k] = _extract_vel_cross_gt_w_cos(
                tr_trajs_id[k], ho_trajs_id[k], tr_trajs_id["sim_gt"], ho_trajs_id["sim_gt"]
            )

    # 4. Coverage, autocorrelation tau_int, N_eff, and z_slow / z_fast / action kNN overlap vs dg_rts & real_train22
    cov_rts = aud2.compute_coverage_and_stats(f"{label}_rts", tr_trajs["sim_rts"])
    cov_comp = aud2.compute_coverage_and_stats(f"{label}_comp", tr_trajs["sim_comp"])

    zs_rs, zf_rs = aud2.extract_slow_fast_latents(tr_trajs["sim_rts"], DGROUP_CKPT, max_samples=2500)
    dg_rts_trajs = aud2.load_pt_trajs(aud2.PATHS["dg_rts"], max_b=36)
    zs_dg, zf_dg = aud2.extract_slow_fast_latents(dg_rts_trajs, DGROUP_CKPT, max_samples=2500)
    real_splits = aud2.load_real_splits()
    zs_r22, zf_r22 = aud2.extract_slow_fast_latents(real_splits["train"], DGROUP_CKPT, max_samples=2500)

    def _collect_arr(trajs: list[dict[str, np.ndarray]], key: str) -> np.ndarray:
        return np.concatenate([t[key][t["valid"]] for t in trajs], axis=0)

    act_rs = _collect_arr(tr_trajs["sim_rts"], "action")
    act_dg = _collect_arr(dg_rts_trajs, "action")
    act_r22 = _collect_arr(real_splits["train"], "action")

    overlap = {
        "realstyle_to_dg_rts": {
            "z_slow": aud2.knn_overlap_distance(zs_dg, zs_rs),
            "z_fast": aud2.knn_overlap_distance(zf_dg, zf_rs),
            "action": aud2.knn_overlap_distance(act_dg, act_rs),
        },
        "realstyle_to_real_train22": {
            "z_slow": aud2.knn_overlap_distance(zs_r22, zs_rs),
            "z_fast": aud2.knn_overlap_distance(zf_r22, zf_rs),
            "action": aud2.knn_overlap_distance(act_r22, act_rs),
        },
        "real_train22_to_dg_rts_ref": {
            "z_slow": aud2.knn_overlap_distance(zs_dg, zs_r22),
            "z_fast": aud2.knn_overlap_distance(zf_dg, zf_r22),
            "action": aud2.knn_overlap_distance(act_dg, act_r22),
        },
        "latent_eff_rank": {
            "realstyle_z_slow": aud2.compute_effective_rank(zs_rs),
            "realstyle_z_fast": aud2.compute_effective_rank(zf_rs),
            "real22_z_slow": aud2.compute_effective_rank(zs_r22),
            "dg_rts_z_slow": aud2.compute_effective_rank(zs_dg),
        },
    }

    # Load reference numbers from original audit JSONs for side-by-side summary
    ref_p1 = json.loads(Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part1_physics_timing_rts.json").read_text())
    ref_p2 = json.loads(Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part2_identifiability_coverage.json").read_text())

    report = {
        "label": label,
        "physics_50hz": {"sim_gt": phys_gt, "sim_rts": phys_rts, "sim_comp": phys_comp},
        "vel_vs_gt": vel_vs_gt,
        "vel_comp_vs_rts": vel_comp_vs_rts,
        "identifiability": ident,
        "cross_gt_action_jacobian": cross_gt_w,
        "coverage": {"sim_rts": cov_rts, "sim_comp": cov_comp},
        "latent_and_action_overlap": overlap,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    def _json_default(o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return str(o)

    out_json.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")

    # Concise console comparison table against REAL & h6_rts
    fr = phys_rts["freq_response_50hz"].get("tau_pd_act_to_eff")
    fr_r22 = ref_p1["sec2_sec4_50hz_physics"]["real_train22"]["freq_response_50hz"]["tau_pd_act_to_eff"]
    fr_h6 = ref_p1["sec2_sec4_50hz_physics"]["h6_gt"]["freq_response_50hz"]["tau_pd_act_to_eff"]
    if fr and "2-5Hz" in fr and "5-12Hz" in fr:
        print(f"  [Actuator 2-5Hz gain/phase]  RS={fr['2-5Hz']['gain_legs12_mean']:.3f}/{fr['2-5Hz']['phase_deg_legs12_mean']:.1f}° | REAL22={fr_r22['2-5Hz']['gain_legs12_mean']:.3f}/{fr_r22['2-5Hz']['phase_deg_legs12_mean']:.1f}° | h6={fr_h6['2-5Hz']['gain_legs12_mean']:.3f}/{fr_h6['2-5Hz']['phase_deg_legs12_mean']:.1f}°")
        print(f"  [Actuator 5-12Hz gain/phase] RS={fr['5-12Hz']['gain_legs12_mean']:.3f}/{fr['5-12Hz']['phase_deg_legs12_mean']:.1f}° | REAL22={fr_r22['5-12Hz']['gain_legs12_mean']:.3f}/{fr_r22['5-12Hz']['phase_deg_legs12_mean']:.1f}° | h6={fr_h6['5-12Hz']['gain_legs12_mean']:.3f}/{fr_h6['5-12Hz']['phase_deg_legs12_mean']:.1f}°")
    else:
        print(f"  [Actuator freq_response] skipped (segments shorter than nperseg=128; keys={list(phys_rts['freq_response_50hz'].keys())})")

    imu_rs = phys_rts["root_imu_accel_consistency"]
    imu_r22 = ref_p1["sec2_sec4_50hz_physics"]["real_train22"]["root_imu_accel_consistency"]
    print(f"  [IMU a_b vs specForce R2 ax/ay/az] RS={imu_rs['ax']['vs_specific_force_r2']:.3f}/{imu_rs['ay']['vs_specific_force_r2']:.3f}/{imu_rs['az']['vs_specific_force_r2']:.3f} | REAL22={imu_r22['ax']['vs_specific_force_r2']:.3f}/{imu_r22['ay']['vs_specific_force_r2']:.3f}/{imu_r22['az']['vs_specific_force_r2']:.3f}")

    for ek in ("sim_e1", "sim_rts", "sim_comp"):
        vg = vel_vs_gt[ek]["per_axis"]
        hg = vel_vs_gt[ek]["horizon_state_change_rmse"]
        cg = cross_gt_w[ek]
        print(
            f"  [Vel vs GT {ek:8s}] vx_rmse={vg['vx']['rmse']:.4f} vy_rmse={vg['vy']['rmse']:.4f} | "
            f"dvx_rmse={vg['vx']['dv_rmse_mps']:.4f} (r={vg['vx']['dv_r']:.3f}, amp={vg['vx']['dv_amp_std_ratio']:.3f}) | "
            f"H8_dvx={hg['H8']['dvx_rmse']:.4f} | W_cos(vx/vy)={cg['W_act_cos_vx']:.3f}/{cg['W_act_cos_vy']:.3f}"
        )

    for k in ("sim_gt", "sim_e1", "sim_rts", "sim_comp"):
        rg = ident[k]["ridge_h1"]
        a1_vx = rg["A1_state_hist_prev_act"]["metrics"]["dvx"]["r2"]
        b_vx = rg["B_plus_action_t"]["metrics"]["dvx"]["r2"]
        a1_all = rg["A1_state_hist_prev_act"]["metrics"]["dv_xyz"]["r2"]
        b_all = rg["B_plus_action_t"]["metrics"]["dv_xyz"]["r2"]
        sh_all = rg["B_state_matched_action_shuffle"]["metrics"]["dv_xyz"]["r2"]
        a1_dq = rg["A1_state_hist_prev_act"]["metrics"]["ddq_vel_legs12"]["r2"]
        b_dq = rg["B_plus_action_t"]["metrics"]["ddq_vel_legs12"]["r2"]
        col = ident[k]["state_action_collinearity"]["s_hist4_plus_prev_act"]
        loc = ident[k]["local_identifiability"]
        print(
            f"  [Ident {k:8s}] dvx A1->B={a1_vx:.3f}->{b_vx:.3f} (dR2={b_vx-a1_vx:+.4f}) | "
            f"dv A1->B={a1_all:.3f}->{b_all:.3f} (shuf={sh_all:.3f}, drop={sh_all-b_all:+.3f}) | "
            f"ddq dR2={b_dq-a1_dq:+.4f} | R2(s,h->a)={col['r2_legs12_mean']:.3f} loc_a_std={loc['knn16_local_act_std_legs12_mean']:.3f}"
        )
    z_dg = overlap["realstyle_to_dg_rts"]["z_slow"]["qry_inside_ref_p95_frac"] * 100.0
    z_r22 = overlap["realstyle_to_real_train22"]["z_slow"]["qry_inside_ref_p95_frac"] * 100.0
    slip_pct = (cov_rts["anomalies_and_saturation"].get("est_slip_any_frac") or 0.0) * 100.0
    print(
        f"  [Coverage/Neff] valid={cov_rts['valid_frames']} | tau_int(vb/act)={cov_rts['autocorr_time_frames']['v_b']:.1f}/{cov_rts['autocorr_time_frames']['action']:.1f} | "
        f"Neff(vb/act)={cov_rts['effective_independent_samples_neff']['by_vb_acf']}/{cov_rts['effective_independent_samples_neff']['by_action_acf']} | "
        f"da_rms_leg={cov_rts['action_stats']['da_rms_legs12_mean']:.3f} | slip={slip_pct:.1f}% | "
        f"z_slow ovlp(->dg_rts / ->real22)={z_dg:.1f}% / {z_r22:.1f}%"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect Real-Style SIM paired datasets & run realism audit.")
    ap.add_argument("--condition", type=str, required=True, choices=("heavy6kg", "rear_pendulum_2p5kg", "front_pendulum_2p5kg", "unloaded"))
    ap.add_argument("--scale", type=str, default="scale_a", choices=("scale_a", "scale_b"))
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT / "datasets")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--ideal", action="store_true", help="Use IDEAL_SIM_CFG (ablation/check).")
    ap.add_argument("--skip-baseline-eval", action="store_true")
    ap.add_argument("--include-mlp", action="store_true")
    ap.add_argument("--rts-device", type=str, default="cpu", help="Device for 200Hz RTS/Comp (cpu is faster for B=1).")
    ap.add_argument("--audit-only", action="store_true", help="Skip collection and audit already-saved datasets.")
    args = ap.parse_args()

    cfg = IDEAL_SIM_CFG if args.ideal else RealStyleSimCfg()
    cond_dir = args.out_dir / f"{args.condition}_{args.scale}"
    cond_dir.mkdir(parents=True, exist_ok=True)

    if args.audit_only:
        tr_pools = {
            k: torch.load(cond_dir / f"{args.condition}_{args.scale}_train_{k}.pt", map_location="cpu", weights_only=False)
            for k in ("sim_gt", "sim_e1", "sim_rts", "sim_comp")
        }
        ho_pools = {
            k: torch.load(cond_dir / f"{args.condition}_{args.scale}_holdout4_{k}.pt", map_location="cpu", weights_only=False)
            for k in ("sim_gt", "sim_e1", "sim_rts", "sim_comp")
        }
        run_full_realism_audit(
            tr_pools,
            ho_pools,
            label=f"{args.condition}_{args.scale}",
            out_json=cond_dir / f"realism_audit_{args.condition}_{args.scale}.json",
            include_mlp=args.include_mlp,
        )
        return

    bundle = load_checkpoint_bundle(DGROUP_CKPT, device=args.device)

    if not args.skip_baseline_eval:
        t0 = time.time()
        ev = eval_policy_realstyle_closed_loop(bundle, args.condition, cfg=cfg, device=args.device)
        (cond_dir / "dgroup_baseline_realstyle_eval.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        print(f"[Baseline RealStyle Eval {args.condition}] ({time.time()-t0:.1f}s): {ev['summary']}", flush=True)

    # Collect train split (replaying real commands)
    t0 = time.time()
    tr_seqs = load_real_command_sequences(args.scale, condition=args.condition)
    print(f"[Collect] {args.condition} / {args.scale}: {len(tr_seqs)} sessions, {sum(s['n_steps'] for s in tr_seqs)} frames...", flush=True)
    tr_res = collect_realstyle_paired_dataset(
        bundle, args.condition, tr_seqs, cfg=cfg, seed=args.seed, device=args.device, rts_device=args.rts_device
    )
    print(f"  Train collected in {time.time()-t0:.1f}s | meta={ {k:v for k,v in tr_res['meta'].items() if k!='realstyle_cfg'} }", flush=True)

    # Collect holdout4 split (replaying real holdout4 commands on SAME target load)
    t1 = time.time()
    ho_seqs = load_real_command_sequences("holdout4", condition=args.condition)
    ho_res = collect_realstyle_paired_dataset(
        bundle, args.condition, ho_seqs, cfg=cfg, seed=args.seed + 5000, device=args.device, rts_device=args.rts_device
    )
    print(f"  Holdout4 collected in {time.time()-t1:.1f}s | meta={ {k:v for k,v in ho_res['meta'].items() if k!='realstyle_cfg'} }", flush=True)

    # Save paired datasets independently
    for split_name, res in (("train", tr_res), ("holdout4", ho_res)):
        for k, pdict in res["pools"].items():
            torch.save(pdict, cond_dir / f"{args.condition}_{args.scale}_{split_name}_{k}.pt")
        (cond_dir / f"{args.condition}_{args.scale}_{split_name}_meta.json").write_text(
            json.dumps(res["meta"], indent=2), encoding="utf-8"
        )

    # Run full original SIM_REAL Data Realism Audit
    run_full_realism_audit(
        tr_res["pools"],
        ho_res["pools"],
        label=f"{args.condition}_{args.scale}",
        out_json=cond_dir / f"realism_audit_{args.condition}_{args.scale}.json",
        include_mlp=args.include_mlp,
    )


if __name__ == "__main__":
    main()
