#!/usr/bin/env python3
"""Step 3 Task 1: Disjoint Velocity Supervision Benchmark & Standard Pool Ingestion Gate.

1. Compares `RTS_adapt_s15`, `Comp_fc1p5_lp15` (legacy ref), and `Comp_fc1p5_disjoint`
   (22 Hz anti-ringing LP on 200 Hz raw debiased IMU accel + strictly disjoint [t, t+20ms]
   trapezoidal integration + < 1.5 Hz RTS complementary fusion; plus causal & order-4 checks) on:
     (a) All 4 clean LuMo optical mocap real-robot sessions (`Gold-2` + `Secondary-2`);
     (b) 12 x 10 s `E_group_sym_locked` Real-Style 200 Hz trajectories (exact SIM_GT reference).
2. Evaluates `H8 Δv_xy RMSE`, `Model A1 R^2`, `dvx ΔR^2`, state-matched Shuffle drop, and
   Cross-GT Jacobian cosine, then locks the primary velocity estimator by strict rule:
     Select `Comp_fc1p5_disjoint` iff `A1 R^2 < 0.65` AND mocap `H8 Δv_xy RMSE < RTS_adapt_s15`;
     otherwise lock `RTS_adapt_s15`.
3. Unit-tests `real_ingest.py` (`>8 ms` stale filtering, fallen/prone frame filtering,
   `rts_chunk_id` zero seam crossings, 2x mirror symmetry, and LOSO identifiability gate).

Saves outputs to `/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe/task1_vel_select/`.
"""
from __future__ import annotations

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
sys.path.insert(
    0, "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/ubuntu_bridge"
)

from fleet_locomotion.contract import DEFAULT_JOINT_POS
from fleet_locomotion.lumo_sync import (
    ClockMapEstimate,
    SyncThresholds,
    analyze_lumo_time_sync,
    load_clock_map_json,
    reconstruct_lumo_pelvis_trajectory,
)
from fleet_locomotion.replay_adapter import (
    check_applied_action_consistency_detailed,
    extract_high_rate_imu_stream,
    load_staged_session,
)
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.real_ingest import (
    audit_pool_identifiability_loso,
    audit_pool_seams_and_contracts,
    build_clean_pool_from_q1bin_dir,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
    build_realstyle_mjmodel,
)
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_RTS_IMU_FC1P5_DISJOINT_CFG,
    COMP_RTS_IMU_FC1P5_LP15_CFG,
    CompIMUCfg,
    fuse_complementary_imu_200hz,
)
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG, run_e1_rts_200hz_torch
from recalibrate_real_velocity_supervision import (
    eval_action_identifiability_cv,
    eval_vs_reference,
    extract_200hz_stream_from_q1bin_session,
    quat_wxyz_to_rotmat_batch,
)
from run_ppo_wm_predeploy_acceptance import load_lightweight_policy

E_SYM_LOCKED_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt"
)
OUT_DIR = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe/task1_vel_select"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


COMP_DISJOINT_ORD4_CFG = CompIMUCfg(
    name="Comp_fc1p5_disjoint_ord4",
    rts_cfg=RTS_ADAPT_S15_CFG,
    fc_cross_hz=1.5,
    fc_high_lp_hz=None,
    filter_order=4,
    fs_hz=200.0,
    max_gap_s=0.05,
    acc_lp_hz=22.0,
    acc_lp_order=4,
    acc_lp_causal=False,
    disjoint_50hz_integrate=True,
)
COMP_DISJOINT_CAUSAL_CFG = CompIMUCfg(
    name="Comp_fc1p5_disjoint_causal",
    rts_cfg=RTS_ADAPT_S15_CFG,
    fc_cross_hz=1.5,
    fc_high_lp_hz=None,
    filter_order=4,
    fs_hz=200.0,
    max_gap_s=0.05,
    acc_lp_hz=22.0,
    acc_lp_order=2,
    acc_lp_causal=True,
    disjoint_50hz_integrate=True,
)

CANDIDATES: dict[str, CompIMUCfg | None] = {
    "RTS_adapt_s15": None,
    "Comp_fc1p5_lp15": COMP_RTS_IMU_FC1P5_LP15_CFG,
    "Comp_fc1p5_disjoint": COMP_RTS_IMU_FC1P5_DISJOINT_CFG,
    "Comp_fc1p5_disjoint_ord4": COMP_DISJOINT_ORD4_CFG,
    "Comp_fc1p5_disjoint_causal": COMP_DISJOINT_CAUSAL_CFG,
}


def run_candidates_on_stream(stream: dict[str, np.ndarray], device: str = "cpu") -> dict[str, np.ndarray]:
    ci = stream["ci_50"]
    B = stream["q_200"].shape[0]
    rts = run_e1_rts_200hz_torch(
        t_200=stream["t_200"],
        q_200=stream["q_200"],
        dq_200=stream["dq_200"],
        w_b_200=stream["w_b_200"],
        a_b_200=stream["a_b_200"],
        quat_200=stream["quat_200"],
        reset_200=stream["reset_200"],
        cfg=RTS_ADAPT_S15_CFG,
        device=device,
        dtype=torch.float64,
    )
    v_w_rts = rts["v_w_sm"].cpu().numpy()
    v_b_rts = rts["v_b_sm"].cpu().numpy()
    R_sm = rts["R_sm"].cpu().numpy()
    ba_sm = rts["ba_sm"].cpu().numpy()
    brk = np.asarray(stream["reset_200"], dtype=bool) | rts["reinit_200"].cpu().numpy().astype(bool)

    def _sub(vb_200: np.ndarray) -> np.ndarray:
        return vb_200[:, ci, :] if ci.ndim == 1 else np.stack([vb_200[b, ci[b]] for b in range(B)], axis=0)

    out: dict[str, np.ndarray] = {"RTS_adapt_s15": _sub(v_b_rts)}
    for cname, cfg in CANDIDATES.items():
        if cfg is None:
            continue
        _, vb_comp = fuse_complementary_imu_200hz(
            t_200=stream["t_200"],
            a_b_200=stream["a_b_200"],
            R_sm_200=R_sm,
            ba_sm_200=ba_sm,
            v_w_anchor_200=v_w_rts,
            reset_or_reinit_200=brk,
            cfg=cfg,
        )
        out[cname] = _sub(vb_comp)
    return out


def load_4_clean_lumo_sessions() -> list[dict[str, Any]]:
    cm_v2 = ClockMapEstimate(
        offset_s=3109.854904,
        slope=1.0,
        drift_ppm=0.0,
        median_rtt_ms=7.767,
        uncertainty_ms=3.884,
        num_samples=20,
        valid=True,
        source="same_boot_persistent_ssh_recovery",
    )
    specs = [
        ("ep1_549052", "gold_v2", Path("/root/autodl-tmp/fleet_v3_continual_r2/raw_sessions/q1_01/q1_ep1_1796549052422"), cm_v2),
        ("ep2_549178", "gold_v2", Path("/root/autodl-tmp/fleet_v3_continual_r2/raw_sessions/q1_01/q1_ep2_1796549178320"), cm_v2),
        ("ep2_569597", "secondary", Path("/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/parity_fixtures/q1_ep2_1796569597376"), None),
        ("ep3_569614", "secondary", Path("/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/parity_fixtures/q1_ep3_1796569614336"), None),
    ]
    out = []
    for tag, tier, sdir, cm_override in specs:
        print(f"  [Mocap] Processing {tag} ({tier})...", flush=True)
        sess = load_staged_session(sdir, verify_checksums=False, load_lumo=True)
        imu_hr = extract_high_rate_imu_stream(sess)
        cm = cm_override if cm_override is not None else load_clock_map_json(sdir)
        t_pol = sess.tick_mono_ns * 1e-9
        t_lumo_rx = sess.l_rx_mono_ns * 1e-9
        lumo_cam = sess.l_cam_us if sess.l_cam_us.size == sess.l_rx_mono_ns.size else None
        rep = analyze_lumo_time_sync(
            imu_t_s=imu_hr["t_q1_s"], imu_gyro_b=imu_hr["gyro_b"], imu_quat_wxyz=imu_hr["quat_wxyz"],
            lumo_rx_t_s=t_lumo_rx, lumo_quat_wxyz=sess.l_quat_4, lumo_pos_w=sess.l_pos_3,
            lumo_cam_us=lumo_cam, lumo_frame_id=sess.l_frame_id, lumo_tracking_valid=sess.l_valid,
            clock_map=cm, thresholds=SyncThresholds(),
        )
        tau_s = float(rep.estimated_delay_ms) * 1e-3
        rec10 = reconstruct_lumo_pelvis_trajectory(
            t_query_q1_s=t_pol, lumo_rx_t_s=t_lumo_rx, lumo_pos_w=sess.l_pos_3, lumo_quat_wxyz=sess.l_quat_4,
            lumo_cam_us=lumo_cam, lumo_valid=sess.l_valid, clock_map=cm, delay_s=tau_s,
            imu_t_q1_s=imu_hr["t_q1_s"], imu_gyro_b=imu_hr["gyro_b"], imu_lin_acc_b=imu_hr["lin_acc_b"],
            query_imu_gyro_b=sess.obs_72[:, 3:6].astype(np.float64), query_imu_acc_b=sess.imu_acc_3.astype(np.float64),
            untrusted_intervals_s=rep.untrusted_intervals_s, max_gap_s=0.05, pos_cutoff_hz=10.0, so3_imu_tau_s=0.10,
        )
        rec20 = reconstruct_lumo_pelvis_trajectory(
            t_query_q1_s=t_pol, lumo_rx_t_s=t_lumo_rx, lumo_pos_w=sess.l_pos_3, lumo_quat_wxyz=sess.l_quat_4,
            lumo_cam_us=lumo_cam, lumo_valid=sess.l_valid, clock_map=cm, delay_s=tau_s,
            imu_t_q1_s=imu_hr["t_q1_s"], imu_gyro_b=imu_hr["gyro_b"], imu_lin_acc_b=imu_hr["lin_acc_b"],
            query_imu_gyro_b=sess.obs_72[:, 3:6].astype(np.float64), query_imu_acc_b=sess.imu_acc_3.astype(np.float64),
            untrusted_intervals_s=rep.untrusted_intervals_s, max_gap_s=0.05, pos_cutoff_hz=20.0, so3_imu_tau_s=0.10,
        )
        act_ok, _, _, _, _ = check_applied_action_consistency_detailed(sess)
        valid = rec10["valid"] & sess.valid_policy & act_ok
        R10 = quat_wxyz_to_rotmat_batch(rec10["q_w"])
        R20 = quat_wxyz_to_rotmat_batch(rec20["q_w"])
        vb_gt10 = np.einsum("tji,tj->ti", R10, rec10["v_w"])
        vb_gt20 = np.einsum("tji,tj->ti", R20, rec20["v_w"])

        stream200 = extract_200hz_stream_from_q1bin_session(sess)
        cand_vb = run_candidates_on_stream(stream200, device="cpu")
        vels = {"MOCAP_GT_10Hz": vb_gt10, "MOCAP_GT_20Hz": vb_gt20}
        for k, v in cand_vb.items():
            vels[k] = v[0]

        out.append({
            "tag": tag,
            "tier": tier,
            "valid": valid,
            "g_b": sess.obs_72[:, 0:3].astype(np.float64),
            "w_b": sess.obs_72[:, 3:6].astype(np.float64),
            "q": sess.obs_72[:, 6:28].astype(np.float64) + DEFAULT_JOINT_POS[None, :],
            "dq": sess.obs_72[:, 28:50].astype(np.float64),
            "action": sess.proc_action_22.astype(np.float64),
            "prev_action": sess.obs_72[:, 50:72].astype(np.float64),
            "command": sess.command_3.astype(np.float64),
            "vels": vels,
        })
    return out


def collect_esym_realstyle_200hz_benchmark(n_trajs: int = 8, steps_per_traj: int = 500) -> list[dict[str, Any]]:
    """Collect 8 x 10 s `E_group_sym_locked` Real-Style 200 Hz streams with exact SIM_GT velocity."""
    print(f"  [E_sym] Collecting {n_trajs} x {steps_per_traj*0.02:.0f}s Real-Style 200Hz streams...", flush=True)
    pol = load_lightweight_policy(E_SYM_LOCKED_CKPT, device="cpu")
    cfg = RealStyleSimCfg(enabled=True)
    model = build_realstyle_mjmodel("rear_pendulum_2p5kg", cfg=cfg)

    T50 = steps_per_traj
    T200 = T50 * 4 + 1
    t_200 = np.zeros((n_trajs, T200), dtype=np.float64)
    q_200 = np.zeros((n_trajs, T200, 22), dtype=np.float64)
    dq_200 = np.zeros((n_trajs, T200, 22), dtype=np.float64)
    w_b_200 = np.zeros((n_trajs, T200, 3), dtype=np.float64)
    a_b_200 = np.zeros((n_trajs, T200, 3), dtype=np.float64)
    quat_200 = np.zeros((n_trajs, T200, 4), dtype=np.float64)
    quat_200[:, :, 0] = 1.0
    a_b_200[:, :, 2] = 9.81
    reset_200 = np.zeros((n_trajs, T200), dtype=bool)
    reset_200[:, 0] = True
    for s in range(T200):
        t_200[:, s] = s * 0.005

    L_s = int(pol.slow_enc.history_length)
    L_f = int(pol.fast_enc.history_length)
    H_a = int(pol.history_length)
    ctx_int = 24
    all_idx = torch.arange(1, dtype=torch.long)

    sessions_raw: list[dict[str, Any]] = []
    # Mix of smooth step & ramp omnidirectional commands + mild OU excitation (matching real-style target data)
    for b in range(n_trajs):
        rng = np.random.default_rng(7001 + b * 17)
        stepper = RealStyleQ1Stepper(model, cfg, seed=8001 + b * 23)
        f0 = stepper.reset()
        q_200[b, 0] = f0["q"]
        dq_200[b, 0] = f0["dq"]
        w_b_200[b, 0] = f0["w_b"]
        a_b_200[b, 0] = f0["a_b"]
        quat_200[b, 0] = f0["quat"]
        smoother = CausalContextSmoother(
            1,
            pol.slow_enc.output_dim,
            enabled=pol.slow_enc.cfg.context_smoothing_enabled,
            beta=pol.slow_enc.cfg.context_smoothing_beta,
            num_anchors=pol.slow_enc.cfg.context_smoothing_num_anchors,
            device="cpu",
        )
        obs_hist = np.zeros((1, H_a, 72), dtype=np.float32)
        enc_hist = np.zeros((1, L_s, 97), dtype=np.float32)
        enc_mask = np.zeros((1, L_s), dtype=bool)
        z_slow = torch.zeros((1, pol.slow_enc.output_dim), dtype=torch.float32)

        # Build 2 s command segments covering fwd/bwd/lat/yaw/stand
        cmds = np.zeros((T50, 3), dtype=np.float32)
        for seg_i in range(0, T50, 100):
            mode = (b + seg_i // 100) % 6
            if mode == 0:
                c = (0.55, 0.0, 0.0)
            elif mode == 1:
                c = (-0.40, 0.0, 0.0)
            elif mode == 2:
                c = (0.0, 0.35, 0.0)
            elif mode == 3:
                c = (0.0, -0.35, 0.0)
            elif mode == 4:
                c = (0.0, 0.0, 0.55 if (b % 2 == 0) else -0.55)
            else:
                c = (0.0, 0.0, 0.0)
            cmds[seg_i : min(T50, seg_i + 100)] = c

        g_b_arr = np.zeros((T50, 3), dtype=np.float64)
        w_b_arr = np.zeros((T50, 3), dtype=np.float64)
        q_arr = np.zeros((T50, 22), dtype=np.float64)
        dq_arr = np.zeros((T50, 22), dtype=np.float64)
        act_arr = np.zeros((T50, 22), dtype=np.float64)
        pact_arr = np.zeros((T50, 22), dtype=np.float64)
        v_gt_arr = np.zeros((T50, 3), dtype=np.float64)
        valid_arr = np.ones(T50, dtype=bool)
        ou = np.zeros(12, dtype=np.float64)

        for t in range(T50):
            obs72, enc97, sf, is_stale = stepper.get_onboard_obs(allow_stale=(t > 0))
            s57 = stepper.get_true_state57()
            R_true = _quat_to_rotmat(s57[3:7])
            v_gt_arr[t] = R_true.T @ s57[29:32]
            g_b_arr[t] = obs72[0:3]
            w_b_arr[t] = obs72[3:6]
            q_arr[t] = s57[7:29]
            dq_arr[t] = s57[35:57]
            pact_arr[t] = obs72[50:72]
            if is_stale or obs72[2] > -0.70:
                valid_arr[t] = False

            if t == 0:
                obs_hist[0, :] = obs72[None, :]
                enc_hist[0, :] = enc97[None, :]
                enc_mask[0, :] = False
                enc_mask[0, -1] = True
            else:
                obs_hist[0, :-1] = obs_hist[0, 1:]
                obs_hist[0, -1] = obs72
                enc_hist[0, :-1] = enc_hist[0, 1:]
                enc_hist[0, -1] = enc97
                enc_mask[0, :-1] = enc_mask[0, 1:]
                enc_mask[0, -1] = True

            et = torch.from_numpy(enc_hist)
            mt = torch.from_numpy(enc_mask)
            with torch.no_grad():
                if t == 0 or (t % ctx_int == 0):
                    z_raw = pol.slow_enc(et, mt).float()
                    z_slow = smoother.push_and_compute(all_idx, z_raw)
                z_fast = pol.fast_enc(et[:, -L_f:], mt[:, -L_f:]).float()
                obs_d = {
                    "history": torch.from_numpy(obs_hist),
                    "command": torch.from_numpy(cmds[t]).unsqueeze(0),
                    "context": torch.cat([z_slow, z_fast], dim=-1),
                }
                a_det = pol.actor(obs_d)[0].float().numpy().astype(np.float64)
            # Small smooth OU perturbation on legs12 matching Task 2 exploration
            ou = 0.72 * ou + 0.06 * np.sqrt(1.0 - 0.72 * 0.72) * rng.normal(0.0, 1.0, size=12)
            a_exec = a_det.copy()
            a_exec[:12] += np.clip(ou, -0.12, 0.12)
            a_exec = np.clip(a_exec, -pol.action_bound, pol.action_bound)
            act_arr[t] = a_exec

            step_out = stepper.step_50hz(a_exec, action_scale=pol.action_scale, action_bound=pol.action_bound)
            i0 = t * 4 + 1
            q_200[b, i0 : i0 + 4] = step_out["sub_q"]
            dq_200[b, i0 : i0 + 4] = step_out["sub_dq"]
            w_b_200[b, i0 : i0 + 4] = step_out["sub_w_b"]
            a_b_200[b, i0 : i0 + 4] = step_out["sub_a_b"]
            quat_200[b, i0 : i0 + 4] = step_out["sub_quat"]

            if step_out["terminated"]:
                valid_arr[max(0, t - 5) :] = False
                if i0 + 4 < T200:
                    reset_200[b, i0 + 4] = True
                break

        sessions_raw.append({
            "tag": f"esym_rear2p5_ep{b}",
            "valid": valid_arr,
            "g_b": g_b_arr,
            "w_b": w_b_arr,
            "q": q_arr,
            "dq": dq_arr,
            "action": act_arr,
            "prev_action": pact_arr,
            "command": cmds.astype(np.float64),
            "v_gt": v_gt_arr,
        })

    ci_50 = np.arange(T50, dtype=np.int64) * 4
    stream = {
        "t_200": t_200,
        "q_200": q_200,
        "dq_200": dq_200,
        "w_b_200": w_b_200,
        "a_b_200": a_b_200,
        "quat_200": quat_200,
        "reset_200": reset_200,
        "ci_50": ci_50,
    }
    cand_vb = run_candidates_on_stream(stream, device="cuda:0" if torch.cuda.is_available() else "cpu")
    out = []
    for b, sr in enumerate(sessions_raw):
        vels = {"SIM_GT": sr.pop("v_gt")}
        for k, v in cand_vb.items():
            vels[k] = v[b]
        sr["vels"] = vels
        out.append(sr)
    return out


def main() -> None:
    t0 = time.time()
    print("=== Step 3 Task 1: Disjoint Velocity Supervision Benchmark ===", flush=True)
    mocap_all4 = load_4_clean_lumo_sessions()
    mocap_gold2 = [s for s in mocap_all4 if s["tier"] == "gold_v2"]
    esym_trajs = collect_esym_realstyle_200hz_benchmark(n_trajs=8, steps_per_traj=500)

    # Full-session LOSO folds
    folds_m4 = [([j for j in range(4) if j != i], [i]) for i in range(4)]
    folds_e8 = [([j for j in range(8) if j != i], [i]) for i in range(8)]

    # Ground-truth reference Jacobians for cosine comparison
    gt_m4_id, gt_m4_W = eval_action_identifiability_cv(mocap_all4, "MOCAP_GT_10Hz", folds=folds_m4)
    gt_e8_id, gt_e8_W = eval_action_identifiability_cv(esym_trajs, "SIM_GT", folds=folds_e8)
    print(
        f"  [GT Ref] Mocap4_GT10 A1_R2={gt_m4_id['self_dv_A1_r2']:.4f} dvx_dR2={gt_m4_id['self_dvx_delta_r2']:+.4f} "
        f"|| Esym_SIM_GT A1_R2={gt_e8_id['self_dv_A1_r2']:.4f} dvx_dR2={gt_e8_id['self_dvx_delta_r2']:+.4f}",
        flush=True,
    )

    results: dict[str, Any] = {
        "ground_truth_ref": {
            "mocap_all4_gt10": gt_m4_id,
            "esym_rear2p5_sim_gt": gt_e8_id,
        },
        "candidates": {},
    }

    print("\n--- Candidate Summary ---", flush=True)
    for cname in CANDIDATES:
        m_gold_10 = eval_vs_reference(mocap_gold2, cname, "MOCAP_GT_10Hz")
        m_all4_10 = eval_vs_reference(mocap_all4, cname, "MOCAP_GT_10Hz")
        m_all4_20 = eval_vs_reference(mocap_all4, cname, "MOCAP_GT_20Hz")
        m_all4_id, _ = eval_action_identifiability_cv(
            mocap_all4, cname, folds=folds_m4, gt_key="MOCAP_GT_10Hz", gt_ref_W_act=gt_m4_W
        )

        e_ref = eval_vs_reference(esym_trajs, cname, "SIM_GT")
        e_id, _ = eval_action_identifiability_cv(
            esym_trajs, cname, folds=folds_e8, gt_key="SIM_GT", gt_ref_W_act=gt_e8_W
        )

        rec = {
            "mocap_gold2_vs_gt10": {
                "H1_dvxy_rmse": m_gold_10["horizons"]["H1"]["dvxy_rmse"],
                "H8_dvxy_rmse": m_gold_10["horizons"]["H8"]["dvxy_rmse"],
                "H24_dvxy_rmse": m_gold_10["horizons"]["H24"]["dvxy_rmse"],
                "vx_rmse": m_gold_10["per_axis"]["vx"]["rmse"],
                "vy_rmse": m_gold_10["per_axis"]["vy"]["rmse"],
            },
            "mocap_all4_vs_gt10": {
                "H1_dvxy_rmse": m_all4_10["horizons"]["H1"]["dvxy_rmse"],
                "H8_dvxy_rmse": m_all4_10["horizons"]["H8"]["dvxy_rmse"],
                "H24_dvxy_rmse": m_all4_10["horizons"]["H24"]["dvxy_rmse"],
                "vx_rmse": m_all4_10["per_axis"]["vx"]["rmse"],
                "vy_rmse": m_all4_10["per_axis"]["vy"]["rmse"],
            },
            "mocap_all4_vs_gt20": {
                "H1_dvxy_rmse": m_all4_20["horizons"]["H1"]["dvxy_rmse"],
                "H8_dvxy_rmse": m_all4_20["horizons"]["H8"]["dvxy_rmse"],
                "H24_dvxy_rmse": m_all4_20["horizons"]["H24"]["dvxy_rmse"],
            },
            "mocap_all4_identifiability": m_all4_id,
            "esym_rear2p5_vs_gt": {
                "H1_dvxy_rmse": e_ref["horizons"]["H1"]["dvxy_rmse"],
                "H8_dvxy_rmse": e_ref["horizons"]["H8"]["dvxy_rmse"],
                "H24_dvxy_rmse": e_ref["horizons"]["H24"]["dvxy_rmse"],
                "vx_rmse": e_ref["per_axis"]["vx"]["rmse"],
                "vy_rmse": e_ref["per_axis"]["vy"]["rmse"],
            },
            "esym_rear2p5_identifiability": e_id,
        }
        results["candidates"][cname] = rec
        print(
            f"  {cname:26s} | Mocap4 H8={rec['mocap_all4_vs_gt10']['H8_dvxy_rmse']:.4f} "
            f"(Gold2={rec['mocap_gold2_vs_gt10']['H8_dvxy_rmse']:.4f}) "
            f"| A1_R2={m_all4_id['self_dv_A1_r2']:.4f} dvx_dR2={m_all4_id['self_dvx_delta_r2']:+.4f} "
            f"shufDrop={m_all4_id['self_dv_shuf_drop']:+.4f} cosGT={m_all4_id.get('jac_W_act_cos_vs_gt_vx', 0):.3f} "
            f"|| Esym H8={rec['esym_rear2p5_vs_gt']['H8_dvxy_rmse']:.4f} "
            f"A1_R2={e_id['self_dv_A1_r2']:.4f} dvx_dR2={e_id['self_dvx_delta_r2']:+.4f}",
            flush=True,
        )

    # Strict Task 1.2 selection rule
    rts_r = results["candidates"]["RTS_adapt_s15"]
    disj_r = results["candidates"]["Comp_fc1p5_disjoint"]
    a1_ok_mocap = disj_r["mocap_all4_identifiability"]["self_dv_A1_r2"] < 0.65
    a1_ok_esym = disj_r["esym_rear2p5_identifiability"]["self_dv_A1_r2"] < 0.65
    h8_better_all4 = disj_r["mocap_all4_vs_gt10"]["H8_dvxy_rmse"] < rts_r["mocap_all4_vs_gt10"]["H8_dvxy_rmse"]
    h8_better_gold2 = disj_r["mocap_gold2_vs_gt10"]["H8_dvxy_rmse"] < rts_r["mocap_gold2_vs_gt10"]["H8_dvxy_rmse"]
    select_disjoint = bool(a1_ok_mocap and a1_ok_esym and h8_better_all4 and h8_better_gold2)
    locked_vel_method = "Comp_fc1p5_disjoint" if select_disjoint else "RTS_adapt_s15"

    results["selection_decision"] = {
        "rule": "Select Comp_fc1p5_disjoint iff A1_R2 < 0.65 (mocap & esym) AND mocap H8_dvxy_rmse < RTS_adapt_s15; else RTS_adapt_s15",
        "comp_disjoint_a1_r2_mocap": disj_r["mocap_all4_identifiability"]["self_dv_A1_r2"],
        "comp_disjoint_a1_r2_esym": disj_r["esym_rear2p5_identifiability"]["self_dv_A1_r2"],
        "a1_r2_lt_0p65_pass": bool(a1_ok_mocap and a1_ok_esym),
        "mocap_all4_h8_disjoint_vs_rts": [
            disj_r["mocap_all4_vs_gt10"]["H8_dvxy_rmse"],
            rts_r["mocap_all4_vs_gt10"]["H8_dvxy_rmse"],
        ],
        "mocap_gold2_h8_disjoint_vs_rts": [
            disj_r["mocap_gold2_vs_gt10"]["H8_dvxy_rmse"],
            rts_r["mocap_gold2_vs_gt10"]["H8_dvxy_rmse"],
        ],
        "mocap_h8_strictly_better": bool(h8_better_all4 and h8_better_gold2),
        "locked_vel_method": locked_vel_method,
    }
    print(f"\n>>> LOCKED PRIMARY VELOCITY ESTIMATOR: {locked_vel_method} <<<", flush=True)

    # Unit-test standard real_ingest.py on real_challenge10 raw .q1bin (temporary test export)
    c10_raw = Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/raw_logs/q1_01")
    tmp_pt = OUT_DIR / f"ingest_unit_test_c10_{locked_vel_method}.pt"
    print(f"\n=== Unit-Testing real_ingest.py on {c10_raw} with {locked_vel_method} ===", flush=True)
    ingest_res = build_clean_pool_from_q1bin_dir(
        c10_raw,
        tmp_pt,
        vel_method=locked_vel_method,
        max_obs_age_ms=8.0,
        mirror_augment=True,
        device="cpu",
    )
    results["ingest_gate_unit_test_c10"] = ingest_res
    results["wall_s"] = round(time.time() - t0, 2)

    out_json = OUT_DIR / "task1_vel_selection_and_ingest_audit.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"Ingest unit test PASS={ingest_res['seam_and_contract_audit']['zero_leak_pass']} | "
        f"valid={ingest_res['seam_and_contract_audit']['valid_frames']} "
        f"wm8={ingest_res['seam_and_contract_audit']['legal_wm8_starts']} | "
        f"ident A1={ingest_res['identifiability_loso_audit']['dv_A1_r2']} "
        f"dvx_dR2={ingest_res['identifiability_loso_audit']['dvx_delta_r2']:+.4f} "
        f"shufDrop={ingest_res['identifiability_loso_audit']['dv_shuf_drop']:+.4f} | "
        f"cmd_vy_mean={ingest_res['command_symmetry_stats']['cmd_vy_mean']} "
        f"cmd_wz_mean={ingest_res['command_symmetry_stats']['cmd_wz_mean']} | wall={results['wall_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
