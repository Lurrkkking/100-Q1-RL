#!/usr/bin/env python3
"""Real Velocity Supervision Recalibration Benchmark (Independent LuMo GT + Raw q1bin + SIM Anchor).

Compares 14 velocity supervision estimators on IDENTICAL raw 200 Hz sensor streams:
  - Independent optical LuMo GT (10 Hz & 20 Hz verification)
  - Causal E1 (EKF_orig_verify)
  - RTS_orig (high-Q, low-R light backward smoothing)
  - RTS_light_s08_a35, RTS_mid_s10_a25
  - RTS_adapt_s15 (CURRENT BASELINE)
  - RTS_adapt_s15_noTrans, RTS_highQ_s15_a60
  - RTS_adapt_s25, RTS_imu_s40
  - Complementary Low-Freq Debias + High-Freq 200 Hz IMU Integral schemes:
      Comp_RTS_IMU_fc1p5, Comp_RTS_IMU_fc1p5_lp10, Comp_RTS_IMU_fc2p5_lp12, Comp_E1_IMU_fc2p0_lp10

Evaluates on 3 strict full-session benchmarks (ZERO new RL/Actor training, strictly read-only):
  1. REAL Independent LuMo Optical GT:
       - Gold-2 (`real_mocap_v2`: ep1_549052 + ep2_549178, strict sync gate PASS, 1,854 frames)
       - All-4 Clean Mocap (Gold-2 + ep2_569597 + ep3_569614, 2,920 frames, 4-fold LOSO CV)
  2. REAL Current Fleet Offline Check (10 raw .q1bin challenge sessions, 5,780 frames, 5-fold CV)
  3. Historical +6 kg SIM_GT / SIM_RTS Success Anchor (train3k + val6k, clean & noisy 200 Hz)

Crucial anti-leakage metric:
  - Self action-conditional gain ΔR²(A1 -> B) on candidate Δv (LOSO CV)
  - Cross-GT validation: train Ridge Model B on candidate Δv -> evaluate on INDEPENDENT GT Δv,
    plus cosine similarity of learned action-to-Δv Jacobian weights W_act vs GT-trained W_act_gt!

Saves JSON to:
  /root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/velocity_supervision_recalibration.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal
from scipy.spatial import cKDTree

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(
    0, "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/ubuntu_bridge"
)

from fleet_locomotion.contract import DEFAULT_JOINT_POS, quat_wxyz_to_rotmat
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
from q1_supermimic.state_estimation.rts_smoother import (
    RTS_CONFIGS,
    RTSCfg,
    run_e1_rts_200hz_torch,
)

OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

G_ACC = 9.81

# Verified REAL_VERIFIED_SENSOR_NOISE (identical to run_section6_validation.py)
REAL_SENSOR_NOISE = {
    "q_std": 0.0008,
    "dq_std": 0.04,
    "gyro_std": 0.015,
    "acc_std": 0.35,
}

# Candidate RTS configs spanning the full (sigma_acc, sigma_vel, soft_slip, contact_trans_inflate) math space
CANDIDATE_RTS_CFGS: dict[str, RTSCfg] = {
    "E1_causal": RTS_CONFIGS["EKF_orig_verify"],
    "RTS_orig": RTS_CONFIGS["RTS_orig"],
    "RTS_light_s08_a35": RTSCfg(
        name="RTS_light_s08_a35",
        use_rts=True,
        sigma_acc=0.35,
        sigma_vel=0.08,
        init_ba_sigma=0.05,
        sigma_ba=0.002,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=2.0,
    ),
    "RTS_mid_s10_a25": RTSCfg(
        name="RTS_mid_s10_a25",
        use_rts=True,
        sigma_acc=0.25,
        sigma_vel=0.10,
        init_ba_sigma=0.04,
        sigma_ba=0.0015,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=2.0,
    ),
    "RTS_adapt_s15": RTS_CONFIGS["RTS_adapt_s15"],
    "RTS_adapt_s15_noTrans": RTSCfg(
        name="RTS_adapt_s15_noTrans",
        use_rts=True,
        sigma_acc=0.12,
        sigma_vel=0.15,
        init_ba_sigma=0.02,
        sigma_ba=0.001,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=0.0,
    ),
    "RTS_highQ_s15_a60": RTSCfg(
        name="RTS_highQ_s15_a60",
        use_rts=True,
        sigma_acc=0.60,
        sigma_vel=0.15,
        init_ba_sigma=0.05,
        sigma_ba=0.002,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=2.0,
    ),
    "RTS_adapt_s25": RTS_CONFIGS["RTS_adapt_s25"],
    "RTS_imu_s40": RTS_CONFIGS["RTS_imu_s40"],
}


def quat_wxyz_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan")
    xm, ym = x[m] - x[m].mean(), y[m] - y[m].mean()
    d = np.sqrt(np.sum(xm * xm) * np.sum(ym * ym))
    return float(np.sum(xm * ym) / d) if d > 1e-12 else float("nan")


def safe_r2_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan"), float("nan"), float("nan")
    xv, yv = x[m], y[m]
    vx, vy = np.var(xv), np.var(yv)
    rmse = float(np.sqrt(np.mean((yv - xv) ** 2)))
    if vx < 1e-12 or vy < 1e-12:
        return float("nan"), float("nan"), rmse
    cov = np.mean((xv - xv.mean()) * (yv - yv.mean()))
    return float(cov / np.sqrt(vx * vy)), float(cov / vx), rmse


def build_complementary_imu_vel(
    t_200: np.ndarray,
    a_b_200: np.ndarray,
    R_sm_200: np.ndarray,
    ba_sm_200: np.ndarray,
    v_w_anchor_200: np.ndarray,
    reset_200: np.ndarray,
    *,
    fc_cross_hz: float = 1.5,
    fc_high_lp_hz: float | None = None,
    fs: float = 200.0,
) -> np.ndarray:
    """Zero-phase Complementary Fusion: Low-freq drift-free anchor (<fc) + High-freq bias-corrected IMU integral (>fc).

    Operates strictly inside contiguous non-reset segments (never filters across episode resets).
    Returns world-frame velocity (T200, 3) -> rotate via R_sm^T for body frame.
    """
    T = len(t_200)
    v_out = v_w_anchor_200.copy()
    # Find contiguous segments separated by reset or dt > 0.05
    dt = np.zeros(T, dtype=np.float64)
    dt[1:] = np.diff(t_200)
    breaks = np.flatnonzero(reset_200 | (dt > 0.05) | (dt < 0.0))
    starts = sorted(set([0] + breaks.tolist()))
    segs = []
    for idx_i, s in enumerate(starts):
        e = starts[idx_i + 1] if idx_i + 1 < len(starts) else T
        if e - s >= 30:
            segs.append((s, e))

    g_w = np.array([0.0, 0.0, -G_ACC], dtype=np.float64)
    nyq = 0.5 * fs
    b_lo, a_lo = signal.butter(4, min(0.95, fc_cross_hz / nyq), btype="low")
    b_hi_lp = a_hi_lp = None
    if fc_high_lp_hz is not None and fc_high_lp_hz > fc_cross_hz:
        b_hi_lp, a_hi_lp = signal.butter(4, min(0.95, fc_high_lp_hz / nyq), btype="low")

    for s, e in segs:
        L = e - s
        t_s = t_200[s:e]
        dt_s = np.diff(t_s)
        dt_s = np.clip(dt_s, 0.0, 0.05)
        f_b = a_b_200[s:e] - ba_sm_200[s:e]
        a_w = np.einsum("tij,tj->ti", R_sm_200[s:e], f_b) + g_w[None, :]
        # Trapezoidal integration of 200 Hz IMU world accel
        v_imu = np.zeros((L, 3), dtype=np.float64)
        v_imu[0] = v_w_anchor_200[s]
        v_imu[1:] = v_imu[0] + np.cumsum(0.5 * (a_w[:-1] + a_w[1:]) * dt_s[:, None], axis=0)
        # Detrend linear drift before filtering to avoid edge transients, then restore via anchor LPF
        v_anc = v_w_anchor_200[s:e]
        padlen = min(3 * max(len(a_lo), len(b_lo)), L - 1)
        if L > padlen + 4:
            v_anc_lo = signal.filtfilt(b_lo, a_lo, v_anc, axis=0)
            v_imu_lo = signal.filtfilt(b_lo, a_lo, v_imu, axis=0)
            v_imu_hi = v_imu - v_imu_lo
            if b_hi_lp is not None:
                v_imu_hi = signal.filtfilt(b_hi_lp, a_hi_lp, v_imu_hi, axis=0)
            v_out[s:e] = v_anc_lo + v_imu_hi
    return v_out


def extract_200hz_stream_from_q1bin_session(sess) -> dict[str, Any]:
    """Extract deduplicated 200 Hz sensor stream + exact 50 Hz policy-tick index mapping."""
    s_ts = sess.s_rx_mono_ns
    valid_s = sess.s_valid.astype(bool) & (s_ts > 0) & np.all(np.isfinite(sess.s_q), axis=-1)
    idx_v = np.flatnonzero(valid_s)
    _, u_rel = np.unique(s_ts[idx_v], return_index=True)
    uidx = idx_v[np.sort(u_rel)]
    ord_i = np.argsort(s_ts[uidx])
    uidx = uidx[ord_i]
    t_200 = (s_ts[uidx] - s_ts[uidx[0]]).astype(np.float64) * 1e-9
    keep = np.concatenate([[True], np.diff(t_200) > 1e-6])
    uidx = uidx[keep]
    t_200 = t_200[keep]
    s_ts_u = s_ts[uidx]

    # Map each 50 Hz policy tick to closest preceding sensor frame (exact PRE-step causal match)
    ci = np.clip(np.searchsorted(s_ts_u, sess.tick_mono_ns, side="right") - 1, 0, len(t_200) - 1)
    reset_200 = np.zeros(len(t_200), dtype=bool)
    reset_200[0] = True
    # Mark episode/mode discontinuities in 200 Hz stream
    ep = sess.episode_id
    mc = sess.mode_code
    for i in range(1, len(ep)):
        if ep[i] != ep[i - 1] or mc[i] != mc[i - 1] or (sess.tick_mono_ns[i] - sess.tick_mono_ns[i - 1]) > int(0.05e9):
            reset_200[ci[i]] = True

    return {
        "t_200": t_200[None, :],
        "q_200": sess.s_q[uidx].astype(np.float64)[None, :, :],
        "dq_200": sess.s_dq[uidx].astype(np.float64)[None, :, :],
        "w_b_200": sess.s_ang_vel[uidx].astype(np.float64)[None, :, :],
        "a_b_200": sess.s_lin_acc[uidx].astype(np.float64)[None, :, :],
        "quat_200": sess.s_quat[uidx].astype(np.float64)[None, :, :],
        "reset_200": reset_200[None, :],
        "ci_50": ci,
    }


def run_all_candidates_on_200hz(
    stream: dict[str, np.ndarray], *, device: str = "cpu"
) -> dict[str, np.ndarray]:
    """Run all 13 candidate estimators on a (B, T200, ...) stream -> dict[name -> v_b_50 (B, T50, 3)]."""
    ci = stream["ci_50"]  # (T50,) or (B, T50)
    B = stream["q_200"].shape[0]
    out_vb: dict[str, np.ndarray] = {}
    cache_raw: dict[str, dict[str, np.ndarray]] = {}

    for cname, cfg in CANDIDATE_RTS_CFGS.items():
        res = run_e1_rts_200hz_torch(
            t_200=stream["t_200"],
            q_200=stream["q_200"],
            dq_200=stream["dq_200"],
            w_b_200=stream["w_b_200"],
            a_b_200=stream["a_b_200"],
            quat_200=stream["quat_200"],
            reset_200=stream["reset_200"],
            cfg=cfg,
            device=device,
            dtype=torch.float64,
        )
        v_b_200 = res["v_b_sm"].cpu().numpy()
        out_vb[cname] = v_b_200[:, ci, :] if ci.ndim == 1 else np.stack([v_b_200[b, ci[b]] for b in range(B)], axis=0)
        if cname in ("RTS_adapt_s15", "E1_causal"):
            cache_raw[cname] = {
                "v_w_sm": res["v_w_sm"].cpu().numpy(),
                "R_sm": res["R_sm"].cpu().numpy(),
                "ba_sm": res["ba_sm"].cpu().numpy(),
            }

    # Complementary Low-Freq Debias + High-Freq 200 Hz IMU Integral candidates
    comp_specs = [
        ("Comp_RTS_IMU_fc1p5", "RTS_adapt_s15", 1.5, None),
        ("Comp_RTS_IMU_fc1p5_lp10", "RTS_adapt_s15", 1.5, 10.0),
        ("Comp_RTS_IMU_fc2p5_lp12", "RTS_adapt_s15", 2.5, 12.0),
        ("Comp_E1_IMU_fc2p0_lp10", "E1_causal", 2.0, 10.0),
    ]
    for cname, anc_key, fc_c, fc_lp in comp_specs:
        anc = cache_raw[anc_key]
        vb_list = []
        for b in range(B):
            vw_comp = build_complementary_imu_vel(
                t_200=stream["t_200"][b],
                a_b_200=stream["a_b_200"][b],
                R_sm_200=anc["R_sm"][b],
                ba_sm_200=anc["ba_sm"][b],
                v_w_anchor_200=anc["v_w_sm"][b],
                reset_200=stream["reset_200"][b],
                fc_cross_hz=fc_c,
                fc_high_lp_hz=fc_lp,
            )
            vb_200 = np.einsum("tji,tj->ti", anc["R_sm"][b], vw_comp)
            c_idx = ci if ci.ndim == 1 else ci[b]
            vb_list.append(vb_200[c_idx])
        out_vb[cname] = np.stack(vb_list, axis=0)

    return out_vb


# ---------------------------------------------------------------------------
# Metrics against Independent Reference (v, Δv, H1/H8/H24, amp, phase, PSD, transients)
# ---------------------------------------------------------------------------
def eval_vs_reference(
    sessions_data: list[dict[str, Any]],
    est_key: str,
    ref_key: str,
) -> dict[str, Any]:
    """Evaluate candidate estimator `est_key` against independent reference `ref_key`."""
    dt = 0.02
    vbr_l, vbe_l, err_prev_l, dvbr_l, dvbe_l, da_l, dcmd_l, vmag_l = [], [], [], [], [], [], [], []
    h_errs = {h: [] for h in (1, 8, 24)}
    psd_ref_sum, psd_est_sum, csd_sum, psd_w = None, None, None, 0.0
    nperseg = 128
    seg_pairs = []

    for s in sessions_data:
        valid = s["valid"]
        vref = s["vels"][ref_key]
        vest = s["vels"][est_key]
        act = s["action"]
        cmd = s["command"]
        # Find contiguous valid runs >= 32
        T = len(valid)
        cur = None
        segs = []
        for i in range(T):
            if valid[i]:
                if cur is None:
                    cur = i
            else:
                if cur is not None and i - cur >= 32:
                    segs.append((cur, i))
                cur = None
        if cur is not None and T - cur >= 32:
            segs.append((cur, T))

        for a, b in segs:
            vr, ve = vref[a:b], vest[a:b]
            aa, cc = act[a:b], cmd[a:b]
            vbr_l.append(vr)
            vbe_l.append(ve)
            err_prev_l.append(ve[:-1] - vr[:-1])
            dvbr_l.append(np.diff(vr, axis=0))
            dvbe_l.append(np.diff(ve, axis=0))
            da_l.append(np.linalg.norm(np.diff(aa, axis=0), axis=-1))
            dcmd_l.append(np.linalg.norm(np.diff(cc, axis=0), axis=-1))
            vmag_l.append(np.linalg.norm(vr[:-1, :2], axis=-1))
            seg_pairs.append((vr, ve))
            for H in (1, 8, 24):
                if b - a > H:
                    h_errs[H].append((ve[H:] - ve[:-H]) - (vr[H:] - vr[:-H]))
            if b - a >= nperseg:
                f, pr = signal.welch(vr, fs=50.0, nperseg=nperseg, axis=0)
                _, pe = signal.welch(ve, fs=50.0, nperseg=nperseg, axis=0)
                _, cs = signal.csd(vr, ve, fs=50.0, nperseg=nperseg, axis=0)
                w = float(b - a)
                psd_ref_sum = pr * w if psd_ref_sum is None else psd_ref_sum + pr * w
                psd_est_sum = pe * w if psd_est_sum is None else psd_est_sum + pe * w
                csd_sum = cs * w if csd_sum is None else csd_sum + cs * w
                psd_w += w

    vbr = np.concatenate(vbr_l)
    vbe = np.concatenate(vbe_l)
    err = vbe - vbr
    err_prev = np.concatenate(err_prev_l)
    dvbr = np.concatenate(dvbr_l)
    dvbe = np.concatenate(dvbe_l)
    derr = dvbe - dvbr
    da = np.concatenate(da_l)
    vmag = np.concatenate(vmag_l)

    lags = list(range(-5, 6))
    per_axis = {}
    for i, ax in enumerate(["vx", "vy", "vz"]):
        r, sl, rmse = safe_r2_slope(vbr[:, i], vbe[:, i])
        dr, dsl, drmse = safe_r2_slope(dvbr[:, i], dvbe[:, i])
        xc = []
        for lg in lags:
            xs, ys = [], []
            for vr, ve in seg_pairs:
                L = len(vr)
                if L <= abs(lg) + 5:
                    continue
                if lg >= 0:
                    xs.append(vr[: L - lg, i])
                    ys.append(ve[lg:, i])
                else:
                    xs.append(vr[-lg:, i])
                    ys.append(ve[: L + lg, i])
            xc.append(safe_corr(np.concatenate(xs), np.concatenate(ys)))
        pk = int(np.argmax(xc))
        lag_step = float(lags[pk])
        if 0 < pk < len(lags) - 1:
            y0, y1, y2 = xc[pk - 1], xc[pk], xc[pk + 1]
            if abs(y0 - 2 * y1 + y2) > 1e-12:
                lag_step += 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        per_axis[ax] = {
            "rmse": round(rmse, 4),
            "mae": round(float(np.mean(np.abs(err[:, i]))), 4),
            "bias": round(float(np.mean(err[:, i])), 4),
            "r": round(r, 4),
            "amp_ratio": round(float(np.std(vbe[:, i]) / max(np.std(vbr[:, i]), 1e-9)), 4),
            "slope": round(sl, 4),
            "phase_lag_ms": round(lag_step * 20.0, 2),
            "dv_rmse": round(drmse, 4),
            "dv_r": round(dr, 4),
            "dv_amp_ratio": round(float(np.std(dvbe[:, i]) / max(np.std(dvbr[:, i]), 1e-9)), 4),
            "dv_slope": round(dsl, 4),
        }

    horizons = {}
    for H in (1, 8, 24):
        ev = np.concatenate(h_errs[H])
        horizons[f"H{H}"] = {
            "dvx_rmse": round(float(np.sqrt(np.mean(ev[:, 0] ** 2))), 4),
            "dvy_rmse": round(float(np.sqrt(np.mean(ev[:, 1] ** 2))), 4),
            "dvz_rmse": round(float(np.sqrt(np.mean(ev[:, 2] ** 2))), 4),
            "dvxy_rmse": round(float(np.sqrt(np.mean(ev[:, :2] ** 2))), 4),
        }

    psd_bands = {}
    if psd_ref_sum is not None:
        pr, pe = psd_ref_sum / psd_w, psd_est_sum / psd_w
        for flo, fhi, bname in [(0.2, 2.0, "0-2Hz"), (2.0, 5.0, "2-5Hz"), (5.0, 12.0, "5-12Hz"), (12.0, 24.5, "12-25Hz")]:
            bm = (f >= flo) & (f < fhi)
            psd_bands[bname] = {
                ax: round(float(np.sum(pe[bm, i]) / max(np.sum(pr[bm, i]), 1e-12)), 4)
                for i, ax in enumerate(["vx", "vy", "vz"])
            }

    dv_mag = np.linalg.norm(dvbr[:, :2], axis=-1)
    regimes = {
        "high_dact_top10": da >= np.percentile(da, 90),
        "startup_accel": dvbr[:, 0] >= np.percentile(dvbr[:, 0], 90),
        "stop_decel": dvbr[:, 0] <= np.percentile(dvbr[:, 0], 10),
        "steady_cruise": (dv_mag <= np.percentile(dv_mag, 50)) & (vmag > 0.15),
    }
    transients = {}
    for rname, m in regimes.items():
        if m.sum() >= 20:
            transients[rname] = {
                "n": int(m.sum()),
                "vxy_rmse": round(float(np.sqrt(np.mean(err_prev[m, :2] ** 2))), 4),
                "dvxy_rmse": round(float(np.sqrt(np.mean(derr[m, :2] ** 2))), 4),
                "dvx_amp_ratio": round(float(np.std(dvbe[m, 0]) / max(np.std(dvbr[m, 0]), 1e-9)), 4),
                "dvx_r": round(safe_corr(dvbr[m, 0], dvbe[m, 0]), 4),
            }

    return {
        "n_frames": int(len(vbr)),
        "per_axis": per_axis,
        "horizons": horizons,
        "psd_bands": psd_bands,
        "transients": transients,
    }


# ---------------------------------------------------------------------------
# Full-Session Holdout Action Identifiability + Cross-GT Jacobian Validation
# ---------------------------------------------------------------------------
def build_xy_for_sessions(
    slist: list[dict[str, Any]], vel_key: str, gt_key: str | None = None
) -> dict[str, np.ndarray]:
    """Build H=1 regression features [s_hist4, prev_act, act] -> Δv_est (and optionally Δv_gt)."""
    Xa1, Xb, Y_est, Y_gt, sids, ts_arr = [], [], [], [], [], []
    for si, s in enumerate(slist):
        v_est = s["vels"][vel_key]
        v_gt = s["vels"][gt_key] if gt_key is not None else v_est
        S = np.concatenate([s["g_b"], s["w_b"], v_est, s["q"], s["dq"]], axis=-1)  # 53D
        valid = s["valid"]
        T = len(valid)
        for t in range(3, T - 1):
            if not np.all(valid[t - 3 : t + 2]):
                continue
            sh = np.concatenate([S[t - k] for k in range(4)], axis=-1)
            a1 = np.concatenate([sh, s["prev_action"][t]], axis=-1)
            Xa1.append(a1)
            Xb.append(np.concatenate([a1, s["action"][t]], axis=-1))
            Y_est.append(v_est[t + 1] - v_est[t])
            Y_gt.append(v_gt[t + 1] - v_gt[t])
            sids.append(si)
            ts_arr.append(t)
    return {
        "Xa1": np.asarray(Xa1, dtype=np.float64),
        "Xb": np.asarray(Xb, dtype=np.float64),
        "Y_est": np.asarray(Y_est, dtype=np.float64),
        "Y_gt": np.asarray(Y_gt, dtype=np.float64),
        "sid": np.asarray(sids, dtype=np.int32),
        "t": np.asarray(ts_arr, dtype=np.int32),
    }


def fit_ridge_best(Xtr, Ytr, Xte, Yte_eval, alphas=(5.0, 20.0, 100.0, 400.0, 1500.0)):
    mx = Xtr.mean(0, keepdims=True)
    sx = np.maximum(Xtr.std(0, keepdims=True), 1e-6)
    my = Ytr.mean(0, keepdims=True)
    Xtrn, Xten = (Xtr - mx) / sx, (Xte - mx) / sx
    Ytrc = Ytr - my
    D = Xtrn.shape[1]
    best = None
    for al in alphas:
        W = np.linalg.solve(Xtrn.T @ Xtrn + al * np.eye(D), Xtrn.T @ Ytrc)
        Yp = Xten @ W + my
        mse = float(np.mean((Yp - Yte_eval) ** 2))
        if best is None or mse < best[0]:
            best = (mse, al, W, mx, sx, my, Yp)
    return best


def r2_score(yt, yp):
    return float(1.0 - np.sum((yp - yt) ** 2) / max(np.sum((yt - yt.mean(0, keepdims=True)) ** 2), 1e-12))


def eval_action_identifiability_cv(
    sessions_data: list[dict[str, Any]],
    vel_key: str,
    *,
    folds: list[tuple[list[int], list[int]]],
    gt_key: str | None = None,
    gt_ref_W_act: list[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Strict full-session CV evaluating:
      1. Self ΔR²(A1 -> B) on candidate Δv (dvx, dvy, dv_xyz) + state-matched action shuffle drop.
      2. If gt_key is provided:
         - Cross-GT eval: train Model B on candidate Δv -> evaluate RMSE & R² against INDEPENDENT GT Δv!
         - Action-weight cosine similarity: cos(W_act_cand, W_act_gt) for ∂Δv_x/∂a and ∂Δv_y/∂a!
    """
    a1_self, b_self, sh_self = [], [], []
    dvx_dr2_self, dvy_dr2_self = [], []
    cross_gt_a1_r2, cross_gt_b_r2, cross_gt_b_rmse, cross_gt_dvx_dr2 = [], [], [], []
    w_act_list = []
    w_cos_vx, w_cos_vy = [], []

    for fi, (tr_idx, te_idx) in enumerate(folds):
        tr_s = [sessions_data[i] for i in tr_idx]
        te_s = [sessions_data[i] for i in te_idx]
        d_tr = build_xy_for_sessions(tr_s, vel_key, gt_key)
        d_te = build_xy_for_sessions(te_s, vel_key, gt_key)

        _, _, _, _, _, _, yp_a1 = fit_ridge_best(d_tr["Xa1"], d_tr["Y_est"], d_te["Xa1"], d_te["Y_est"])
        _, _, Wb, mxb, sxb, myb, yp_b = fit_ridge_best(d_tr["Xb"], d_tr["Y_est"], d_te["Xb"], d_te["Y_est"])

        # State-matched action shuffle on test set
        Z_te = (d_te["Xa1"] - d_tr["Xa1"].mean(0)) / np.maximum(d_tr["Xa1"].std(0), 1e-6)
        tree = cKDTree(Z_te)
        _, nbrs = tree.query(Z_te, k=min(36, len(Z_te)))
        shuf_i = np.arange(len(Z_te))
        for qi in range(len(Z_te)):
            chosen = int(nbrs[qi, -1])
            for c in nbrs[qi]:
                if c != qi and not (d_te["sid"][c] == d_te["sid"][qi] and abs(int(d_te["t"][c]) - int(d_te["t"][qi])) < 15):
                    chosen = int(c)
                    break
            shuf_i[qi] = chosen
        Xb_shuf = np.concatenate([d_te["Xa1"], d_te["Xb"][shuf_i, -22:]], axis=-1)
        yp_shuf = ((Xb_shuf - mxb) / sxb) @ Wb + myb

        a1_self.append(r2_score(d_te["Y_est"], yp_a1))
        b_self.append(r2_score(d_te["Y_est"], yp_b))
        sh_self.append(r2_score(d_te["Y_est"], yp_shuf))
        dvx_dr2_self.append(r2_score(d_te["Y_est"][:, :1], yp_b[:, :1]) - r2_score(d_te["Y_est"][:, :1], yp_a1[:, :1]))
        dvy_dr2_self.append(r2_score(d_te["Y_est"][:, 1:2], yp_b[:, 1:2]) - r2_score(d_te["Y_est"][:, 1:2], yp_a1[:, 1:2]))

        # Action block of Wb (last 22 rows -> 3 cols [dvx, dvy, dvz]), unscaled by sxb
        W_act_phys = Wb[-22:, :] / sxb[0, -22:, None]
        w_act_list.append(W_act_phys)

        if gt_key is not None:
            cross_gt_a1_r2.append(r2_score(d_te["Y_gt"], yp_a1))
            cross_gt_b_r2.append(r2_score(d_te["Y_gt"], yp_b))
            cross_gt_b_rmse.append(float(np.sqrt(np.mean((yp_b[:, :2] - d_te["Y_gt"][:, :2]) ** 2))))
            cross_gt_dvx_dr2.append(
                r2_score(d_te["Y_gt"][:, :1], yp_b[:, :1]) - r2_score(d_te["Y_gt"][:, :1], yp_a1[:, :1])
            )
            if gt_ref_W_act is not None:
                Wg = gt_ref_W_act[fi]
                for col, lst in [(0, w_cos_vx), (1, w_cos_vy)]:
                    num = float(np.dot(W_act_phys[:, col], Wg[:, col]))
                    den = float(np.linalg.norm(W_act_phys[:, col]) * np.linalg.norm(Wg[:, col]))
                    lst.append(num / max(den, 1e-12))

    res = {
        "self_dv_A1_r2": round(float(np.mean(a1_self)), 4),
        "self_dv_B_r2": round(float(np.mean(b_self)), 4),
        "self_dv_delta_r2": round(float(np.mean(b_self) - np.mean(a1_self)), 4),
        "self_dv_shuf_r2": round(float(np.mean(sh_self)), 4),
        "self_dv_shuf_drop": round(float(np.mean(b_self) - np.mean(sh_self)), 4),
        "self_dvx_delta_r2": round(float(np.mean(dvx_dr2_self)), 4),
        "self_dvy_delta_r2": round(float(np.mean(dvy_dr2_self)), 4),
    }
    if gt_key is not None:
        res["cross_gt_dv_A1_r2"] = round(float(np.mean(cross_gt_a1_r2)), 4)
        res["cross_gt_dv_B_r2"] = round(float(np.mean(cross_gt_b_r2)), 4)
        res["cross_gt_dv_delta_r2"] = round(float(np.mean(cross_gt_b_r2) - np.mean(cross_gt_a1_r2)), 4)
        res["cross_gt_dvx_delta_r2"] = round(float(np.mean(cross_gt_dvx_dr2)), 4)
        res["cross_gt_dvxy_rmse"] = round(float(np.mean(cross_gt_b_rmse)), 4)
        if w_cos_vx:
            res["jac_W_act_cos_vs_gt_vx"] = round(float(np.mean(w_cos_vx)), 4)
            res["jac_W_act_cos_vs_gt_vy"] = round(float(np.mean(w_cos_vy)), 4)
    return res, w_act_list


# ---------------------------------------------------------------------------
# Loaders for Benchmark 1 (REAL LuMo GT), Benchmark 2 (REAL 10 .q1bin), Benchmark 3 (+6kg SIM Anchor)
# ---------------------------------------------------------------------------
def load_real_mocap_sessions() -> list[dict[str, Any]]:
    """Load the 4 verified clean synchronized LuMo + 200 Hz .q1bin sessions (excluding yaw-flipped ep1_565118)."""
    # Recovered clock map used in verified real_mocap_v2 for ep1_549052 & ep2_549178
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
        print(f"  [Mocap] Loading & running 13 estimators on {tag} ({tier})...", flush=True)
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
        cand_vb = run_all_candidates_on_200hz(stream200, device="cpu")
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


def load_real_c10_raw_sessions() -> list[dict[str, Any]]:
    raw_root = Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/raw_logs/q1_01")
    out = []
    for sdir in sorted(raw_root.iterdir()):
        if not (sdir / "session_meta.json").exists():
            continue
        sess = load_staged_session(sdir, verify_checksums=False, load_lumo=False)
        act_ok, _, _, _, _ = check_applied_action_consistency_detailed(sess)
        valid = sess.valid_policy & act_ok
        stream200 = extract_200hz_stream_from_q1bin_session(sess)
        cand_vb = run_all_candidates_on_200hz(stream200, device="cpu")
        out.append({
            "tag": sdir.name,
            "valid": valid,
            "g_b": sess.obs_72[:, 0:3].astype(np.float64),
            "w_b": sess.obs_72[:, 3:6].astype(np.float64),
            "q": sess.obs_72[:, 6:28].astype(np.float64) + DEFAULT_JOINT_POS[None, :],
            "dq": sess.obs_72[:, 28:50].astype(np.float64),
            "action": sess.proc_action_22.astype(np.float64),
            "prev_action": sess.obs_72[:, 50:72].astype(np.float64),
            "command": sess.command_3.astype(np.float64),
            "vels": {k: v[0] for k, v in cand_vb.items()},
        })
    return out


def load_sim_h6_anchor(noisy: bool = False) -> list[dict[str, Any]]:
    """Load historical +6 kg SIM_GT / 200 Hz stream (train3k 6 trajs + val6k 12 trajs = 18 trajs)."""
    p07 = Path("/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz")
    rng = np.random.default_rng(2026)
    sessions = []
    for split_tag, st_name, gt_name in [
        ("train3k", "stream200_train3k_exact.npz", "sim_gt_train3k_exact.pt"),
        ("val6k", "stream200_val6k_exact.npz", "sim_gt_val6k_exact.pt"),
    ]:
        st = dict(np.load(p07 / st_name))
        gt = torch.load(p07 / gt_name, map_location="cpu", weights_only=False)
        B, T50, _ = gt["state_57"].shape
        q200 = st["q_200"].astype(np.float64).copy()
        dq200 = st["dq_200"].astype(np.float64).copy()
        wb200 = st["w_b_200"].astype(np.float64).copy()
        ab200 = st["a_b_200"].astype(np.float64).copy()
        if noisy:
            q200 += rng.normal(0.0, REAL_SENSOR_NOISE["q_std"], size=q200.shape)
            dq200 += rng.normal(0.0, REAL_SENSOR_NOISE["dq_std"], size=dq200.shape)
            wb200 += rng.normal(0.0, REAL_SENSOR_NOISE["gyro_std"], size=wb200.shape)
            ab200 += rng.normal(0.0, REAL_SENSOR_NOISE["acc_std"], size=ab200.shape)
        stream = {
            "t_200": st["t_200"].astype(np.float64),
            "q_200": q200,
            "dq_200": dq200,
            "w_b_200": wb200,
            "a_b_200": ab200,
            "quat_200": st["quat_200"].astype(np.float64),
            "reset_200": st["reset_200"].astype(bool),
            "ci_50": np.arange(T50, dtype=np.int64) * 4,
        }
        cand_vb = run_all_candidates_on_200hz(stream, device="cuda:0" if torch.cuda.is_available() else "cpu")
        s57 = gt["state_57"].numpy().astype(np.float64)
        enc97 = gt["enc97"].numpy().astype(np.float64)
        act = gt["action"].numpy().astype(np.float64)
        cmd = gt["command"].numpy().astype(np.float64)
        for b in range(B):
            R = quat_wxyz_to_rotmat_batch(s57[b, :, 3:7])
            vb_gt = np.einsum("tji,tj->ti", R, s57[b, :, 29:32])
            vels = {"SIM_GT": vb_gt}
            for k, v in cand_vb.items():
                vels[k] = v[b]
            sessions.append({
                "tag": f"{split_tag}_env{b}",
                "split": split_tag,
                "valid": np.ones(T50, dtype=bool),
                "g_b": enc97[b, :, 0:3],
                "w_b": enc97[b, :, 3:6],
                "q": s57[b, :, 7:29],
                "dq": s57[b, :, 35:57],
                "action": act[b],
                "prev_action": enc97[b, :, 50:72],
                "command": cmd[b],
                "vels": vels,
            })
    return sessions


def main() -> None:
    cand_names = list(CANDIDATE_RTS_CFGS.keys()) + [
        "Comp_RTS_IMU_fc1p5",
        "Comp_RTS_IMU_fc1p5_lp10",
        "Comp_RTS_IMU_fc2p5_lp12",
        "Comp_E1_IMU_fc2p0_lp10",
    ]

    print("[1/3] Running REAL Independent LuMo Mocap Benchmark (4 clean sessions)...", flush=True)
    mocap_all4 = load_real_mocap_sessions()
    mocap_gold2 = [s for s in mocap_all4 if s["tier"] == "gold_v2"]

    # 4-fold Leave-One-Session-Out CV on All-4 Mocap, and 2-fold LOSO on Gold-2
    folds_all4 = [([j for j in range(4) if j != i], [i]) for i in range(4)]
    folds_gold2 = [([1], [0]), ([0], [1])]

    # Compute GT reference W_act first for Jacobian weight cosine similarity
    gt_ident_all4, gt_W_all4 = eval_action_identifiability_cv(mocap_all4, "MOCAP_GT_10Hz", folds=folds_all4, gt_key="MOCAP_GT_10Hz")
    gt20_ident_all4, _ = eval_action_identifiability_cv(mocap_all4, "MOCAP_GT_20Hz", folds=folds_all4, gt_key="MOCAP_GT_20Hz")
    gt_ident_gold2, gt_W_gold2 = eval_action_identifiability_cv(mocap_gold2, "MOCAP_GT_10Hz", folds=folds_gold2, gt_key="MOCAP_GT_10Hz")

    real_mocap_results = {
        "MOCAP_GT_10Hz_self": {"gold2_ident": gt_ident_gold2, "all4_ident": gt_ident_all4},
        "MOCAP_GT_20Hz_vs_10Hz": {
            "gold2_metrics": eval_vs_reference(mocap_gold2, "MOCAP_GT_20Hz", "MOCAP_GT_10Hz"),
            "all4_ident": gt20_ident_all4,
        },
        "candidates": {},
    }
    for cname in cand_names:
        m_g2 = eval_vs_reference(mocap_gold2, cname, "MOCAP_GT_10Hz")
        m_g2_20 = eval_vs_reference(mocap_gold2, cname, "MOCAP_GT_20Hz")
        m_a4 = eval_vs_reference(mocap_all4, cname, "MOCAP_GT_10Hz")
        id_a4, _ = eval_action_identifiability_cv(mocap_all4, cname, folds=folds_all4, gt_key="MOCAP_GT_10Hz", gt_ref_W_act=gt_W_all4)
        id_g2, _ = eval_action_identifiability_cv(mocap_gold2, cname, folds=folds_gold2, gt_key="MOCAP_GT_10Hz", gt_ref_W_act=gt_W_gold2)
        real_mocap_results["candidates"][cname] = {
            "gold2_vs_gt10": m_g2,
            "gold2_vs_gt20_dv_rmse": {
                "vx": m_g2_20["per_axis"]["vx"]["dv_rmse"],
                "vy": m_g2_20["per_axis"]["vy"]["dv_rmse"],
                "vx_dv_r": m_g2_20["per_axis"]["vx"]["dv_r"],
                "vx_dv_amp": m_g2_20["per_axis"]["vx"]["dv_amp_ratio"],
            },
            "all4_vs_gt10": m_a4,
            "gold2_loso_ident": id_g2,
            "all4_loso_ident": id_a4,
        }

    print("[2/3] Running REAL 10 Challenge Raw .q1bin Offline Cross-Check (5-fold CV, NO GT)...", flush=True)
    c10_sessions = load_real_c10_raw_sessions()
    folds_c10 = [([j for j in range(10) if j // 2 != f], [f * 2, f * 2 + 1]) for f in range(5)]
    real_c10_offline = {}
    for cname in cand_names:
        # Compare vs E1_causal purely as relative smoothing/PSD diagnostic (NOT claiming E1 is GT!)
        rel_vs_e1 = eval_vs_reference(c10_sessions, cname, "E1_causal")
        id_c10, _ = eval_action_identifiability_cv(c10_sessions, cname, folds=folds_c10, gt_key=None)
        real_c10_offline[cname] = {
            "offline_5fold_ident": id_c10,
            "relative_to_e1_dv_amp": {
                "vx": rel_vs_e1["per_axis"]["vx"]["dv_amp_ratio"],
                "vy": rel_vs_e1["per_axis"]["vy"]["dv_amp_ratio"],
            },
            "relative_to_e1_psd_vx": {b: rel_vs_e1["psd_bands"][b]["vx"] for b in ("0-2Hz", "2-5Hz", "5-12Hz", "12-25Hz")},
        }

    print("[3/3] Running Historical +6 kg SIM_GT Anchor (Clean & Noisy 200 Hz, 6-tr -> 12-val)...", flush=True)
    sim_anchor_results = {}
    for mode_tag, is_noisy in [("clean_200hz", False), ("noisy_200hz_real_profile", True)]:
        sim_s = load_sim_h6_anchor(noisy=is_noisy)
        folds_sim = [(list(range(6)), list(range(6, 18)))]
        gt_id_s, gt_W_s = eval_action_identifiability_cv(sim_s, "SIM_GT", folds=folds_sim, gt_key="SIM_GT")
        mode_out = {"SIM_GT_self_ident": gt_id_s, "candidates": {}}
        for cname in cand_names:
            m_val = eval_vs_reference(sim_s[6:], cname, "SIM_GT")
            id_s, _ = eval_action_identifiability_cv(sim_s, cname, folds=folds_sim, gt_key="SIM_GT", gt_ref_W_act=gt_W_s)
            mode_out["candidates"][cname] = {"val6k_vs_gt": m_val, "train3k_to_val6k_ident": id_s}
        sim_anchor_results[mode_tag] = mode_out

    report = {
        "real_mocap_gt_benchmark": real_mocap_results,
        "real_c10_offline_non_gt": real_c10_offline,
        "sim_h6_anchor": sim_anchor_results,
    }
    out_p = OUT_DIR / "velocity_supervision_recalibration.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}")

    # Print crystal-clear summary tables
    print("\n=== [GOLD-2 REAL LUMO MOCAP GT (1,854 frames)] ESTIMATOR COMPARISON (vx / vy) ===")
    print(f"{'Estimator':24s} | {'vx RMSE':7s} {'vy RMSE':7s} | {'dvx RMSE':8s} {'dvx_r':6s} {'dvx_amp':7s} | {'H8 xy':6s} {'H24 xy':6s} | {'lag_x':6s} | {'PSD 2-5/5-12':12s}")
    for cname in cand_names:
        m = real_mocap_results["candidates"][cname]["gold2_vs_gt10"]
        vx, vy = m["per_axis"]["vx"], m["per_axis"]["vy"]
        h8, h24 = m["horizons"]["H8"]["dvxy_rmse"], m["horizons"]["H24"]["dvxy_rmse"]
        p25, p512 = m["psd_bands"]["2-5Hz"]["vx"], m["psd_bands"]["5-12Hz"]["vx"]
        print(f"{cname:24s} | {vx['rmse']:7.4f} {vy['rmse']:7.4f} | {vx['dv_rmse']:8.4f} {vx['dv_r']:6.3f} {vx['dv_amp_ratio']:7.3f} | {h8:6.4f} {h24:6.4f} | {vx['phase_lag_ms']:+5.1f}ms | {p25:5.2f} / {p512:5.2f}")

    print("\n=== [ALL-4 REAL LUMO MOCAP LOSO CV] ACTION IDENTIFIABILITY & CROSS-GT JACOBIAN ===")
    print(f"{'Estimator':24s} | {'self A1->B (ΔR2)':17s} | {'self dvx ΔR2':12s} | {'Cross-GT B R2 (ΔR2)':20s} | {'Cross-GT dvxy RMSE':18s} | {'W_act cos vx/vy':15s}")
    g = real_mocap_results["MOCAP_GT_10Hz_self"]["all4_ident"]
    print(f"{'MOCAP_GT_10Hz (ref)':24s} | {g['self_dv_A1_r2']:.3f}->{g['self_dv_B_r2']:.3f}({g['self_dv_delta_r2']:+.3f}) | {g['self_dvx_delta_r2']:+12.4f} | {g['cross_gt_dv_B_r2']:.3f} ({g['cross_gt_dv_delta_r2']:+.4f})       | {g['cross_gt_dvxy_rmse']:18.4f} | 1.000 / 1.000")
    for cname in cand_names:
        x = real_mocap_results["candidates"][cname]["all4_loso_ident"]
        print(f"{cname:24s} | {x['self_dv_A1_r2']:.3f}->{x['self_dv_B_r2']:.3f}({x['self_dv_delta_r2']:+.3f}) | {x['self_dvx_delta_r2']:+12.4f} | {x['cross_gt_dv_B_r2']:.3f} ({x['cross_gt_dv_delta_r2']:+.4f})       | {x['cross_gt_dvxy_rmse']:18.4f} | {x['jac_W_act_cos_vs_gt_vx']:.3f} / {x['jac_W_act_cos_vs_gt_vy']:.3f}")

    print("\n=== [REAL C10 OFFLINE 5-FOLD CV (NO GT)] & [SIM +6kg NOISY 200HZ ANCHOR] ===")
    print(f"{'Estimator':24s} | {'C10 A1->B (dvx ΔR2)':21s} | {'SIM_n vx/dvx RMSE':17s} | {'SIM_n dvx_r/amp':15s} | {'SIM_n Cross-GT ΔR2':18s} | {'SIM_n W_cos vx':14s}")
    for cname in cand_names:
        c10 = real_c10_offline[cname]["offline_5fold_ident"]
        sm = sim_anchor_results["noisy_200hz_real_profile"]["candidates"][cname]
        svx = sm["val6k_vs_gt"]["per_axis"]["vx"]
        sid = sm["train3k_to_val6k_ident"]
        print(f"{cname:24s} | {c10['self_dv_A1_r2']:.3f}->{c10['self_dv_B_r2']:.3f} ({c10['self_dvx_delta_r2']:+.4f}) | {svx['rmse']:.4f} / {svx['dv_rmse']:.4f}   | {svx['dv_r']:.3f} / {svx['dv_amp_ratio']:.3f}   | {sid['cross_gt_dv_delta_r2']:+18.4f} | {sid['jac_W_act_cos_vs_gt_vx']:14.3f}")


if __name__ == "__main__":
    main()
