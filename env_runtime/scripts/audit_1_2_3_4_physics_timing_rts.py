#!/usr/bin/env python3
"""SIM vs REAL Raw Dynamics Data Deep Audit — Part 1 (Sections 1, 2, 3, 4).

Audits:
  Sec 1: Historical anchor & current dataset inventory (zero synthetic replacements).
  Sec 2: Time & action semantics (200 Hz raw .q1bin + 50 Hz PRE-step, PD torque, lag xcorr,
         frequency-band transfer gain/phase per joint across all 22 DoFs).
  Sec 3: RTS estimation quality (GT vs E1 vs RTS on paired historical +6kg & D_group_10500;
         REAL E1 vs RTS PSD/transient attenuation + independent kinematic stance-foot & standing checks).
  Sec 4: Raw physical consistency per joint (all 22) and per root axis (3D):
         dq vs Δq/dt, PD torque vs logged effort, effort vs Δdq/dt, gyro vs quat delta,
         IMU specific force vs root velocity delta + gravity, standing drift, stance-foot residual.

Strictly read-only on all datasets and checkpoints. Saves JSON outputs to:
  /root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part1_physics_timing_rts.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
from scipy import signal

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
UBUNTU_BRIDGE_PARENT = Path(
    "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/ubuntu_bridge"
)
sys.path.insert(0, str(UBUNTU_BRIDGE_PARENT))

from fleet_locomotion.q1bin_reader import read_q1bin_chunk
from q1_supermimic.assets.q1_asset import (
    Q1_ACTION_SCALE,
    Q1_CANONICAL_JOINT_NAMES,
    Q1_DEFAULT_JOINT_ANGLES,
    Q1_EFFORT_LIMITS_CANON,
    build_q1_mjspec,
)

OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Canonical PD gains from q1_asset.py (matching MuJoCo IdealPdActuatorCfg & real robot contract)
Q_DEF = np.array([Q1_DEFAULT_JOINT_ANGLES[n] for n in Q1_CANONICAL_JOINT_NAMES], dtype=np.float64)
EFF_LIM = np.array(Q1_EFFORT_LIMITS_CANON, dtype=np.float64)
KP = np.array(
    [30, 30, 30, 30, 20, 20, 30, 30, 30, 30, 20, 20, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30],
    dtype=np.float64,
)
KD = np.array(
    [1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.0, 1.0, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5],
    dtype=np.float64,
)

PATHS = {
    "h6_gt_paired": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_paired_study/paired_data/heavy6kg_3k_sim_gt.pt"
    ),
    "h6_gt_exact": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/sim_gt_train3k_exact.pt"
    ),
    "h6_e1_exact": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/sim_e1_train3k_exact.pt"
    ),
    "h6_rts": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/heavy6kg_3k_sim_e1_RTS_adapt_s15.pt"
    ),
    "h6_stream200": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/p0_7_offline_smoothing/data_200hz/stream200_train3k_exact.npz"
    ),
    "base_gt": Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"),
    "dg_gt": Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_train_72k_prestep.pt"),
    "dg_rts": Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_train_72k_prestep.pt"),
    "real_index": Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json"),
    "raw_q1bin_r3": Path("/root/autodl-tmp/fleet_v3_continual_r3/final_eval_data_20261208/raw_logs/q1_01"),
    "raw_q1bin_parity": Path(
        "/root/autodl-tmp/fleet_v3_continual_r2/analysis/sim_real_data_root_cause/parity_fixtures"
    ),
}


def sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def quat_wxyz_to_rotmat_batch(q: np.ndarray) -> np.ndarray:
    """q: (..., 4) wxyz -> (..., 3, 3)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(n, 1e-12)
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


def rotmat_log_batch(R: np.ndarray) -> np.ndarray:
    """SO(3) logarithm R -> omega in R^3, shape (..., 3, 3) -> (..., 3)."""
    tr = np.clip((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(tr)
    w = np.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        axis=-1,
    )
    small = theta < 1e-5
    scale = np.where(small, 0.5, theta / np.maximum(2.0 * np.sin(theta), 1e-12))
    return w * scale[..., None]


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan")
    xm = x[m] - x[m].mean()
    ym = y[m] - y[m].mean()
    denom = np.sqrt(np.sum(xm * xm) * np.sum(ym * ym))
    if denom < 1e-12:
        return float("nan")
    return float(np.sum(xm * ym) / denom)


def safe_r2_slope(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Fit y ≈ slope * x + intercept; return (r2, slope, intercept, rmse_direct)."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return (float("nan"),) * 4
    xv, yv = x[m], y[m]
    vx = np.var(xv)
    vy = np.var(yv)
    if vx < 1e-12 or vy < 1e-12:
        return (float("nan"), float("nan"), float("nan"), float(np.sqrt(np.mean((yv - xv) ** 2))))
    cov = np.mean((xv - xv.mean()) * (yv - yv.mean()))
    slope = float(cov / vx)
    intercept = float(yv.mean() - slope * xv.mean())
    r = cov / np.sqrt(vx * vy)
    rmse_direct = float(np.sqrt(np.mean((yv - xv) ** 2)))
    return float(r * r), slope, intercept, rmse_direct


def load_pt_dataset(path: Path) -> list[dict[str, np.ndarray]]:
    """Load a SIM .pt pool into a list of per-trajectory dicts of float64 numpy arrays."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    s57 = d["state_57"].numpy().astype(np.float64)
    act = d["action"].numpy().astype(np.float64)
    enc97 = d["enc97"].numpy().astype(np.float64)
    cmd = d["command"].numpy().astype(np.float64)
    B, T, _ = s57.shape
    term = d["terminated"].numpy().astype(bool) if "terminated" in d else np.zeros((B, T), dtype=bool)
    trunc = d["truncated"].numpy().astype(bool) if "truncated" in d else np.zeros((B, T), dtype=bool)
    valid = np.ones((B, T), dtype=bool)
    if "sample_valid" in d:
        valid = d["sample_valid"].numpy().astype(bool)
    elif "valid" in d:
        valid = d["valid"].numpy().astype(bool)
    # Extract motor_torque & imu_accel from enc97 (always present at [72:94], [94:97])
    torque = enc97[:, :, 72:94]
    imu_acc = enc97[:, :, 94:97]
    prev_act = enc97[:, :, 50:72]
    est_vb_e1 = d["est_v_b_e1"].numpy().astype(np.float64) if "est_v_b_e1" in d else None
    est_cp = d["est_contact_prob"].numpy().astype(np.float64) if "est_contact_prob" in d else None
    est_slip = d["est_slip"].numpy().astype(bool) if "est_slip" in d else None

    trajs = []
    for b in range(B):
        tr = {
            "state_57": s57[b],
            "action": act[b],
            "prev_action": prev_act[b],
            "enc97": enc97[b],
            "motor_torque": torque[b],
            "imu_accel": imu_acc[b],
            "command": cmd[b],
            "terminated": term[b],
            "truncated": trunc[b],
            "valid": valid[b],
        }
        if est_vb_e1 is not None:
            tr["est_v_b_e1"] = est_vb_e1[b]
        if est_cp is not None:
            tr["est_contact_prob"] = est_cp[b]
        if est_slip is not None:
            tr["est_slip"] = est_slip[b]
        trajs.append(tr)
    return trajs


def load_real_sessions_by_split() -> dict[str, list[dict[str, Any]]]:
    idx = json.loads(PATHS["real_index"].read_text(encoding="utf-8"))
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "holdout_4": [], "challenge_10": []}
    for entry in idx:
        raw_sp = entry["split"]
        if raw_sp == "train":
            sp = "train"
        elif raw_sp in ("holdout", "holdout_r3"):
            sp = "holdout_4"
        elif raw_sp == "latest_10_eval_challenge":
            sp = "challenge_10"
        else:
            sp = raw_sp
        if sp not in by_split:
            by_split[sp] = []
        p = Path(entry["npz_path"])
        with np.load(p, allow_pickle=True) as z:
            def _sq(k):
                a = z[k]
                return a[0] if (a.ndim >= 2 and a.shape[0] == 1) else a
            s57 = _sq("state_57").astype(np.float64)
            enc97 = _sq("enc97").astype(np.float64)
            act = _sq("action").astype(np.float64)
            prev_act = _sq("prev_action").astype(np.float64)
            cmd = _sq("command").astype(np.float64)
            valid = _sq("valid").astype(bool)
            term = _sq("terminated").astype(bool) if "terminated" in z else np.zeros(len(valid), dtype=bool)
            trunc = _sq("truncated").astype(bool) if "truncated" in z else np.zeros(len(valid), dtype=bool)
            tr = {
                "session_id": entry["session_id"],
                "load_group": entry.get("load_group", ""),
                "regime": entry.get("regime", ""),
                "npz_path": str(p),
                "state_57": s57,
                "action": act,
                "prev_action": prev_act,
                "enc97": enc97,
                "motor_torque": enc97[:, 72:94],
                "imu_accel": enc97[:, 94:97],
                "command": cmd,
                "terminated": term,
                "truncated": trunc,
                "valid": valid,
                "timestamp": _sq("timestamp").astype(np.float64) if "timestamp" in z else None,
                "transition_dt_s": _sq("transition_dt_s").astype(np.float64) if "transition_dt_s" in z else None,
                "substep_count": _sq("substep_count").astype(np.int32) if "substep_count" in z else None,
                "est_v_b_e1": _sq("est_v_b_e1").astype(np.float64) if "est_v_b_e1" in z else None,
                "est_z_e1": _sq("est_z_e1").astype(np.float64) if "est_z_e1" in z else None,
                "est_v_b_std": _sq("est_v_b_std").astype(np.float64) if "est_v_b_std" in z else None,
                "est_contact_prob": _sq("est_contact_prob").astype(np.float64) if "est_contact_prob" in z else None,
                "est_slip": _sq("est_slip").astype(bool) if "est_slip" in z else None,
                "est_reinit": _sq("est_reinit").astype(bool) if "est_reinit" in z else None,
            }
            by_split[sp].append(tr)
    return by_split


def get_contiguous_valid_segments(tr: dict[str, np.ndarray], min_len: int = 32) -> list[tuple[int, int]]:
    """Return [start, end) slices where all frames are valid and no episode boundary is crossed."""
    v = tr["valid"].astype(bool)
    term = tr["terminated"].astype(bool)
    trunc = tr["truncated"].astype(bool)
    T = len(v)
    segs = []
    s = None
    for t in range(T):
        if not v[t]:
            if s is not None and t - s >= min_len:
                segs.append((s, t))
            s = None
            continue
        if s is None:
            s = t
        if term[t] or trunc[t]:
            if t + 1 - s >= min_len:
                segs.append((s, t + 1))
            s = None
    if s is not None and T - s >= min_len:
        segs.append((s, T))
    return segs


# ---------------------------------------------------------------------------
# Section 2A/2B: Raw 200 Hz .q1bin timing & step-response audit
# ---------------------------------------------------------------------------
def load_raw_q1bin_session(session_dir: Path) -> dict[str, np.ndarray]:
    meta = json.loads((session_dir / "session_meta.json").read_text(encoding="utf-8"))
    buckets: dict[str, list[np.ndarray]] = {}
    for entry in meta["chunks"]:
        d = read_q1bin_chunk(session_dir / "chunks" / entry["chunk_name"])
        for k, v in d.items():
            buckets.setdefault(k, []).append(v)
    out = {k: np.concatenate(v, axis=0) for k, v in buckets.items()}
    out["_meta"] = meta
    return out


def audit_raw_q1bin_200hz() -> dict[str, Any]:
    """Deep 200 Hz timestamp, state-feedback age, command dispatch latency, and lag xcorr audit."""
    session_dirs = sorted(p for p in PATHS["raw_q1bin_r3"].iterdir() if (p / "session_meta.json").exists())
    # Also include unique parity fixtures
    parity_dirs = sorted(p for p in PATHS["raw_q1bin_parity"].iterdir() if (p / "session_meta.json").exists())

    all_pol_dt_ms = []
    all_sen_dt_ms = []
    all_cmd_dt_ms = []
    all_joint_src_to_rx_ms = []
    all_imu_src_to_rx_ms = []
    all_imu_vs_joint_rx_ms = []
    all_age_ms = []
    all_pol_minus_obs_joint_rx_ms = []
    all_pol_minus_obs_joint_src_ms = []
    all_cmd_first_minus_pol_ms = []
    all_cmd_last_minus_pol_ms = []
    all_substep_counts = []
    raw_vs_proc_diff_max = []
    proc_vs_applied_diff_max = []
    obs_match_err_max = []
    fresh_joint_frac = []
    fresh_imu_frac = []
    slew_override_cnt = 0
    safety_override_cnt = 0
    total_cmd_cnt = 0

    # For 200 Hz lag cross-correlation: collect aligned 200 Hz (q_tgt, q, dq, effort)
    lags_200 = list(range(-12, 21))  # -60 ms .. +100 ms in 5 ms steps
    # Accumulate sufficient stats (sum x, sum y, sum xx, sum yy, sum xy, N) per lag per joint
    n_lags = len(lags_200)
    J = 22
    # Pairs: (tau_pd_200 -> effort_200), (d_qtgt_200 -> d_effort_200), (d_qtgt_200 -> d_dq_200)
    stats_names = ["tau_pd_to_effort", "dqtgt_to_deffort", "dqtgt_to_ddq"]
    acc = {
        nm: {
            "sx": np.zeros((n_lags, J)),
            "sy": np.zeros((n_lags, J)),
            "sxx": np.zeros((n_lags, J)),
            "syy": np.zeros((n_lags, J)),
            "sxy": np.zeros((n_lags, J)),
            "n": np.zeros((n_lags, J)),
        }
        for nm in stats_names
    }

    per_session_summary = []
    for sdir in session_dirs + parity_dirs:
        group = "challenge_10_raw" if sdir.parent == PATHS["raw_q1bin_r3"] else "parity_raw"
        raw = load_raw_q1bin_session(sdir)
        p_t = raw["p_tick_mono_ns"]
        p_id = raw["p_tick_id"]
        p_valid = raw["p_valid"].astype(bool)
        if p_t.size < 20:
            continue

        # Policy dt
        ep = raw["p_episode_id"]
        mc = raw["p_mode_code"]
        same_ep = (ep[1:] == ep[:-1]) & (mc[1:] == mc[:-1])
        p_dt = np.diff(p_t)[same_ep] * 1e-6
        all_pol_dt_ms.append(p_dt)

        # Sensor dt & ages
        s_jrx = raw["s_joint_rx_ns"]
        s_jsrc = raw["s_joint_src_ns"]
        s_irx = raw["s_imu_rx_ns"]
        s_isrc = raw["s_imu_src_ns"]
        s_v = raw["s_valid"].astype(bool)
        if s_jrx.size > 10:
            s_dt = np.diff(s_jrx) * 1e-6
            s_dt_pos = s_dt[(s_dt > 0.1) & (s_dt < 100.0)]
            all_sen_dt_ms.append(s_dt_pos)
            m_src = s_v & (s_jsrc > 0) & (s_jrx > 0)
            if m_src.any():
                all_joint_src_to_rx_ms.append((s_jrx[m_src] - s_jsrc[m_src]) * 1e-6)
            m_isrc = s_v & (s_isrc > 0) & (s_irx > 0)
            if m_isrc.any():
                all_imu_src_to_rx_ms.append((s_irx[m_isrc] - s_isrc[m_isrc]) * 1e-6)
            m_both = s_v & (s_jrx > 0) & (s_irx > 0)
            if m_both.any():
                all_imu_vs_joint_rx_ms.append((s_irx[m_both] - s_jrx[m_both]) * 1e-6)
            all_age_ms.append(raw["s_age_ms"][s_v].astype(np.float64))
            fresh_joint_frac.append(float(np.mean(raw["s_fresh_joint"][s_v] > 0)))
            fresh_imu_frac.append(float(np.mean(raw["s_fresh_imu"][s_v] > 0)))

        # Match each policy tick obs_72[:, 6:28]+Q_DEF to closest preceding sensor frame s_q
        s_q = raw["s_q"].astype(np.float64)
        p_q = raw["p_obs_72"][:, 6:28].astype(np.float64) + Q_DEF[None, :]
        # Search within ±15 sensor ticks around searchsorted(s_jrx, p_t)
        matched_rx_lag = []
        matched_src_lag = []
        matched_err = []
        idx_approx = np.searchsorted(s_jrx, p_t, side="right") - 1
        for i in range(len(p_t)):
            if not p_valid[i]:
                continue
            c = int(idx_approx[i])
            lo = max(0, c - 12)
            hi = min(len(s_jrx), c + 6)
            if hi <= lo:
                continue
            errs = np.max(np.abs(s_q[lo:hi] - p_q[i]), axis=-1)
            best_rel = int(np.argmin(errs))
            best_j = lo + best_rel
            matched_err.append(float(errs[best_rel]))
            if errs[best_rel] < 1e-3:
                matched_rx_lag.append((p_t[i] - s_jrx[best_j]) * 1e-6)
                if s_jsrc[best_j] > 0:
                    matched_src_lag.append((p_t[i] - s_jsrc[best_j]) * 1e-6)
        if matched_rx_lag:
            all_pol_minus_obs_joint_rx_ms.append(np.array(matched_rx_lag))
        if matched_src_lag:
            all_pol_minus_obs_joint_src_ms.append(np.array(matched_src_lag))
        if matched_err:
            obs_match_err_max.append(float(np.median(matched_err)))

        # Applied cmd dispatch latency relative to policy tick
        c_t = raw["c_send_mono_ns"]
        c_pid = raw["c_policy_tick_id"]
        c_ov = raw["c_override_flags"]
        total_cmd_cnt += int(c_ov.size)
        slew_override_cnt += int(np.sum((c_ov & 2) > 0))
        safety_override_cnt += int(np.sum((c_ov & (1 | 4)) > 0))
        if c_t.size > 10:
            c_dt = np.diff(c_t) * 1e-6
            all_cmd_dt_ms.append(c_dt[(c_dt > 0.1) & (c_dt < 100.0)])

        tid_to_i = {int(tid): i for i, tid in enumerate(p_id.tolist())}
        first_lat, last_lat, sub_cnts = [], [], []
        grouped_c: dict[int, list[int]] = {}
        for j, tid in enumerate(c_pid.tolist()):
            if tid in tid_to_i:
                grouped_c.setdefault(tid_to_i[tid], []).append(j)
        for i, clist in grouped_c.items():
            if not p_valid[i]:
                continue
            ts_c = c_t[clist]
            first_lat.append((ts_c.min() - p_t[i]) * 1e-6)
            last_lat.append((ts_c.max() - p_t[i]) * 1e-6)
            sub_cnts.append(len(clist))
        if first_lat:
            all_cmd_first_minus_pol_ms.append(np.array(first_lat))
            all_cmd_last_minus_pol_ms.append(np.array(last_lat))
            all_substep_counts.append(np.array(sub_cnts))

        # Raw vs proc vs applied action checks
        a_raw = raw["p_raw_action_22"][p_valid].astype(np.float64)
        a_proc = raw["p_proc_action_22"][p_valid].astype(np.float64)
        a_app = (raw["p_applied_target_22"][p_valid].astype(np.float64) - Q_DEF[None, :]) / Q1_ACTION_SCALE
        raw_vs_proc_diff_max.append(float(np.max(np.abs(a_raw - a_proc))) if len(a_raw) else 0.0)
        proc_vs_applied_diff_max.append(float(np.max(np.abs(a_proc - a_app))) if len(a_raw) else 0.0)

        # Build 200 Hz aligned stream (deduplicated sensor stream + zero-order-held c_target_22 by c_send_mono_ns)
        if group == "challenge_10_raw" and c_t.size > 40 and s_jrx.size > 40:
            # Deduplicate sensor timestamps
            valid_s = s_v & (s_jrx > 0)
            idx_s = np.flatnonzero(valid_s)
            _, u_rel = np.unique(s_jrx[idx_s], return_index=True)
            uidx = idx_s[np.sort(u_rel)]
            t_s = s_jrx[uidx]
            # Restrict to active policy window
            t_lo = int(c_t.min())
            t_hi = int(c_t.max())
            in_win = (t_s >= t_lo) & (t_s <= t_hi)
            uidx = uidx[in_win]
            t_s = t_s[in_win]
            if len(t_s) >= 100:
                # For each sensor frame t_s[i], find latest command sent at or before t_s[i]
                ci = np.clip(np.searchsorted(c_t, t_s, side="right") - 1, 0, len(c_t) - 1)
                qtgt_200 = raw["c_target_22"][ci].astype(np.float64)
                q_200 = raw["s_q"][uidx].astype(np.float64)
                dq_200 = raw["s_dq"][uidx].astype(np.float64)
                eff_200 = raw["s_effort"][uidx].astype(np.float64)
                tau_pd_200 = np.clip(KP[None, :] * (qtgt_200 - q_200) - KD[None, :] * dq_200, -EFF_LIM[None, :], EFF_LIM[None, :])
                d_qtgt = np.diff(qtgt_200, axis=0)
                d_eff = np.diff(eff_200, axis=0)
                d_dq = np.diff(dq_200, axis=0)

                def _accum(name, X, Y):
                    N_t = min(len(X), len(Y))
                    for li, lag in enumerate(lags_200):
                        if lag >= 0:
                            xs, ys = X[: N_t - lag], Y[lag:N_t]
                        else:
                            xs, ys = X[-lag:N_t], Y[: N_t + lag]
                        if len(xs) < 10:
                            continue
                        st = acc[name]
                        st["sx"][li] += xs.sum(axis=0)
                        st["sy"][li] += ys.sum(axis=0)
                        st["sxx"][li] += (xs * xs).sum(axis=0)
                        st["syy"][li] += (ys * ys).sum(axis=0)
                        st["sxy"][li] += (xs * ys).sum(axis=0)
                        st["n"][li] += len(xs)

                _accum("tau_pd_to_effort", tau_pd_200, eff_200)
                _accum("dqtgt_to_deffort", d_qtgt, d_eff)
                _accum("dqtgt_to_ddq", d_qtgt, d_dq)

        per_session_summary.append(
            {
                "session_id": sdir.name,
                "group": group,
                "n_pol": int(len(p_t)),
                "n_sen": int(len(s_jrx)),
                "n_cmd": int(len(c_t)),
                "pol_dt_med_ms": float(np.median(p_dt)) if len(p_dt) else float("nan"),
                "obs_rx_age_med_ms": float(np.median(matched_rx_lag)) if matched_rx_lag else float("nan"),
                "cmd_first_lat_med_ms": float(np.median(first_lat)) if first_lat else float("nan"),
            }
        )

    def _stats(arr_list):
        if not arr_list:
            return {}
        a = np.concatenate(arr_list)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {}
        return {
            "n": int(a.size),
            "mean": round(float(a.mean()), 4),
            "std": round(float(a.std()), 4),
            "p05": round(float(np.percentile(a, 5)), 4),
            "p50": round(float(np.percentile(a, 50)), 4),
            "p95": round(float(np.percentile(a, 95)), 4),
            "p99": round(float(np.percentile(a, 99)), 4),
            "min": round(float(a.min()), 4),
            "max": round(float(a.max()), 4),
        }

    # Finalize 200 Hz lag correlation matrices
    xcorr_200 = {}
    for nm in stats_names:
        st = acc[nm]
        n = np.maximum(st["n"], 1.0)
        mx = st["sx"] / n
        my = st["sy"] / n
        vx = np.maximum(st["sxx"] / n - mx * mx, 1e-12)
        vy = np.maximum(st["syy"] / n - my * my, 1e-12)
        corr = (st["sxy"] / n - mx * my) / np.sqrt(vx * vy)  # (n_lags, 22)
        peak_idx = np.argmax(corr, axis=0)
        peak_lags_ticks = [lags_200[i] for i in peak_idx]
        peak_lags_ms = [lags_200[i] * 5.0 for i in peak_idx]
        peak_corrs = [round(float(corr[peak_idx[j], j]), 4) for j in range(J)]
        lag0_corrs = [round(float(corr[lags_200.index(0), j]), 4) for j in range(J)]
        xcorr_200[nm] = {
            "lags_ticks_5ms": lags_200,
            "mean_across_joints": [round(float(v), 4) for v in np.mean(corr, axis=1)],
            "leg_mean_across_joints": [round(float(v), 4) for v in np.mean(corr[:, :12], axis=1)],
            "per_joint_peak_lag_ms": {Q1_CANONICAL_JOINT_NAMES[j]: peak_lags_ms[j] for j in range(J)},
            "per_joint_peak_corr": {Q1_CANONICAL_JOINT_NAMES[j]: peak_corrs[j] for j in range(J)},
            "per_joint_lag0_corr": {Q1_CANONICAL_JOINT_NAMES[j]: lag0_corrs[j] for j in range(J)},
            "corr_matrix": np.round(corr, 4).tolist(),
        }

    # Also compute SIM 200 Hz reference xcorr from stream200_train3k_exact.npz (dqtgt -> ddq)
    sim200 = dict(np.load(PATHS["h6_stream200"]))
    h6_gt_pt = torch.load(PATHS["h6_gt_exact"], map_location="cpu", weights_only=False)
    act_50 = h6_gt_pt["action"].numpy().astype(np.float64)  # (6, 500, 22)
    # Repeat each 50 Hz action for 4 substeps (200 Hz)
    act_200 = np.repeat(act_50, 4, axis=1)  # (6, 2000, 22)
    qtgt_sim200 = Q_DEF[None, None, :] + Q1_ACTION_SCALE * act_200
    dq_sim200 = sim200["dq_200"].astype(np.float64)
    T200 = min(qtgt_sim200.shape[1], dq_sim200.shape[1])
    d_qtgt_s = np.diff(qtgt_sim200[:, :T200, :], axis=1)
    d_dq_s = np.diff(dq_sim200[:, :T200, :], axis=1)
    sim_corr_200 = np.zeros((n_lags, J))
    for li, lag in enumerate(lags_200):
        if lag >= 0:
            xs = d_qtgt_s[:, : T200 - 1 - lag, :].reshape(-1, J)
            ys = d_dq_s[:, lag : T200 - 1, :].reshape(-1, J)
        else:
            xs = d_qtgt_s[:, -lag : T200 - 1, :].reshape(-1, J)
            ys = d_dq_s[:, : T200 - 1 + lag, :].reshape(-1, J)
        for j in range(J):
            sim_corr_200[li, j] = safe_corr(xs[:, j], ys[:, j])
    sim_peak_idx = np.argmax(sim_corr_200, axis=0)
    xcorr_200["sim_h6_dqtgt_to_ddq"] = {
        "lags_ticks_5ms": lags_200,
        "mean_across_joints": [round(float(v), 4) for v in np.mean(sim_corr_200, axis=1)],
        "leg_mean_across_joints": [round(float(v), 4) for v in np.mean(sim_corr_200[:, :12], axis=1)],
        "per_joint_peak_lag_ms": {Q1_CANONICAL_JOINT_NAMES[j]: lags_200[sim_peak_idx[j]] * 5.0 for j in range(J)},
        "per_joint_peak_corr": {
            Q1_CANONICAL_JOINT_NAMES[j]: round(float(sim_corr_200[sim_peak_idx[j], j]), 4) for j in range(J)
        },
    }

    return {
        "n_sessions_audited": len(per_session_summary),
        "policy_dt_ms": _stats(all_pol_dt_ms),
        "sensor_dt_ms": _stats(all_sen_dt_ms),
        "cmd_dt_ms": _stats(all_cmd_dt_ms),
        "joint_src_to_rx_ms": _stats(all_joint_src_to_rx_ms),
        "imu_src_to_rx_ms": _stats(all_imu_src_to_rx_ms),
        "imu_rx_minus_joint_rx_ms": _stats(all_imu_vs_joint_rx_ms),
        "sensor_data_age_ms": _stats(all_age_ms),
        "pol_tick_minus_obs_joint_rx_ms": _stats(all_pol_minus_obs_joint_rx_ms),
        "pol_tick_minus_obs_joint_src_ms": _stats(all_pol_minus_obs_joint_src_ms),
        "cmd_first_send_minus_pol_tick_ms": _stats(all_cmd_first_minus_pol_ms),
        "cmd_last_send_minus_pol_tick_ms": _stats(all_cmd_last_minus_pol_ms),
        "substep_count_per_tick": _stats(all_substep_counts),
        "fresh_joint_mean_frac": round(float(np.mean(fresh_joint_frac)), 4) if fresh_joint_frac else None,
        "fresh_imu_mean_frac": round(float(np.mean(fresh_imu_frac)), 4) if fresh_imu_frac else None,
        "raw_vs_proc_action_max_diff": round(float(max(raw_vs_proc_diff_max)), 6) if raw_vs_proc_diff_max else None,
        "proc_vs_applied_action_max_diff": round(float(max(proc_vs_applied_diff_max)), 6) if proc_vs_applied_diff_max else None,
        "obs_q_match_median_err_rad": round(float(np.median(obs_match_err_max)), 6) if obs_match_err_max else None,
        "total_cmd_records": total_cmd_cnt,
        "slew_override_cnt": slew_override_cnt,
        "safety_override_cnt": safety_override_cnt,
        "xcorr_200hz": xcorr_200,
        "per_session": per_session_summary,
    }


# ---------------------------------------------------------------------------
# Section 2C & Section 4: 50 Hz lag xcorr, frequency response, and raw physics
# ---------------------------------------------------------------------------
def build_mujoco_fk():
    spec = build_q1_mjspec(include_visuals=False)
    model = spec.compile()
    data = mujoco.MjData(model)
    l_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"))
    r_bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"))
    return model, data, l_bid, r_bid


def compute_dataset_physics_and_timing_50hz(
    name: str, trajs: list[dict[str, np.ndarray]], mj_fk: tuple, max_fk_frames: int = 4000
) -> dict[str, Any]:
    """Full Section 2C + Section 4 audit for one dataset (all 22 joints + 3 root axes)."""
    dt = 0.02
    lags_50 = [-3, -2, -1, 0, 1, 2, 3, 4, 5]
    J = 22

    # Collect contiguous segments
    seg_list = []
    for ti, tr in enumerate(trajs):
        for s, e in get_contiguous_valid_segments(tr, min_len=32):
            seg_list.append((ti, s, e))

    # Concatenate aligned transition pairs across all valid contiguous segments
    q_t_l, q_tp1_l, dq_t_l, dq_tp1_l = [], [], [], []
    a_t_l, pa_t_l, eff_t_l, eff_tp1_l = [], [], [], []
    R_t_l, R_tp1_l, wb_t_l, wb_tp1_l, ab_t_l, g_obs_l = [], [], [], [], [], []
    vb_t_l, vb_tp1_l, vw_t_l, vw_tp1_l, cmd_t_l = [], [], [], [], []
    # Also store segments for lag xcorr & PSD
    seg_arrays = []

    for ti, s, e in seg_list:
        tr = trajs[ti]
        s57 = tr["state_57"][s:e]
        q = s57[:, 7:29]
        dq = s57[:, 35:57]
        quat = s57[:, 3:7]
        vw = s57[:, 29:32]
        ww = s57[:, 32:35]
        R = quat_wxyz_to_rotmat_batch(quat)
        vb = np.einsum("tji,tj->ti", R, vw)
        wb_s57 = np.einsum("tji,tj->ti", R, ww)
        wb_obs = tr["enc97"][s:e, 3:6]
        g_obs = tr["enc97"][s:e, 0:3]
        act = tr["action"][s:e]
        pact = tr["prev_action"][s:e]
        eff = tr["motor_torque"][s:e]
        ab = tr["imu_accel"][s:e]
        cmd = tr["command"][s:e]

        q_t_l.append(q[:-1])
        q_tp1_l.append(q[1:])
        dq_t_l.append(dq[:-1])
        dq_tp1_l.append(dq[1:])
        a_t_l.append(act[:-1])
        pa_t_l.append(pact[:-1])
        eff_t_l.append(eff[:-1])
        eff_tp1_l.append(eff[1:])
        R_t_l.append(R[:-1])
        R_tp1_l.append(R[1:])
        wb_t_l.append(wb_obs[:-1])
        wb_tp1_l.append(wb_obs[1:])
        ab_t_l.append(ab[:-1])
        g_obs_l.append(g_obs[:-1])
        vb_t_l.append(vb[:-1])
        vb_tp1_l.append(vb[1:])
        vw_t_l.append(vw[:-1])
        vw_tp1_l.append(vw[1:])
        cmd_t_l.append(cmd[:-1])

        tau_pd_act = np.clip(KP * (Q_DEF + Q1_ACTION_SCALE * act - q) - KD * dq, -EFF_LIM, EFF_LIM)
        tau_pd_prev = np.clip(KP * (Q_DEF + Q1_ACTION_SCALE * pact - q) - KD * dq, -EFF_LIM, EFF_LIM)
        seg_arrays.append(
            {
                "q": q,
                "dq": dq,
                "act": act,
                "pact": pact,
                "eff": eff,
                "tau_pd_act": tau_pd_act,
                "tau_pd_prev": tau_pd_prev,
                "vb": vb,
                "wb": wb_obs,
                "ab": ab,
                "cmd": cmd,
                "cp": tr["est_contact_prob"][s:e] if "est_contact_prob" in tr and tr["est_contact_prob"] is not None else None,
                "slip": tr["est_slip"][s:e] if "est_slip" in tr and tr["est_slip"] is not None else None,
                "R": R,
                "quat": quat,
                "pos": s57[:, 0:3],
            }
        )

    q_t = np.concatenate(q_t_l)
    q_tp1 = np.concatenate(q_tp1_l)
    dq_t = np.concatenate(dq_t_l)
    dq_tp1 = np.concatenate(dq_tp1_l)
    a_t = np.concatenate(a_t_l)
    pa_t = np.concatenate(pa_t_l)
    eff_t = np.concatenate(eff_t_l)
    eff_tp1 = np.concatenate(eff_tp1_l)
    R_t = np.concatenate(R_t_l)
    R_tp1 = np.concatenate(R_tp1_l)
    wb_t = np.concatenate(wb_t_l)
    wb_tp1 = np.concatenate(wb_tp1_l)
    ab_t = np.concatenate(ab_t_l)
    g_obs = np.concatenate(g_obs_l)
    vb_t = np.concatenate(vb_t_l)
    vb_tp1 = np.concatenate(vb_tp1_l)
    vw_t = np.concatenate(vw_t_l)
    vw_tp1 = np.concatenate(vw_tp1_l)
    cmd_t = np.concatenate(cmd_t_l)

    # ---- 2C. 50 Hz Lag Cross-Correlations across all 22 joints ----
    def _seg_lag_xcorr(fn_x, fn_y):
        mat = np.zeros((len(lags_50), J))
        for li, lag in enumerate(lags_50):
            xs_all, ys_all = [], []
            for seg in seg_arrays:
                X = fn_x(seg)
                Y = fn_y(seg)
                N = min(len(X), len(Y))
                if N <= abs(lag) + 5:
                    continue
                if lag >= 0:
                    xs_all.append(X[: N - lag])
                    ys_all.append(Y[lag:N])
                else:
                    xs_all.append(X[-lag:N])
                    ys_all.append(Y[: N + lag])
            if xs_all:
                Xa = np.concatenate(xs_all)
                Ya = np.concatenate(ys_all)
                for j in range(J):
                    mat[li, j] = safe_corr(Xa[:, j], Ya[:, j])
        peak_i = np.argmax(mat, axis=0)
        return {
            "lags_50hz": lags_50,
            "mean_all22": [round(float(v), 4) for v in np.nanmean(mat, axis=1)],
            "mean_legs12": [round(float(v), 4) for v in np.nanmean(mat[:, :12], axis=1)],
            "mean_arms8": [round(float(v), 4) for v in np.nanmean(mat[:, 14:22], axis=1)],
            "per_joint_peak_lag": {Q1_CANONICAL_JOINT_NAMES[j]: int(lags_50[peak_i[j]]) for j in range(J)},
            "per_joint_peak_corr": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(mat[peak_i[j], j]), 4) for j in range(J)},
            "per_joint_lag0_corr": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(mat[lags_50.index(0), j]), 4) for j in range(J)},
            "per_joint_lag1_corr": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(mat[lags_50.index(1), j]), 4) for j in range(J)},
            "corr_matrix": np.round(mat, 4).tolist(),
        }

    xcorr_50 = {
        "tau_pd_act_to_eff": _seg_lag_xcorr(lambda s: s["tau_pd_act"], lambda s: s["eff"]),
        "tau_pd_prev_to_eff": _seg_lag_xcorr(lambda s: s["tau_pd_prev"], lambda s: s["eff"]),
        "dact_to_deff": _seg_lag_xcorr(lambda s: np.diff(s["act"], axis=0), lambda s: np.diff(s["eff"], axis=0)),
        "dact_to_ddq": _seg_lag_xcorr(
            lambda s: np.diff(s["act"], axis=0),
            lambda s: np.diff(s["dq"], axis=0) / dt,
        ),
        "act_to_dq": _seg_lag_xcorr(lambda s: s["act"], lambda s: s["dq"]),
        "act_to_ddq": _seg_lag_xcorr(lambda s: s["act"][:-1], lambda s: np.diff(s["dq"], axis=0) / dt),
        "eff_to_ddq": _seg_lag_xcorr(lambda s: s["eff"][:-1], lambda s: np.diff(s["dq"], axis=0) / dt),
    }

    # ---- 2C. Frequency-band Transfer Function H(f) = S_xy / S_xx for action -> q_rel & action -> effort ----
    bands = [(0.2, 2.0, "0-2Hz"), (2.0, 5.0, "2-5Hz"), (5.0, 12.0, "5-12Hz"), (12.0, 24.5, "12-25Hz")]
    nperseg = 128
    # Average Welch Sxx, Syy, Sxy across segments with len >= nperseg
    long_segs = [s for s in seg_arrays if len(s["act"]) >= nperseg]
    freq_resp: dict[str, Any] = {}
    if long_segs:
        for pair_name, x_fn, y_fn in [
            ("act_to_qrel", lambda s: s["act"] * Q1_ACTION_SCALE, lambda s: s["q"] - Q_DEF),
            ("act_to_eff", lambda s: s["act"], lambda s: s["eff"]),
            ("tau_pd_act_to_eff", lambda s: s["tau_pd_act"], lambda s: s["eff"]),
        ]:
            Sxx_sum, Syy_sum, Sxy_sum = None, None, None
            w_tot = 0.0
            for seg in long_segs:
                X = x_fn(seg)
                Y = y_fn(seg)
                w = float(len(X))
                f, sxx = signal.welch(X, fs=50.0, nperseg=nperseg, axis=0)
                _, syy = signal.welch(Y, fs=50.0, nperseg=nperseg, axis=0)
                _, sxy = signal.csd(X, Y, fs=50.0, nperseg=nperseg, axis=0)
                if Sxx_sum is None:
                    Sxx_sum = sxx * w
                    Syy_sum = syy * w
                    Sxy_sum = sxy * w
                else:
                    Sxx_sum += sxx * w
                    Syy_sum += syy * w
                    Sxy_sum += sxy * w
                w_tot += w
            Sxx = Sxx_sum / w_tot
            Syy = Syy_sum / w_tot
            Sxy = Sxy_sum / w_tot
            H = Sxy / np.maximum(Sxx, 1e-12)
            coh = (np.abs(Sxy) ** 2) / np.maximum(Sxx * Syy, 1e-12)
            band_out = {}
            for flo, fhi, bname in bands:
                bm = (f >= flo) & (f < fhi)
                # Weighted by Sxx within band
                w_b = Sxx[bm]
                gain_j = np.sum(np.abs(H[bm]) * w_b, axis=0) / np.maximum(np.sum(w_b, axis=0), 1e-12)
                # Circular mean phase weighted by coherence * Sxx
                H_b = np.sum(Sxy[bm], axis=0) / np.maximum(np.sum(Sxx[bm], axis=0), 1e-12)
                phase_deg_j = np.degrees(np.angle(H_b))
                coh_j = np.mean(coh[bm], axis=0)
                band_out[bname] = {
                    "gain_all22_mean": round(float(np.mean(gain_j)), 4),
                    "gain_legs12_mean": round(float(np.mean(gain_j[:12])), 4),
                    "phase_deg_legs12_mean": round(float(np.mean(phase_deg_j[:12])), 2),
                    "coherence_legs12_mean": round(float(np.mean(coh_j[:12])), 4),
                    "per_joint_gain": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(gain_j[j]), 4) for j in range(J)},
                    "per_joint_phase_deg": {Q1_CANONICAL_JOINT_NAMES[j]: round(float(phase_deg_j[j]), 2) for j in range(J)},
                }
            freq_resp[pair_name] = band_out

    # ---- Section 4: Per-Joint Physical Consistency (ALL 22 JOINTS) ----
    dq_fd = (q_tp1 - q_t) / dt
    dq_mid = 0.5 * (dq_t + dq_tp1)
    ddq_fd = (dq_tp1 - dq_t) / dt
    tau_pd_t_act = np.clip(KP * (Q_DEF + Q1_ACTION_SCALE * a_t - q_t) - KD * dq_t, -EFF_LIM, EFF_LIM)
    tau_pd_t_prev = np.clip(KP * (Q_DEF + Q1_ACTION_SCALE * pa_t - q_t) - KD * dq_t, -EFF_LIM, EFF_LIM)

    per_joint = {}
    for j, jname in enumerate(Q1_CANONICAL_JOINT_NAMES):
        r2_dq, sl_dq, _, rmse_dq = safe_r2_slope(dq_mid[:, j], dq_fd[:, j])
        r2_dq_t, _, _, rmse_dq_t = safe_r2_slope(dq_t[:, j], dq_fd[:, j])
        r2_dq_tp1, _, _, rmse_dq_tp1 = safe_r2_slope(dq_tp1[:, j], dq_fd[:, j])

        # PD consistency: compare eff[t] vs tau_pd(prev_action[t]), eff[t+1] vs tau_pd(action[t]), eff[t] vs tau_pd(action[t])
        r2_pd_prev_t, sl_pd_prev_t, off_pd_prev_t, rmse_pd_prev_t = safe_r2_slope(tau_pd_t_prev[:, j], eff_t[:, j])
        r2_pd_act_tp1, sl_pd_act_tp1, off_pd_act_tp1, rmse_pd_act_tp1 = safe_r2_slope(tau_pd_t_act[:, j], eff_tp1[:, j])
        r2_pd_act_t, sl_pd_act_t, _, rmse_pd_act_t = safe_r2_slope(tau_pd_t_act[:, j], eff_t[:, j])

        # Sign agreement where |tau_pd| > 1.0 Nm
        m_nz = np.abs(tau_pd_t_act[:, j]) > 1.0
        sign_agree_tp1 = float(np.mean(np.sign(tau_pd_t_act[m_nz, j]) == np.sign(eff_tp1[m_nz, j]))) if m_nz.sum() > 20 else float("nan")
        m_nzp = np.abs(tau_pd_t_prev[:, j]) > 1.0
        sign_agree_prev_t = float(np.mean(np.sign(tau_pd_t_prev[m_nzp, j]) == np.sign(eff_t[m_nzp, j]))) if m_nzp.sum() > 20 else float("nan")

        # Effort -> ddq correlation
        corr_eff_ddq = safe_corr(eff_tp1[:, j], ddq_fd[:, j])
        corr_efft_ddq = safe_corr(eff_t[:, j], ddq_fd[:, j])
        corr_taupd_ddq = safe_corr(tau_pd_t_act[:, j], ddq_fd[:, j])

        # Saturation fractions
        eff_sat = float(np.mean(np.abs(eff_t[:, j]) >= 0.95 * EFF_LIM[j]))
        act_clip = float(np.mean(np.abs(a_t[:, j]) >= 7.9))

        per_joint[jname] = {
            "dq_mid_vs_dq_fd_r2": round(r2_dq, 4),
            "dq_mid_vs_dq_fd_slope": round(sl_dq, 4),
            "dq_mid_vs_dq_fd_rmse": round(rmse_dq, 4),
            "dq_t_vs_dq_fd_rmse": round(rmse_dq_t, 4),
            "dq_tp1_vs_dq_fd_rmse": round(rmse_dq_tp1, 4),
            "pd_prev_to_eff_t_r2": round(r2_pd_prev_t, 4),
            "pd_prev_to_eff_t_slope": round(sl_pd_prev_t, 4),
            "pd_prev_to_eff_t_offset_nm": round(off_pd_prev_t, 4),
            "pd_prev_to_eff_t_rmse_nm": round(rmse_pd_prev_t, 4),
            "pd_prev_to_eff_t_sign_agree": round(sign_agree_prev_t, 4),
            "pd_act_to_eff_tp1_r2": round(r2_pd_act_tp1, 4),
            "pd_act_to_eff_tp1_slope": round(sl_pd_act_tp1, 4),
            "pd_act_to_eff_tp1_offset_nm": round(off_pd_act_tp1, 4),
            "pd_act_to_eff_tp1_rmse_nm": round(rmse_pd_act_tp1, 4),
            "pd_act_to_eff_tp1_sign_agree": round(sign_agree_tp1, 4),
            "pd_act_to_eff_t_r2": round(r2_pd_act_t, 4),
            "pd_act_to_eff_t_slope": round(sl_pd_act_t, 4),
            "eff_std_nm": round(float(np.std(eff_t[:, j])), 4),
            "tau_pd_std_nm": round(float(np.std(tau_pd_t_act[:, j])), 4),
            "eff_to_taupd_std_ratio": round(float(np.std(eff_t[:, j]) / max(np.std(tau_pd_t_act[:, j]), 1e-6)), 4),
            "corr_eff_t_ddq": round(corr_efft_ddq, 4),
            "corr_eff_tp1_ddq": round(corr_eff_ddq, 4),
            "corr_taupd_act_ddq": round(corr_taupd_ddq, 4),
            "eff_sat_95pct_frac": round(eff_sat, 5),
            "act_clip_frac": round(act_clip, 5),
        }

    # ---- Section 4: Per-Axis Root Kinematics & IMU Consistency ----
    # 1. Gyro w_b vs SO(3) log(R_t^T R_{t+1}) / dt
    dR = np.einsum("tji,tjk->tik", R_t, R_tp1)
    w_quat_fd = rotmat_log_batch(dR) / dt
    w_mid = 0.5 * (wb_t + wb_tp1)
    gyro_axes = {}
    for ax_i, ax in enumerate(["wx", "wy", "wz"]):
        r2, sl, off, rmse = safe_r2_slope(w_mid[:, ax_i], w_quat_fd[:, ax_i])
        gyro_axes[ax] = {
            "r2": round(r2, 4),
            "slope": round(sl, 4),
            "bias_rad_s": round(float(np.mean(w_mid[:, ax_i] - w_quat_fd[:, ax_i])), 5),
            "rmse_rad_s": round(rmse, 4),
            "corr_wt": round(safe_corr(wb_t[:, ax_i], w_quat_fd[:, ax_i]), 4),
            "corr_wtp1": round(safe_corr(wb_tp1[:, ax_i], w_quat_fd[:, ax_i]), 4),
        }

    # 2. Projected gravity obs vs R^T [0, 0, -1]
    g_from_R = np.einsum("tji,j->ti", R_t, np.array([0.0, 0.0, -1.0]))
    g_err = g_obs - g_from_R
    proj_g_audit = {
        ax: {
            "bias": round(float(np.mean(g_err[:, i])), 5),
            "rmse": round(float(np.sqrt(np.mean(g_err[:, i] ** 2))), 5),
        }
        for i, ax in enumerate(["gx", "gy", "gz"])
    }

    # 3. IMU lin_acc vs world acceleration + gravity (check BOTH sign conventions & gravity norm!)
    # Specific force f_b = R_t^T (a_w - g_w), with g_w = [0, 0, -9.81] -> when standing, f_b ≈ [0, 0, +9.81]
    a_w_fd = (vw_tp1 - vw_t) / dt
    g_w = np.array([0.0, 0.0, -9.81])
    f_b_expected = np.einsum("tji,tj->ti", R_t, a_w_fd - g_w[None, :])
    # Also dynamic linear accel in body frame: a_b_dyn = ab_t + R_t^T g_w  (if ab_t is specific force ~ +9.81 on z)
    # Check mean ab_t[2] to verify sign!
    ab_mean = np.mean(ab_t, axis=0)
    ab_norm_mean = float(np.mean(np.linalg.norm(ab_t, axis=-1)))
    # Compare ab_t vs f_b_expected (and vs a_b_fd = R^T a_w_fd in case gravity already removed)
    a_b_nograv = np.einsum("tji,tj->ti", R_t, a_w_fd)
    imu_acc_axes = {}
    for ax_i, ax in enumerate(["ax", "ay", "az"]):
        r2_sf, sl_sf, off_sf, rmse_sf = safe_r2_slope(f_b_expected[:, ax_i], ab_t[:, ax_i])
        r2_ng, _, _, rmse_ng = safe_r2_slope(a_b_nograv[:, ax_i], ab_t[:, ax_i])
        # Also test 1-step shifted ab_tp1 vs f_b_expected
        imu_acc_axes[ax] = {
            "raw_mean_mps2": round(float(ab_mean[ax_i]), 4),
            "raw_std_mps2": round(float(np.std(ab_t[:, ax_i])), 4),
            "expected_sf_mean_mps2": round(float(np.mean(f_b_expected[:, ax_i])), 4),
            "expected_sf_std_mps2": round(float(np.std(f_b_expected[:, ax_i])), 4),
            "vs_specific_force_r2": round(r2_sf, 4),
            "vs_specific_force_slope": round(sl_sf, 4),
            "vs_specific_force_bias": round(float(np.mean(ab_t[:, ax_i] - f_b_expected[:, ax_i])), 4),
            "vs_specific_force_rmse": round(rmse_sf, 4),
            "vs_nograv_acc_r2": round(r2_ng, 4),
            "vs_nograv_acc_rmse": round(rmse_ng, 4),
        }
    imu_acc_axes["norm_mean_mps2"] = round(ab_norm_mean, 4)

    # 4. Standing-period audit (|cmd| < 0.03 and ||dq_legs||_rms < 0.35 rad/s)
    cmd_norm = np.linalg.norm(cmd_t, axis=-1)
    dq_leg_rms = np.sqrt(np.mean(dq_t[:, :12] ** 2, axis=-1))
    stand_m = (cmd_norm < 0.03) & (dq_leg_rms < 0.35)
    # Also check looser cmd_zero mask (stepping in place vs quiet stand)
    cmd_zero_m = cmd_norm < 0.03
    standing_audit = {
        "n_cmd_zero_frames": int(cmd_zero_m.sum()),
        "n_quiet_stand_frames": int(stand_m.sum()),
    }
    for label, mask in [("cmd_zero", cmd_zero_m), ("quiet_stand", stand_m)]:
        if mask.sum() >= 20:
            R_s = R_t[mask]
            pitch_deg = np.degrees(np.arcsin(np.clip(-R_s[:, 2, 0], -1.0, 1.0)))
            roll_deg = np.degrees(np.arctan2(R_s[:, 2, 1], R_s[:, 2, 2]))
            ab_res = ab_t[mask] - np.einsum("tji,j->ti", R_s, np.array([0.0, 0.0, 9.81]))
            standing_audit[label] = {
                "vb_mean": [round(float(x), 4) for x in np.mean(vb_t[mask], axis=0)],
                "vb_std": [round(float(x), 4) for x in np.std(vb_t[mask], axis=0)],
                "vb_rmse": [round(float(x), 4) for x in np.sqrt(np.mean(vb_t[mask] ** 2, axis=0))],
                "wb_mean": [round(float(x), 4) for x in np.mean(wb_t[mask], axis=0)],
                "wb_std": [round(float(x), 4) for x in np.std(wb_t[mask], axis=0)],
                "ab_minus_g_mean": [round(float(x), 4) for x in np.mean(ab_res, axis=0)],
                "ab_minus_g_std": [round(float(x), 4) for x in np.std(ab_res, axis=0)],
                "pitch_mean_deg": round(float(np.mean(pitch_deg)), 3),
                "pitch_std_deg": round(float(np.std(pitch_deg)), 3),
                "roll_mean_deg": round(float(np.mean(roll_deg)), 3),
                "roll_std_deg": round(float(np.std(roll_deg)), 3),
            }

    # 5. Independent Foot-Sole Kinematic Stance Velocity Residual (via MuJoCo FK + Jacobian)
    # Computes v_kin_b = -(v_sole_in_body + w_b x p_sole_in_body) for the lower foot (independent of RTS & IMU accel!)
    model, data, l_bid, r_bid = mj_fk
    sole_off = np.array([0.0, 0.0, -0.040], dtype=np.float64)
    # Subsample uniformly up to max_fk_frames across valid frames
    N_all = len(q_t)
    step = max(1, N_all // max_fk_frames)
    idxs = np.arange(0, N_all, step)
    v_kin_list = []
    v_state_list = []
    foot_z_diff_list = []
    for k in idxs:
        # Place pelvis at origin with body orientation R_t[k] = I to get sole pos & Jacobian in body frame directly!
        data.qpos[0:3] = 0.0
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7:29] = q_t[k]
        data.qvel[0:6] = 0.0
        data.qvel[6:28] = dq_t[k]
        mujoco.mj_forward(model, data)
        # World z of left and right sole using R_t[k]
        p_l_b = data.xpos[l_bid] + data.xmat[l_bid].reshape(3, 3) @ sole_off
        p_r_b = data.xpos[r_bid] + data.xmat[r_bid].reshape(3, 3) @ sole_off
        zl_w = float((R_t[k] @ p_l_b)[2])
        zr_w = float((R_t[k] @ p_r_b)[2])
        # Compute sole linear velocity in body frame via mj_jac
        jacp = np.zeros((3, model.nv))
        if zl_w <= zr_w:
            bid, p_b = l_bid, p_l_b
            foot_z_diff = zr_w - zl_w
        else:
            bid, p_b = r_bid, p_r_b
            foot_z_diff = zl_w - zr_w
        mujoco.mj_jac(model, data, jacp, None, p_b, bid)
        v_sole_rel_b = jacp[:, 6:28] @ dq_t[k]
        v_kin_b = -(v_sole_rel_b + np.cross(wb_t[k], p_b))
        v_kin_list.append(v_kin_b)
        v_state_list.append(vb_t[k])
        foot_z_diff_list.append(foot_z_diff)

    v_kin = np.asarray(v_kin_list)
    v_st = np.asarray(v_state_list)
    fz_diff = np.asarray(foot_z_diff_list)
    # Single-stance mask (one foot clearly lower by > 15 mm -> stance foot well-defined) & all frames
    st_res = v_st - v_kin
    ss_mask = fz_diff > 0.015
    stance_kin_audit = {
        "n_fk_frames": int(len(v_kin)),
        "n_clear_single_stance": int(ss_mask.sum()),
        "all_frames": {
            ax: {
                "bias": round(float(np.mean(st_res[:, i])), 4),
                "rmse": round(float(np.sqrt(np.mean(st_res[:, i] ** 2))), 4),
                "corr": round(safe_corr(v_st[:, i], v_kin[:, i]), 4),
            }
            for i, ax in enumerate(["vx", "vy", "vz"])
        },
        "clear_single_stance": {
            ax: {
                "bias": round(float(np.mean(st_res[ss_mask, i])), 4),
                "rmse": round(float(np.sqrt(np.mean(st_res[ss_mask, i] ** 2))), 4),
                "corr": round(safe_corr(v_st[ss_mask, i], v_kin[ss_mask, i]), 4),
            }
            for i, ax in enumerate(["vx", "vy", "vz"])
        }
        if ss_mask.sum() >= 30
        else {},
    }

    return {
        "dataset": name,
        "n_trajs": len(trajs),
        "n_valid_segments": len(seg_list),
        "n_valid_transitions": int(len(q_t)),
        "xcorr_50hz": xcorr_50,
        "freq_response_50hz": freq_resp,
        "per_joint_physics": per_joint,
        "root_gyro_consistency": gyro_axes,
        "root_proj_gravity_consistency": proj_g_audit,
        "root_imu_accel_consistency": imu_acc_axes,
        "standing_audit": standing_audit,
        "stance_foot_kinematic_residual": stance_kin_audit,
    }


# ---------------------------------------------------------------------------
# Section 3: RTS Estimation Quality Audit (Paired SIM GT/E1/RTS + REAL E1/RTS)
# ---------------------------------------------------------------------------
def compare_vel_pair(
    ref_trajs: list[dict[str, np.ndarray]],
    est_trajs: list[dict[str, np.ndarray]],
    label: str,
) -> dict[str, Any]:
    """Compare est vs ref (GT) root_lin_vel (body frame) in full detail."""
    dt = 0.02
    assert len(ref_trajs) == len(est_trajs)
    vb_ref_l, vb_est_l = [], []
    vb_ref_prev_l, vb_est_prev_l = [], []
    dvb_ref_l, dvb_est_l = [], []
    da_norm_l, dcmd_norm_l, v_mag_l = [], [], []
    h_errs = {h: {"vb": [], "pxy": [], "z": []} for h in (1, 8, 24)}
    nperseg = 128
    psd_ref_sum, psd_est_sum, csd_sum = None, None, None
    psd_w = 0.0
    lags = list(range(-5, 6))
    lag_x_l, lag_y_l = [], []

    for rtr, etr in zip(ref_trajs, est_trajs):
        T = min(len(rtr["state_57"]), len(etr["state_57"]))
        sr = rtr["state_57"][:T]
        se = etr["state_57"][:T]
        Rr = quat_wxyz_to_rotmat_batch(sr[:, 3:7])
        Re = quat_wxyz_to_rotmat_batch(se[:, 3:7])
        vbr = np.einsum("tji,tj->ti", Rr, sr[:, 29:32])
        vbe = np.einsum("tji,tj->ti", Re, se[:, 29:32])
        act = rtr["action"][:T]
        cmd = rtr["command"][:T]

        vb_ref_l.append(vbr)
        vb_est_l.append(vbe)
        vb_ref_prev_l.append(vbr[:-1])
        vb_est_prev_l.append(vbe[:-1])
        dvb_ref_l.append(np.diff(vbr, axis=0))
        dvb_est_l.append(np.diff(vbe, axis=0))
        da_norm_l.append(np.linalg.norm(np.diff(act, axis=0), axis=-1))
        dcmd_norm_l.append(np.linalg.norm(np.diff(cmd, axis=0), axis=-1))
        v_mag_l.append(np.linalg.norm(vbr[:-1, :2], axis=-1))
        lag_x_l.append(vbr)
        lag_y_l.append(vbe)

        for H in (1, 8, 24):
            if T > H:
                h_errs[H]["vb"].append((vbe[H:] - vbe[:-H]) - (vbr[H:] - vbr[:-H]))
                # Body-frame horizontal displacement change in H steps (yaw-invariant!)
                dp_r = np.einsum("tji,tj->ti", Rr[:-H], sr[H:, 0:3] - sr[:-H, 0:3])
                dp_e = np.einsum("tji,tj->ti", Re[:-H], se[H:, 0:3] - se[:-H, 0:3])
                h_errs[H]["pxy"].append(dp_e[:, :2] - dp_r[:, :2])
                h_errs[H]["z"].append((se[H:, 2] - se[:-H, 2]) - (sr[H:, 2] - sr[:-H, 2]))

        if T >= nperseg:
            f, pr = signal.welch(vbr, fs=50.0, nperseg=nperseg, axis=0)
            _, pe = signal.welch(vbe, fs=50.0, nperseg=nperseg, axis=0)
            _, cs = signal.csd(vbr, vbe, fs=50.0, nperseg=nperseg, axis=0)
            if psd_ref_sum is None:
                psd_ref_sum = pr * T
                psd_est_sum = pe * T
                csd_sum = cs * T
            else:
                psd_ref_sum += pr * T
                psd_est_sum += pe * T
                csd_sum += cs * T
            psd_w += T

    vbr = np.concatenate(vb_ref_l)
    vbe = np.concatenate(vb_est_l)
    err_prev = np.concatenate(vb_est_prev_l) - np.concatenate(vb_ref_prev_l)
    dvbr = np.concatenate(dvb_ref_l)
    dvbe = np.concatenate(dvb_est_l)
    da_norm = np.concatenate(da_norm_l)
    dcmd_norm = np.concatenate(dcmd_norm_l)

    err = vbe - vbr
    derr = dvbe - dvbr

    per_axis = {}
    for i, ax in enumerate(["vx", "vy", "vz"]):
        r2, sl, off, rmse = safe_r2_slope(vbr[:, i], vbe[:, i])
        dr2, dsl, _, drmse = safe_r2_slope(dvbr[:, i], dvbe[:, i])
        # Cross-correlation lag (steps & parabolic sub-step ms)
        xc = []
        for lag in lags:
            xs, ys = [], []
            for a_arr, b_arr in zip(lag_x_l, lag_y_l):
                N = len(a_arr)
                if lag >= 0:
                    xs.append(a_arr[: N - lag, i])
                    ys.append(b_arr[lag:N, i])
                else:
                    xs.append(a_arr[-lag:N, i])
                    ys.append(b_arr[: N + lag, i])
            xc.append(safe_corr(np.concatenate(xs), np.concatenate(ys)))
        pk = int(np.argmax(xc))
        lag_step = float(lags[pk])
        if 0 < pk < len(lags) - 1:
            y0, y1, y2 = xc[pk - 1], xc[pk], xc[pk + 1]
            denom = y0 - 2 * y1 + y2
            if abs(denom) > 1e-12:
                lag_step += 0.5 * (y0 - y2) / denom
        per_axis[ax] = {
            "mae": round(float(np.mean(np.abs(err[:, i]))), 4),
            "bias": round(float(np.mean(err[:, i])), 4),
            "rmse": round(rmse, 4),
            "r": round(float(np.sqrt(max(r2, 0.0))), 4),
            "amp_std_ratio": round(float(np.std(vbe[:, i]) / max(np.std(vbr[:, i]), 1e-9)), 4),
            "ols_slope": round(sl, 4),
            "phase_lag_ms": round(lag_step * 20.0, 2),
            "dv_rmse_mps": round(drmse, 4),
            "acc_rmse_mps2": round(drmse / dt, 4),
            "dv_r": round(float(np.sqrt(max(dr2, 0.0))), 4),
            "dv_amp_std_ratio": round(float(np.std(dvbe[:, i]) / max(np.std(dvbr[:, i]), 1e-9)), 4),
            "dv_ols_slope": round(dsl, 4),
        }

    # PSD band energy ratios & phase lag
    bands = [(0.2, 2.0, "0-2Hz"), (2.0, 5.0, "2-5Hz"), (5.0, 12.0, "5-12Hz"), (12.0, 24.5, "12-25Hz")]
    psd_bands = {}
    if psd_ref_sum is not None:
        pr = psd_ref_sum / psd_w
        pe = psd_est_sum / psd_w
        cs = csd_sum / psd_w
        for flo, fhi, bname in bands:
            bm = (f >= flo) & (f < fhi)
            er = np.sum(pr[bm], axis=0)
            ee = np.sum(pe[bm], axis=0)
            H_b = np.sum(cs[bm], axis=0) / np.maximum(np.sum(pr[bm], axis=0), 1e-12)
            psd_bands[bname] = {
                ax: {
                    "energy_ratio_est_over_ref": round(float(ee[i] / max(er[i], 1e-12)), 4),
                    "amp_ratio_sqrt": round(float(np.sqrt(ee[i] / max(er[i], 1e-12))), 4),
                    "gain_H": round(float(np.abs(H_b[i])), 4),
                    "phase_deg": round(float(np.degrees(np.angle(H_b[i]))), 2),
                }
                for i, ax in enumerate(["vx", "vy", "vz"])
            }

    # Transient regimes
    dv_mag = np.linalg.norm(dvbr[:, :2], axis=-1)
    q90_dv = np.percentile(dv_mag, 90)
    q90_da = np.percentile(da_norm, 90)
    v_mag = np.concatenate(v_mag_l)
    # Acceleration / deceleration / high-action-step / steady
    regimes = {
        "all": np.ones(len(dvbr), dtype=bool),
        "high_dv_top10pct": dv_mag >= q90_dv,
        "high_dact_top10pct": da_norm >= q90_da,
        "cmd_switch": dcmd_norm > 0.05,
        "startup_accel": (dvbr[:, 0] > np.percentile(dvbr[:, 0], 90)),
        "stop_decel": (dvbr[:, 0] < np.percentile(dvbr[:, 0], 10)),
        "steady_low_dv": (dv_mag < np.percentile(dv_mag, 50)) & (v_mag > 0.15),
    }
    transient_out = {}
    for rname, m in regimes.items():
        if m.sum() < 20:
            continue
        transient_out[rname] = {
            "n": int(m.sum()),
            "vxy_rmse": round(float(np.sqrt(np.mean(err_prev[m, :2] ** 2))), 4),
            "dv_xy_rmse": round(float(np.sqrt(np.mean(derr[m, :2] ** 2))), 4),
            "dv_x_std_ratio": round(float(np.std(dvbe[m, 0]) / max(np.std(dvbr[m, 0]), 1e-9)), 4),
            "dv_y_std_ratio": round(float(np.std(dvbe[m, 1]) / max(np.std(dvbr[m, 1]), 1e-9)), 4),
            "dv_x_corr": round(safe_corr(dvbr[m, 0], dvbe[m, 0]), 4),
        }

    # H1 / H8 / H24 state-change RMSE
    horizon_out = {}
    for H in (1, 8, 24):
        ev = np.concatenate(h_errs[H]["vb"])
        ep = np.concatenate(h_errs[H]["pxy"])
        ez = np.concatenate(h_errs[H]["z"])
        horizon_out[f"H{H}"] = {
            "dvx_rmse": round(float(np.sqrt(np.mean(ev[:, 0] ** 2))), 4),
            "dvy_rmse": round(float(np.sqrt(np.mean(ev[:, 1] ** 2))), 4),
            "dvz_rmse": round(float(np.sqrt(np.mean(ev[:, 2] ** 2))), 4),
            "dpxy_rmse_m": round(float(np.sqrt(np.mean(ep ** 2))), 4),
            "dz_rmse_m": round(float(np.sqrt(np.mean(ez ** 2))), 4),
        }

    return {
        "label": label,
        "n_frames": int(len(vbr)),
        "per_axis": per_axis,
        "psd_bands": psd_bands,
        "transient_regimes": transient_out,
        "horizon_state_change_rmse": horizon_out,
    }


def audit_real_e1_vs_rts(real_trajs: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Compare causal E1 (est_v_b_e1) vs offline RTS (state_57 v_b) on REAL sessions."""
    vb_e1_l, vb_rts_l, dvb_e1_l, dvb_rts_l, da_l = [], [], [], [], []
    nperseg = 128
    pe1_sum, prts_sum = None, None
    w_tot = 0.0
    for tr in real_trajs:
        if tr.get("est_v_b_e1") is None:
            continue
        for s, e in get_contiguous_valid_segments(tr, min_len=32):
            s57 = tr["state_57"][s:e]
            R = quat_wxyz_to_rotmat_batch(s57[:, 3:7])
            v_rts = np.einsum("tji,tj->ti", R, s57[:, 29:32])
            v_e1 = tr["est_v_b_e1"][s:e]
            act = tr["action"][s:e]
            vb_e1_l.append(v_e1)
            vb_rts_l.append(v_rts)
            dvb_e1_l.append(np.diff(v_e1, axis=0))
            dvb_rts_l.append(np.diff(v_rts, axis=0))
            da_l.append(np.linalg.norm(np.diff(act, axis=0), axis=-1))
            if e - s >= nperseg:
                f, p1 = signal.welch(v_e1, fs=50.0, nperseg=nperseg, axis=0)
                _, p2 = signal.welch(v_rts, fs=50.0, nperseg=nperseg, axis=0)
                T = float(e - s)
                pe1_sum = p1 * T if pe1_sum is None else pe1_sum + p1 * T
                prts_sum = p2 * T if prts_sum is None else prts_sum + p2 * T
                w_tot += T

    v1 = np.concatenate(vb_e1_l)
    v2 = np.concatenate(vb_rts_l)
    dv1 = np.concatenate(dvb_e1_l)
    dv2 = np.concatenate(dvb_rts_l)
    da = np.concatenate(da_l)
    q90_da = np.percentile(da, 90)
    hi_da = da >= q90_da

    bands = [(0.2, 2.0, "0-2Hz"), (2.0, 5.0, "2-5Hz"), (5.0, 12.0, "5-12Hz"), (12.0, 24.5, "12-25Hz")]
    psd_ratio = {}
    if pe1_sum is not None:
        p1 = pe1_sum / w_tot
        p2 = prts_sum / w_tot
        for flo, fhi, bname in bands:
            bm = (f >= flo) & (f < fhi)
            psd_ratio[bname] = {
                ax: round(float(np.sum(p2[bm, i]) / max(np.sum(p1[bm, i]), 1e-12)), 4)
                for i, ax in enumerate(["vx", "vy", "vz"])
            }

    return {
        "label": label,
        "n_frames": int(len(v1)),
        "per_axis_rts_vs_e1": {
            ax: {
                "diff_rmse": round(float(np.sqrt(np.mean((v2[:, i] - v1[:, i]) ** 2))), 4),
                "diff_bias": round(float(np.mean(v2[:, i] - v1[:, i])), 4),
                "v_std_ratio_rts_over_e1": round(float(np.std(v2[:, i]) / max(np.std(v1[:, i]), 1e-9)), 4),
                "dv_std_ratio_rts_over_e1": round(float(np.std(dv2[:, i]) / max(np.std(dv1[:, i]), 1e-9)), 4),
                "dv_std_ratio_high_dact": round(
                    float(np.std(dv2[hi_da, i]) / max(np.std(dv1[hi_da, i]), 1e-9)), 4
                ),
                "dv_corr_rts_vs_e1": round(safe_corr(dv1[:, i], dv2[:, i]), 4),
            }
            for i, ax in enumerate(["vx", "vy", "vz"])
        },
        "psd_energy_ratio_rts_over_e1": psd_ratio,
    }


def main() -> None:
    print("[Part 1] Loading datasets...")
    h6_gt_paired = load_pt_dataset(PATHS["h6_gt_paired"])
    h6_gt = load_pt_dataset(PATHS["h6_gt_exact"])
    h6_e1 = load_pt_dataset(PATHS["h6_e1_exact"])
    h6_rts = load_pt_dataset(PATHS["h6_rts"])
    base_gt = load_pt_dataset(PATHS["base_gt"])
    dg_gt = load_pt_dataset(PATHS["dg_gt"])
    dg_rts = load_pt_dataset(PATHS["dg_rts"])
    real_splits = load_real_sessions_by_split()

    # Check exact trajectory pairing
    h6_gt_vs_paired_diff = float(
        max(np.max(np.abs(a["state_57"] - b["state_57"])) for a, b in zip(h6_gt, h6_gt_paired))
    )
    h6_act_diff = float(max(np.max(np.abs(a["action"] - b["action"])) for a, b in zip(h6_gt, h6_rts)))
    dg_act_diff = float(max(np.max(np.abs(a["action"] - b["action"])) for a, b in zip(dg_gt, dg_rts)))
    dg_enc_diff = float(max(np.max(np.abs(a["enc97"] - b["enc97"])) for a, b in zip(dg_gt, dg_rts)))
    dg_q_diff = float(
        max(np.max(np.abs(a["state_57"][:, 7:29] - b["state_57"][:, 7:29])) for a, b in zip(dg_gt, dg_rts))
    )
    h6_enc_diff = float(max(np.max(np.abs(a["enc97"] - b["enc97"])) for a, b in zip(h6_gt, h6_rts)))

    sec1_inventory = {
        "h6_gt_exact": {
            "path": str(PATHS["h6_gt_exact"]),
            "sha256_16": sha256_short(PATHS["h6_gt_exact"]),
            "trajs": len(h6_gt),
            "frames": sum(len(t["valid"]) for t in h6_gt),
            "diff_vs_p0_paired_gt_max": round(h6_gt_vs_paired_diff, 6),
        },
        "h6_e1_exact": {
            "path": str(PATHS["h6_e1_exact"]),
            "sha256_16": sha256_short(PATHS["h6_e1_exact"]),
            "trajs": len(h6_e1),
            "frames": sum(len(t["valid"]) for t in h6_e1),
        },
        "h6_rts": {
            "path": str(PATHS["h6_rts"]),
            "sha256_16": sha256_short(PATHS["h6_rts"]),
            "trajs": len(h6_rts),
            "frames": sum(len(t["valid"]) for t in h6_rts),
            "paired_action_max_diff_vs_gt": round(h6_act_diff, 6),
            "paired_enc97_max_diff_vs_gt": round(h6_enc_diff, 6),
        },
        "base_gt": {
            "path": str(PATHS["base_gt"]),
            "sha256_16": sha256_short(PATHS["base_gt"]),
            "trajs": len(base_gt),
            "frames": sum(len(t["valid"]) for t in base_gt),
        },
        "dg_gt": {
            "path": str(PATHS["dg_gt"]),
            "sha256_16": sha256_short(PATHS["dg_gt"]),
            "trajs": len(dg_gt),
            "frames": sum(len(t["valid"]) for t in dg_gt),
        },
        "dg_rts": {
            "path": str(PATHS["dg_rts"]),
            "sha256_16": sha256_short(PATHS["dg_rts"]),
            "trajs": len(dg_rts),
            "frames": sum(len(t["valid"]) for t in dg_rts),
            "paired_action_max_diff_vs_gt": round(dg_act_diff, 6),
            "paired_enc97_max_diff_vs_gt": round(dg_enc_diff, 6),
            "paired_q_max_diff_vs_gt": round(dg_q_diff, 6),
        },
        "real_splits": {
            sp: {
                "sessions": len(trs),
                "total_frames": int(sum(len(t["valid"]) for t in trs)),
                "valid_frames": int(sum(int(t["valid"].sum()) for t in trs)),
            }
            for sp, trs in real_splits.items()
        },
    }
    print("[Part 1] Sec 1 inventory done.")

    print("[Part 1] Running Sec 2A/2B raw 200 Hz .q1bin audit...")
    sec2_q1bin = audit_raw_q1bin_200hz()
    print(
        f"[Part 1] Raw q1bin: {sec2_q1bin['n_sessions_audited']} sessions | "
        f"pol_dt p50={sec2_q1bin['policy_dt_ms']['p50']}ms | "
        f"obs_rx_age p50={sec2_q1bin['pol_tick_minus_obs_joint_rx_ms']['p50']}ms | "
        f"cmd_first_lat p50={sec2_q1bin['cmd_first_send_minus_pol_tick_ms']['p50']}ms"
    )

    print("[Part 1] Running Sec 2C & Sec 4 50 Hz timing + per-joint/per-axis physics audit...")
    mj_fk = build_mujoco_fk()
    sec2_4_50hz = {}
    for ds_name, ds_trajs in [
        ("h6_gt", h6_gt),
        ("h6_rts", h6_rts),
        ("base_gt", base_gt[:36]),  # 18k frames (fast & representative)
        ("dg_gt", dg_gt[:36]),      # 18k frames
        ("dg_rts", dg_rts[:36]),
        ("real_train22", real_splits["train"]),
        ("real_holdout4", real_splits["holdout_4"]),
        ("real_challenge10", real_splits["challenge_10"]),
    ]:
        print(f"  -> auditing {ds_name} ({len(ds_trajs)} trajs)...")
        sec2_4_50hz[ds_name] = compute_dataset_physics_and_timing_50hz(ds_name, ds_trajs, mj_fk)

    print("[Part 1] Running Sec 3 RTS estimation quality audit...")
    sec3_rts = {
        "h6_e1_vs_gt": compare_vel_pair(h6_gt, h6_e1, "h6_e1_vs_gt"),
        "h6_rts_vs_gt": compare_vel_pair(h6_gt, h6_rts, "h6_rts_vs_gt"),
        "dg_rts_vs_gt": compare_vel_pair(dg_gt, dg_rts, "dg_rts_vs_gt"),
        "real_train22_rts_vs_e1": audit_real_e1_vs_rts(real_splits["train"], "real_train22_rts_vs_e1"),
        "real_holdout4_rts_vs_e1": audit_real_e1_vs_rts(real_splits["holdout_4"], "real_holdout4_rts_vs_e1"),
        "real_challenge10_rts_vs_e1": audit_real_e1_vs_rts(real_splits["challenge_10"], "real_challenge10_rts_vs_e1"),
    }

    report = {
        "sec1_inventory": sec1_inventory,
        "sec2_raw_200hz_q1bin": sec2_q1bin,
        "sec2_sec4_50hz_physics": sec2_4_50hz,
        "sec3_rts_quality": sec3_rts,
    }
    out_path = OUT_DIR / "audit_part1_physics_timing_rts.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Part 1] Saved -> {out_path}")

    # Concise console highlights
    print("\n=== PART 1 KEY HIGHLIGHTS ===")
    print("200 Hz REAL lag xcorr (leg mean across lags -60..+100ms, step 5ms):")
    for nm in ("tau_pd_to_effort", "dqtgt_to_deffort", "dqtgt_to_ddq", "sim_h6_dqtgt_to_ddq"):
        d = sec2_q1bin["xcorr_200hz"][nm]
        lags = d["lags_ticks_5ms"]
        vals = d["leg_mean_across_joints"]
        bi = int(np.argmax(vals))
        print(f"  {nm:20s}: peak lag={lags[bi]*5:+4d}ms (r={vals[bi]:.4f}) | lag0={vals[lags.index(0)]:.4f}")

    print("\n50 Hz lag xcorr (leg mean, lags -3..+5):")
    for ds in ("h6_gt", "base_gt", "dg_gt", "real_train22", "real_challenge10"):
        xc = sec2_4_50hz[ds]["xcorr_50hz"]
        lags = xc["tau_pd_act_to_eff"]["lags_50hz"]
        p1 = xc["tau_pd_act_to_eff"]["mean_legs12"]
        p2 = xc["dact_to_deff"]["mean_legs12"]
        p3 = xc["dact_to_ddq"]["mean_legs12"]
        print(
            f"  {ds:16s} | tau_pd->eff: peak lag={lags[int(np.argmax(p1))]:+d} (r={max(p1):.3f}) "
            f"| da->deff: peak lag={lags[int(np.argmax(p2))]:+d} (r={max(p2):.3f}) "
            f"| da->ddq: peak lag={lags[int(np.argmax(p3))]:+d} (r={max(p3):.3f})"
        )

    print("\nRTS vs GT paired summary (vx / vy / vz):")
    for k in ("h6_e1_vs_gt", "h6_rts_vs_gt", "dg_rts_vs_gt"):
        pa = sec3_rts[k]["per_axis"]
        print(
            f"  {k:14s} | vx RMSE={pa['vx']['rmse']:.4f} amp={pa['vx']['amp_std_ratio']:.3f} lag={pa['vx']['phase_lag_ms']:+.1f}ms dv_amp={pa['vx']['dv_amp_std_ratio']:.3f} "
            f"| vy RMSE={pa['vy']['rmse']:.4f} dv_amp={pa['vy']['dv_amp_std_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
