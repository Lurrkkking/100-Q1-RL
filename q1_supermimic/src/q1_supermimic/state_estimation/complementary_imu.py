"""Offline Complementary Low-Freq RTS Debias + High-Freq 200 Hz IMU Integral Velocity Estimator.

Single source of truth for `Comp_RTS_IMU_fc1p5_lp15` (and configurable variants), strictly
mocap-free and offline-only:
  - Consumes ONLY 200 Hz onboard proprioception + IMU (`q`, `dq`, `w_b`, `a_b`, `quat`, `t`, `reset`).
  - NEVER touches LuMo/mocap files or online Actor/Encoder causal inputs.
  - Preserves ALL THREE velocity estimates side-by-side (`E1`, `RTS`, `Comp`) when requested.
  - Never filters across episode reset, reinit, or time-gap (`> max_gap_s`) boundaries.

Algorithm (`Comp_RTS_IMU_fc1p5_lp15`):
  1. Run 200 Hz 15-state Error-State EKF + RTS backward smoother (`RTS_adapt_s15`) to obtain
     drift-free world velocity anchor `v_w_rts`, smoothed attitude `R_sm`, and accel bias `ba_sm`.
  2. Within each contiguous non-reset segment, integrate bias-corrected 200 Hz IMU world acceleration:
       a_w(t) = R_sm(t) @ (a_b(t) - ba_sm(t)) + [0, 0, -g]
       v_imu(t) = v_w_rts(t_0) + integral_{t_0}^{t} a_w(tau) dtau   (trapezoidal)
  3. Combine via zero-phase 4th-order Butterworth complementary filter at crossover `fc_cross_hz`:
       v_w_comp = LPF_{fc_cross}(v_w_rts) + LPF_{fc_high_lp}(v_imu - LPF_{fc_cross}(v_imu))
     where `fc_cross_hz = 1.5 Hz` removes IMU integration drift using RTS, and `fc_high_lp_hz = 15.0 Hz`
     rejects >15 Hz real-robot chassis impact ringing while preserving 100% of 1.5–15 Hz locomotion
     acceleration transients.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import signal

from .e1_ekf import G
from .q1_kinematics import DEFAULT_Q1_URDF
from .rts_smoother import (
    RTS_ADAPT_S15_CFG,
    RTS_CONFIGS,
    RTSCfg,
    build_state57_from_rts_torch,
    run_e1_rts_200hz_torch,
)


@dataclass
class CompIMUCfg:
    """Configuration for offline complementary RTS + 200 Hz IMU integral velocity supervision."""

    name: str = "Comp_RTS_IMU_fc1p5_lp15"
    rts_cfg: RTSCfg = field(default_factory=lambda: RTS_ADAPT_S15_CFG)
    fc_cross_hz: float = 1.5
    fc_high_lp_hz: float | None = 15.0
    filter_order: int = 4
    fs_hz: float = 200.0
    max_gap_s: float = 0.05
    # Optional anti-ringing LP applied on 200 Hz debiased IMU acceleration BEFORE disjoint window
    # trapezoidal integration (used by `Comp_fc1p5_disjoint`; default None preserves legacy exact behavior).
    acc_lp_hz: float | None = None
    acc_lp_order: int = 2
    acc_lp_causal: bool = False
    disjoint_50hz_integrate: bool = False


COMP_RTS_IMU_FC1P5_LP15_CFG: CompIMUCfg = CompIMUCfg(
    name="Comp_RTS_IMU_fc1p5_lp15",
    rts_cfg=RTS_ADAPT_S15_CFG,
    fc_cross_hz=1.5,
    fc_high_lp_hz=15.0,
    filter_order=4,
    fs_hz=200.0,
    max_gap_s=0.05,
)

COMP_RTS_IMU_FC1P5_RAW_CFG: CompIMUCfg = CompIMUCfg(
    name="Comp_RTS_IMU_fc1p5_raw",
    rts_cfg=RTS_ADAPT_S15_CFG,
    fc_cross_hz=1.5,
    fc_high_lp_hz=None,
    filter_order=4,
    fs_hz=200.0,
    max_gap_s=0.05,
)

COMP_RTS_IMU_FC1P5_DISJOINT_CFG: CompIMUCfg = CompIMUCfg(
    name="Comp_fc1p5_disjoint",
    rts_cfg=RTS_ADAPT_S15_CFG,
    fc_cross_hz=1.5,
    fc_high_lp_hz=None,
    filter_order=4,
    fs_hz=200.0,
    max_gap_s=0.05,
    acc_lp_hz=22.0,
    acc_lp_order=2,
    acc_lp_causal=False,
    disjoint_50hz_integrate=True,
)

COMP_CONFIGS: dict[str, CompIMUCfg] = {
    "Comp_RTS_IMU_fc1p5_lp15": COMP_RTS_IMU_FC1P5_LP15_CFG,
    "Comp_RTS_IMU_fc1p5_raw": COMP_RTS_IMU_FC1P5_RAW_CFG,
    "Comp_fc1p5_disjoint": COMP_RTS_IMU_FC1P5_DISJOINT_CFG,
}


def _to_np64(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(x, dtype=np.float64)


def _to_np_bool(x: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(bool, copy=False)
    return np.asarray(x, dtype=bool)


def fuse_complementary_imu_200hz_single(
    t_200: np.ndarray,
    a_b_200: np.ndarray,
    R_sm_200: np.ndarray,
    ba_sm_200: np.ndarray,
    v_w_anchor_200: np.ndarray,
    reset_or_reinit_200: np.ndarray,
    cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
) -> np.ndarray:
    """Zero-phase complementary fusion on one 200 Hz trajectory `(T200, 3) -> (T200, 3)` world vel."""
    t_arr = np.asarray(t_200, dtype=np.float64)
    a_b = np.asarray(a_b_200, dtype=np.float64)
    R_sm = np.asarray(R_sm_200, dtype=np.float64)
    ba_sm = np.asarray(ba_sm_200, dtype=np.float64)
    v_anc = np.asarray(v_w_anchor_200, dtype=np.float64)
    brk = np.asarray(reset_or_reinit_200, dtype=bool)

    T = t_arr.shape[0]
    v_out = v_anc.copy()
    if T < 30:
        return v_out

    dt = np.zeros(T, dtype=np.float64)
    dt[1:] = np.diff(t_arr)
    breaks = np.flatnonzero(brk | (dt > cfg.max_gap_s) | (dt < 0.0))
    starts = sorted(set([0] + breaks.tolist()))
    segs: list[tuple[int, int]] = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else T
        if e - s >= 30:
            segs.append((s, e))

    nyq = 0.5 * float(cfg.fs_hz)
    b_lo, a_lo = signal.butter(cfg.filter_order, min(0.95, cfg.fc_cross_hz / nyq), btype="low")
    b_hi = a_hi = None
    if cfg.fc_high_lp_hz is not None and cfg.fc_high_lp_hz > cfg.fc_cross_hz:
        b_hi, a_hi = signal.butter(cfg.filter_order, min(0.95, cfg.fc_high_lp_hz / nyq), btype="low")
    sos_acc = None
    if cfg.acc_lp_hz is not None and cfg.acc_lp_hz > 0.0:
        sos_acc = signal.butter(int(cfg.acc_lp_order), min(0.95, float(cfg.acc_lp_hz) / nyq), btype="low", output="sos")

    g_w = np.array([0.0, 0.0, -float(G)], dtype=np.float64)
    min_pad = 3 * max(len(a_lo), len(b_lo)) + 4

    for s, e in segs:
        L = e - s
        if L <= min_pad:
            continue
        dt_s = np.clip(np.diff(t_arr[s:e]), 0.0, cfg.max_gap_s)
        f_b = a_b[s:e] - ba_sm[s:e]
        a_w = np.einsum("tij,tj->ti", R_sm[s:e], f_b) + g_w[None, :]
        if sos_acc is not None:
            if cfg.acc_lp_causal:
                zi_base = signal.sosfilt_zi(sos_acc)
                a_w_f = np.empty_like(a_w)
                for ax in range(3):
                    a_w_f[:, ax], _ = signal.sosfilt(sos_acc, a_w[:, ax], zi=zi_base * a_w[0, ax])
                a_w = a_w_f
            else:
                a_w = signal.sosfiltfilt(sos_acc, a_w, axis=0)

        v_imu = np.zeros((L, 3), dtype=np.float64)
        v_imu[0] = v_anc[s]
        if cfg.disjoint_50hz_integrate:
            # Explicit strictly-disjoint [t, t+20ms] (4-substep) trapezoidal velocity increments;
            # NO velocity-level 15 Hz filtfilt is applied to the resulting 50 Hz sequence.
            step_inc = 0.5 * (a_w[:-1] + a_w[1:]) * dt_s[:, None]
            v_imu[1:] = v_imu[0] + np.cumsum(step_inc, axis=0)
            # Slow < fc_cross_hz drift correction only (preserves exact disjoint high-freq Δv)
            drift_lo = signal.filtfilt(b_lo, a_lo, v_anc[s:e] - v_imu, axis=0)
            v_out[s:e] = v_imu + drift_lo
        else:
            v_imu[1:] = v_imu[0] + np.cumsum(0.5 * (a_w[:-1] + a_w[1:]) * dt_s[:, None], axis=0)

            v_anc_lo = signal.filtfilt(b_lo, a_lo, v_anc[s:e], axis=0)
            v_imu_lo = signal.filtfilt(b_lo, a_lo, v_imu, axis=0)
            v_imu_hi = v_imu - v_imu_lo
            if b_hi is not None and a_hi is not None:
                v_imu_hi = signal.filtfilt(b_hi, a_hi, v_imu_hi, axis=0)
            v_out[s:e] = v_anc_lo + v_imu_hi

    return v_out


def fuse_complementary_imu_200hz(
    t_200: np.ndarray | torch.Tensor,
    a_b_200: np.ndarray | torch.Tensor,
    R_sm_200: np.ndarray | torch.Tensor,
    ba_sm_200: np.ndarray | torch.Tensor,
    v_w_anchor_200: np.ndarray | torch.Tensor,
    reset_or_reinit_200: np.ndarray | torch.Tensor,
    cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched `(B, T200, ...)` complementary fusion -> `(v_w_comp [B, T200, 3], v_b_comp [B, T200, 3])`."""
    t_np = _to_np64(t_200)
    a_np = _to_np64(a_b_200)
    R_np = _to_np64(R_sm_200)
    ba_np = _to_np64(ba_sm_200)
    v_np = _to_np64(v_w_anchor_200)
    brk_np = _to_np_bool(reset_or_reinit_200)

    B = t_np.shape[0]
    v_w_comp = np.empty_like(v_np)
    for b in range(B):
        v_w_comp[b] = fuse_complementary_imu_200hz_single(
            t_200=t_np[b],
            a_b_200=a_np[b],
            R_sm_200=R_np[b],
            ba_sm_200=ba_np[b],
            v_w_anchor_200=v_np[b],
            reset_or_reinit_200=brk_np[b],
            cfg=cfg,
        )
    v_b_comp = np.einsum("btji,btj->bti", R_np, v_w_comp)
    return v_w_comp, v_b_comp


@torch.no_grad()
def run_e1_rts_comp_200hz(
    t_200: np.ndarray | torch.Tensor,
    q_200: np.ndarray | torch.Tensor,
    dq_200: np.ndarray | torch.Tensor,
    w_b_200: np.ndarray | torch.Tensor,
    a_b_200: np.ndarray | torch.Tensor,
    quat_200: np.ndarray | torch.Tensor,
    reset_200: np.ndarray | torch.Tensor,
    cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
    *,
    include_e1: bool = True,
    rts_precomputed: dict[str, torch.Tensor | np.ndarray] | None = None,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> dict[str, np.ndarray]:
    """Run onboard-only 200 Hz estimation returning E1, RTS, and Comp side-by-side (zero mocap)."""
    if rts_precomputed is not None:
        rts_out = {
            k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
            for k, v in rts_precomputed.items()
        }
    else:
        rts_t = run_e1_rts_200hz_torch(
            t_200=t_200,
            q_200=q_200,
            dq_200=dq_200,
            w_b_200=w_b_200,
            a_b_200=a_b_200,
            quat_200=quat_200,
            reset_200=reset_200,
            cfg=cfg.rts_cfg,
            urdf_path=urdf_path,
            device=device,
            dtype=dtype,
        )
        rts_out = {k: v.detach().cpu().numpy() for k, v in rts_t.items()}

    brk_mask = _to_np_bool(reset_200) | _to_np_bool(rts_out["reinit_200"])
    v_w_comp, v_b_comp = fuse_complementary_imu_200hz(
        t_200=t_200,
        a_b_200=a_b_200,
        R_sm_200=rts_out["R_sm"],
        ba_sm_200=rts_out["ba_sm"],
        v_w_anchor_200=rts_out["v_w_sm"],
        reset_or_reinit_200=brk_mask,
        cfg=cfg,
    )

    out: dict[str, np.ndarray] = {
        "v_w_rts": rts_out["v_w_sm"],
        "v_b_rts": rts_out["v_b_sm"],
        "v_w_comp": v_w_comp,
        "v_b_comp": v_b_comp,
        "p_w_sm": rts_out["p_w_sm"],
        "R_sm": rts_out["R_sm"],
        "quat_sm": rts_out["quat_sm"],
        "ba_sm": rts_out["ba_sm"],
        "bg_sm": rts_out["bg_sm"],
        "cov_v_b_sm": rts_out["cov_v_b_sm"],
        "contact_p_200": rts_out["contact_p_200"],
        "h_kin_200": rts_out["h_kin_200"],
        "slip_200": rts_out["slip_200"],
        "reinit_200": rts_out["reinit_200"],
    }

    if include_e1:
        e1_t = run_e1_rts_200hz_torch(
            t_200=t_200,
            q_200=q_200,
            dq_200=dq_200,
            w_b_200=w_b_200,
            a_b_200=a_b_200,
            quat_200=quat_200,
            reset_200=reset_200,
            cfg=RTS_CONFIGS["EKF_orig_verify"],
            urdf_path=urdf_path,
            device=device,
            dtype=dtype,
        )
        out["v_w_e1"] = e1_t["v_w_sm"].detach().cpu().numpy()
        out["v_b_e1"] = e1_t["v_b_sm"].detach().cpu().numpy()
        out["z_e1"] = e1_t["p_w_sm"][..., 2].detach().cpu().numpy()

    return out


@torch.no_grad()
def build_state57_from_comp_torch(
    comp_out: dict[str, np.ndarray | torch.Tensor],
    *,
    q_50: np.ndarray | torch.Tensor,
    dq_50: np.ndarray | torch.Tensor,
    w_b_50: np.ndarray | torch.Tensor,
    quat_50: np.ndarray | torch.Tensor,
    reset_50: np.ndarray | torch.Tensor,
    sample_idx_50: np.ndarray | torch.Tensor | None = None,
    dec: int = 4,
    dt_50: float = 0.02,
    substep_coeff: float = 0.625,
    ahrs_tilt_gain: float = 0.05,
    reintegrate_pos: bool = True,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Build 50 Hz 57D GenCoord state using `v_w_comp` + re-integrated episode-local root_pos.

    Also subsamples and returns `v_b_rts_50` and (when available) `v_b_e1_50` alongside `v_b_comp_50`
    so all three velocity tracks are preserved side-by-side without overwriting.
    """
    rts_proxy: dict[str, Any] = {
        "v_w_sm": comp_out["v_w_comp"],
        "R_sm": comp_out["R_sm"],
        "p_w_sm": comp_out["p_w_sm"],
        "cov_v_b_sm": comp_out["cov_v_b_sm"],
        "contact_p_200": comp_out["contact_p_200"],
        "slip_200": comp_out["slip_200"],
        "reinit_200": comp_out["reinit_200"],
    }
    res = build_state57_from_rts_torch(
        rts_out=rts_proxy,
        q_50=q_50,
        dq_50=dq_50,
        w_b_50=w_b_50,
        quat_50=quat_50,
        reset_50=reset_50,
        sample_idx_50=sample_idx_50,
        dec=dec,
        dt_50=dt_50,
        substep_coeff=substep_coeff,
        ahrs_tilt_gain=ahrs_tilt_gain,
        reintegrate_pos=reintegrate_pos,
        device=device,
    )
    T = int(q_50.shape[1]) if not isinstance(q_50, torch.Tensor) else int(q_50.shape[1])
    dev = res["state_57"].device
    ci = (
        torch.arange(T, dtype=torch.long, device=dev) * int(dec)
        if sample_idx_50 is None
        else torch.as_tensor(sample_idx_50, dtype=torch.long, device=dev)
    )
    res["v_b_comp_50"] = res["v_b_50"]
    v_b_rts = torch.as_tensor(comp_out["v_b_rts"], dtype=torch.float32, device=dev)
    res["v_b_rts_50"] = v_b_rts[:, ci] if ci.ndim == 1 else torch.stack([v_b_rts[b, ci[b]] for b in range(v_b_rts.shape[0])], dim=0)
    if "v_b_e1" in comp_out:
        v_b_e1 = torch.as_tensor(comp_out["v_b_e1"], dtype=torch.float32, device=dev)
        res["v_b_e1_50"] = v_b_e1[:, ci] if ci.ndim == 1 else torch.stack([v_b_e1[b, ci[b]] for b in range(v_b_e1.shape[0])], dim=0)
    if "z_e1" in comp_out:
        z_e1 = torch.as_tensor(comp_out["z_e1"], dtype=torch.float32, device=dev)
        res["z_e1_50"] = z_e1[:, ci] if ci.ndim == 1 else torch.stack([z_e1[b, ci[b]] for b in range(z_e1.shape[0])], dim=0)
    return res


__all__ = [
    "CompIMUCfg",
    "COMP_RTS_IMU_FC1P5_LP15_CFG",
    "COMP_RTS_IMU_FC1P5_RAW_CFG",
    "COMP_RTS_IMU_FC1P5_DISJOINT_CFG",
    "COMP_CONFIGS",
    "fuse_complementary_imu_200hz_single",
    "fuse_complementary_imu_200hz",
    "run_e1_rts_comp_200hz",
    "build_state57_from_comp_torch",
]
