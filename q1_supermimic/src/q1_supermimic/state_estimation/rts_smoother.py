"""Offline 200 Hz Error-State EKF + Exact RTS Backward Smoother (Single Source of Truth).

Modularized from the verified `p0_7_rts_smoother.py` implementation and backed directly by
`q1_supermimic.state_estimation.{q1_kinematics,e0_kinematic,e1_ekf,adapter}` — zero duplicate
kinematics or EKF implementations.

Strictly OFFLINE:
  - Uses future 200 Hz observations during the backward RTS pass to reconstruct smooth,
    physically consistent velocity/position supervision (`SIM_RTS` / `REAL_RTS`).
  - NEVER used in online control, Actor observations, or Slow/Fast Context Encoder inputs.
  - NEVER smooths across episode reset / time-gap / reinit boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .adapter import integrate_episode_local_pose
from .e0_kinematic import E0Cfg, E0KinematicEstimator
from .e1_ekf import G, R_to_quat_wxyz, quat_wxyz_to_R, so3_exp
from .q1_kinematics import DEFAULT_Q1_URDF, Q1LegKinematics, skew

# Active 15-state error vector: p(0:3), v(3:6), th(6:9), ba(9:12), bg(12:15)
IDX15: dict[str, slice] = {
    "p": slice(0, 3),
    "v": slice(3, 6),
    "th": slice(6, 9),
    "ba": slice(9, 12),
    "bg": slice(12, 15),
}
N15: int = 15

_KIN_CACHE: dict[tuple[str, torch.dtype, str], Q1LegKinematics] = {}


def get_cached_q1_leg_kinematics(
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    *,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
) -> Q1LegKinematics:
    """Return cached Q1LegKinematics (moving internal chain tensors to `device` if needed)."""
    dev_str = str(torch.device(device))
    key = (str(Path(urdf_path).resolve()), dtype, dev_str)
    kin = _KIN_CACHE.get(key)
    if kin is None:
        kin = Q1LegKinematics(urdf_path=urdf_path, dtype=dtype)
        dev = torch.device(device)
        if dev.type != "cpu":
            for side in kin.chains:
                for j in kin.chains[side]:
                    j.origin_R = j.origin_R.to(dev)
                    j.origin_p = j.origin_p.to(dev)
                    j.axis = j.axis.to(dev)
            for side in kin.feet:
                kin.feet[side].sphere_centers = kin.feet[side].sphere_centers.to(dev)
        _KIN_CACHE[key] = kin
    return kin


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """Exact SO(3) log map ``(..., 3, 3) -> (..., 3)``."""
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0)
    th = torch.acos(cos_th)
    w = 0.5 * torch.stack(
        [
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ],
        dim=-1,
    )
    sin_th = torch.sin(th)
    small = th < 1e-6
    scale = torch.where(small, torch.ones_like(th), th / sin_th.clamp(min=1e-12))
    return w * scale.unsqueeze(-1)


@dataclass
class RTSCfg:
    """Configuration for 200 Hz 15-state Error-State EKF + RTS backward smoother."""

    name: str
    use_rts: bool = True
    sigma_acc: float = 0.35
    sigma_gyro: float = 0.02
    sigma_ba: float = 0.005
    sigma_bg: float = 0.0005
    init_ba_sigma: float = 0.1
    init_bg_sigma: float = 0.01
    init_vel_sigma: float = 0.3
    sigma_vel: float = 0.05
    sigma_hkin: float = 0.01
    sigma_ahrs: float = 0.03
    contact_eps: float = 0.02
    stance_thresh: float = 0.5
    gate_chi2: float = 16.27
    soft_slip: bool = False
    soft_chi2_scale: float = 6.0
    hard_chi2_reject: float = 60.0
    contact_trans_inflate: float = 0.0
    max_gap_s: float = 0.05
    use_ahrs_gravity: bool = True


RTS_CONFIGS: dict[str, RTSCfg] = {
    "EKF_orig_verify": RTSCfg(name="EKF_orig_verify", use_rts=False),
    "RTS_orig": RTSCfg(name="RTS_orig", use_rts=True),
    "EKF_adapt_s20": RTSCfg(
        name="EKF_adapt_s20",
        use_rts=False,
        sigma_acc=0.12,
        sigma_vel=0.20,
        init_ba_sigma=0.02,
        sigma_ba=0.001,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=4.0,
    ),
    "RTS_adapt_s15": RTSCfg(
        name="RTS_adapt_s15",
        use_rts=True,
        sigma_acc=0.12,
        sigma_vel=0.15,
        init_ba_sigma=0.02,
        sigma_ba=0.001,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=4.0,
    ),
    "RTS_adapt_s15_constBa": RTSCfg(
        name="RTS_adapt_s15_constBa",
        use_rts=True,
        sigma_acc=0.12,
        sigma_vel=0.15,
        init_ba_sigma=0.12,
        sigma_ba=0.0005,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=4.0,
    ),
    "RTS_adapt_s25": RTSCfg(
        name="RTS_adapt_s25",
        use_rts=True,
        sigma_acc=0.12,
        sigma_vel=0.25,
        init_ba_sigma=0.02,
        sigma_ba=0.001,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=4.0,
    ),
    "RTS_adapt_s25_constBa": RTSCfg(
        name="RTS_adapt_s25_constBa",
        use_rts=True,
        sigma_acc=0.12,
        sigma_vel=0.25,
        init_ba_sigma=0.12,
        sigma_ba=0.0005,
        soft_slip=True,
        soft_chi2_scale=6.0,
        contact_trans_inflate=4.0,
    ),
    "RTS_imu_s40": RTSCfg(
        name="RTS_imu_s40",
        use_rts=True,
        sigma_acc=0.08,
        sigma_vel=0.40,
        init_ba_sigma=0.015,
        sigma_ba=0.0005,
        soft_slip=True,
        soft_chi2_scale=4.0,
        contact_trans_inflate=8.0,
    ),
    "RTS_imu_s60_tight": RTSCfg(
        name="RTS_imu_s60_tight",
        use_rts=True,
        sigma_acc=0.05,
        sigma_vel=0.60,
        init_ba_sigma=0.01,
        sigma_ba=0.0005,
        soft_slip=True,
        soft_chi2_scale=4.0,
        contact_trans_inflate=8.0,
    ),
}

RTS_ADAPT_S15_CFG: RTSCfg = RTS_CONFIGS["RTS_adapt_s15"]


def _as_tensor(x: np.ndarray | torch.Tensor, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.from_numpy(np.asarray(x)).to(device=device, dtype=dtype)


@torch.no_grad()
def run_e1_rts_200hz_torch(
    t_200: np.ndarray | torch.Tensor,
    q_200: np.ndarray | torch.Tensor,
    dq_200: np.ndarray | torch.Tensor,
    w_b_200: np.ndarray | torch.Tensor,
    a_b_200: np.ndarray | torch.Tensor,
    quat_200: np.ndarray | torch.Tensor,
    reset_200: np.ndarray | torch.Tensor,
    cfg: RTSCfg = RTS_ADAPT_S15_CFG,
    *,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
    single_thread_cpu: bool = True,
) -> dict[str, torch.Tensor]:
    """Batched 200 Hz 15-state Error-State EKF + optional exact RTS backward smoother (torch output).

    Inputs have shape ``(B, T200, ...)``. Never smooths across reset/reinit boundaries.
    Matches the verified offline `RTS_adapt_s15` real-robot export 1:1 when run in float64.
    """
    dev = torch.device(device)
    prev_threads = torch.get_num_threads()
    if dev.type == "cpu" and single_thread_cpu:
        torch.set_num_threads(1)
    try:
        kin = get_cached_q1_leg_kinematics(urdf_path, dtype=dtype, device=dev)
        e0 = E0KinematicEstimator(kin, E0Cfg(lpf_alpha=1.0))

        t = _as_tensor(t_200, dtype=dtype, device=dev)
        q = _as_tensor(q_200, dtype=dtype, device=dev)
        dq = _as_tensor(dq_200, dtype=dtype, device=dev)
        gyro = _as_tensor(w_b_200, dtype=dtype, device=dev)
        acc = _as_tensor(a_b_200, dtype=dtype, device=dev)
        R_ahrs = quat_wxyz_to_R(_as_tensor(quat_200, dtype=dtype, device=dev))
        reset = _as_tensor(reset_200, dtype=torch.bool, device=dev)

        down = torch.tensor([0.0, 0.0, -1.0], dtype=dtype, device=dev)
        g_b = (R_ahrs.transpose(-1, -2) @ down).squeeze(-1)

        o0 = e0.run_sequence(q, dq, gyro, g_b, reset=reset)
        p_contact = o0["contact_p"]
        v_feet = o0["v_feet"]
        h_kin = o0["height"]

        B, T = gyro.shape[:2]
        dt_eye = torch.eye(N15, dtype=dtype, device=dev)
        eye3 = torch.eye(3, dtype=dtype, device=dev)
        g_vec = torch.tensor([0.0, 0.0, -G], dtype=dtype, device=dev)
        init_diag = (
            torch.cat(
                [
                    torch.full((3,), 0.01, dtype=dtype, device=dev),
                    torch.full((3,), cfg.init_vel_sigma, dtype=dtype, device=dev),
                    torch.full((3,), 0.03, dtype=dtype, device=dev),
                    torch.full((3,), cfg.init_ba_sigma, dtype=dtype, device=dev),
                    torch.full((3,), cfg.init_bg_sigma, dtype=dtype, device=dev),
                ]
            )
            ** 2
        )
        P0_template = torch.diag(init_diag).unsqueeze(0).expand(B, N15, N15)

        # Storage for RTS backward pass
        p_pred = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        v_pred = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        R_pred = torch.zeros(B, T, 3, 3, dtype=dtype, device=dev)
        ba_pred = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        bg_pred = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        P_pred = torch.zeros(B, T, N15, N15, dtype=dtype, device=dev)
        F_step = torch.zeros(B, T, N15, N15, dtype=dtype, device=dev)

        p_post = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        v_post = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        R_post = torch.zeros(B, T, 3, 3, dtype=dtype, device=dev)
        ba_post = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        bg_post = torch.zeros(B, T, 3, dtype=dtype, device=dev)
        P_post = torch.zeros(B, T, N15, N15, dtype=dtype, device=dev)

        reinit_mask = torch.zeros(B, T, dtype=torch.bool, device=dev)
        slip_mask = torch.zeros(B, T, 2, dtype=torch.bool, device=dev)

        def _init_state(R0: torch.Tensor, h0: torch.Tensor):
            p0 = torch.zeros(B, 3, dtype=dtype, device=dev)
            p0[:, 2] = h0
            v0 = torch.zeros(B, 3, dtype=dtype, device=dev)
            ba0 = torch.zeros(B, 3, dtype=dtype, device=dev)
            bg0 = torch.zeros(B, 3, dtype=dtype, device=dev)
            return p0, v0, R0.clone(), ba0, bg0, P0_template.clone()

        p_c, v_c, R_c, ba_c, bg_c, P_c = _init_state(R_ahrs[:, 0], h_kin[:, 0])
        pc_prev = p_contact[:, 0].clone()
        qv_const = torch.zeros(N15, dtype=dtype, device=dev)
        qv_const[IDX15["v"]] = cfg.sigma_acc**2
        qv_const[IDX15["th"]] = cfg.sigma_gyro**2
        qv_const[IDX15["ba"]] = cfg.sigma_ba**2
        qv_const[IDX15["bg"]] = cfg.sigma_bg**2

        n_meas = 7 + (3 if cfg.use_ahrs_gravity else 0)
        g_meas_all = (R_ahrs.transpose(-1, -2) @ down).squeeze(-1) if cfg.use_ahrs_gravity else None
        sigma_ahrs_sq = torch.full((B, 3), cfg.sigma_ahrs**2, dtype=dtype, device=dev)

        for k in range(T):
            if k == 0:
                need = torch.ones(B, dtype=torch.bool, device=dev)
                dt = torch.zeros(B, dtype=dtype, device=dev)
            else:
                dt = t[:, k] - t[:, k - 1]
                need = (dt > cfg.max_gap_s) | reset[:, k]
            reinit_mask[:, k] = need
            if k > 0 and need.any():
                p0, v0, R0, ba0, bg0, P0 = _init_state(R_ahrs[:, k], h_kin[:, k])
                m1 = need[:, None]
                m2 = need[:, None, None]
                p_c = torch.where(m1, p0, p_c)
                v_c = torch.where(m1, v0, v_c)
                R_c = torch.where(m2, R0, R_c)
                ba_c = torch.where(m1, ba0, ba_c)
                bg_c = torch.where(m1, bg0, bg_c)
                P_c = torch.where(m2, P0, P_c)
                pc_prev = torch.where(m1, p_contact[:, k], pc_prev)

            prop = (~need) & (dt > 0)
            dtp = torch.where(prop, dt, torch.zeros_like(dt))

            # Propagate
            w = gyro[:, k] - bg_c
            f = acc[:, k] - ba_c
            a_w = (R_c @ f.unsqueeze(-1)).squeeze(-1) + g_vec
            dtc = dtp[:, None]
            p_c = p_c + v_c * dtc + 0.5 * a_w * (dtc**2)
            v_c = v_c + a_w * dtc
            R_next = R_c @ so3_exp(w * dtc)

            A = torch.zeros(B, N15, N15, dtype=dtype, device=dev)
            A[:, IDX15["p"], IDX15["v"]] = eye3
            A[:, IDX15["v"], IDX15["th"]] = -R_c @ skew(f)
            A[:, IDX15["v"], IDX15["ba"]] = -R_c
            A[:, IDX15["th"], IDX15["th"]] = -skew(w)
            A[:, IDX15["th"], IDX15["bg"]] = -eye3
            F_k = dt_eye + A * dtp[:, None, None]

            Q = torch.diag_embed(qv_const.unsqueeze(0) * dtp[:, None])
            P_c = F_k @ P_c @ F_k.transpose(-1, -2) + Q
            R_c = R_next

            p_pred[:, k] = p_c
            v_pred[:, k] = v_c
            R_pred[:, k] = R_c
            ba_pred[:, k] = ba_c
            bg_pred[:, k] = bg_c
            P_pred[:, k] = P_c
            F_step[:, k] = F_k

            # Measurement update
            Rt = R_c.transpose(-1, -2)
            hv = (Rt @ v_c.unsqueeze(-1)).squeeze(-1)
            H_all = torch.zeros(B, n_meas, N15, dtype=dtype, device=dev)
            r_all = torch.zeros(B, n_meas, dtype=dtype, device=dev)
            n_all = torch.zeros(B, n_meas, dtype=dtype, device=dev)

            dpc = (p_contact[:, k] - pc_prev).abs()
            pc_prev = p_contact[:, k].clone()
            sk_hv = skew(hv)

            for i in range(2):
                H_i = torch.zeros(B, 3, N15, dtype=dtype, device=dev)
                H_i[:, :, IDX15["v"]] = Rt
                H_i[:, :, IDX15["th"]] = sk_hv
                r_i = v_feet[:, k, i] - hv
                pc = p_contact[:, k, i].clamp(min=cfg.contact_eps)
                is_st = p_contact[:, k, i] > cfg.stance_thresh
                base_var = (cfg.sigma_vel**2) / pc
                if cfg.contact_trans_inflate > 0.0:
                    base_var = base_var * (1.0 + cfg.contact_trans_inflate * (dpc[:, i] / 0.1).pow(2))
                var = torch.where(is_st, base_var, torch.full_like(pc, 1e4))
                n_i = var[:, None].expand(B, 3).clone()
                S_i = H_i @ P_c @ H_i.transpose(-1, -2) + torch.diag_embed(n_i)
                d2 = (r_i.unsqueeze(-2) @ torch.linalg.solve(S_i, r_i.unsqueeze(-1))).squeeze(-1).squeeze(-1)
                if cfg.soft_slip:
                    mult = 1.0 + (d2 / cfg.soft_chi2_scale).pow(2)
                    sl_hard = is_st & (d2 > cfg.hard_chi2_reject)
                    slip_mask[:, k, i] = is_st & (d2 > cfg.gate_chi2)
                    n_soft = n_i * mult[:, None]
                    n_i = torch.where(
                        sl_hard[:, None],
                        torch.full_like(n_i, 1e4),
                        torch.where(is_st[:, None], n_soft, n_i),
                    )
                else:
                    sl = is_st & (d2 > cfg.gate_chi2)
                    slip_mask[:, k, i] = sl
                    n_i = torch.where(sl[:, None], torch.full_like(n_i, 1e4), n_i)
                sl_row = slice(3 * i, 3 * i + 3)
                H_all[:, sl_row, :] = H_i
                r_all[:, sl_row] = r_i
                n_all[:, sl_row] = n_i

            any_st = p_contact[:, k].max(-1).values > cfg.stance_thresh
            H_all[:, 6, IDX15["p"].start + 2] = 1.0
            r_all[:, 6] = h_kin[:, k] - p_c[:, 2]
            n_all[:, 6] = torch.where(
                any_st,
                torch.full_like(h_kin[:, k], cfg.sigma_hkin**2),
                torch.full_like(h_kin[:, k], 1e4),
            )

            if cfg.use_ahrs_gravity:
                assert g_meas_all is not None
                hg = (Rt @ down).squeeze(-1)
                H_all[:, 7:10, IDX15["th"]] = skew(hg)
                r_all[:, 7:10] = g_meas_all[:, k] - hg
                n_all[:, 7:10] = sigma_ahrs_sq

            Rn = torch.diag_embed(n_all)
            S_all = H_all @ P_c @ H_all.transpose(-1, -2) + Rn
            K = torch.linalg.solve(S_all, H_all @ P_c).transpose(-1, -2)
            dx = (K @ r_all.unsqueeze(-1)).squeeze(-1)
            IKH = dt_eye - K @ H_all
            P_c = IKH @ P_c @ IKH.transpose(-1, -2) + K @ Rn @ K.transpose(-1, -2)
            P_c = 0.5 * (P_c + P_c.transpose(-1, -2))

            p_c = p_c + dx[:, IDX15["p"]]
            v_c = v_c + dx[:, IDX15["v"]]
            R_c = R_c @ so3_exp(dx[:, IDX15["th"]])
            ba_c = ba_c + dx[:, IDX15["ba"]]
            bg_c = bg_c + dx[:, IDX15["bg"]]

            p_post[:, k] = p_c
            v_post[:, k] = v_c
            R_post[:, k] = R_c
            ba_post[:, k] = ba_c
            bg_post[:, k] = bg_c
            P_post[:, k] = P_c

        # Exact RTS Backward Pass (strictly respecting reset/reinit boundaries)
        p_sm = p_post.clone()
        v_sm = v_post.clone()
        R_sm = R_post.clone()
        ba_sm = ba_post.clone()
        bg_sm = bg_post.clone()
        P_sm = P_post.clone()

        if cfg.use_rts:
            reg = (1e-12 if dtype == torch.float64 else 1e-6) * dt_eye
            for k in range(T - 2, -1, -1):
                cont = ~reinit_mask[:, k + 1]
                if not cont.any():
                    continue
                Pp_next = P_pred[:, k + 1] + reg
                Fk = F_step[:, k + 1]
                Gk = torch.linalg.solve(Pp_next, Fk @ P_post[:, k]).transpose(-1, -2)
                dth_next = so3_log(R_pred[:, k + 1].transpose(-1, -2) @ R_sm[:, k + 1])
                dx_next = torch.cat(
                    [
                        p_sm[:, k + 1] - p_pred[:, k + 1],
                        v_sm[:, k + 1] - v_pred[:, k + 1],
                        dth_next,
                        ba_sm[:, k + 1] - ba_pred[:, k + 1],
                        bg_sm[:, k + 1] - bg_pred[:, k + 1],
                    ],
                    dim=-1,
                )
                dx_k = (Gk @ dx_next.unsqueeze(-1)).squeeze(-1)
                m1 = cont[:, None]
                m2 = cont[:, None, None]
                p_sm[:, k] = torch.where(m1, p_post[:, k] + dx_k[:, IDX15["p"]], p_post[:, k])
                v_sm[:, k] = torch.where(m1, v_post[:, k] + dx_k[:, IDX15["v"]], v_post[:, k])
                R_sm[:, k] = torch.where(m2, R_post[:, k] @ so3_exp(dx_k[:, IDX15["th"]]), R_post[:, k])
                ba_sm[:, k] = torch.where(m1, ba_post[:, k] + dx_k[:, IDX15["ba"]], ba_post[:, k])
                bg_sm[:, k] = torch.where(m1, bg_post[:, k] + dx_k[:, IDX15["bg"]], bg_post[:, k])
                P_new = P_post[:, k] + Gk @ (P_sm[:, k + 1] - P_pred[:, k + 1]) @ Gk.transpose(-1, -2)
                P_new = 0.5 * (P_new + P_new.transpose(-1, -2))
                P_sm[:, k] = torch.where(m2, P_new, P_post[:, k])

        v_b_sm = (R_sm.transpose(-1, -2) @ v_sm.unsqueeze(-1)).squeeze(-1)
        cov_v_b_sm = R_sm.transpose(-1, -2) @ P_sm[:, :, IDX15["v"], IDX15["v"]] @ R_sm
        return {
            "v_w_sm": v_sm,
            "v_b_sm": v_b_sm,
            "p_w_sm": p_sm,
            "R_sm": R_sm,
            "quat_sm": R_to_quat_wxyz(R_sm),
            "ba_sm": ba_sm,
            "bg_sm": bg_sm,
            "cov_v_b_sm": cov_v_b_sm,
            "contact_p_200": p_contact,
            "h_kin_200": h_kin,
            "slip_200": slip_mask,
            "reinit_200": reinit_mask,
        }
    finally:
        if dev.type == "cpu" and single_thread_cpu:
            torch.set_num_threads(prev_threads)


@torch.no_grad()
def run_e1_rts_200hz(
    t_200: np.ndarray,
    q_200: np.ndarray,
    dq_200: np.ndarray,
    w_b_200: np.ndarray,
    a_b_200: np.ndarray,
    quat_200: np.ndarray,
    reset_200: np.ndarray,
    cfg: RTSCfg = RTS_ADAPT_S15_CFG,
    *,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> dict[str, np.ndarray]:
    """NumPy-returning wrapper around :func:`run_e1_rts_200hz_torch` (exact API parity)."""
    out_t = run_e1_rts_200hz_torch(
        t_200=t_200,
        q_200=q_200,
        dq_200=dq_200,
        w_b_200=w_b_200,
        a_b_200=a_b_200,
        quat_200=quat_200,
        reset_200=reset_200,
        cfg=cfg,
        urdf_path=urdf_path,
        device=device,
        dtype=dtype,
    )
    return {k: v.detach().cpu().numpy() for k, v in out_t.items()}


@torch.no_grad()
def build_state57_from_rts_torch(
    rts_out: dict[str, torch.Tensor | np.ndarray],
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
    R_50_override: np.ndarray | torch.Tensor | None = None,
    z_50_override: np.ndarray | torch.Tensor | None = None,
    reintegrate_pos: bool = True,
    device: str | torch.device | None = None,
) -> dict[str, torch.Tensor]:
    """Build physically consistent 50 Hz 57D GenCoord state from 200 Hz RTS outputs.

    Follows the exact `RTS_adapt_s15` real-robot export semantics:
      1. Subsample 200 Hz RTS world velocity `v_w_sm` at exact 50 Hz PRE-step indices `ci`.
      2. Rotate `v_w_50` into body frame via `R_50^T @ v_w_50` (using `rts_out["R_sm"][:, ci]`
         by default, or `R_50_override` if reproducing the earlier canonical-E1-frame ablation).
      3. Re-integrate episode-local SO(3) orientation and XY root position with
         `integrate_episode_local_pose(substep_coeff=0.625, ahrs_tilt_gain=0.05)` so
         `root_pos`, `root_quat`, `root_lin_vel_w`, and `root_ang_vel_w` are mutually consistent.
    """
    ref_v = rts_out["v_w_sm"]
    dev = torch.device(device) if device is not None else (
        ref_v.device if isinstance(ref_v, torch.Tensor) else torch.device("cpu")
    )
    dtype = torch.float64

    q50_t = _as_tensor(q_50, dtype=dtype, device=dev)
    dq50_t = _as_tensor(dq_50, dtype=dtype, device=dev)
    wb50_t = _as_tensor(w_b_50, dtype=dtype, device=dev)
    quat50_t = _as_tensor(quat_50, dtype=dtype, device=dev)
    rst50_t = _as_tensor(reset_50, dtype=torch.bool, device=dev)
    B, T = q50_t.shape[:2]

    if sample_idx_50 is None:
        ci = torch.arange(T, dtype=torch.long, device=dev) * int(dec)
    else:
        ci = _as_tensor(sample_idx_50, dtype=torch.long, device=dev)

    v_w_200 = _as_tensor(rts_out["v_w_sm"], dtype=dtype, device=dev)
    if R_50_override is not None:
        R_50 = _as_tensor(R_50_override, dtype=dtype, device=dev)
    else:
        R_50 = _as_tensor(rts_out["R_sm"], dtype=dtype, device=dev)[:, ci]
    if z_50_override is not None:
        z_50 = _as_tensor(z_50_override, dtype=dtype, device=dev)
    else:
        z_50 = _as_tensor(rts_out["p_w_sm"], dtype=dtype, device=dev)[:, ci, 2]

    v_w_50_ekf = v_w_200[:, ci]
    v_b_50 = (R_50.transpose(-1, -2) @ v_w_50_ekf.unsqueeze(-1)).squeeze(-1)

    R_ahrs_50 = quat_wxyz_to_R(quat50_t)
    if reintegrate_pos:
        p_w, q_w, R_wb = integrate_episode_local_pose(
            v_b=v_b_50,
            w_b=wb50_t,
            R_ahrs=R_ahrs_50,
            z_est=z_50,
            dt=dt_50,
            reset=rst50_t,
            substep_coeff=substep_coeff,
            ahrs_tilt_gain=ahrs_tilt_gain,
        )
    else:
        p_w = _as_tensor(rts_out["p_w_sm"], dtype=dtype, device=dev)[:, ci]
        R_wb = R_50
        q_w = R_to_quat_wxyz(R_wb)

    v_w = (R_wb @ v_b_50.unsqueeze(-1)).squeeze(-1)
    w_w = (R_wb @ wb50_t.unsqueeze(-1)).squeeze(-1)
    state_57 = torch.cat([p_w, q_w, q50_t, v_w, w_w, dq50_t], dim=-1).to(torch.float32)

    out: dict[str, torch.Tensor] = {
        "state_57": state_57,
        "v_b_50": v_b_50.to(torch.float32),
        "z_50": z_50.to(torch.float32),
    }
    if "cov_v_b_sm" in rts_out and "slip_200" in rts_out and "reinit_200" in rts_out:
        cov_vb = _as_tensor(rts_out["cov_v_b_sm"], dtype=dtype, device=dev)[:, ci]
        v_b_std = torch.diagonal(cov_vb, dim1=-2, dim2=-1).clamp(min=1e-9).sqrt()
        slip_50 = _as_tensor(rts_out["slip_200"], dtype=torch.bool, device=dev)[:, ci]
        reinit_50 = _as_tensor(rts_out["reinit_200"], dtype=torch.bool, device=dev)[:, ci]
        slip_any = slip_50.any(dim=-1)
        conf = (
            torch.exp(-torch.linalg.norm(v_b_std[..., :2], dim=-1) / 0.12)
            * (1.0 - 0.5 * slip_any.to(dtype))
        ).to(torch.float32)
        valid = (
            torch.isfinite(v_b_50).all(dim=-1)
            & (torch.linalg.norm(v_b_50, dim=-1) < 5.0)
            & (z_50 > 0.10)
            & (z_50 < 0.85)
            & (~reinit_50)
        )
        out["v_b_std_50"] = v_b_std.to(torch.float32)
        out["slip_50"] = slip_50
        out["reinit_50"] = reinit_50
        out["conf_50"] = conf
        out["valid_50"] = valid
    if "contact_p_200" in rts_out:
        out["contact_prob_50"] = _as_tensor(rts_out["contact_p_200"], dtype=torch.float32, device=dev)[:, ci]
    return out


def build_state57_from_rts(
    rts_out: dict[str, np.ndarray],
    stream: dict[str, np.ndarray],
    e1_inst: dict[str, np.ndarray] | None = None,
    *,
    dec: int = 4,
    dt_50: float = 0.02,
    reintegrate_pos: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy compatibility wrapper matching `p0_7_rts_smoother.py::build_state57_from_rts`.

    When `e1_inst` is passed, rotates `v_w_sm` with `e1_inst["R_ekf"]` and uses `e1_inst["z_ekf"]`
    (exact legacy parity); when `e1_inst` is None, uses `rts_out["R_sm"]` and `rts_out["p_w_sm"][..., 2]`.
    """
    T = stream["q_50"].shape[1]
    ci = np.arange(T, dtype=np.int64) * int(dec)
    R_ov = e1_inst["R_ekf"][:, ci] if e1_inst is not None else None
    z_ov = e1_inst["z_ekf"][:, ci] if e1_inst is not None else None
    res = build_state57_from_rts_torch(
        rts_out=rts_out,
        q_50=stream["q_50"],
        dq_50=stream["dq_50"],
        w_b_50=stream["w_b_50"],
        quat_50=stream["quat_50"],
        reset_50=stream["reset_50"],
        sample_idx_50=ci,
        dec=dec,
        dt_50=dt_50,
        R_50_override=R_ov,
        z_50_override=z_ov,
        reintegrate_pos=reintegrate_pos,
        device="cpu",
    )
    return res["state_57"].cpu().numpy(), res["v_b_50"].cpu().numpy()


__all__ = [
    "IDX15",
    "N15",
    "RTSCfg",
    "RTS_CONFIGS",
    "RTS_ADAPT_S15_CFG",
    "get_cached_q1_leg_kinematics",
    "so3_log",
    "run_e1_rts_200hz_torch",
    "run_e1_rts_200hz",
    "build_state57_from_rts_torch",
    "build_state57_from_rts",
]
