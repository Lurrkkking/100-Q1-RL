"""Uniform runners producing ``EstimatedStateBundle`` at 50 Hz control rate for all estimators.

Shared 1:1 by the mandatory benchmark and by the P2 WM compatibility experiments so every
estimator is constructed and evaluated identically with strict GT isolation.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from .adapter import EstimatedStateBundle, build_estimated_57d
from .contact import ContactCfg
from .data import SUB, ctrl_index
from .e0_kinematic import E0Cfg, E0KinematicEstimator
from .e1_ekf import E1Cfg, E1ContactEKF
from .e2_learned import E2Cfg, E2VelocityTCN, build_e2_frames, episode_start_index, gather_windows
from .q1_kinematics import Q1LegKinematics


def load_e2_checkpoint(ckpt_path: Path | str, device: str = "cpu") -> tuple[E2VelocityTCN, dict]:
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = E2Cfg(**blob["cfg"])
    model = E2VelocityTCN(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    return model, blob


def _g_b_from_ahrs(R_ahrs: torch.Tensor) -> torch.Tensor:
    down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
    return (R_ahrs.transpose(-1, -2) @ down).squeeze(-1)


@torch.no_grad()
def run_e0(
    kin: Q1LegKinematics,
    inp: dict[str, torch.Tensor],
    *,
    contact_mode: str = "kin",
    lpf_alpha: float = 0.1,
    robot_mass: float = 16.34,
    oracle_contact: torch.Tensor | None = None,
    offline_smooth_half_win: int = 0,
) -> EstimatedStateBundle:
    B, TS = inp["q"].shape[:2]
    T = TS // SUB
    ci = ctrl_index(T)
    g_b = _g_b_from_ahrs(inp["R_ahrs"])
    cfg = E0Cfg(contact_mode=contact_mode, lpf_alpha=lpf_alpha, contact=ContactCfg(robot_mass=robot_mass))
    est = E0KinematicEstimator(kin, cfg)
    o = est.run_sequence(
        inp["q"], inp["dq"], inp["gyro"], g_b,
        tau=inp["tau"] if cfg.requires_effort else None,
        reset=inp["reset_sub"],
        oracle_contact=oracle_contact,
    )
    # Heuristic per-axis uncertainty from contact confidence + left/right foot disagreement
    vf_c = o["v_feet"][:, ci]                           # (B, T, 2, 3)
    disagree = (vf_c[:, :, 0] - vf_c[:, :, 1]).abs()    # (B, T, 3)
    cp_c = o["contact_p"][:, ci]                        # (B, T, 2)
    both = (cp_c.min(-1).values > 0.3)[..., None].double()
    base_std = 0.03 + 0.15 * (1.0 - o["conf"][:, ci].clamp(0, 1))[..., None]
    v_std = base_std + 0.5 * both * disagree

    ver = f"E0-{contact_mode}-lpf{lpf_alpha}"
    return build_estimated_57d(
        q=inp["q"][:, ci],
        dq=inp["dq"][:, ci],
        w_b=inp["gyro"][:, ci],
        v_b=o["v_b"][:, ci],
        z_est=o["height"][:, ci],
        R_ahrs=inp["R_ahrs"][:, ci],
        dt=0.02,
        estimator_version=ver,
        reset=inp["reset_ctrl"],
        v_b_std=v_std,
        confidence=o["conf"][:, ci],
        contact_prob=cp_c,
        valid_vel=o["valid"][:, ci],
        offline_smooth_half_win=offline_smooth_half_win,
        metadata={"deployable": cfg.deployable, "requires_effort": cfg.requires_effort},
    )


@torch.no_grad()
def run_e1(
    kin: Q1LegKinematics,
    inp: dict[str, torch.Tensor],
    *,
    ekf_cfg: E1Cfg | None = None,
    contact_mode: str = "kin",
    robot_mass: float = 16.34,
    oracle_contact: torch.Tensor | None = None,
    custom_contact_prob_sub: torch.Tensor | None = None,
    offline_smooth_half_win: int = 0,
    tag: str | None = None,
) -> EstimatedStateBundle:
    B, TS = inp["q"].shape[:2]
    T = TS // SUB
    ci = ctrl_index(T)
    g_b = _g_b_from_ahrs(inp["R_ahrs"])
    e0_cfg = E0Cfg(contact_mode=contact_mode, lpf_alpha=1.0, contact=ContactCfg(robot_mass=robot_mass))
    e0 = E0KinematicEstimator(kin, e0_cfg)
    pf = e0.per_foot(inp["q"], inp["dq"], inp["gyro"], g_b, tau=inp["tau"] if e0_cfg.requires_effort else None)
    o0 = e0.run_sequence(
        inp["q"], inp["dq"], inp["gyro"], g_b,
        tau=inp["tau"] if e0_cfg.requires_effort else None,
        reset=inp["reset_sub"],
        oracle_contact=oracle_contact,
    )
    cp_sub = custom_contact_prob_sub if custom_contact_prob_sub is not None else o0["contact_p"]
    cfg = ekf_cfg or E1Cfg(meas_mode="vel", sigma_vel=0.05, gate_chi2=16.27, sigma_acc=0.35)
    ekf = E1ContactEKF(cfg)
    o1 = ekf.run_sequence(
        inp["t"], inp["gyro"], inp["acc"], pf["p_sole"], cp_sub,
        inp["R_ahrs"], o0["height"], reset=inp["reset_sub"], v_feet=pf["v_feet"],
    )
    v_std = torch.diagonal(o1["cov_v_b"][:, ci], dim1=-2, dim2=-1).clamp(min=1e-9).sqrt()
    slip_any = o1["slip"][:, ci].any(-1).double()
    sigma_xy = v_std[..., :2].norm(dim=-1)
    conf = torch.exp(-sigma_xy / 0.12) * (1.0 - 0.5 * slip_any)

    ver = tag or f"E1-{contact_mode}-sv{cfg.sigma_vel}-g{cfg.gate_chi2}"
    return build_estimated_57d(
        q=inp["q"][:, ci],
        dq=inp["dq"][:, ci],
        w_b=o1["w_b"][:, ci],
        v_b=o1["v_b"][:, ci],
        z_est=o1["p_w"][:, ci, 2],
        R_ahrs=inp["R_ahrs"][:, ci],
        dt=0.02,
        estimator_version=ver,
        reset=inp["reset_ctrl"],
        p_w_override=o1["p_w"][:, ci] if offline_smooth_half_win <= 0 else None,
        quat_override=o1["quat"][:, ci] if offline_smooth_half_win <= 0 else None,
        v_b_std=v_std,
        confidence=conf,
        contact_prob=cp_sub[:, ci],
        valid_vel=~o1["reinit"][:, ci],
        offline_smooth_half_win=offline_smooth_half_win,
        metadata={
            "deployable": contact_mode != "oracle",
            "requires_effort": e0_cfg.requires_effort,
            "slip_rate": float(o1["slip"].float().mean()),
        },
    )


@torch.no_grad()
def run_e2(
    model: E2VelocityTCN,
    kin: Q1LegKinematics,
    inp: dict[str, torch.Tensor],
    default_joint_pos: torch.Tensor,
    *,
    use_torque: bool = True,
    device: str = "cuda:0",
    offline_smooth_half_win: int = 0,
    tag: str | None = None,
) -> EstimatedStateBundle:
    B, TS = inp["q"].shape[:2]
    T = TS // SUB
    ci = ctrl_index(T)
    frames = build_e2_frames(inp, default_joint_pos, use_torque=use_torque)
    starts = episode_start_index(inp["reset_ctrl"])
    L = model.cfg.window

    dev = torch.device(device)
    model_d = model.to(dev).eval()
    fr_d = frames.to(dev)
    st_d = starts.to(dev)
    bb = torch.arange(B, device=dev).repeat_interleave(T)
    tt = torch.arange(T, device=dev).repeat(B)
    vs, lvs, cls = [], [], []
    for i in range(0, len(bb), 32768):
        win = gather_windows(fr_d, st_d, bb[i:i + 32768], tt[i:i + 32768], L)
        v, lv, cl = model_d(win)
        vs.append(v.cpu()); lvs.append(lv.cpu()); cls.append(cl.cpu())
    v_b = torch.cat(vs).view(B, T, 3).double()
    v_std = (0.5 * torch.cat(lvs).view(B, T, 3)).exp().double()
    cp = torch.sigmoid(torch.cat(cls).view(B, T, 2)).double()

    # Height from kinematic stance-foot depth weighted by E2's learned contact probabilities!
    g_b = _g_b_from_ahrs(inp["R_ahrs"][:, ci])
    e0_h = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin"))
    pf = e0_h.per_foot(inp["q"][:, ci], inp["dq"][:, ci], inp["gyro"][:, ci], g_b)
    depth = pf["depth"]                                  # (B, T, 2)
    cp_sum = cp.sum(-1)
    h_est = torch.where(cp_sum > 0.1, (cp * depth).sum(-1) / cp_sum.clamp(min=1e-9), depth.amax(-1))

    sigma_xy = v_std[..., :2].norm(dim=-1)
    conf = torch.exp(-sigma_xy / 0.12)
    ver = tag or f"E2-tcn-w{L}-{'97d' if use_torque else '75d'}"
    return build_estimated_57d(
        q=inp["q"][:, ci],
        dq=inp["dq"][:, ci],
        w_b=inp["gyro"][:, ci],
        v_b=v_b,
        z_est=h_est,
        R_ahrs=inp["R_ahrs"][:, ci],
        dt=0.02,
        estimator_version=ver,
        reset=inp["reset_ctrl"],
        v_b_std=v_std,
        confidence=conf,
        contact_prob=cp,
        offline_smooth_half_win=offline_smooth_half_win,
        metadata={"deployable": True, "requires_effort": use_torque},
    )


@torch.no_grad()
def run_e3_learned_contact_ekf(
    e2_model: E2VelocityTCN,
    kin: Q1LegKinematics,
    inp: dict[str, torch.Tensor],
    default_joint_pos: torch.Tensor,
    *,
    use_torque: bool = True,
    device: str = "cuda:0",
    ekf_cfg: E1Cfg | None = None,
    tag: str = "E3-lcontact-EKF",
) -> EstimatedStateBundle:
    """E3a: E1 Contact-aided EKF driven by E2's learned contact probabilities (upsampled 50->200 Hz)."""
    e2_b = run_e2(e2_model, kin, inp, default_joint_pos, use_torque=use_torque, device=device)
    cp_sub = e2_b.contact_prob.repeat_interleave(SUB, dim=1)
    return run_e1(kin, inp, ekf_cfg=ekf_cfg, custom_contact_prob_sub=cp_sub, tag=tag)


@torch.no_grad()
def run_e3_uncertainty_fusion(
    b_e1: EstimatedStateBundle,
    b_e2: EstimatedStateBundle,
    inp: dict[str, torch.Tensor],
    *,
    offline_smooth_half_win: int = 0,
    tag: str = "E3-fusion-E1E2",
) -> EstimatedStateBundle:
    """E3b: Inverse-variance fusion of E1 (kinematic-inertial) and E2 (learned causal TCN).

    Uses E1's slip-inflated variance and E2's heteroscedastic predicted variance so E1 dominates
    when stance is clean & un-slipped, while E2 takes over when E1 flags slip or large uncertainty.
    """
    ci = ctrl_index(inp["q"].shape[1] // SUB)
    var1 = b_e1.v_b_std.pow(2).clamp(min=1e-4)
    # Also penalize E1 when E1 confidence drops (e.g. slip rejected)
    var1 = var1 / b_e1.confidence.clamp(min=0.1)[..., None]
    var2 = b_e2.v_b_std.pow(2).clamp(min=1e-4)
    prec1 = 1.0 / var1
    prec2 = 1.0 / var2
    v_fused = (prec1 * b_e1.v_b + prec2 * b_e2.v_b) / (prec1 + prec2)
    v_std = (1.0 / (prec1 + prec2)).sqrt()
    z_est = 0.5 * (b_e1.full_state_57[..., 2] + b_e2.full_state_57[..., 2])
    conf = torch.exp(-v_std[..., :2].norm(dim=-1) / 0.12)
    return build_estimated_57d(
        q=inp["q"][:, ci],
        dq=inp["dq"][:, ci],
        w_b=inp["gyro"][:, ci],
        v_b=v_fused,
        z_est=z_est,
        R_ahrs=inp["R_ahrs"][:, ci],
        dt=0.02,
        estimator_version=tag,
        reset=inp["reset_ctrl"],
        v_b_std=v_std,
        confidence=conf,
        contact_prob=b_e2.contact_prob,
        offline_smooth_half_win=offline_smooth_half_win,
        metadata={"deployable": True, "requires_effort": b_e2.metadata.get("requires_effort", True)},
    )


def benchmark_cpu_latency(
    kin: Q1LegKinematics,
    e2_w32: E2VelocityTCN,
    e2_w16: E2VelocityTCN,
    e2_notq: E2VelocityTCN,
    n_steps: int = 200,
) -> dict[str, float]:
    """Single-robot single-thread CPU inference latency [ms/step] for E0, E1, E2."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        B, T = 1, n_steps
        TS = T * SUB
        q = torch.zeros(B, TS, 22, dtype=torch.float64)
        dq = torch.zeros(B, TS, 22, dtype=torch.float64)
        gyro = torch.zeros(B, TS, 3, dtype=torch.float64)
        acc = torch.tensor([0.0, 0.0, 9.81], dtype=torch.float64).view(1, 1, 3).expand(B, TS, 3).clone()
        R = torch.eye(3, dtype=torch.float64).view(1, 1, 3, 3).expand(B, TS, 3, 3).clone()
        g_b = _g_b_from_ahrs(R)
        t_arr = torch.arange(TS, dtype=torch.float64)[None] * 0.005

        e0 = E0KinematicEstimator(kin, E0Cfg(contact_mode="kin", lpf_alpha=0.1))
        # Warmup
        _ = e0.run_sequence(q[:, :20], dq[:, :20], gyro[:, :20], g_b[:, :20])
        t0 = time.perf_counter()
        o0 = e0.run_sequence(q, dq, gyro, g_b)
        e0_ms_per_200hz = 1000.0 * (time.perf_counter() - t0) / TS
        e0_ms_per_50hz = e0_ms_per_200hz * SUB

        pf = e0.per_foot(q, dq, gyro, g_b)
        ekf = E1ContactEKF(E1Cfg(meas_mode="vel", sigma_vel=0.05, gate_chi2=16.27, sigma_acc=0.35))
        _ = ekf.run_sequence(t_arr[:, :20], gyro[:, :20], acc[:, :20], pf["p_sole"][:, :20],
                             o0["contact_p"][:, :20], R[:, :20], o0["height"][:, :20], v_feet=pf["v_feet"][:, :20])
        t0 = time.perf_counter()
        _ = ekf.run_sequence(t_arr, gyro, acc, pf["p_sole"], o0["contact_p"], R, o0["height"], v_feet=pf["v_feet"])
        e1_ekf_ms_per_200hz = 1000.0 * (time.perf_counter() - t0) / TS
        e1_total_ms_per_50hz = (e0_ms_per_200hz + e1_ekf_ms_per_200hz) * SUB

        out = {
            "E0_ms_per_200hz_substep": round(e0_ms_per_200hz, 4),
            "E0_ms_per_50hz_ctrl": round(e0_ms_per_50hz, 4),
            "E1_ms_per_200hz_substep": round(e0_ms_per_200hz + e1_ekf_ms_per_200hz, 4),
            "E1_ms_per_50hz_ctrl": round(e1_total_ms_per_50hz, 4),
        }
        for name, m in [("E2_w32_97d", e2_w32), ("E2_w16_97d", e2_w16), ("E2_w32_75d", e2_notq)]:
            mc = m.to("cpu").eval()
            win = torch.zeros(1, mc.cfg.window, mc.cfg.in_dim)
            for _ in range(10):
                _ = mc(win)
            t0 = time.perf_counter()
            for _ in range(n_steps):
                _ = mc(win)
            out[f"{name}_ms_per_50hz_ctrl"] = round(1000.0 * (time.perf_counter() - t0) / n_steps, 4)
        return out
    finally:
        torch.set_num_threads(prev_threads)
