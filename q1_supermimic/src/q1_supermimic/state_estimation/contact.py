"""Deployable contact-probability estimators for Q1 (no GT contact force at runtime).

Two independent cues:
  * Kinematic (geometry) cue: relative vertical height of each foot's lowest contact sphere,
    using IMU gravity direction + leg FK. Needs only q and IMU roll/pitch.
  * Torque (GRF) cue: quasi-static ground-reaction wrench F = -J^{-T} tau_leg from the 6 leg
    joint torques. Needs a PHYSICALLY MEANINGFUL joint torque signal. On the real Q1 the
    `JointState.effort` semantics are REAL_UNVERIFIED (see Q1_SENSOR_AND_STATE_CONTRACT_AUDIT.md),
    so any estimator using this cue is tagged ``requires_effort=True``.

``oracle_*`` helpers use simulator GT and are for diagnostics/upper bounds ONLY.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .q1_kinematics import Q1LegKinematics, skew

SIDES = ("left", "right")


@dataclass
class ContactCfg:
    softmin_tau: float = 0.003      # [m] soft-min temperature over the 4 sole spheres
    geom_margin: float = 0.015      # [m] foot counted as "low" if within this of the lowest foot
    geom_scale: float = 0.004       # [m] sigmoid width
    grf_frac_thresh: float = 0.15   # fraction of body weight
    grf_frac_scale: float = 0.05
    robot_mass: float = 0.0         # [kg]; must be set from the model (sim) or spec sheet (real)
    jac_damping: float = 1e-9


def foot_contact_geometry(kin: Q1LegKinematics, q: torch.Tensor, g_b: torch.Tensor, tau: float):
    """Per-foot soft lowest contact point, its Jacobian, and vertical "down-depth".

    g_b: (B,3) unit gravity direction in pelvis frame (from IMU orientation; NOT GT).
    Returns dict with, per side stacked on dim 1:
      p_c (B,2,3) soft contact point in pelvis frame, J_c (B,2,3,6), depth (B,2) = g_b . p_c
      (vertical distance of contact point below pelvis), R_f (B,2,3,3), J_ang (B,2,3,6),
      sphere_depth (B,2,4)
    """
    out = {k: [] for k in ("p_c", "J_c", "depth", "R_f", "J_ang", "sphere_depth", "p_ankle", "J_ankle")}
    for side in SIDES:
        R_f, p_f, _, _ = kin.leg_fk(q[..., 0:6] if side == "left" else q[..., 6:12], side)
        g_foot = (R_f.transpose(-1, -2) @ g_b.unsqueeze(-1)).squeeze(-1)
        pts = kin.sphere_bottom_points_foot(side, g_foot)                   # (B,4,3)
        P, J, R_f2, J_ang = kin.foot_points(q, side, pts)                   # (B,4,3), (B,4,3,6)
        d = (P * g_b.unsqueeze(-2)).sum(-1)                                 # (B,4) depth below pelvis
        w = torch.softmax((d - d.max(-1, keepdim=True).values) / tau, dim=-1)
        out["p_c"].append((w.unsqueeze(-1) * P).sum(-2))
        out["J_c"].append((w[..., None, None] * J).sum(-3))
        out["depth"].append((w * d).sum(-1))
        out["R_f"].append(R_f2)
        out["J_ang"].append(J_ang)
        out["sphere_depth"].append(d)
        zero = torch.zeros(1, 3, dtype=q.dtype)
        Pa, Ja, _, _ = kin.foot_points(q, side, zero)
        out["p_ankle"].append(Pa[..., 0, :])
        out["J_ankle"].append(Ja[..., 0, :, :])
    return {k: torch.stack(v, 1) for k, v in out.items()}


def kinematic_contact_prob(depth: torch.Tensor, cfg: ContactCfg) -> torch.Tensor:
    """depth (B,2): larger = lower foot. Foot within ``geom_margin`` of the lowest foot -> contact."""
    clearance = depth.max(-1, keepdim=True).values - depth
    return torch.sigmoid((cfg.geom_margin - clearance) / cfg.geom_scale)


def quasi_static_grf(geo: dict, tau_legs: torch.Tensor, g_b: torch.Tensor, cfg: ContactCfg) -> torch.Tensor:
    """Vertical ground-reaction force per foot [N] (B,2) from leg torques (B,12).

    Massless-leg static balance at the ankle origin: tau + J^T F_ext = 0 -> F_ext = -J^{-T} tau.
    """
    fz = []
    for i in range(2):
        J6 = torch.cat([geo["J_ankle"][:, i], geo["J_ang"][:, i]], dim=-2)  # (B,6,6)
        t = tau_legs[:, 6 * i: 6 * i + 6].to(J6.dtype)
        JT = J6.transpose(-1, -2)
        # J^T F = -tau  ->  F = -J^{-T} tau = -(J J^T + λI)^{-1} J tau  (damped, singularity-safe)
        JJt = J6 @ JT + cfg.jac_damping * torch.eye(6, dtype=J6.dtype)
        F = -torch.linalg.solve(JJt, (J6 @ t.unsqueeze(-1))).squeeze(-1)
        f_b = F[:, :3]
        fz.append(-(f_b * g_b).sum(-1))  # upward component
    return torch.stack(fz, 1)


def torque_contact_prob(fz: torch.Tensor, cfg: ContactCfg) -> torch.Tensor:
    assert cfg.robot_mass > 0, "ContactCfg.robot_mass must be set"
    frac = fz / (cfg.robot_mass * 9.81)
    return torch.sigmoid((frac - cfg.grf_frac_thresh) / cfg.grf_frac_scale)


__all__ = [
    "ContactCfg",
    "foot_contact_geometry",
    "kinematic_contact_prob",
    "quasi_static_grf",
    "torque_contact_prob",
    "skew",
]
