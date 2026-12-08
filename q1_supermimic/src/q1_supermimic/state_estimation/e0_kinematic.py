"""E0: leg-kinematics floating-base velocity estimator (no IMU integration, no learning).

For a foot point c that is stationary in the world (no slip):
    v_base_b = -(J_c(q) dq_leg + omega_b x p_c_b)
computed per foot, fused with contact-confidence weights.

Runtime inputs (all deployable): q, dq (22, canonical order), gyro omega_b (pelvis frame),
IMU gravity direction g_b (from the IMU orientation estimate; roll/pitch only), optional leg
joint torques (only for the ``torque``/``fused`` contact modes, requires_effort=True).
NOT used: GT root velocity, velocity command, GT contact (except ``contact_mode='oracle'``,
a simulation-only diagnostic upper bound).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .contact import (
    ContactCfg,
    foot_contact_geometry,
    kinematic_contact_prob,
    quasi_static_grf,
    torque_contact_prob,
)
from .q1_kinematics import Q1LegKinematics


@dataclass
class E0Cfg:
    contact_mode: str = "kin"          # kin | torque | fused | oracle
    contact: ContactCfg = field(default_factory=ContactCfg)
    consistency_sigma: float = 0.35    # [m/s] down-weight a foot disagreeing with previous estimate
    min_weight: float = 0.05           # below -> no reliable contact, hold estimate & flag invalid
    lpf_alpha: float = 1.0             # 1.0 = no filtering; causal first-order low-pass otherwise
    hold_decay: float = 0.98           # confidence decay per step while holding

    @property
    def requires_effort(self) -> bool:
        return self.contact_mode in ("torque", "fused")

    @property
    def deployable(self) -> bool:
        return self.contact_mode != "oracle"


class E0KinematicEstimator:
    version = "E0-legkin-0.1"

    def __init__(self, kin: Q1LegKinematics, cfg: E0Cfg):
        self.kin = kin
        self.cfg = cfg

    def per_foot(self, q, dq, gyro, g_b, tau=None):
        """Stateless per-foot quantities for arbitrary leading batch dims (flattened internally)."""
        lead = q.shape[:-1]
        dt = self.kin.dtype
        f = lambda x: x.reshape(-1, x.shape[-1]).to(dt)
        q2, dq2, w2, g2 = f(q), f(dq), f(gyro), f(g_b)
        g2 = g2 / g2.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        geo = foot_contact_geometry(self.kin, q2, g2, self.cfg.contact.softmin_tau)
        v_feet = []
        for i, sl in enumerate((slice(0, 6), slice(6, 12))):
            Jdq = (geo["J_c"][:, i] @ dq2[:, sl].unsqueeze(-1)).squeeze(-1)
            v_feet.append(-(Jdq + torch.cross(w2, geo["p_c"][:, i], dim=-1)))
        v_feet = torch.stack(v_feet, 1)                       # (N,2,3)
        p_kin = kinematic_contact_prob(geo["depth"], self.cfg.contact)
        out = {"v_feet": v_feet, "p_kin": p_kin, "depth": geo["depth"], "p_c": geo["p_c"]}
        # non-migrating foot-fixed sole-centre point (for position-type EKF updates)
        out["p_sole"] = torch.stack([
            self.kin.foot_points(q2, s, self.kin.feet[s].sole_center.unsqueeze(0))[0][:, 0] for s in ("left", "right")], 1)
        if tau is not None:
            fz = quasi_static_grf(geo, f(tau)[:, :12], g2, self.cfg.contact)
            out["grf_z"] = fz
            if self.cfg.contact.robot_mass > 0:
                out["p_tau"] = torque_contact_prob(fz, self.cfg.contact)
        return {k: v.reshape(*lead, *v.shape[1:]) for k, v in out.items()}

    def contact_prob(self, pf: dict, oracle_contact=None) -> torch.Tensor:
        m = self.cfg.contact_mode
        if m == "kin":
            return pf["p_kin"]
        if m == "torque":
            return pf["p_tau"]
        if m == "fused":
            return torch.sqrt(pf["p_kin"] * pf["p_tau"])
        if m == "oracle":
            assert oracle_contact is not None, "oracle mode requires GT contact (sim-only)"
            return oracle_contact.to(torch.float64)
        raise ValueError(m)

    def run_sequence(self, q, dq, gyro, g_b, tau=None, reset=None, oracle_contact=None):
        """Causal estimation over sequences with shape (B,T,...). ``reset`` (B,T) bool marks the
        first frame of a new episode / data gap (state is re-initialised there)."""
        B, T = q.shape[:2]
        dev = q.device
        dt = self.kin.dtype
        pf = self.per_foot(q, dq, gyro, g_b, tau)
        p = self.contact_prob(pf, oracle_contact)                      # (B,T,2)
        v_feet = pf["v_feet"]
        depth = pf["depth"]
        v_out = torch.zeros(B, T, 3, device=dev, dtype=dt)
        conf = torch.zeros(B, T, device=dev, dtype=dt)
        valid = torch.zeros(B, T, device=dev, dtype=torch.bool)
        h_out = torch.zeros(B, T, device=dev, dtype=dt)
        v_prev = torch.zeros(B, 3, device=dev, dtype=dt)
        c_prev = torch.zeros(B, device=dev, dtype=dt)
        h_prev = torch.full((B,), float("nan"), device=dev, dtype=dt)
        s2 = self.cfg.consistency_sigma ** 2
        a = self.cfg.lpf_alpha
        for t in range(T):
            if reset is not None:
                r = reset[:, t]
                v_prev = torch.where(r[:, None], torch.zeros_like(v_prev), v_prev)
                c_prev = torch.where(r, torch.zeros_like(c_prev), c_prev)
            vf = v_feet[:, t]
            pt = p[:, t]
            dev = ((vf - v_prev[:, None]) ** 2).sum(-1)
            cons = torch.where(c_prev[:, None] > 0.2, torch.exp(-dev / (2 * s2)), torch.ones_like(dev))
            w = pt * cons
            ws = w.sum(-1)
            ok = ws > self.cfg.min_weight
            v_new = (w[..., None] * vf).sum(1) / ws.clamp(min=1e-9)[:, None]
            # if consistency killed both feet but contact is present, fall back to contact-only weights
            fallback = (~ok) & (pt.sum(-1) > self.cfg.min_weight)
            v_fb = (pt[..., None] * vf).sum(1) / pt.sum(-1).clamp(min=1e-9)[:, None]
            v_new = torch.where(fallback[:, None], v_fb, v_new)
            ok2 = ok | fallback
            v_filt = a * v_new + (1 - a) * v_prev
            v_cur = torch.where(ok2[:, None], v_filt, v_prev)
            c_cur = torch.where(ok2, pt.max(-1).values * torch.where(ok, torch.ones_like(ws), 0.5 * torch.ones_like(ws)),
                                c_prev * self.cfg.hold_decay)
            # base height above flat ground: contact-weighted depth of the stance contact point
            h_new = (pt * depth[:, t]).sum(-1) / pt.sum(-1).clamp(min=1e-9)
            h_cur = torch.where(pt.sum(-1) > self.cfg.min_weight, h_new,
                                torch.where(torch.isnan(h_prev), depth[:, t].max(-1).values, h_prev))
            v_out[:, t], conf[:, t], valid[:, t], h_out[:, t] = v_cur, c_cur, ok2, h_cur
            v_prev, c_prev, h_prev = v_cur, c_cur, h_cur
        return {"v_b": v_out, "conf": conf, "valid": valid, "height": h_out, "contact_p": p,
                "v_feet": v_feet, "grf_z": pf.get("grf_z")}
