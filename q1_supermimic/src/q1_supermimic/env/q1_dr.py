"""Physically consistent Moderate Domain Randomization for Q1 22-DoF on MuJoCo Warp.

Implements 5 physical dynamics variations calibrated directly from the Q1 URDF audit
(total nominal mass 16.344 kg, pelvis 1.703 kg, torso 4.415 kg, forearms 0.312 kg each,
shins 1.197 kg each, nominal foot friction 0.80):
  1. Foot tangential friction (both feet shared per env).
  2. Base (pelvis) CoM offset (body_ipos).
  3. Torso attached payload (consistent mass + CoM + full 3D inertia via parallel-axis theorem).
  4. Left / Right arm attached payload (independent L/R mass + CoM + inertia on elbow links).
  5. Left / Right leg attached payload (independent L/R mass + CoM + inertia on knee links).

Explicitly excluded in V1 (per P5 specification):
  - Action delay, motor strength DR, PD gain DR, encoder bias DR, velocity pushes, rough terrain.

DR parameters are stored ONLY as offline diagnostic metadata (``env.dr_metadata``) and
NEVER passed to Encoder, Dynamics, Actor, or Critic.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import mujoco_warp as mjw
import torch
from mjlab.utils.lab_api.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_from_euler_xyz,
    quat_from_matrix,
    quat_mul,
)


@dataclass
class Q1DRCfg:
    """Moderate DR configuration with nominal / single-factor / multi-factor mixture."""

    enabled: bool = False
    randomize_on_reset: bool = False  # False = fixed per env (fleet of distinct robots)

    # Mixture fractions across envs (must sum <= 1.0; remainder assigned to multi-factor)
    nominal_frac: float = 0.20
    single_factor_frac: float = 0.40  # split equally across the 5 factors (8% each)

    # 1. Foot tangential friction (nominal 0.80)
    friction_range: tuple[float, float] = (0.45, 1.25)

    # 2. Base (pelvis) CoM additive offset [m] (nominal ipos=[0.0016, 0.0, 0.048])
    base_com_x_range: tuple[float, float] = (-0.025, 0.025)
    base_com_y_range: tuple[float, float] = (-0.015, 0.015)
    base_com_z_range: tuple[float, float] = (-0.020, 0.020)

    # 3. Torso attached payload (torso nominal 4.415 kg; box 0.16 x 0.14 x 0.18 m)
    torso_payload_mass_range: tuple[float, float] = (0.0, 2.0)
    torso_payload_pos_x_range: tuple[float, float] = (-0.06, 0.06)
    torso_payload_pos_y_range: tuple[float, float] = (-0.03, 0.03)
    torso_payload_pos_z_range: tuple[float, float] = (0.06, 0.18)
    torso_payload_box_dims: tuple[float, float, float] = (0.16, 0.14, 0.18)

    # 4. Left / Right arm attached payload (elbow_link nominal 0.312 kg; box 0.08 x 0.06 x 0.06 m)
    arm_payload_mass_range: tuple[float, float] = (0.0, 0.45)
    arm_payload_pos_x_range: tuple[float, float] = (0.12, 0.22)
    arm_payload_box_dims: tuple[float, float, float] = (0.08, 0.06, 0.06)

    # 5. Left / Right leg attached payload (knee_link nominal 1.197 kg; box 0.08 x 0.08 x 0.16 m)
    leg_payload_mass_range: tuple[float, float] = (0.0, 0.60)
    leg_payload_pos_z_range: tuple[float, float] = (-0.14, -0.02)
    leg_payload_box_dims: tuple[float, float, float] = (0.08, 0.08, 0.16)

    # Deterministic eval preset override (None = use training mixture above)
    eval_preset: str | None = None

    # Optional Real-Style nominal/non-friction floor friction range (default None = legacy fixed 0.80)
    realstyle_base_friction_range: tuple[float, float] | None = None


# ---------------------------------------------------------------------------
# Strictly L/R-symmetric 22-DoF hardware DR priors (calibrated from SIM_REAL_DYNAMICS_DATA_AUDIT.md)
# Order: 0..5 left leg, 6..11 right leg, 12..13 waist (roll, yaw), 14..17 left arm, 18..21 right arm
# Left & right joints share IDENTICAL prior intervals, but are sampled INDEPENDENTLY per env/episode
# so global training distribution is 100% L/R symmetric (zero conflict with Actor Mirror Loss w=0.5)
# while individual episodes cover real per-robot L/R stiffness/friction asymmetry (e.g. L/R knee 0.80/0.88).
# ---------------------------------------------------------------------------
Q1_NOMINAL_KP_CANON: tuple[float, ...] = (
    30.0, 30.0, 30.0, 30.0, 20.0, 20.0,
    30.0, 30.0, 30.0, 30.0, 20.0, 20.0,
    30.0, 30.0,
    30.0, 30.0, 30.0, 30.0,
    30.0, 30.0, 30.0, 30.0,
)
Q1_NOMINAL_KD_CANON: tuple[float, ...] = (
    1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
    1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
    1.5, 1.5,
    1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5,
)

RS_KP_SCALE_LOW: tuple[float, ...] = (
    0.82, 0.86, 0.82, 0.72, 0.88, 0.85,  # left leg  (knee: [0.72, 0.96])
    0.82, 0.86, 0.82, 0.72, 0.88, 0.85,  # right leg (exact L/R symmetric prior)
    0.85, 0.62,                          # waist     (waist_yaw: [0.62, 0.90])
    0.60, 0.60, 0.60, 0.60,              # left arm  ([0.60, 0.95])
    0.60, 0.60, 0.60, 0.60,              # right arm (exact L/R symmetric prior)
)
RS_KP_SCALE_HIGH: tuple[float, ...] = (
    1.02, 1.02, 1.02, 0.96, 1.02, 1.02,
    1.02, 1.02, 1.02, 0.96, 1.02, 1.02,
    1.02, 0.90,
    0.95, 0.95, 0.95, 0.95,
    0.95, 0.95, 0.95, 0.95,
)
RS_KD_SCALE_LOW: tuple[float, ...] = (
    0.85, 0.85, 0.85, 0.76, 0.88, 0.88,
    0.85, 0.85, 0.85, 0.76, 0.88, 0.88,
    0.86, 0.68,
    0.68, 0.68, 0.68, 0.68,
    0.68, 0.68, 0.68, 0.68,
)
RS_KD_SCALE_HIGH: tuple[float, ...] = (
    1.02, 1.02, 1.02, 0.98, 1.02, 1.02,
    1.02, 1.02, 1.02, 0.98, 1.02, 1.02,
    1.02, 0.94,
    0.98, 0.98, 0.98, 0.98,
    0.98, 0.98, 0.98, 0.98,
)
RS_TORQUE_BIAS_ABS_NM: tuple[float, ...] = (
    0.30, 0.30, 0.30, 0.30, 0.12, 0.12,
    0.30, 0.30, 0.30, 0.30, 0.12, 0.12,
    0.12, 0.12,
    0.10, 0.10, 0.10, 0.10,
    0.10, 0.10, 0.10, 0.10,
)
RS_COULOMB_FRIC_LOW_NM: tuple[float, ...] = (
    0.15, 0.10, 0.10, 0.30, 0.05, 0.05,  # left leg  (knee: [0.30, 1.80] Nm)
    0.15, 0.10, 0.10, 0.30, 0.05, 0.05,  # right leg
    0.05, 0.15,                          # waist
    0.15, 0.15, 0.15, 0.15,              # left arm
    0.15, 0.15, 0.15, 0.15,              # right arm
)
RS_COULOMB_FRIC_HIGH_NM: tuple[float, ...] = (
    0.85, 0.55, 0.55, 1.80, 0.45, 0.45,
    0.85, 0.55, 0.55, 1.80, 0.45, 0.45,
    0.45, 0.80,
    0.95, 0.95, 0.95, 0.95,
    0.95, 0.95, 0.95, 0.95,
)
RS_VISCOUS_FRIC_LOW: tuple[float, ...] = (
    0.05, 0.02, 0.02, 0.10, 0.02, 0.02,
    0.05, 0.02, 0.02, 0.10, 0.02, 0.02,
    0.02, 0.05,
    0.06, 0.06, 0.06, 0.06,
    0.06, 0.06, 0.06, 0.06,
)
RS_VISCOUS_FRIC_HIGH: tuple[float, ...] = (
    0.25, 0.16, 0.16, 0.45, 0.14, 0.14,
    0.25, 0.16, 0.16, 0.45, 0.14, 0.14,
    0.14, 0.26,
    0.34, 0.34, 0.34, 0.34,
    0.34, 0.34, 0.34, 0.34,
)


@dataclass
class Q1RealStyleDRCfg:
    """CUDA-Graph-compatible GPU Real-Style hardware randomization configuration.

    Isolated behind ``Q1VelocityEnvCfg.enable_realstyle_dr=False`` so legacy D-group
    behavior is bit-for-bit untouched when disabled.
    """

    # 1. Action delay ring buffer (0 / 1 / 2 substeps @ 200 Hz = 0 / 5 / 10 ms)
    action_delay_probs: tuple[float, float, float] = (0.20, 0.60, 0.20)

    # 2. First-order actuator torque lag (ms, sampled per episode)
    torque_lag_tau_ms_range: tuple[float, float] = (4.0, 12.0)

    # 3. Per-joint independent symmetric prior sampling (22 DoF)
    kp_scale_low: tuple[float, ...] = RS_KP_SCALE_LOW
    kp_scale_high: tuple[float, ...] = RS_KP_SCALE_HIGH
    kd_scale_low: tuple[float, ...] = RS_KD_SCALE_LOW
    kd_scale_high: tuple[float, ...] = RS_KD_SCALE_HIGH
    torque_bias_abs_nm: tuple[float, ...] = RS_TORQUE_BIAS_ABS_NM
    coulomb_fric_low_nm: tuple[float, ...] = RS_COULOMB_FRIC_LOW_NM
    coulomb_fric_high_nm: tuple[float, ...] = RS_COULOMB_FRIC_HIGH_NM
    coulomb_vel_scale: float = 0.05
    viscous_fric_low: tuple[float, ...] = RS_VISCOUS_FRIC_LOW
    viscous_fric_high: tuple[float, ...] = RS_VISCOUS_FRIC_HIGH
    floor_friction_base_range: tuple[float, float] = (0.45, 0.80)

    # 4. Foot-impact chassis ringing IMU (2nd-order damped oscillator @ 200 Hz) + biases + AHRS + stale
    impact_ring_freq_hz_range: tuple[float, float] = (22.0, 30.0)
    impact_ring_zeta_range: tuple[float, float] = (0.15, 0.25)
    impact_ring_gain: tuple[float, float, float] = (0.014, 0.011, 0.024)
    impact_ring_white_gain: tuple[float, float, float] = (0.0035, 0.0028, 0.0055)
    impact_ring_clip: float = 7.5
    q_noise_std_rad: float = 0.0008
    q_ep_bias_std_rad: float = 0.0015
    dq_noise_std_rads: float = 0.055
    gyro_noise_std_rads: float = 0.015
    gyro_ep_bias_std_rads: float = 0.004
    acc_base_noise_std: tuple[float, float, float] = (0.18, 0.15, 0.15)
    acc_ep_bias_std: float = 0.030
    effort_readout_noise_std_nm: float = 0.18
    ahrs_tilt_noise_std_rad: float = 0.0040
    ahrs_tilt_ar_rho: float = 0.85
    stale_obs_prob: float = 0.010


# Built-in named deterministic evaluation presets (including strictly held-out conditions)
Q1_DR_EVAL_PRESETS: dict[str, dict[str, object]] = {
    "nominal": {
        "friction": 0.80,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "friction_low": {
        "friction": 0.50,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "friction_high": {
        "friction": 1.20,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "torso_payload": {
        "friction": 0.80,
        "base_com_offset": (0.015, 0.0, 0.0),
        "torso_mass": 1.80,
        "torso_pos": (-0.03, 0.0, 0.13),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "arm_payload": {
        "friction": 0.80,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.42,
        "l_arm_pos": (0.18, 0.0, 0.0),
        "r_arm_mass": 0.15,
        "r_arm_pos": (0.18, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "leg_payload": {
        "friction": 0.80,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.55,
        "l_leg_pos": (0.0, 0.0, -0.09),
        "r_leg_mass": 0.20,
        "r_leg_pos": (0.0, 0.0, -0.09),
    },
    # Strictly HELD-OUT out-of-distribution dynamics (never seen during training)
    "heldout_low_friction": {
        "friction": 0.35,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "heldout_heavy_combined": {
        "friction": 0.40,
        "base_com_offset": (0.025, -0.012, 0.015),
        "torso_mass": 2.40,
        "torso_pos": (-0.04, 0.02, 0.15),
        "l_arm_mass": 0.55,
        "l_arm_pos": (0.20, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.70,
        "r_leg_pos": (0.0, 0.0, -0.10),
    },
}


def compose_rigid_body_payload(
    m0: torch.Tensor,
    c0: torch.Tensor,
    I0_diag: torch.Tensor,
    q0: torch.Tensor,
    mp: torch.Tensor,
    rp: torch.Tensor,
    box_dims: tuple[float, float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combine a nominal rigid body ``(m0, c0, I0_diag, q0)`` with an attached box payload
    ``(mp, rp, box_dims)`` via exact Parallel Axis Theorem + eigendecomposition.

    All inputs batched over ``(N,)`` / ``(N, 3)`` / ``(N, 4)``.
    Returns exact physically valid ``(m_new, c_new, I_diag_new, q_new)``.
    """
    N = mp.shape[0]
    device = mp.device
    dtype = torch.float32

    m0 = m0.to(device=device, dtype=dtype)
    c0 = c0.to(device=device, dtype=dtype)
    I0_diag = I0_diag.to(device=device, dtype=dtype)
    q0 = q0.to(device=device, dtype=dtype)
    mp = mp.clamp(min=0.0).to(device=device, dtype=dtype)
    rp = rp.to(device=device, dtype=dtype)

    # Full 3x3 inertia tensor of nominal body about its own CoM c0, in link frame
    R0 = matrix_from_quat(q0)  # (N, 3, 3)
    I0_mat = torch.einsum("nij,nj,nkj->nik", R0, I0_diag, R0)

    # Solid cuboid inertia of payload about its own CoM rp: (1/12) * m * (b^2+c^2, ...)
    lx, ly, lz = box_dims
    ip_coeff = torch.tensor(
        [(ly * ly + lz * lz) / 12.0, (lx * lx + lz * lz) / 12.0, (lx * lx + ly * ly) / 12.0],
        device=device,
        dtype=dtype,
    )
    Ip_diag = mp.unsqueeze(-1) * ip_coeff.unsqueeze(0)  # (N, 3)
    Ip_mat = torch.diag_embed(Ip_diag)

    # Combined mass & CoM
    m_new = m0 + mp
    c_new = (m0.unsqueeze(-1) * c0 + mp.unsqueeze(-1) * rp) / m_new.unsqueeze(-1).clamp(min=1e-6)

    # Parallel axis shifts: d0 = c0 - c_new, dp = rp - c_new
    eye3 = torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(N, 3, 3)
    d0 = c0 - c_new
    dp = rp - c_new
    shift0 = m0.view(N, 1, 1) * ((d0 * d0).sum(-1).view(N, 1, 1) * eye3 - torch.einsum("ni,nj->nij", d0, d0))
    shiftp = mp.view(N, 1, 1) * ((dp * dp).sum(-1).view(N, 1, 1) * eye3 - torch.einsum("ni,nj->nij", dp, dp))

    I_new = 0.5 * ((I0_mat + shift0 + Ip_mat + shiftp) + (I0_mat + shift0 + Ip_mat + shiftp).transpose(-1, -2))

    # Diagonalize into principal inertias (descending or ascending, enforce right-handed R)
    eigvals, eigvecs = torch.linalg.eigh(I_new)  # (N, 3), (N, 3, 3)
    eigvals = eigvals.clamp(min=1e-7)
    det = torch.linalg.det(eigvecs)
    # Flip first eigenvector when det < 0 so eigvecs is in SO(3)
    sign = torch.where(det < 0.0, -1.0, 1.0).view(N, 1, 1)
    eigvecs = torch.cat([eigvecs[:, :, :1] * sign, eigvecs[:, :, 1:]], dim=-1)
    q_new = quat_from_matrix(eigvecs)
    q_new = q_new / q_new.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    # Where mp == 0, keep exact original values (bit-exact nominal)
    zero_mask = mp <= 1e-8
    if zero_mask.any():
        m_new = torch.where(zero_mask, m0, m_new)
        c_new = torch.where(zero_mask.unsqueeze(-1), c0, c_new)
        eigvals = torch.where(zero_mask.unsqueeze(-1), I0_diag, eigvals)
        q_new = torch.where(zero_mask.unsqueeze(-1), q0, q_new)

    return m_new, c_new, eigvals, q_new


class Q1DomainRandomizer:
    """Applies physically consistent Moderate DR to a MuJoCo Warp ``Q1VelocityEnv``."""

    FIELDS = ("geom_friction", "body_mass", "body_ipos", "body_inertia", "body_iquat")

    def __init__(self, sim, robot, cfg: Q1DRCfg, device: str = "cuda:0") -> None:
        self.sim = sim
        self.robot = robot
        self.cfg = cfg
        self.device = device
        self.num_envs = sim.num_envs

        # Expand MuJoCo Warp model fields so every env has independent physical properties
        self.sim.expand_model_fields(self.FIELDS)

        # Resolve global MuJoCo body & geom indices
        self.pelvis_bid = self._global_body_id("pelvis")
        self.torso_bid = self._global_body_id("torso_link")
        self.l_arm_bid = self._global_body_id("left_elbow_link")
        self.r_arm_bid = self._global_body_id("right_elbow_link")
        self.l_leg_bid = self._global_body_id("left_knee_link")
        self.r_leg_bid = self._global_body_id("right_knee_link")

        pat = re.compile(r"^(left|right)_ankle_roll_link_.*_collision$")
        foot_local = [i for i, n in enumerate(robot.geom_names) if pat.match(n)]
        if not foot_local:
            raise RuntimeError("Q1DomainRandomizer found no foot collision geoms!")
        self.foot_gids = [int(robot.indexing.geom_ids[i].item()) for i in foot_local]

        # Snapshot exact nominal baseline parameters from MuJoCo model
        self._nom_friction = self.sim.model.geom_friction[0, self.foot_gids[0], 0].clone()
        self._nom_body: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for bid in (self.pelvis_bid, self.torso_bid, self.l_arm_bid, self.r_arm_bid, self.l_leg_bid, self.r_leg_bid):
            self._nom_body[bid] = (
                self.sim.model.body_mass[0, bid].clone(),
                self.sim.model.body_ipos[0, bid].clone(),
                self.sim.model.body_inertia[0, bid].clone(),
                self.sim.model.body_iquat[0, bid].clone(),
            )

        # Diagnostic metadata (NEVER fed to Encoder, Dynamics, Actor, or Critic!)
        # Regime codes: 0=nominal, 1=friction, 2=base_com, 3=torso, 4=arm, 5=leg, 6=multi, 7=preset
        self.regime_id = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.friction_val = torch.full((self.num_envs,), float(self._nom_friction.item()), device=device)
        self.base_com_offset = torch.zeros((self.num_envs, 3), device=device)
        self.torso_payload_mass = torch.zeros(self.num_envs, device=device)
        self.arm_payload_mass = torch.zeros((self.num_envs, 2), device=device)
        self.leg_payload_mass = torch.zeros((self.num_envs, 2), device=device)

    def _global_body_id(self, body_name: str) -> int:
        local_idx = self.robot.body_names.index(body_name)
        return int(self.robot.indexing.body_ids[local_idx].item())

    def apply(self, env_ids: torch.Tensor | None = None) -> None:
        """Apply Moderate DR (or deterministic eval preset) to ``env_ids`` and recompute constants."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        n = env_ids.numel()
        if n == 0:
            return

        if self.cfg.eval_preset is not None:
            self._apply_preset(env_ids, self.cfg.eval_preset)
            return

        # Sample regime assignment: 0=nominal, 1..5=single-factor, 6=multi-factor
        u = torch.rand(n, device=self.device)
        nom_cut = self.cfg.nominal_frac
        sf_cut = nom_cut + self.cfg.single_factor_frac
        regime = torch.full((n,), 6, dtype=torch.long, device=self.device)
        regime[u < nom_cut] = 0
        sf_mask = (u >= nom_cut) & (u < sf_cut)
        if sf_mask.any():
            regime[sf_mask] = torch.randint(1, 6, (int(sf_mask.sum().item()),), device=self.device)

        m_fric = (regime == 1) | (regime == 6)
        m_com = (regime == 2) | (regime == 6)
        m_torso = (regime == 3) | (regime == 6)
        m_arm = (regime == 4) | (regime == 6)
        m_leg = (regime == 5) | (regime == 6)

        # 1. Foot friction (when realstyle_base_friction_range is set, non-m_fric envs sample [0.45, 0.80])
        if self.cfg.realstyle_base_friction_range is not None:
            fric = torch.empty(n, device=self.device).uniform_(*self.cfg.realstyle_base_friction_range)
        else:
            fric = torch.full((n,), float(self._nom_friction.item()), device=self.device)
        fric_rand = torch.empty(n, device=self.device).uniform_(*self.cfg.friction_range)
        fric = torch.where(m_fric, fric_rand, fric)

        # 2. Base CoM offset
        com_off = torch.zeros((n, 3), device=self.device)
        com_rand = torch.stack(
            [
                torch.empty(n, device=self.device).uniform_(*self.cfg.base_com_x_range),
                torch.empty(n, device=self.device).uniform_(*self.cfg.base_com_y_range),
                torch.empty(n, device=self.device).uniform_(*self.cfg.base_com_z_range),
            ],
            dim=-1,
        )
        com_off = torch.where(m_com.unsqueeze(-1), com_rand, com_off)

        # 3. Torso payload
        torso_m = torch.where(
            m_torso,
            torch.empty(n, device=self.device).uniform_(*self.cfg.torso_payload_mass_range),
            torch.zeros(n, device=self.device),
        )
        torso_pos = torch.stack(
            [
                torch.empty(n, device=self.device).uniform_(*self.cfg.torso_payload_pos_x_range),
                torch.empty(n, device=self.device).uniform_(*self.cfg.torso_payload_pos_y_range),
                torch.empty(n, device=self.device).uniform_(*self.cfg.torso_payload_pos_z_range),
            ],
            dim=-1,
        )

        # 4. Arm payloads (independent L/R)
        l_arm_m = torch.where(
            m_arm,
            torch.empty(n, device=self.device).uniform_(*self.cfg.arm_payload_mass_range),
            torch.zeros(n, device=self.device),
        )
        r_arm_m = torch.where(
            m_arm,
            torch.empty(n, device=self.device).uniform_(*self.cfg.arm_payload_mass_range),
            torch.zeros(n, device=self.device),
        )
        l_arm_pos = torch.zeros((n, 3), device=self.device)
        l_arm_pos[:, 0] = torch.empty(n, device=self.device).uniform_(*self.cfg.arm_payload_pos_x_range)
        r_arm_pos = torch.zeros((n, 3), device=self.device)
        r_arm_pos[:, 0] = torch.empty(n, device=self.device).uniform_(*self.cfg.arm_payload_pos_x_range)

        # 5. Leg payloads (independent L/R)
        l_leg_m = torch.where(
            m_leg,
            torch.empty(n, device=self.device).uniform_(*self.cfg.leg_payload_mass_range),
            torch.zeros(n, device=self.device),
        )
        r_leg_m = torch.where(
            m_leg,
            torch.empty(n, device=self.device).uniform_(*self.cfg.leg_payload_mass_range),
            torch.zeros(n, device=self.device),
        )
        l_leg_pos = torch.zeros((n, 3), device=self.device)
        l_leg_pos[:, 2] = torch.empty(n, device=self.device).uniform_(*self.cfg.leg_payload_pos_z_range)
        r_leg_pos = torch.zeros((n, 3), device=self.device)
        r_leg_pos[:, 2] = torch.empty(n, device=self.device).uniform_(*self.cfg.leg_payload_pos_z_range)

        self._write_physics(
            env_ids=env_ids,
            regime=regime,
            fric=fric,
            com_off=com_off,
            torso_m=torso_m,
            torso_pos=torso_pos,
            l_arm_m=l_arm_m,
            l_arm_pos=l_arm_pos,
            r_arm_m=r_arm_m,
            r_arm_pos=r_arm_pos,
            l_leg_m=l_leg_m,
            l_leg_pos=l_leg_pos,
            r_leg_m=r_leg_m,
            r_leg_pos=r_leg_pos,
        )

    def _apply_preset(self, env_ids: torch.Tensor, preset_name: str) -> None:
        if preset_name not in Q1_DR_EVAL_PRESETS:
            raise ValueError(f"Unknown DR eval preset {preset_name!r}; options={list(Q1_DR_EVAL_PRESETS)}")
        p = Q1_DR_EVAL_PRESETS[preset_name]
        n = env_ids.numel()
        dev = self.device
        self._write_physics(
            env_ids=env_ids,
            regime=torch.full((n,), 7, dtype=torch.long, device=dev),
            fric=torch.full((n,), float(p["friction"]), device=dev),
            com_off=torch.tensor(p["base_com_offset"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
            torso_m=torch.full((n,), float(p["torso_mass"]), device=dev),
            torso_pos=torch.tensor(p["torso_pos"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
            l_arm_m=torch.full((n,), float(p["l_arm_mass"]), device=dev),
            l_arm_pos=torch.tensor(p["l_arm_pos"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
            r_arm_m=torch.full((n,), float(p["r_arm_mass"]), device=dev),
            r_arm_pos=torch.tensor(p["r_arm_pos"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
            l_leg_m=torch.full((n,), float(p["l_leg_mass"]), device=dev),
            l_leg_pos=torch.tensor(p["l_leg_pos"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
            r_leg_m=torch.full((n,), float(p["r_leg_mass"]), device=dev),
            r_leg_pos=torch.tensor(p["r_leg_pos"], dtype=torch.float32, device=dev).unsqueeze(0).expand(n, 3),
        )

    def _write_body_payload(
        self,
        env_ids: torch.Tensor,
        bid: int,
        mp: torch.Tensor,
        rp: torch.Tensor,
        box_dims: tuple[float, float, float],
    ) -> None:
        n = env_ids.numel()
        m0_s, c0_s, I0_s, q0_s = self._nom_body[bid]
        m_new, c_new, I_new, q_new = compose_rigid_body_payload(
            m0=m0_s.expand(n),
            c0=c0_s.unsqueeze(0).expand(n, 3),
            I0_diag=I0_s.unsqueeze(0).expand(n, 3),
            q0=q0_s.unsqueeze(0).expand(n, 4),
            mp=mp,
            rp=rp,
            box_dims=box_dims,
        )
        self.sim.model.body_mass[env_ids, bid] = m_new
        self.sim.model.body_ipos[env_ids, bid] = c_new
        self.sim.model.body_inertia[env_ids, bid] = I_new
        self.sim.model.body_iquat[env_ids, bid] = q_new

    def _write_physics(
        self,
        *,
        env_ids: torch.Tensor,
        regime: torch.Tensor,
        fric: torch.Tensor,
        com_off: torch.Tensor,
        torso_m: torch.Tensor,
        torso_pos: torch.Tensor,
        l_arm_m: torch.Tensor,
        l_arm_pos: torch.Tensor,
        r_arm_m: torch.Tensor,
        r_arm_pos: torch.Tensor,
        l_leg_m: torch.Tensor,
        l_leg_pos: torch.Tensor,
        r_leg_m: torch.Tensor,
        r_leg_pos: torch.Tensor,
    ) -> None:
        # 1. Foot tangential friction (all foot collision geoms share env friction)
        for gid in self.foot_gids:
            self.sim.model.geom_friction[env_ids, gid, 0] = fric

        # 2. Pelvis CoM offset (mass & inertia about CoM preserved)
        _, p_c0, _, _ = self._nom_body[self.pelvis_bid]
        self.sim.model.body_ipos[env_ids, self.pelvis_bid] = p_c0.unsqueeze(0) + com_off

        # 3-5. Physically exact rigid-body payloads (mass + CoM + inertia + iquat)
        self._write_body_payload(env_ids, self.torso_bid, torso_m, torso_pos, self.cfg.torso_payload_box_dims)
        self._write_body_payload(env_ids, self.l_arm_bid, l_arm_m, l_arm_pos, self.cfg.arm_payload_box_dims)
        self._write_body_payload(env_ids, self.r_arm_bid, r_arm_m, r_arm_pos, self.cfg.arm_payload_box_dims)
        self._write_body_payload(env_ids, self.l_leg_bid, l_leg_m, l_leg_pos, self.cfg.leg_payload_box_dims)
        self._write_body_payload(env_ids, self.r_leg_bid, r_leg_m, r_leg_pos, self.cfg.leg_payload_box_dims)

        # Recompute derived MuJoCo Warp mass/inertia constants cleanly on GPU
        self.sim.recompute_constants(
            mjw.SetConstGroup.FIXED | mjw.SetConstGroup.KIN0 | mjw.SetConstGroup.INERT0
        )

        # Record offline diagnostic metadata only
        self.regime_id[env_ids] = regime
        self.friction_val[env_ids] = fric
        self.base_com_offset[env_ids] = com_off
        self.torso_payload_mass[env_ids] = torso_m
        self.arm_payload_mass[env_ids, 0] = l_arm_m
        self.arm_payload_mass[env_ids, 1] = r_arm_m
        self.leg_payload_mass[env_ids, 0] = l_leg_m
        self.leg_payload_mass[env_ids, 1] = r_leg_m

    def summary_dict(self) -> dict[str, object]:
        """Diagnostic summary for logging & reports (offline analysis only)."""
        counts = {
            name: int((self.regime_id == idx).sum().item())
            for idx, name in enumerate(
                ["nominal", "friction_only", "base_com_only", "torso_only", "arm_only", "leg_only", "multi_factor", "preset"]
            )
        }
        return {
            "regime_counts": counts,
            "friction_min_max": [round(float(self.friction_val.min()), 3), round(float(self.friction_val.max()), 3)],
            "torso_mass_max": round(float(self.torso_payload_mass.max()), 3),
            "arm_mass_max": round(float(self.arm_payload_mass.max()), 3),
            "leg_mass_max": round(float(self.leg_payload_mass.max()), 3),
        }


class Q1RealStyleDRHandler:
    """Pure-GPU, static-shape, branchless 200 Hz Real-Style actuator & sensor randomization handler.

    All per-substep operations use fixed tensor shapes with ``torch.where`` / ``torch.gather``
    and zero Python control-flow on GPU values so CUDA Graphs and high-throughput vectorization
    remain 100% intact.
    """

    RING_LEN: int = 3  # supports delays 0, 1, 2 substeps (0 / 5 / 10 ms @ 200 Hz)

    def __init__(
        self,
        *,
        num_envs: int,
        physics_dt: float,
        default_joint_pos: torch.Tensor,
        effort_limits: torch.Tensor,
        lfoot_bid: int,
        rfoot_bid: int,
        cfg: Q1RealStyleDRCfg,
        device: str = "cuda:0",
    ) -> None:
        self.num_envs = int(num_envs)
        self.physics_dt = float(physics_dt)
        self.cfg = cfg
        self.device = device
        self.lfoot_bid = int(lfoot_bid)
        self.rfoot_bid = int(rfoot_bid)
        self.default_joint_pos = default_joint_pos.to(device=device, dtype=torch.float32)
        self.effort_limits = effort_limits.to(device=device, dtype=torch.float32).unsqueeze(0)

        # Static nominal & prior bound tensors (1, 22)
        self._kp_nom = torch.tensor(Q1_NOMINAL_KP_CANON, dtype=torch.float32, device=device).unsqueeze(0)
        self._kd_nom = torch.tensor(Q1_NOMINAL_KD_CANON, dtype=torch.float32, device=device).unsqueeze(0)
        self._kp_lo = torch.tensor(cfg.kp_scale_low, dtype=torch.float32, device=device).unsqueeze(0)
        self._kp_hi = torch.tensor(cfg.kp_scale_high, dtype=torch.float32, device=device).unsqueeze(0)
        self._kd_lo = torch.tensor(cfg.kd_scale_low, dtype=torch.float32, device=device).unsqueeze(0)
        self._kd_hi = torch.tensor(cfg.kd_scale_high, dtype=torch.float32, device=device).unsqueeze(0)
        self._bias_abs = torch.tensor(cfg.torque_bias_abs_nm, dtype=torch.float32, device=device).unsqueeze(0)
        self._tc_lo = torch.tensor(cfg.coulomb_fric_low_nm, dtype=torch.float32, device=device).unsqueeze(0)
        self._tc_hi = torch.tensor(cfg.coulomb_fric_high_nm, dtype=torch.float32, device=device).unsqueeze(0)
        self._bv_lo = torch.tensor(cfg.viscous_fric_low, dtype=torch.float32, device=device).unsqueeze(0)
        self._bv_hi = torch.tensor(cfg.viscous_fric_high, dtype=torch.float32, device=device).unsqueeze(0)

        p0, p1, p2 = cfg.action_delay_probs
        p_sum = max(float(p0 + p1 + p2), 1e-8)
        self._delay_c0 = float(p0) / p_sum
        self._delay_c1 = float(p0 + p1) / p_sum

        self._imp_gain = torch.tensor(cfg.impact_ring_gain, dtype=torch.float32, device=device).unsqueeze(0)
        self._wh_gain = torch.tensor(cfg.impact_ring_white_gain, dtype=torch.float32, device=device).unsqueeze(0)
        self._acc_noise_std = torch.tensor(cfg.acc_base_noise_std, dtype=torch.float32, device=device).unsqueeze(0)
        self._ahrs_rho = float(cfg.ahrs_tilt_ar_rho)
        self._ahrs_innov_std = float(cfg.ahrs_tilt_noise_std_rad) * math.sqrt(max(1.0 - self._ahrs_rho ** 2, 1e-6))
        self._g_world = torch.tensor([[0.0, 0.0, -1.0]], dtype=torch.float32, device=device).expand(self.num_envs, 3)
        self._zeros_n = torch.zeros(self.num_envs, dtype=torch.float32, device=device)

        N = self.num_envs
        # Per-episode randomized hardware parameters (never exposed to Actor/Encoder/WM)
        self.delay_substeps = torch.ones(N, dtype=torch.long, device=device)
        self.tau_lag_s = torch.full((N, 1), 0.008, dtype=torch.float32, device=device)
        self.tau_alpha = torch.full((N, 1), 1.0 - math.exp(-self.physics_dt / 0.008), dtype=torch.float32, device=device)
        self.kp_scale = torch.ones((N, 22), dtype=torch.float32, device=device)
        self.kd_scale = torch.ones((N, 22), dtype=torch.float32, device=device)
        self.kp_eff = self._kp_nom.expand(N, 22).clone()
        self.kd_eff = self._kd_nom.expand(N, 22).clone()
        self.tau_bias = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.tau_c = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.b_v = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.ring_wn = torch.full((N, 1), 2.0 * math.pi * 26.0, dtype=torch.float32, device=device)
        self.ring_zeta = torch.full((N, 1), 0.18, dtype=torch.float32, device=device)
        self.q_bias = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.gyro_bias = torch.zeros((N, 3), dtype=torch.float32, device=device)
        self.acc_bias = torch.zeros((N, 3), dtype=torch.float32, device=device)

        # Static 200 Hz dynamical buffers
        self._ring_head: int = 0
        self.q_tgt_ring = self.default_joint_pos.view(1, 1, 22).expand(N, self.RING_LEN, 22).clone()
        self.tau_act = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.prev_fz = torch.zeros(N, dtype=torch.float32, device=device)
        self.just_reset = torch.ones(N, dtype=torch.bool, device=device)
        self.ring_x = torch.zeros((N, 3), dtype=torch.float32, device=device)
        self.ring_v = torch.zeros((N, 3), dtype=torch.float32, device=device)
        self.ahrs_err = torch.zeros((N, 2), dtype=torch.float32, device=device)

        # Measured 50 Hz sensor frame caches (cur vs prev for 1% stale-observation hold)
        self.cur_g_b = self._g_world.clone()
        self.cur_w_b = torch.zeros((N, 3), dtype=torch.float32, device=device)
        self.cur_q = self.default_joint_pos.unsqueeze(0).expand(N, 22).clone()
        self.cur_dq = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.cur_a_b = torch.tensor([[0.0, 0.0, 9.81]], dtype=torch.float32, device=device).expand(N, 3).clone()
        self.cur_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=device).expand(N, 4).clone()

        self.prev_g_b = self.cur_g_b.clone()
        self.prev_w_b = self.cur_w_b.clone()
        self.prev_q = self.cur_q.clone()
        self.prev_dq = self.cur_dq.clone()

        self.last_4sub_acc_mean = self.cur_a_b.clone()
        self.last_4sub_tau_mean = torch.zeros((N, 22), dtype=torch.float32, device=device)
        self.stale_mask = torch.zeros(N, dtype=torch.bool, device=device)

    def reset_envs(
        self,
        env_ids: torch.Tensor,
        *,
        q_true: torch.Tensor,
        dq_true: torch.Tensor,
        w_true: torch.Tensor,
        a_true: torch.Tensor,
        quat_true: torch.Tensor,
    ) -> None:
        """Reset dynamical states & resample per-episode Real-Style DR params for ``env_ids``."""
        n = int(env_ids.numel())
        if n == 0:
            return
        dev = self.device
        cfg = self.cfg

        # 1. Sample discrete action delay {0, 1, 2} with probs [0.2, 0.6, 0.2]
        u_d = torch.rand(n, device=dev)
        d_sub = torch.where(
            u_d < self._delay_c0,
            torch.zeros(n, dtype=torch.long, device=dev),
            torch.where(
                u_d < self._delay_c1,
                torch.ones(n, dtype=torch.long, device=dev),
                torch.full((n,), 2, dtype=torch.long, device=dev),
            ),
        )
        self.delay_substeps[env_ids] = d_sub

        # 2. Sample 1st-order torque lag tau_lag in [4, 12] ms
        lo_ms, hi_ms = cfg.torque_lag_tau_ms_range
        tau_s = torch.empty((n, 1), dtype=torch.float32, device=dev).uniform_(lo_ms * 1e-3, hi_ms * 1e-3)
        self.tau_lag_s[env_ids] = tau_s
        self.tau_alpha[env_ids] = 1.0 - torch.exp(-self.physics_dt / tau_s.clamp(min=1e-5))

        # 3. Independent per-joint sampling from strictly L/R-symmetric priors
        u_kp = torch.rand((n, 22), device=dev)
        u_kd = torch.rand((n, 22), device=dev)
        u_tc = torch.rand((n, 22), device=dev)
        u_bv = torch.rand((n, 22), device=dev)
        u_tb = torch.empty((n, 22), device=dev).uniform_(-1.0, 1.0)

        kp_s = self._kp_lo + u_kp * (self._kp_hi - self._kp_lo)
        kd_s = self._kd_lo + u_kd * (self._kd_hi - self._kd_lo)
        self.kp_scale[env_ids] = kp_s
        self.kd_scale[env_ids] = kd_s
        self.kp_eff[env_ids] = self._kp_nom * kp_s
        self.kd_eff[env_ids] = self._kd_nom * kd_s
        self.tau_bias[env_ids] = u_tb * self._bias_abs
        self.tau_c[env_ids] = self._tc_lo + u_tc * (self._tc_hi - self._tc_lo)
        self.b_v[env_ids] = self._bv_lo + u_bv * (self._bv_hi - self._bv_lo)

        # 4. Per-episode chassis ringing resonance & sensor biases
        f_lo, f_hi = cfg.impact_ring_freq_hz_range
        z_lo, z_hi = cfg.impact_ring_zeta_range
        freq = torch.empty((n, 1), dtype=torch.float32, device=dev).uniform_(f_lo, f_hi)
        self.ring_wn[env_ids] = 2.0 * math.pi * freq
        self.ring_zeta[env_ids] = torch.empty((n, 1), dtype=torch.float32, device=dev).uniform_(z_lo, z_hi)
        self.q_bias[env_ids] = torch.randn((n, 22), device=dev) * float(cfg.q_ep_bias_std_rad)
        self.gyro_bias[env_ids] = torch.randn((n, 3), device=dev) * float(cfg.gyro_ep_bias_std_rads)
        self.acc_bias[env_ids] = torch.randn((n, 3), device=dev) * float(cfg.acc_ep_bias_std)

        # Reset dynamical states (ring filled with default_joint_pos -> last_action = 0)
        self.q_tgt_ring[env_ids] = self.default_joint_pos.view(1, 1, 22)
        self.tau_act[env_ids] = 0.0
        self.prev_fz[env_ids] = 0.0
        self.just_reset[env_ids] = True
        self.ring_x[env_ids] = 0.0
        self.ring_v[env_ids] = 0.0
        self.ahrs_err[env_ids] = 0.0
        self.stale_mask[env_ids] = False

        # Initialize reset sensor frames (clean AHRS=0, vib=0 + episode bias + white noise)
        q_m = q_true + self.q_bias[env_ids] + torch.randn_like(q_true) * float(cfg.q_noise_std_rad)
        dq_m = dq_true + torch.randn_like(dq_true) * float(cfg.dq_noise_std_rads)
        w_m = w_true + self.gyro_bias[env_ids] + torch.randn_like(w_true) * float(cfg.gyro_noise_std_rads)
        a_m = a_true + self.acc_bias[env_ids] + torch.randn_like(a_true) * self._acc_noise_std
        g_b = quat_apply_inverse(quat_true, self._g_world[:n])

        self.cur_q[env_ids] = q_m
        self.cur_dq[env_ids] = dq_m
        self.cur_w_b[env_ids] = w_m
        self.cur_a_b[env_ids] = a_m
        self.cur_quat[env_ids] = quat_true
        self.cur_g_b[env_ids] = g_b

        self.prev_q[env_ids] = q_m
        self.prev_dq[env_ids] = dq_m
        self.prev_w_b[env_ids] = w_m
        self.prev_g_b[env_ids] = g_b
        self.last_4sub_acc_mean[env_ids] = a_m
        self.last_4sub_tau_mean[env_ids] = 0.0

    def snapshot_prev_frame(self) -> None:
        """Snapshot current 50 Hz sensor frame before stepping (for 1% stale-observation hold)."""
        self.prev_g_b.copy_(self.cur_g_b)
        self.prev_w_b.copy_(self.cur_w_b)
        self.prev_q.copy_(self.cur_q)
        self.prev_dq.copy_(self.cur_dq)

    def substep_actuate(
        self,
        q_target: torch.Tensor,
        q_now: torch.Tensor,
        dq_now: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one 200 Hz substep motor torque ``tau_act`` and gearbox friction ``tau_fric``.

        Uses fixed-length circular ring buffer + ``torch.gather`` (zero Python branching).
        """
        N = self.num_envs
        head = self._ring_head
        self.q_tgt_ring[:, head, :] = q_target
        read_slot = (head - self.delay_substeps) % self.RING_LEN
        read_idx = read_slot.view(N, 1, 1).expand(N, 1, 22)
        q_tgt_eff = torch.gather(self.q_tgt_ring, dim=1, index=read_idx).squeeze(1)
        self._ring_head = (head + 1) % self.RING_LEN

        # PD target torque with per-joint kp/kd scale & static bias, clamped to motor limits
        tau_cmd = torch.clamp(
            self.kp_eff * (q_tgt_eff - q_now) - self.kd_eff * dq_now + self.tau_bias,
            -self.effort_limits,
            self.effort_limits,
        )
        # First-order actuator torque lag (exponential smoothing at 200 Hz) + clamp
        self.tau_act = torch.clamp(
            (1.0 - self.tau_alpha) * self.tau_act + self.tau_alpha * tau_cmd,
            -self.effort_limits,
            self.effort_limits,
        )
        # Smooth Coulomb + viscous gearbox friction opposing joint velocity
        tau_fric = self.tau_c * torch.tanh(dq_now / float(self.cfg.coulomb_vel_scale)) + self.b_v * dq_now
        return self.tau_act, tau_fric

    def substep_sense(
        self,
        *,
        q_true: torch.Tensor,
        dq_true: torch.Tensor,
        w_true: torch.Tensor,
        a_true: torch.Tensor,
        quat_true: torch.Tensor,
        cfrc_ext: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute one 200 Hz measured sensor frame (impact ringing IMU + AHRS AR(1) + biases + noise)."""
        cfg = self.cfg
        dt = self.physics_dt

        # 1. Foot normal contact force jump |ΔF_z| driving 2nd-order chassis ringing
        fz = (cfrc_ext[:, self.lfoot_bid, 5].abs() + cfrc_ext[:, self.rfoot_bid, 5].abs()).clamp(max=800.0)
        dfz = torch.where(self.just_reset, self._zeros_n, (fz - self.prev_fz).abs()).clamp(max=600.0)
        self.prev_fz.copy_(fz)
        self.just_reset.fill_(False)

        impulse = torch.randn_like(self.ring_x) * (self._imp_gain * dfz.unsqueeze(-1))
        acc_osc = -2.0 * self.ring_zeta * self.ring_wn * self.ring_v - (self.ring_wn * self.ring_wn) * self.ring_x
        self.ring_v = (self.ring_v + acc_osc * dt + impulse * self.ring_wn).clamp(-400.0, 400.0)
        self.ring_x = (self.ring_x + self.ring_v * dt).clamp(-15.0, 15.0)
        tremor = torch.randn_like(self.ring_x) * (self._wh_gain * fz.unsqueeze(-1))
        a_vib = (self.ring_x + tremor).clamp(-float(cfg.impact_ring_clip), float(cfg.impact_ring_clip))

        # 2. AHRS dynamic tilt error (AR(1) on roll/pitch)
        self.ahrs_err = self._ahrs_rho * self.ahrs_err + self._ahrs_innov_std * torch.randn_like(self.ahrs_err)
        q_err = quat_from_euler_xyz(self.ahrs_err[:, 0], self.ahrs_err[:, 1], self._zeros_n)
        quat_m = quat_mul(quat_true, q_err)
        quat_m = quat_m / quat_m.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        quat_m = torch.where((quat_m * quat_true).sum(dim=-1, keepdim=True) < 0.0, -quat_m, quat_m)
        g_b_m = quat_apply_inverse(quat_m, self._g_world)

        # 3. Sensor white noise + per-episode biases
        q_m = q_true + self.q_bias + torch.randn_like(q_true) * float(cfg.q_noise_std_rad)
        dq_m = dq_true + torch.randn_like(dq_true) * float(cfg.dq_noise_std_rads)
        w_m = w_true + self.gyro_bias + torch.randn_like(w_true) * float(cfg.gyro_noise_std_rads)
        a_m = a_true + self.acc_bias + torch.randn_like(a_true) * self._acc_noise_std + a_vib
        tau_m = self.tau_act + torch.randn_like(self.tau_act) * float(cfg.effort_readout_noise_std_nm)
        return q_m, dq_m, w_m, a_m, quat_m, g_b_m, tau_m

    def finalize_step(
        self,
        *,
        q_m: torch.Tensor,
        dq_m: torch.Tensor,
        w_m: torch.Tensor,
        a_m: torch.Tensor,
        quat_m: torch.Tensor,
        g_b_m: torch.Tensor,
        acc_4sub_mean: torch.Tensor,
        tau_4sub_mean: torch.Tensor,
    ) -> None:
        """Commit end-of-step 50 Hz sensor caches and draw 1% stale-observation mask."""
        self.cur_q.copy_(q_m)
        self.cur_dq.copy_(dq_m)
        self.cur_w_b.copy_(w_m)
        self.cur_a_b.copy_(a_m)
        self.cur_quat.copy_(quat_m)
        self.cur_g_b.copy_(g_b_m)
        self.last_4sub_acc_mean.copy_(acc_4sub_mean)
        self.last_4sub_tau_mean.copy_(tau_4sub_mean)
        self.stale_mask.copy_(torch.rand(self.num_envs, device=self.device) < float(self.cfg.stale_obs_prob))

    def get_actor_proprio(self, last_action: torch.Tensor) -> torch.Tensor:
        """Build 72D Actor proprio using branchless ``torch.where`` for 1% stale frame hold."""
        m = self.stale_mask.unsqueeze(-1)
        g_b = torch.where(m, self.prev_g_b, self.cur_g_b)
        w_b = torch.where(m, self.prev_w_b, self.cur_w_b)
        q = torch.where(m, self.prev_q, self.cur_q)
        dq = torch.where(m, self.prev_dq, self.cur_dq)
        return torch.cat([g_b, w_b, q - self.default_joint_pos.unsqueeze(0), dq, last_action], dim=-1)

    def summary_dict(self) -> dict[str, object]:
        """Offline diagnostic summary of sampled Real-Style DR distributions."""
        d0 = float((self.delay_substeps == 0).float().mean().item())
        d1 = float((self.delay_substeps == 1).float().mean().item())
        d2 = float((self.delay_substeps == 2).float().mean().item())
        return {
            "delay_frac_0_1_2": [round(d0, 4), round(d1, 4), round(d2, 4)],
            "tau_lag_ms_min_max": [
                round(float(self.tau_lag_s.min().item() * 1e3), 2),
                round(float(self.tau_lag_s.max().item() * 1e3), 2),
            ],
            "knee_kp_L_mean_std": [
                round(float(self.kp_scale[:, 3].mean().item()), 4),
                round(float(self.kp_scale[:, 3].std().item()), 4),
            ],
            "knee_kp_R_mean_std": [
                round(float(self.kp_scale[:, 9].mean().item()), 4),
                round(float(self.kp_scale[:, 9].std().item()), 4),
            ],
            "knee_kp_abs_LR_diff_mean": round(float((self.kp_scale[:, 3] - self.kp_scale[:, 9]).abs().mean().item()), 4),
            "knee_tau_c_L_R_mean": [
                round(float(self.tau_c[:, 3].mean().item()), 4),
                round(float(self.tau_c[:, 9].mean().item()), 4),
            ],
            "waist_yaw_kp_min_max": [
                round(float(self.kp_scale[:, 13].min().item()), 4),
                round(float(self.kp_scale[:, 13].max().item()), 4),
            ],
            "ring_freq_hz_min_max": [
                round(float(self.ring_wn.min().item() / (2.0 * math.pi)), 2),
                round(float(self.ring_wn.max().item() / (2.0 * math.pi)), 2),
            ],
            "ring_zeta_min_max": [
                round(float(self.ring_zeta.min().item()), 3),
                round(float(self.ring_zeta.max().item()), 3),
            ],
        }
