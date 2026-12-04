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

import re
from dataclasses import dataclass

import mujoco_warp as mjw
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_matrix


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

        # 1. Foot friction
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
