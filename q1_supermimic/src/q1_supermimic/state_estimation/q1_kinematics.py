"""URDF-derived Q1 leg kinematics (pelvis-frame FK, point Jacobians, foot contact points).

Pure torch (batched, float64 by default) so it runs on CPU (ARM / x86) without MuJoCo.
Parsed directly from the SAME URDF used by the V3 simulator asset
(``q1_supermimic.assets.q1_asset.Q1_URDF_PATH``) and cross-checked against MuJoCo in
``env_runtime/scripts/state_est/test_kinematics.py``.

Frames:
  * All outputs are expressed in the PELVIS (root link / floating-base) frame, which is the
    frame of ``root_link_*`` in the simulator and of ``v_b`` / ``w_b`` in the 54D rep_state.
  * Joint ordering: canonical 22-DoF order (left leg 0..5, right leg 6..11, waist 12..13,
    arms 14..21) == ``Q1_CANONICAL_JOINT_NAMES``. Legs attach DIRECTLY to the pelvis, so waist
    joints do NOT enter leg kinematics (they only matter if the IMU were on the torso).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_Q1_URDF = Path(
    "/root/autodl-tmp/Humanoid-Goalkeeper-finetune/legged_gym/resources/robots/q1/q1_box_footcoll.urdf"
)

LEG_JOINTS = {
    "left": (
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    ),
    "right": (
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    ),
}
LEG_QIDX = {"left": slice(0, 6), "right": slice(6, 12)}
FOOT_LINK = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}


def _rpy_to_R(r: float, p: float, y: float) -> torch.Tensor:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = torch.tensor([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=torch.float64)
    Ry = torch.tensor([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=torch.float64)
    Rz = torch.tensor([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=torch.float64)
    return Rz @ Ry @ Rx


def axis_angle_R(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues rotation. axis (3,) unit, angle (...,) -> (..., 3, 3)."""
    dev = angle.device
    k = axis.to(device=dev, dtype=angle.dtype)
    K = torch.zeros(3, 3, device=dev, dtype=angle.dtype)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -k[2], k[1], k[2], -k[0], -k[1], k[0]
    s = torch.sin(angle)[..., None, None]
    c = torch.cos(angle)[..., None, None]
    eye = torch.eye(3, device=dev, dtype=angle.dtype)
    return eye + s * K + (1 - c) * (K @ K)


def skew(v: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) cross-product matrix."""
    z = torch.zeros_like(v[..., 0])
    return torch.stack(
        [
            torch.stack([z, -v[..., 2], v[..., 1]], -1),
            torch.stack([v[..., 2], z, -v[..., 0]], -1),
            torch.stack([-v[..., 1], v[..., 0], z], -1),
        ],
        -2,
    )


@dataclass
class _Joint:
    name: str
    origin_R: torch.Tensor  # (3,3)
    origin_p: torch.Tensor  # (3,)
    axis: torch.Tensor      # (3,)


@dataclass
class FootGeometry:
    sphere_centers: torch.Tensor  # (K,3) in ankle_roll_link frame
    sphere_radius: float

    @property
    def sole_center(self) -> torch.Tensor:
        """Sole reference point: centroid of the sphere bottoms (foot-flat contact reference)."""
        c = self.sphere_centers.mean(0).clone()
        c[2] -= self.sphere_radius
        return c


class Q1LegKinematics:
    """Floating-base-agnostic leg kinematics in the pelvis frame."""

    def __init__(self, urdf_path: Path | str = DEFAULT_Q1_URDF, dtype: torch.dtype = torch.float64):
        self.urdf_path = Path(urdf_path)
        self.dtype = dtype
        root = ET.parse(self.urdf_path).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        self.chains: dict[str, list[_Joint]] = {}
        for side, names in LEG_JOINTS.items():
            chain: list[_Joint] = []
            expected_parent = "pelvis"
            for n in names:
                j = joints[n]
                assert j.get("type") == "revolute", n
                parent = j.find("parent").get("link")
                assert parent == expected_parent, f"{n}: parent {parent} != {expected_parent}"
                o = j.find("origin")
                xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
                rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
                ax = torch.tensor([float(v) for v in j.find("axis").get("xyz").split()], dtype=torch.float64)
                ax = ax / ax.norm()
                chain.append(_Joint(n, _rpy_to_R(*rpy).to(dtype), torch.tensor(xyz, dtype=dtype), ax.to(dtype)))
                expected_parent = j.find("child").get("link")
            assert expected_parent == FOOT_LINK[side], expected_parent
            self.chains[side] = chain
        # Foot collision spheres (contact points) parsed from the same URDF.
        self.feet: dict[str, FootGeometry] = {}
        for link in root.findall("link"):
            for side, fl in FOOT_LINK.items():
                if link.get("name") != fl:
                    continue
                centers, radii = [], []
                for c in link.findall("collision"):
                    g = c.find("geometry")[0]
                    if g.tag != "sphere":
                        continue
                    o = c.find("origin")
                    centers.append([float(v) for v in o.get("xyz").split()])
                    radii.append(float(g.get("radius")))
                assert len(centers) == 4 and len(set(radii)) == 1, (fl, centers, radii)
                self.feet[side] = FootGeometry(torch.tensor(centers, dtype=dtype), radii[0])

    # ------------------------------------------------------------------
    def leg_fk(self, q_leg: torch.Tensor, side: str):
        """q_leg (..., 6) -> (R_foot (...,3,3), p_foot (...,3), joint_origins (...,6,3), joint_axes (...,6,3))."""
        dev = q_leg.device
        q_leg = q_leg.to(self.dtype)
        batch = q_leg.shape[:-1]
        R = torch.eye(3, device=dev, dtype=self.dtype).expand(*batch, 3, 3)
        p = torch.zeros(*batch, 3, device=dev, dtype=self.dtype)
        origins, axes = [], []
        for i, jt in enumerate(self.chains[side]):
            op = jt.origin_p.to(dev)
            oR = jt.origin_R.to(dev)
            ax = jt.axis.to(dev)
            p = p + (R @ op.unsqueeze(-1)).squeeze(-1)
            R = R @ oR
            origins.append(p)
            axes.append((R @ ax.unsqueeze(-1)).squeeze(-1))
            R = R @ axis_angle_R(ax, q_leg[..., i])
        return R, p, torch.stack(origins, -2), torch.stack(axes, -2)

    def foot_points(self, q: torch.Tensor, side: str, points_foot: torch.Tensor):
        """Positions and linear Jacobians of foot-fixed points.

        q: (..., 22) canonical joint positions; points_foot: (..., K, 3) or (K, 3) in foot frame.
        Returns p (..., K, 3) in pelvis frame, J (..., K, 3, 6) w.r.t. that leg's 6 joint rates,
        R_foot (..., 3, 3), J_ang (..., 3, 6).
        """
        R_f, p_f, o, a = self.leg_fk(q[..., LEG_QIDX[side]], side)
        pts = points_foot.to(device=q.device, dtype=self.dtype)
        P = p_f.unsqueeze(-2) + (R_f.unsqueeze(-3) @ pts.unsqueeze(-1)).squeeze(-1)  # (...,K,3)
        # J[..., k, :, i] = a_i x (P_k - o_i)
        diff = P.unsqueeze(-2) - o.unsqueeze(-3)                     # (...,K,6,3)
        J = torch.cross(a.unsqueeze(-3).expand_as(diff), diff, dim=-1)  # (...,K,6,3)
        return P, J.transpose(-1, -2), R_f, a.transpose(-1, -2)

    def sphere_bottom_points_foot(self, side: str, g_foot: torch.Tensor | None = None) -> torch.Tensor:
        """Lowest point of each contact sphere in foot frame. If ``g_foot`` (..., 3) (unit gravity
        direction in foot frame) is given, the bottom follows gravity; else foot -Z."""
        fg = self.feet[side]
        c = fg.sphere_centers
        if g_foot is None:
            return c - torch.tensor([0.0, 0.0, fg.sphere_radius], device=c.device, dtype=self.dtype)
        return c.to(device=g_foot.device, dtype=g_foot.dtype) + fg.sphere_radius * g_foot.unsqueeze(-2)

    @property
    def sphere_radius(self) -> float:
        return self.feet["left"].sphere_radius
