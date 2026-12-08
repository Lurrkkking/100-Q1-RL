"""Exact XZ-plane Left/Right Mirror Symmetry operators for 22-DoF Q1.

Single source of truth reusing `Q1_MIRROR_DOF_PERM` and `Q1_MIRROR_DOF_SIGN` from
`q1_supermimic.amp.amp_dataset` (verified against MuJoCo FK across tilted hip/shoulder frames).

Coordinate convention (pelvis/body & heading frames):
  - X: forward (+), Y: left (+), Z: up (+)
  - XZ-plane reflection maps:
      * Polar 3D vectors (position, linear velocity, projected gravity, IMU specific force):
          (x, y, z) -> (x, -y, z)
      * Axial 3D vectors (angular velocity):
          (wx, wy, wz) -> (-wx, +wy, -wz)
      * Velocity command [vx, vy, wz] -> [vx, -vy, -wz]
      * 22-DoF joints (q, q_rel, dq, action, prev_action, motor_torque):
          swap left <-> right limbs; keep pitch/knee/elbow (+1), negate roll/yaw/waist (-1).
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

from q1_supermimic.amp.amp_dataset import (
    Q1_MIRROR_DOF_PERM,
    Q1_MIRROR_DOF_SIGN,
    mirror_q1_amp_features,
    mirror_q1_full_state,
)

_PERM_CACHE: dict[torch.device, torch.Tensor] = {}
_SIGN_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_VEC_POLAR_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_VEC_AXIAL_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_CMD_SIGN_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_OBS72_PERM_CACHE: dict[torch.device, torch.Tensor] = {}
_OBS72_SIGN_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_ENC97_PERM_CACHE: dict[torch.device, torch.Tensor] = {}
_ENC97_SIGN_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _dof_perm_sign(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    perm = _PERM_CACHE.get(device)
    if perm is None:
        perm = torch.tensor(Q1_MIRROR_DOF_PERM, device=device, dtype=torch.long)
        _PERM_CACHE[device] = perm
    key = (device, dtype)
    sign = _SIGN_CACHE.get(key)
    if sign is None:
        sign = torch.tensor(Q1_MIRROR_DOF_SIGN, device=device, dtype=dtype)
        _SIGN_CACHE[key] = sign
    return perm, sign


def _obs72_perm_sign(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Single fused gather+multiply map for 72D actor_obs: [g_b(3), w_b(3), q_rel(22), dq(22), prev_act(22)]."""
    perm = _OBS72_PERM_CACHE.get(device)
    if perm is None:
        idx = (
            [0, 1, 2, 3, 4, 5]
            + [6 + p for p in Q1_MIRROR_DOF_PERM]
            + [28 + p for p in Q1_MIRROR_DOF_PERM]
            + [50 + p for p in Q1_MIRROR_DOF_PERM]
        )
        perm = torch.tensor(idx, device=device, dtype=torch.long)
        _OBS72_PERM_CACHE[device] = perm
    key = (device, dtype)
    sign = _OBS72_SIGN_CACHE.get(key)
    if sign is None:
        s = (
            [1.0, -1.0, 1.0]          # projected_gravity_b: (gx, -gy, gz)
            + [-1.0, 1.0, -1.0]       # ang_vel_b: (-wx, +wy, -wz)
            + list(Q1_MIRROR_DOF_SIGN)  # q_rel
            + list(Q1_MIRROR_DOF_SIGN)  # dq
            + list(Q1_MIRROR_DOF_SIGN)  # prev_action
        )
        sign = torch.tensor(s, device=device, dtype=dtype)
        _OBS72_SIGN_CACHE[key] = sign
    return perm, sign


def _enc97_perm_sign(device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Single fused gather+multiply map for 97D encoder frame: [actor_obs(72), motor_torque(22), imu_accel(3)]."""
    perm = _ENC97_PERM_CACHE.get(device)
    if perm is None:
        idx = (
            [0, 1, 2, 3, 4, 5]
            + [6 + p for p in Q1_MIRROR_DOF_PERM]
            + [28 + p for p in Q1_MIRROR_DOF_PERM]
            + [50 + p for p in Q1_MIRROR_DOF_PERM]
            + [72 + p for p in Q1_MIRROR_DOF_PERM]
            + [94, 95, 96]
        )
        perm = torch.tensor(idx, device=device, dtype=torch.long)
        _ENC97_PERM_CACHE[device] = perm
    key = (device, dtype)
    sign = _ENC97_SIGN_CACHE.get(key)
    if sign is None:
        s = (
            [1.0, -1.0, 1.0]            # g_b
            + [-1.0, 1.0, -1.0]         # w_b
            + list(Q1_MIRROR_DOF_SIGN)  # q_rel
            + list(Q1_MIRROR_DOF_SIGN)  # dq
            + list(Q1_MIRROR_DOF_SIGN)  # prev_action
            + list(Q1_MIRROR_DOF_SIGN)  # motor_torque
            + [1.0, -1.0, 1.0]          # imu_accel: (ax, -ay, az)
        )
        sign = torch.tensor(s, device=device, dtype=dtype)
        _ENC97_SIGN_CACHE[key] = sign
    return perm, sign


def mirror_q1_dof(x: torch.Tensor) -> torch.Tensor:
    """Mirror any 22-DoF joint vector ``(..., 22)`` (q, q_rel, dq, action, prev_action, torque)."""
    perm, sign = _dof_perm_sign(x.device, x.dtype)
    return x.index_select(-1, perm) * sign


def mirror_q1_command(cmd: torch.Tensor) -> torch.Tensor:
    """Mirror 3D velocity command ``(..., 3)``: ``[vx, vy, wz] -> [vx, -vy, -wz]``."""
    key = (cmd.device, cmd.dtype)
    sign = _CMD_SIGN_CACHE.get(key)
    if sign is None:
        sign = torch.tensor([1.0, -1.0, -1.0], device=cmd.device, dtype=cmd.dtype)
        _CMD_SIGN_CACHE[key] = sign
    return cmd * sign


def mirror_q1_actor_obs(obs72: torch.Tensor) -> torch.Tensor:
    """Mirror 72D deployable actor proprioception ``(..., 72)`` (works on single frame or history)."""
    perm, sign = _obs72_perm_sign(obs72.device, obs72.dtype)
    return obs72.index_select(-1, perm) * sign


def mirror_q1_enc_frame(enc97: torch.Tensor) -> torch.Tensor:
    """Mirror 97D encoder sensor frame ``(..., 97)`` (works on single frame or ``(B, L, 97)`` history)."""
    perm, sign = _enc97_perm_sign(enc97.device, enc97.dtype)
    return enc97.index_select(-1, perm) * sign


def mirror_q1_rep_state(rep54: torch.Tensor) -> torch.Tensor:
    """Mirror 54D GenCoord rep_state ``(..., 54)``: ``[z(1), g_b(3), v_b(3), w_b(3), qj(22), vj(22)]``."""
    perm, sign = _dof_perm_sign(rep54.device, rep54.dtype)
    key = (rep54.device, rep54.dtype)
    p_s = _VEC_POLAR_CACHE.get(key)
    if p_s is None:
        p_s = torch.tensor([1.0, -1.0, 1.0], device=rep54.device, dtype=rep54.dtype)
        _VEC_POLAR_CACHE[key] = p_s
    a_s = _VEC_AXIAL_CACHE.get(key)
    if a_s is None:
        a_s = torch.tensor([-1.0, 1.0, -1.0], device=rep54.device, dtype=rep54.dtype)
        _VEC_AXIAL_CACHE[key] = a_s
    return torch.cat(
        [
            rep54[..., 0:1],
            rep54[..., 1:4] * p_s,
            rep54[..., 4:7] * p_s,
            rep54[..., 7:10] * a_s,
            rep54[..., 10:32].index_select(-1, perm) * sign,
            rep54[..., 32:54].index_select(-1, perm) * sign,
        ],
        dim=-1,
    )


def mirror_q1_actor_td(
    obs_td: TensorDict,
    mirror_context: torch.Tensor | None = None,
) -> TensorDict:
    """Build mirrored Actor input TensorDict from ``obs_td`` and optional mirrored Encoder context."""
    fields: dict[str, torch.Tensor] = {
        "history": mirror_q1_actor_obs(obs_td["history"]),
        "command": mirror_q1_command(obs_td["command"]),
    }
    if "context" in obs_td.keys():
        fields["context"] = mirror_context if mirror_context is not None else obs_td["context"]
    if "phase_clock" in obs_td.keys():
        # Legacy phase clock (unused in phase-free Fleet V3): shift phase by pi -> negate [sin, cos]
        fields["phase_clock"] = -obs_td["phase_clock"]
    return TensorDict(fields, batch_size=obs_td.batch_size, device=obs_td.device)


__all__ = [
    "Q1_MIRROR_DOF_PERM",
    "Q1_MIRROR_DOF_SIGN",
    "mirror_q1_dof",
    "mirror_q1_command",
    "mirror_q1_actor_obs",
    "mirror_q1_enc_frame",
    "mirror_q1_rep_state",
    "mirror_q1_full_state",
    "mirror_q1_amp_features",
    "mirror_q1_actor_td",
]
