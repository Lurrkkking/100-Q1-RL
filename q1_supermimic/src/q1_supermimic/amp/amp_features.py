"""Differentiable 78-D Q1 AMP feature extractor shared by real sim and WM imagination.

Exact 78-D schema matching ``convert_q1_gmr_pkl_to_amp.py`` and Q1 AMP reference ``.pt`` files:
  [0:1]   root_height (1)
  [1:4]   projected_gravity_body (3)
  [4:7]   root_lin_vel_heading (3)
  [7:10]  root_ang_vel_heading (3)
  [10:32] dof_pos - default_dof_pos (22)
  [32:54] dof_vel (22)
  [54:60] left/right foot pos relative to root in heading frame (6)
  [60:66] left/right foot lin vel in heading frame (6)
  [66:72] left/right elbow pos relative to root in heading frame (6)
  [72:78] left/right elbow lin vel in heading frame (6)
"""
from __future__ import annotations

import torch
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state

from q1_supermimic.continual.pure_fk_math import (
    PureForwardKinematics as ForwardKinematics,
    quat_apply,
    quat_apply_inverse,
    yaw_quat,
)

from q1_supermimic.env.task_reward import compute_q1_fk_bodies

Q1_AMP_FEATURE_DIM = 78
Q1_AMP_TRANSITION_DIM = 156


def extract_q1_amp_features(
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    fk: ForwardKinematics,
    default_joint_pos: torch.Tensor,
    body_kinematics: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Differentiably extract 78-D Q1 AMP frame features ``(..., 78)``.

    Can be called on both real-env states (via ``extract_q1_amp_features_from_full_state``)
    and imagined WM states ``(aux_state, rep_state)`` with bitwise-identical semantics.
    """
    z_col, g_b, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]

    if body_kinematics is None:
        body_pos_w, _, body_lin_vel_w, _ = compute_q1_fk_bodies(aux_state, rep_state, fk)
    else:
        body_pos_w, _, body_lin_vel_w, _ = body_kinematics

    # Heading quaternion (pure yaw of root_quat)
    heading_q = yaw_quat(root_quat)
    v_world = quat_apply(root_quat, v_b)
    w_world = quat_apply(root_quat, w_b)
    v_heading = quat_apply_inverse(heading_q, v_world)
    w_heading = quat_apply_inverse(heading_q, w_world)

    # FK bodies are ordered: (left_foot, right_foot, left_elbow, right_elbow)
    h_exp = heading_q.unsqueeze(-2).expand(*aux_state.shape[:-1], 4, 4)
    rel_pos_h = quat_apply_inverse(h_exp, body_pos_w - root_pos.unsqueeze(-2))
    vel_h = quat_apply_inverse(h_exp, body_lin_vel_w)

    foot_pos_h = rel_pos_h[..., 0:2, :].flatten(-2, -1)   # (..., 6)
    foot_vel_h = vel_h[..., 0:2, :].flatten(-2, -1)       # (..., 6)
    elbow_pos_h = rel_pos_h[..., 2:4, :].flatten(-2, -1)  # (..., 6)
    elbow_vel_h = vel_h[..., 2:4, :].flatten(-2, -1)      # (..., 6)

    return torch.cat(
        [
            z_col,
            g_b,
            v_heading,
            w_heading,
            qj - default_joint_pos,
            vj,
            foot_pos_h,
            foot_vel_h,
            elbow_pos_h,
            elbow_vel_h,
        ],
        dim=-1,
    )


def extract_q1_amp_features_from_full_state(
    full_state: torch.Tensor,
    fk: ForwardKinematics,
    default_joint_pos: torch.Tensor,
) -> torch.Tensor:
    """Convenience wrapper extracting 78-D AMP features from GenCoord full_state ``(..., 57)``."""
    aux = full_state[..., :7]
    rep = compute_gencoord_state(full_state)
    return extract_q1_amp_features(aux, rep, fk, default_joint_pos)
