"""Single-source differentiable Q1 velocity tracking reward & termination.

Shared 1:1 between the real mjlab environment and TaskWorldModelEnv so both use
identical coordinate frames, time indexing (scoring post-step state against
pre-step command and action/last_action), and single dt scaling.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.forward_kinematics import ForwardKinematics
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, yaw_quat
from supermimic.utils.gencoord_helpers import decompose_rep_state

from q1_supermimic.assets.q1_asset import Q1_FOOT_SOLE_Z_OFFSET

# Exact Q1 left-to-right foot lateral spacing d0 [m] when all 22 joints are at 0.0 rad
# (verified identically via both URDF Q1LegKinematics and MuJoCo MjSpec FK:
# left_ankle_roll_link y = +0.09055675 m, right_ankle_roll_link y = -0.09055657 m).
Q1_ZERO_JOINT_FOOT_WIDTH_M: float = 0.18111332400988206


# Per-joint posture regularization multipliers in canonical 22-DoF order:
# Light on sagittal leg swing joints (hip_pitch, knee, ankle_pitch), stronger on
# hip_roll/yaw, ankle_roll, waist, and arms to maintain natural human-like posture.
Q1_POSTURE_WEIGHTS: tuple[float, ...] = (
    0.15, 1.50, 1.50, 0.15, 0.25, 1.20,  # left leg
    0.15, 1.50, 1.50, 0.15, 0.25, 1.20,  # right leg
    2.00, 1.50,                          # waist_roll, waist_yaw
    1.00, 1.50, 1.50, 1.00,              # left arm
    1.00, 1.50, 1.50, 1.00,              # right arm
)


@dataclass(frozen=True)
class Q1TaskRewardCfg:
    """Calibrated reward and termination config for 0.8 m tall 22-DoF Q1."""

    # Positive velocity-tracking rewards (per-second rates, scaled by dt)
    # Combined with L2 velocity error penalties below so standing still on a moving
    # command yields near-zero reward (eliminating the standing local minimum for BPTT).
    w_track_lin_vel: float = 4.0
    sigma_lin_vel: float = 0.50       # coarse kernel (50%)
    sigma_lin_vel_fine: float = 0.25  # fine kernel   (50%)
    w_lin_vel_l2: float = -3.5        # direct quadratic error penalty -> strong gradient at v=0
    w_lin_vel_y_l2: float = -2.0      # extra lateral velocity L2 penalty (tight straight-line tracking)
    w_track_ang_vel: float = 2.5
    sigma_ang_vel: float = 0.50
    sigma_ang_vel_fine: float = 0.15
    w_ang_vel_l2: float = -2.0
    w_upright: float = 0.0            # replaced by orientation penalty w_ori_xy (no free rest bonus)
    sigma_upright: float = 0.28
    w_ori_xy: float = -3.0            # -3.0 * ||g_xy||^2 (0 at upright, strong restoring grad)
    w_alive: float = 0.15

    # Phase-free locomotion: rely on velocity tracking + mirrored LSGAN-AMP + physical
    # anti-hopping constraints (no gait clock and no unpaced swing-speed hack).
    use_gait_phase_reward: bool = False
    gait_freq: float = 1.25           # legacy only when use_gait_phase_reward=True
    w_foot_swing_clearance: float = 0.0
    target_swing_height: float = 0.050  # 5.0 cm clearance scale
    swing_height_sigma: float = 0.040
    w_stand_feet_planted: float = 1.0

    # Smooth differentiable penalties (anti-hopping & hardware-friendly smoothness,
    # calibrated with reference to Q1 clear_cmd_stage1 physical scales).
    w_base_height: float = -5.0
    target_base_height: float = 0.41
    w_lin_vel_z: float = -4.5         # strong anti-bounce vertical velocity penalty
    w_double_flight: float = -40.0    # smooth penalty whenever BOTH feet leave ground (>1.2 cm)
    w_ang_vel_xy: float = -0.25
    w_action_rate: float = -0.35      # strong smoothness penalty (prevents choppy hopping)
    w_joint_limits: float = -5.0
    w_joint_posture: float = -0.15
    w_joint_vel: float = -2.0e-4
    w_feet_min_distance: float = -15.0
    min_feet_xy_dist: float = 0.14
    min_feet_lat_dist: float = 0.12
    # Independent one-sided Foot Width penalty (penalizes signed lateral spacing lat_sep < d0 ONLY;
    # zero penalty & zero gradient when lat_sep >= d0, never enforces fixed width or ever-wider stance).
    enable_foot_width_reward: bool = False
    foot_width_d0: float = Q1_ZERO_JOINT_FOOT_WIDTH_M
    w_foot_width: float = -8.0
    w_feet_ori: float = -1.0          # keep feet flat (penalize tiptoe/rolled ankles)
    w_feet_heading: float = -0.3      # keep toes aligned with torso heading
    w_feet_slip_soft: float = -0.5
    w_torso_vel_align: float = -3.0   # align torso +X with velocity (forward=+v, backward=-v; lateral ungated)
    w_torso_ori_xy: float = -4.0      # keep upper torso upright (pelvis + waist_roll)
    w_torso_ang_vel_xy: float = -0.5  # penalize upper torso roll/pitch sway velocity
    w_foot_impact: float = -2.0       # penalize heavy foot touchdown impact velocity near ground

    # Termination thresholds (shared by real hard termination and WM soft termination)
    min_base_height: float = 0.25
    max_gravity_z: float = -0.50  # projected_gravity_b[:, 2] > -0.5 -> tilt > 60 deg
    term_height_scale: float = 0.05
    term_ori_scale: float = 0.15
    term_softness: float = 0.25

    def max_positive_rate(self) -> float:
        """Analytic upper bound on positive task reward per second (before dt)."""
        # Swing clearance and stand_feet_planted are complementary via is_moving in [0, 1]
        gait_max = max(self.w_foot_swing_clearance, self.w_stand_feet_planted)
        return self.w_track_lin_vel + self.w_track_ang_vel + self.w_upright + self.w_alive + gait_max

    def max_step_reward(self, dt: float) -> float:
        return dt * self.max_positive_rate()


def compute_q1_hard_termination(
    rep_state: torch.Tensor,
    cfg: Q1TaskRewardCfg,
) -> torch.Tensor:
    """Boolean hard termination ``(B,)`` matching Q1 height & tilt limits."""
    z, g_b, _, _, _, _ = decompose_rep_state(rep_state)
    too_low = z.squeeze(-1) < cfg.min_base_height
    too_tilted = g_b[..., 2] > cfg.max_gravity_z
    return too_low | too_tilted


def compute_q1_soft_termination(
    rep_state: torch.Tensor,
    cfg: Q1TaskRewardCfg,
) -> torch.Tensor:
    """Differentiable soft termination probability ``(B,)`` in (0, 1) aligned with hard rules."""
    z, g_b, _, _, _, _ = decompose_rep_state(rep_state)
    err_z = (cfg.min_base_height - z.squeeze(-1)) / cfg.term_height_scale
    err_ori = (g_b[..., 2] - cfg.max_gravity_z) / cfg.term_ori_scale
    err = torch.maximum(err_z, err_ori)
    return torch.sigmoid(err / cfg.term_softness)


def compute_q1_fk_bodies(
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    fk: ForwardKinematics,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable world-frame (pos, quat, lin_vel, ang_vel) for tracked Q1 bodies."""
    _, _, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    root_pos = aux_state[..., :3]
    root_quat = aux_state[..., 3:7]
    return fk(
        root_pos,
        root_quat,
        qj,
        quat_apply(root_quat, v_b),
        quat_apply(root_quat, w_b),
        vj,
    )


def compute_phase_clock(gait_phase: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
    """Compute deployable 2-D gait phase clock ``[is_moving*sin(2*pi*phi), is_moving*cos(2*pi*phi)]``."""
    cmd_speed = torch.sqrt(cmd[..., 0] ** 2 + cmd[..., 1] ** 2 + 1e-8) + 0.5 * torch.abs(cmd[..., 2])
    is_moving = torch.sigmoid((cmd_speed - 0.12) / 0.04)
    angle = 2.0 * torch.pi * gait_phase
    return torch.stack([is_moving * torch.sin(angle), is_moving * torch.cos(angle)], dim=-1)


def compute_q1_task_reward(
    aux_state: torch.Tensor,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    last_action: torch.Tensor,
    cmd: torch.Tensor,
    fk: ForwardKinematics,
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    posture_weights: torch.Tensor,
    cfg: Q1TaskRewardCfg,
    dt: float,
    body_kinematics: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gait_phase: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute scalar per-env task reward ``(B,)`` and per-term weighted breakdown.

    All terms are strictly differentiable w.r.t. ``(aux_state, rep_state, action)``
    and scaled ONCE by ``dt``.
    """
    z_col, g_b, v_b, w_b, qj, vj = decompose_rep_state(rep_state)
    z = z_col.squeeze(-1)

    if body_kinematics is None:
        body_pos_w, body_quat_w, body_lin_vel_w, _ = compute_q1_fk_bodies(aux_state, rep_state, fk)
    else:
        body_pos_w, body_quat_w, body_lin_vel_w, _ = body_kinematics

    # First two FK bodies are guaranteed to be (left_ankle_roll_link, right_ankle_roll_link)
    feet_pos_w = body_pos_w[..., :2, :]      # (B, 2, 3)
    feet_quat_w = body_quat_w[..., :2, :]    # (B, 2, 4)
    feet_vel_w = body_lin_vel_w[..., :2, :]  # (B, 2, 3)

    # 1. Dual-scale velocity tracking + direct L2 velocity penalties (body frame)
    lin_err_sq = torch.sum((v_b[..., :2] - cmd[..., :2]) ** 2, dim=-1)
    vy_err_sq = (v_b[..., 1] - cmd[..., 1]) ** 2
    r_lin = (
        cfg.w_track_lin_vel
        * (
            0.5 * torch.exp(-lin_err_sq / (cfg.sigma_lin_vel ** 2))
            + 0.5 * torch.exp(-lin_err_sq / (cfg.sigma_lin_vel_fine ** 2))
        )
        + cfg.w_lin_vel_l2 * lin_err_sq
        + cfg.w_lin_vel_y_l2 * vy_err_sq
    )

    ang_err_sq = (w_b[..., 2] - cmd[..., 2]) ** 2
    r_ang = cfg.w_track_ang_vel * (
        0.5 * torch.exp(-ang_err_sq / (cfg.sigma_ang_vel ** 2))
        + 0.5 * torch.exp(-ang_err_sq / (cfg.sigma_ang_vel_fine ** 2))
    ) + cfg.w_ang_vel_l2 * ang_err_sq

    # 2. Upright orientation penalty & small alive term (no large free standing bonus)
    g_xy_sq = torch.sum(g_b[..., :2] ** 2, dim=-1)
    r_upright = cfg.w_upright * torch.exp(-g_xy_sq / (cfg.sigma_upright ** 2)) + cfg.w_ori_xy * g_xy_sq
    r_alive = torch.full_like(z, cfg.w_alive)

    # 3. Differentiable FK phase-synchronized alternating gait (moving) & double-support (standing)
    cmd_speed = torch.sqrt(cmd[..., 0] ** 2 + cmd[..., 1] ** 2 + 1e-8) + 0.5 * torch.abs(cmd[..., 2])
    is_moving = torch.sigmoid((cmd_speed - 0.12) / 0.04)

    foot_sole_z = feet_pos_w[..., 2] - Q1_FOOT_SOLE_Z_OFFSET  # (B, 2), ~0 when on ground
    foot_xy_spd = torch.sqrt(feet_vel_w[..., 0] ** 2 + feet_vel_w[..., 1] ** 2 + 1e-8)

    if cfg.use_gait_phase_reward and gait_phase is not None:
        # Legacy phase-conditioned alternating single-foot lift (disabled in Fleet V1).
        sin_p = torch.sin(2.0 * torch.pi * gait_phase)
        lift = torch.tanh(foot_sole_z.clamp(min=0.0) / cfg.target_swing_height)
        excess = (foot_sole_z - 1.6 * cfg.target_swing_height).clamp(min=0.0)
        lift = lift * torch.exp(-((excess / 0.04) ** 2))
        stance = torch.exp(-((foot_sole_z / 0.025) ** 2))
        l_phase = torch.clamp(sin_p, min=0.0)
        r_phase = torch.clamp(-sin_p, min=0.0)
        alt_lift = l_phase * lift[..., 0] * stance[..., 1] + r_phase * lift[..., 1] * stance[..., 0]
        r_swing = cfg.w_foot_swing_clearance * is_moving * alt_lift
    else:
        # Strictly phase-free alternating single-foot swing clearance:
        # Zero at rest (z=0 and v=0), maximal when ONE foot lifts & swings while the OTHER stays planted.
        lift = torch.tanh(foot_sole_z.clamp(min=0.0) / cfg.target_swing_height)
        excess = (foot_sole_z - 1.6 * cfg.target_swing_height).clamp(min=0.0)
        lift = lift * torch.exp(-((excess / 0.04) ** 2))
        swing_v = torch.tanh(foot_xy_spd / 0.25)
        swing_score = lift * swing_v
        stance_score = torch.exp(-((foot_sole_z / 0.025) ** 2))
        alt_gait = torch.maximum(
            swing_score[..., 0] * stance_score[..., 1],
            swing_score[..., 1] * stance_score[..., 0],
        )
        r_swing = cfg.w_foot_swing_clearance * is_moving * alt_gait

    # Standing planted bonus: both feet near ground & stationary when cmd ≈ 0
    planted = torch.exp(-((foot_sole_z / 0.025) ** 2) - ((foot_xy_spd / 0.15) ** 2))
    r_stand = cfg.w_stand_feet_planted * (1.0 - is_moving) * planted.mean(dim=-1)

    # 4. Base height, vertical velocity, roll/pitch angular velocity
    r_height = cfg.w_base_height * ((z - cfg.target_base_height) ** 2)
    r_vz = cfg.w_lin_vel_z * (v_b[..., 2] ** 2)
    r_wxy = cfg.w_ang_vel_xy * torch.sum(w_b[..., :2] ** 2, dim=-1)

    # 5. Control smoothness, joint limits, posture, joint velocity
    r_act_rate = cfg.w_action_rate * torch.sum((action - last_action) ** 2, dim=-1)
    lo, hi = soft_joint_pos_limits.unbind(-1)
    jlim_viol = (lo - qj).clamp(min=0.0) + (qj - hi).clamp(min=0.0)
    r_jlim = cfg.w_joint_limits * jlim_viol.sum(dim=-1)

    r_posture = cfg.w_joint_posture * torch.sum(posture_weights * ((qj - default_joint_pos) ** 2), dim=-1)
    r_jvel = cfg.w_joint_vel * torch.sum(vj ** 2, dim=-1)

    # 6. Foot spacing, flat-foot orientation, foot heading alignment & soft-contact slip
    feet_diff_xy = feet_pos_w[..., 0, :2] - feet_pos_w[..., 1, :2]
    feet_xy_dist = torch.sqrt(torch.sum(feet_diff_xy ** 2, dim=-1) + 1e-6)
    heading_q = yaw_quat(aux_state[..., 3:7])
    heading_q_exp = heading_q.unsqueeze(-2).expand(*aux_state.shape[:-1], 2, 4)
    feet_rel_h = quat_apply_inverse(
        heading_q_exp,
        feet_pos_w - aux_state[..., :3].unsqueeze(-2),
    )
    lat_sep = feet_rel_h[..., 0, 1] - feet_rel_h[..., 1, 1]  # left_y - right_y > 0
    r_feet_dist = cfg.w_feet_min_distance * (
        (cfg.min_feet_xy_dist - feet_xy_dist).clamp(min=0.0) ** 2
        + (cfg.min_feet_lat_dist - lat_sep).clamp(min=0.0) ** 2
    )
    if cfg.enable_foot_width_reward and cfg.w_foot_width != 0.0:
        d0 = max(float(cfg.foot_width_d0), 1e-4)
        width_deficit = (d0 - lat_sep).clamp(min=0.0) / d0
        r_foot_width = cfg.w_foot_width * (width_deficit ** 2)
    else:
        r_foot_width = torch.zeros_like(lat_sep)

    # Flat-foot orientation (local +Z up -> projected world gravity [0,0,-1] has xy ≈ 0)
    g_world = torch.zeros_like(feet_pos_w)
    g_world[..., 2] = -1.0
    feet_g = quat_apply_inverse(feet_quat_w, g_world)
    r_feet_ori = cfg.w_feet_ori * torch.sum(feet_g[..., :2] ** 2, dim=(-2, -1))

    # Foot heading alignment (local +X forward -> aligned with root heading +X)
    x_local = torch.zeros_like(feet_pos_w)
    x_local[..., 0] = 1.0
    feet_x_h = quat_apply_inverse(heading_q_exp, quat_apply(feet_quat_w, x_local))
    r_feet_heading = cfg.w_feet_heading * torch.sum(
        (1.0 - feet_x_h[..., 0]).clamp(min=0.0) + (feet_x_h[..., 1] ** 2),
        dim=-1,
    )

    soft_contact = torch.sigmoid((0.018 - foot_sole_z) / 0.006)
    r_slip = cfg.w_feet_slip_soft * torch.sum(soft_contact * (foot_xy_spd ** 2), dim=-1)

    # Torso heading vs velocity alignment (sagittal commands only; lateral sidestepping ungated):
    # Forward (cmd_x > 0): torso +X aligns with +v_xy; Backward (cmd_x < 0): torso +X aligns with -v_xy.
    v_xy_norm = torch.sqrt(v_b[..., 0] ** 2 + v_b[..., 1] ** 2 + 1e-6)
    v_hat_x = v_b[..., 0] / v_xy_norm
    v_hat_y = v_b[..., 1] / v_xy_norm
    waist_yaw = qj[..., 13]
    f_torso_x = torch.cos(waist_yaw)
    f_torso_y = torch.sin(waist_yaw)
    abs_cx = torch.abs(cmd[..., 0])
    abs_cy = torch.abs(cmd[..., 1])
    sagittal_gate = torch.sigmoid((abs_cx - 0.15) / 0.05) * torch.sigmoid((abs_cx - 1.2 * abs_cy) / 0.08)
    speed_gate = torch.sigmoid((v_xy_norm - 0.12) / 0.05)
    dir_sign = torch.tanh(cmd[..., 0] / 0.10)
    cos_align = dir_sign * (f_torso_x * v_hat_x + f_torso_y * v_hat_y)
    r_torso_vel_align = cfg.w_torso_vel_align * sagittal_gate * speed_gate * (1.0 - cos_align)

    # Upper torso uprightness & anti-sway (exact pelvis + waist_roll kinematics)
    waist_roll = qj[..., 12]
    dq_waist_roll = vj[..., 12]
    c_wr, s_wr = torch.cos(waist_roll), torch.sin(waist_roll)
    torso_gx = g_b[..., 0]
    torso_gy = g_b[..., 1] * c_wr + g_b[..., 2] * s_wr
    r_torso_ori = cfg.w_torso_ori_xy * (torso_gx ** 2 + torso_gy ** 2)
    torso_wx = w_b[..., 0] + dq_waist_roll
    torso_wy = w_b[..., 1] * c_wr + w_b[..., 2] * s_wr
    r_torso_wxy = cfg.w_torso_ang_vel_xy * (torso_wx ** 2 + torso_wy ** 2)

    # Soft foot touchdown impact penalty (differentiable proxy for heavy contact force)
    near_ground_impact = torch.sigmoid((0.025 - foot_sole_z) / 0.008)
    down_vel = (-feet_vel_w[..., 2]).clamp(min=0.0)
    r_foot_impact = cfg.w_foot_impact * torch.sum(near_ground_impact * (down_vel ** 2), dim=-1)

    # Smooth anti-double-flight penalty: zero whenever at least one foot is within 1.2 cm of ground
    min_foot_z = torch.minimum(foot_sole_z[..., 0], foot_sole_z[..., 1])
    flight_excess = (min_foot_z - 0.012).clamp(min=0.0)
    r_double_flight = cfg.w_double_flight * (torch.sqrt(flight_excess ** 2 + 1e-6) - 1e-3)

    total_rate = (
        r_lin + r_ang + r_upright + r_alive + r_swing + r_stand
        + r_height + r_vz + r_wxy + r_double_flight
        + r_act_rate + r_jlim + r_posture + r_jvel
        + r_feet_dist + r_foot_width + r_feet_ori + r_feet_heading + r_slip + r_torso_vel_align
        + r_torso_ori + r_torso_wxy + r_foot_impact
    )
    reward = dt * total_rate
    terms = {
        "track_lin_vel": dt * r_lin,
        "track_ang_vel": dt * r_ang,
        "upright": dt * r_upright,
        "alive": dt * r_alive,
        "foot_swing": dt * r_swing,
        "stand_planted": dt * r_stand,
        "base_height": dt * r_height,
        "lin_vel_z": dt * r_vz,
        "double_flight": dt * r_double_flight,
        "ang_vel_xy": dt * r_wxy,
        "action_rate": dt * r_act_rate,
        "joint_limits": dt * r_jlim,
        "joint_posture": dt * r_posture,
        "joint_vel": dt * r_jvel,
        "feet_min_dist": dt * r_feet_dist,
        "foot_width": dt * r_foot_width,
        "feet_ori": dt * r_feet_ori,
        "feet_heading": dt * r_feet_heading,
        "feet_slip_soft": dt * r_slip,
        "torso_vel_align": dt * r_torso_vel_align,
        "torso_ori_xy": dt * r_torso_ori,
        "torso_ang_vel_xy": dt * r_torso_wxy,
        "foot_impact": dt * r_foot_impact,
    }
    return reward, terms
