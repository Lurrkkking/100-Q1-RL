"""Self-contained Q1 MuJoCo Payload & Leg-Obstruction Closed-Loop Evaluator.

Evaluates policies on physically matched 200 Hz MuJoCo Q1 environments:
  - unloaded             : 16.344 kg nominal robot (0 kg payload)
  - center_mass          : +2.5 kg rigidly at torso CoM (-0.01, 0.0, 0.125)
  - rear_rigid           : +2.5 kg rigidly mounted behind torso (-0.10, 0.0, -0.02)
  - rear_pendulum        : +2.5 kg 2-DoF rear swinging pendulum (hook -0.10, 0.0, 0.16; L=0.18 m)
  - front_rigid          : +2.5 kg rigidly mounted in front of torso (+0.08, 0.0, -0.02)
  - front_pendulum       : +2.5 kg 2-DoF front swinging pendulum (hook +0.08, 0.0, 0.16; L=0.26 m, collision-free)
  - front_pendulum_coll  : Same front pendulum WITH physical collision enabled against legs/knees/shins,
                           explicitly isolating physical leg-obstruction/collision from general load dynamics.
"""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import (
    Q1_ACTION_SCALE,
    Q1_CANONICAL_JOINT_NAMES,
    Q1_DEFAULT_JOINT_ANGLES,
    Q1_EFFORT_LIMITS_CANON,
    Q1_INIT_POS_Z,
    Q1_URDF_PATH,
    build_q1_mjspec,
)
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M

KP_CANON = np.array(
    [
        30, 30, 30, 30, 20, 20,  # left leg
        30, 30, 30, 30, 20, 20,  # right leg
        30, 30,                  # waist
        30, 30, 30, 30,          # left arm
        30, 30, 30, 30,          # right arm
    ],
    dtype=np.float64,
)
KD_CANON = np.array(
    [
        1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
        1.5, 1.5, 1.5, 1.5, 1.0, 1.0,
        1.5, 1.5,
        1.5, 1.5, 1.5, 1.5,
        1.5, 1.5, 1.5, 1.5,
    ],
    dtype=np.float64,
)
EFFORT_LIM_CANON = np.array(Q1_EFFORT_LIMITS_CANON, dtype=np.float64)
Q_DEF_CANON = np.array([Q1_DEFAULT_JOINT_ANGLES[j] for j in Q1_CANONICAL_JOINT_NAMES], dtype=np.float64)


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _quat_pitch_roll_yaw(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sin_p = float(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
    pitch = math.degrees(math.asin(sin_p))
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return pitch, roll, yaw


def build_payload_mjmodel(
    mode: str,
    *,
    mass_kg: float = 2.5,
    rear_dx: float = 0.10,
    rear_z: float = -0.02,
    front_dx: float = 0.08,
    front_z: float = -0.02,
    pend_hook_z: float = 0.16,
    rear_pend_len: float = 0.18,
    front_pend_len: float = 0.26,
    pend_damp: float = 0.06,
    include_visuals: bool = False,
) -> mujoco.MjModel:
    """Build Q1 MuJoCo model for any unloaded/center/rear/front payload configuration."""
    valid_modes = (
        "unloaded",
        "center_mass",
        "rear_rigid",
        "rear_pendulum",
        "front_rigid",
        "front_pendulum",
        "front_pendulum_coll",
    )
    if mode not in valid_modes:
        raise ValueError(f"Unknown payload mode={mode!r}; expected one of {valid_modes}")

    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=include_visuals)
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.005
    spec.option.iterations = 12
    spec.option.ls_iterations = 30

    spec.worldbody.add_geom(
        name="ground_plane",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(40.0, 40.0, 0.1),
        pos=(0.0, 0.0, 0.0),
        friction=(0.8, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        condim=3,
    )

    for j in spec.joints:
        if j.name in Q1_CANONICAL_JOINT_NAMES:
            j.armature = 0.004

    with_leg_coll = mode == "front_pendulum_coll"
    for body in spec.bodies:
        if body.name == "world":
            continue
        for g in body.geoms:
            if not g.name.endswith("_collision"):
                continue
            bn = body.name
            if bn in ("left_knee_link", "left_ankle_roll_link"):
                g.contype, g.conaffinity = (2, 5 | (256 if with_leg_coll else 0))
            elif bn in ("right_knee_link", "right_ankle_roll_link"):
                g.contype, g.conaffinity = (4, 3 | (256 if with_leg_coll else 0))
            elif bn == "left_elbow_link":
                g.contype, g.conaffinity = 8, 97
            elif bn == "right_elbow_link":
                g.contype, g.conaffinity = 16, 161
            elif bn == "pelvis":
                g.contype, g.conaffinity = 32, 25
            elif bn in ("left_hip_roll_link", "left_hip_yaw_link"):
                g.contype, g.conaffinity = (64, 9 | (256 if with_leg_coll else 0))
            elif bn in ("right_hip_roll_link", "right_hip_yaw_link"):
                g.contype, g.conaffinity = (128, 17 | (256 if with_leg_coll else 0))
            else:
                g.contype, g.conaffinity = 0, 1
            if bn in ("left_ankle_roll_link", "right_ankle_roll_link"):
                g.condim = 3
                g.priority = 1
                g.friction = (0.8, 0.005, 0.0001)
            else:
                g.condim = 1
                g.priority = 0
                g.friction = (0.5, 0.005, 0.0001)

    torso = spec.body("torso_link")
    if mode == "center_mass" and mass_kg > 0.0:
        pb = torso.add_body(name="payload_body", pos=(-0.01, 0.0, 0.125))
        pb.explicitinertial = True
        pb.mass = mass_kg
        r = 0.06
        pb.inertia = (0.4 * mass_kg * r * r,) * 3
    elif mode == "rear_rigid" and mass_kg > 0.0:
        pb = torso.add_body(name="payload_body", pos=(-rear_dx, 0.0, rear_z))
        pb.explicitinertial = True
        pb.mass = mass_kg
        ix = mass_kg * (0.14**2 + 0.14**2) / 12.0
        iy = mass_kg * (0.10**2 + 0.14**2) / 12.0
        iz = mass_kg * (0.10**2 + 0.14**2) / 12.0
        pb.inertia = (ix, iy, iz)
    elif mode == "front_rigid" and mass_kg > 0.0:
        pb = torso.add_body(name="payload_body", pos=(front_dx, 0.0, front_z))
        pb.explicitinertial = True
        pb.mass = mass_kg
        ix = mass_kg * (0.14**2 + 0.14**2) / 12.0
        iy = mass_kg * (0.10**2 + 0.14**2) / 12.0
        iz = mass_kg * (0.10**2 + 0.14**2) / 12.0
        pb.inertia = (ix, iy, iz)
    elif mode in ("rear_pendulum", "front_pendulum", "front_pendulum_coll") and mass_kg > 0.0:
        hx = -rear_dx if mode == "rear_pendulum" else front_dx
        plen = rear_pend_len if mode == "rear_pendulum" else front_pend_len
        piv = torso.add_body(name="pend_pivot", pos=(hx, 0.0, pend_hook_z))
        piv.explicitinertial = True
        piv.mass = 0.02
        piv.inertia = (1e-4, 1e-4, 1e-4)
        piv.add_joint(
            name="pend_pitch_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=(0.0, 1.0, 0.0),
            damping=pend_damp,
            limited=True,
            range=(-0.95, 0.95),
        )
        piv.add_joint(
            name="pend_roll_joint",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=(1.0, 0.0, 0.0),
            damping=pend_damp,
            limited=True,
            range=(-0.95, 0.95),
        )
        pb = piv.add_body(name="payload_body", pos=(0.0, 0.0, -plen))
        pb.explicitinertial = True
        pb.mass = mass_kg
        r = 0.06
        pb.inertia = (0.4 * mass_kg * r * r,) * 3
        pb.add_geom(
            name="payload_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(r, 0.0, 0.0),
            mass=0.0,
            contype=256 if with_leg_coll else 0,
            conaffinity=(2 | 4 | 64 | 128) if with_leg_coll else 0,
            condim=3,
            friction=(0.4, 0.005, 0.0001),
        )

    m = spec.compile()
    if mode != "unloaded" and mass_kg > 0.0:
        pid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload_body")
        assert pid >= 0 and abs(float(m.body_mass[pid]) - mass_kg) < 1e-3
    return m


def make_command_schedule(regime: str, n_steps: int) -> np.ndarray:
    cmds = np.zeros((n_steps, 3), dtype=np.float32)
    if regime == "stand":
        pass
    elif regime == "fwd_05":
        cmds[:, 0] = 0.50
    elif regime == "fwd_08":
        cmds[:, 0] = 0.80
    elif regime == "bwd_04":
        cmds[:, 0] = -0.40
    elif regime == "lat_l":
        cmds[:, 1] = 0.35
    elif regime == "lat_r":
        cmds[:, 1] = -0.35
    elif regime == "yaw_p":
        cmds[:, 2] = 0.60
    elif regime == "yaw_m":
        cmds[:, 2] = -0.60
    elif regime == "start_stop_fwd":
        cmds[75:225, 0] = 0.60
        cmds[300:, 0] = 0.60
    elif regime == "start_stop_bwd":
        cmds[75:225, 0] = -0.40
        cmds[300:, 0] = -0.40
    else:
        raise ValueError(f"Unknown regime={regime!r}")
    return cmds


@torch.no_grad()
def run_payload_episode(
    model: mujoco.MjModel,
    bundle: Any,
    regime: str,
    *,
    eval_steps: int = 300,
    device: str = "cuda:0",
    d0: float = Q1_ZERO_JOINT_FOOT_WIDTH_M,
) -> dict[str, Any]:
    """Run one 50 Hz episode (200 Hz MuJoCo physics) and return tracking, survival, gait, and obstruction metrics."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )

    data.qpos[0:3] = (0.0, 0.0, Q1_INIT_POS_Z)
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[qpos_idx] = Q_DEF_CANON
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    lknee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_knee_link")
    rknee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_knee_link")
    payload_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload_body")
    payload_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")

    def _s_slice(name: str) -> slice:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        adr = int(model.sensor_adr[sid])
        dim = int(model.sensor_dim[sid])
        return slice(adr, adr + dim)

    sl_gyro = _s_slice("imu_ang_vel")
    sl_acc = _s_slice("imu_lin_acc")

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    h_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(bundle.env_cfg.action_bound)
    act_scale = float(bundle.env_cfg.action_scale)
    actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

    last_action = np.zeros(22, dtype=np.float32)
    last_tau = np.zeros(22, dtype=np.float32)

    def _get_obs() -> tuple[np.ndarray, np.ndarray]:
        R = _quat_to_rotmat(data.qpos[3:7])
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = data.sensordata[sl_gyro].copy()
        q_rel = data.qpos[qpos_idx] - Q_DEF_CANON
        dq = data.qvel[dof_idx]
        obs72 = np.concatenate([g_b, w_b, q_rel, dq, last_action]).astype(np.float32)
        acc = data.sensordata[sl_acc].copy().astype(np.float32)
        enc97 = np.concatenate([obs72, last_tau, acc]).astype(np.float32)
        return obs72, enc97

    obs72_0, enc97_0 = _get_obs()
    hist = torch.from_numpy(obs72_0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
    enc_hist = torch.from_numpy(enc97_0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((1, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(
        1,
        slow_enc.output_dim,
        enabled=slow_enc.cfg.context_smoothing_enabled,
        beta=slow_enc.cfg.context_smoothing_beta,
        num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
        device=device,
    )

    cmds = make_command_schedule(regime, eval_steps)
    vx_errs, vy_errs, wz_errs = [], [], []
    vx_overshoots = []
    pitches, rolls, heights, foot_widths = [], [], [], []
    min_payload_leg_dist = float("inf")
    n_payload_leg_contacts = 0
    steps_done = 0
    fell = False

    idx0 = torch.zeros(1, dtype=torch.long, device=device)
    for t in range(eval_steps):
        if t % ctx_int == 0:
            z_raw = slow_enc(enc_hist, enc_mask).float()
            z_slow = smoother.push_and_compute(idx0, z_raw)
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()

        cmd_t = torch.from_numpy(cmds[t]).to(device).view(1, 3)
        td = TensorDict({"history": hist, "command": cmd_t}, batch_size=[1], device=device)
        if actor_uses_ctx:
            td["context"] = torch.cat([z_slow, z_fast], dim=-1)
        act = torch.clamp(actor(td).float(), -bound, bound)[0].cpu().numpy()

        q_tgt = Q_DEF_CANON + act_scale * act
        tau_accum = np.zeros(22, dtype=np.float64)
        for _ in range(4):
            tau = KP_CANON * (q_tgt - data.qpos[qpos_idx]) - KD_CANON * data.qvel[dof_idx]
            tau = np.clip(tau, -EFFORT_LIM_CANON, EFFORT_LIM_CANON)
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dof_idx] = tau
            mujoco.mj_step(model, data)
            tau_accum += tau
            if payload_geom_id >= 0 and data.ncon > 0:
                for ci in range(int(data.ncon)):
                    c = data.contact[ci]
                    if c.geom1 == payload_geom_id or c.geom2 == payload_geom_id:
                        n_payload_leg_contacts += 1

        last_action = act.astype(np.float32)
        last_tau = (tau_accum / 4.0).astype(np.float32)
        steps_done = t + 1

        R = _quat_to_rotmat(data.qpos[3:7])
        v_b = R.T @ data.qvel[0:3]
        w_b = data.qvel[3:6]
        pitch, roll, yaw = _quat_pitch_roll_yaw(data.qpos[3:7])
        z_pelvis = float(data.qpos[2])

        # Heading-frame lateral foot separation
        cy, sy = math.cos(yaw), math.sin(yaw)
        df = data.xpos[lfoot_id] - data.xpos[rfoot_id]
        lat_sep = -sy * float(df[0]) + cy * float(df[1])
        foot_widths.append(lat_sep)

        if payload_id >= 0:
            p_pay = data.xpos[payload_id]
            d_lk = float(np.linalg.norm(p_pay - data.xpos[lknee_id]))
            d_rk = float(np.linalg.norm(p_pay - data.xpos[rknee_id]))
            min_payload_leg_dist = min(min_payload_leg_dist, d_lk, d_rk)

        vx_errs.append((float(v_b[0]) - float(cmds[t, 0])) ** 2)
        vx_overshoots.append(float(v_b[0]) - float(cmds[t, 0]))
        vy_errs.append((float(v_b[1]) - float(cmds[t, 1])) ** 2)
        wz_errs.append((float(w_b[2]) - float(cmds[t, 2])) ** 2)
        pitches.append(pitch)
        rolls.append(roll)
        heights.append(z_pelvis)

        # Standard Q1 hard termination: height < 0.30 m or g_b.z > -0.50 (tilt > 60 deg)
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        if z_pelvis < 0.30 or float(g_b[2]) > -0.50:
            fell = True
            break

        obs72_n, enc97_n = _get_obs()
        hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_n).to(device).view(1, 1, 72)], dim=1)
        enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_n).to(device).view(1, 1, 97)], dim=1)
        enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

    fw = np.array(foot_widths, dtype=np.float64)
    p_arr = np.array(pitches, dtype=np.float64)
    r_arr = np.array(rolls, dtype=np.float64)
    h_arr = np.array(heights, dtype=np.float64)
    ov_arr = np.array(vx_overshoots, dtype=np.float64)
    tail_vx_rmse = float(np.sqrt(np.mean(vx_errs[-min(100, len(vx_errs)):])))
    return {
        "regime": regime,
        "surv_s": round(steps_done * 0.02, 2),
        "survived": not fell,
        "vx_rmse": round(float(np.sqrt(np.mean(vx_errs))), 4),
        "tail_recovery_vx_rmse": round(tail_vx_rmse, 4),
        "peak_vx_overshoot": round(float(np.max(ov_arr)), 4),
        "vy_rmse": round(float(np.sqrt(np.mean(vy_errs))), 4),
        "vyaw_rmse": round(float(np.sqrt(np.mean(wz_errs))), 4),
        "mean_pitch_deg": round(float(np.mean(p_arr)), 2),
        "abs_pitch_deg": round(float(np.mean(np.abs(p_arr))), 2),
        "max_abs_pitch_deg": round(float(np.max(np.abs(p_arr))), 2),
        "max_pitch_fwd_deg": round(float(np.max(p_arr)), 2),
        "max_pitch_bwd_deg": round(float(np.min(p_arr)), 2),
        "abs_roll_deg": round(float(np.mean(np.abs(r_arr))), 2),
        "max_abs_roll_deg": round(float(np.max(np.abs(r_arr))), 2),
        "mean_z_m": round(float(np.mean(h_arr)), 4),
        "min_z_m": round(float(np.min(h_arr)), 4),
        "foot_width_mean_m": round(float(np.mean(fw)), 4),
        "foot_width_below_d0_pct": round(float(100.0 * np.mean(fw < d0)), 2),
        "payload_leg_min_dist_m": round(min_payload_leg_dist, 4) if payload_id >= 0 else None,
        "n_payload_leg_contacts": int(n_payload_leg_contacts),
    }


def eval_payload_suite(
    bundle: Any,
    *,
    modes: tuple[str, ...] = (
        "unloaded",
        "rear_rigid",
        "rear_pendulum",
        "front_rigid",
        "front_pendulum",
        "front_pendulum_coll",
    ),
    regimes: tuple[str, ...] = ("stand", "fwd_05", "bwd_04", "lat_l", "yaw_p", "start_stop_fwd"),
    mass_kg: float = 2.5,
    eval_steps: int = 300,
    device: str = "cuda:0",
    cached_models: dict[str, mujoco.MjModel] | None = None,
) -> dict[str, Any]:
    """Evaluate a policy bundle across payload modes and command regimes."""
    models = cached_models if cached_models is not None else {}
    out: dict[str, Any] = {}
    for mode in modes:
        if mode not in models:
            models[mode] = build_payload_mjmodel(mode, mass_kg=mass_kg, include_visuals=False)
        per_reg: dict[str, Any] = {}
        for reg in regimes:
            per_reg[reg] = run_payload_episode(
                models[mode], bundle, reg, eval_steps=eval_steps, device=device
            )
        surv_vals = [r["surv_s"] for r in per_reg.values()]
        surv_rate = float(np.mean([1.0 if r["survived"] else 0.0 for r in per_reg.values()]))
        vx_vals = [r["vx_rmse"] for r in per_reg.values()]
        vy_vals = [r["vy_rmse"] for r in per_reg.values()]
        wz_vals = [r["vyaw_rmse"] for r in per_reg.values()]
        fw_vals = [r["foot_width_mean_m"] for r in per_reg.values()]
        b_d0_vals = [r["foot_width_below_d0_pct"] for r in per_reg.values()]
        contacts = [r["n_payload_leg_contacts"] for r in per_reg.values()]
        min_dists = [r["payload_leg_min_dist_m"] for r in per_reg.values() if r["payload_leg_min_dist_m"] is not None]
        out[mode] = {
            "summary": {
                "mean_surv_s": round(float(np.mean(surv_vals)), 3),
                "surv_rate": round(surv_rate, 3),
                "mean_vx_rmse": round(float(np.mean(vx_vals)), 4),
                "mean_tail_recovery_vx_rmse": round(float(np.mean([r["tail_recovery_vx_rmse"] for r in per_reg.values()])), 4),
                "max_vx_overshoot": round(float(max(r["peak_vx_overshoot"] for r in per_reg.values())), 4),
                "mean_vy_rmse": round(float(np.mean(vy_vals)), 4),
                "mean_vyaw_rmse": round(float(np.mean(wz_vals)), 4),
                "max_abs_pitch_deg": round(float(max(r["max_abs_pitch_deg"] for r in per_reg.values())), 2),
                "max_pitch_fwd_deg": round(float(max(r["max_pitch_fwd_deg"] for r in per_reg.values())), 2),
                "max_abs_roll_deg": round(float(max(r["max_abs_roll_deg"] for r in per_reg.values())), 2),
                "min_z_m": round(float(min(r["min_z_m"] for r in per_reg.values())), 4),
                "foot_width_mean_m": round(float(np.mean(fw_vals)), 4),
                "foot_width_below_d0_pct": round(float(np.mean(b_d0_vals)), 2),
                "total_payload_leg_contacts": int(sum(contacts)),
                "min_payload_leg_dist_m": round(float(min(min_dists)), 4) if min_dists else None,
            },
            "per_regime": per_reg,
        }
    return out
