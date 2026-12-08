#!/usr/bin/env python3
"""Pure-CPU (OSMesa) MuJoCo Gait Video Renderer for Q1 Fleet V3 Checkpoints.

Renders tracking camera videos matching the blue reflective checkerboard floor style
without allocating any GPU memory (safe to run concurrently with GPU training/eval).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import (
    Q1_CANONICAL_JOINT_NAMES,
    Q1_INIT_POS_Z,
    Q1_URDF_PATH,
    build_q1_mjspec,
)
from q1_supermimic.continual.payload_eval import (
    EFFORT_LIM_CANON,
    KD_CANON,
    KP_CANON,
    Q_DEF_CANON,
    _quat_to_rotmat,
)
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle


def build_vis_mjmodel() -> mujoco.MjModel:
    """Build Q1 MuJoCo model with glossy blue checkerboard floor and tracking cameras."""
    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=True)
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.005
    spec.option.iterations = 12
    spec.option.ls_iterations = 30

    # Match classic blue reflective checkerboard floor look
    tex = spec.add_texture(
        name="blue_grid",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=(0.20, 0.34, 0.50),
        rgb2=(0.50, 0.62, 0.74),
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=(0.82, 0.88, 0.94),
        width=512,
        height=512,
    )
    mat = spec.add_material(
        name="blue_grid_mat",
        texrepeat=(20, 20),
        reflectance=0.32,
        shininess=0.5,
        specular=0.4,
    )
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "blue_grid"
    spec.worldbody.add_geom(
        name="ground_plane",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(40.0, 40.0, 0.1),
        pos=(0.0, 0.0, 0.0),
        material="blue_grid_mat",
        friction=(0.8, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        condim=3,
    )
    spec.worldbody.add_light(
        name="top_light",
        pos=(1.5, -1.5, 4.0),
        dir=(-0.25, 0.25, -1.0),
        diffuse=(0.85, 0.85, 0.85),
        specular=(0.35, 0.35, 0.35),
        castshadow=False,
    )

    pelvis = spec.body("pelvis")
    # Front-right elevated 3/4 tracking camera (matches user reference video!)
    pelvis.add_camera(
        name="iso_front_right",
        pos=(1.55, -1.45, 0.65),
        xyaxes=(0.68, 0.73, 0.0, -0.22, 0.20, 0.95),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    # Direct front tracking camera (clearly shows lateral foot width & symmetry)
    pelvis.add_camera(
        name="front_track",
        pos=(1.85, 0.0, 0.35),
        xyaxes=(0.0, 1.0, 0.0, -0.14, 0.0, 0.99),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    # Side tracking camera
    pelvis.add_camera(
        name="side_track",
        pos=(0.0, -1.85, 0.32),
        xyaxes=(1.0, 0.0, 0.0, 0.0, 0.14, 0.99),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )

    for j in spec.joints:
        if j.name in Q1_CANONICAL_JOINT_NAMES:
            j.armature = 0.004

    for body in spec.bodies:
        if body.name == "world":
            continue
        for g in body.geoms:
            if not g.name.endswith("_collision"):
                continue
            bn = body.name
            if bn in ("left_knee_link", "left_ankle_roll_link"):
                g.contype, g.conaffinity = 2, 5
            elif bn in ("right_knee_link", "right_ankle_roll_link"):
                g.contype, g.conaffinity = 4, 3
            elif bn == "left_elbow_link":
                g.contype, g.conaffinity = 8, 97
            elif bn == "right_elbow_link":
                g.contype, g.conaffinity = 16, 161
            elif bn == "pelvis":
                g.contype, g.conaffinity = 32, 25
            elif bn in ("left_hip_roll_link", "left_hip_yaw_link"):
                g.contype, g.conaffinity = 64, 9
            elif bn in ("right_hip_roll_link", "right_hip_yaw_link"):
                g.contype, g.conaffinity = 128, 17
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

    return spec.compile()


def _annotate(frame: np.ndarray, text: str) -> np.ndarray:
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(6, 6), (min(frame.shape[1] - 6, 10 + 7 * len(text)), 28)], fill=(0, 0, 0))
    draw.text((12, 11), text, fill=(255, 255, 255))
    return np.asarray(img)


@torch.no_grad()
def render_rollout(
    model: mujoco.MjModel,
    bundle,
    cmd_schedule: np.ndarray,
    *,
    cameras: tuple[str, ...] = ("iso_front_right",),
    label: str = "",
    width: int = 480,
    height: int = 360,
    render_stride: int = 2,  # 50 Hz / 2 = 25 fps
    device: str = "cpu",
) -> dict[str, list[np.ndarray]]:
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
    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    def _s_slice(name: str) -> slice:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return slice(int(model.sensor_adr[sid]), int(model.sensor_adr[sid]) + int(model.sensor_dim[sid]))

    sl_gyro = _s_slice("imu_ang_vel")
    sl_acc = _s_slice("imu_lin_acc")

    data.qpos[0:3] = (0.0, 0.0, Q1_INIT_POS_Z)
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[qpos_idx] = Q_DEF_CANON
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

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

    o0, e0 = _get_obs()
    hist = torch.from_numpy(o0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
    enc_hist = torch.from_numpy(e0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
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
    idx0 = torch.zeros(1, dtype=torch.long, device=device)

    renderer = mujoco.Renderer(model, height=height, width=width)
    frames: dict[str, list[np.ndarray]] = {c: [] for c in cameras}

    for t in range(len(cmd_schedule)):
        if t % ctx_int == 0:
            z_raw = slow_enc(enc_hist, enc_mask).float()
            z_slow = smoother.push_and_compute(idx0, z_raw)
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        cmd_t = torch.from_numpy(cmd_schedule[t]).to(device).view(1, 3)
        td = TensorDict({"history": hist, "command": cmd_t}, batch_size=[1], device=device)
        if actor_uses_ctx:
            td["context"] = torch.cat([z_slow, z_fast], dim=-1)
        act = torch.clamp(actor(td).float(), -bound, bound)[0].cpu().numpy()

        q_tgt = Q_DEF_CANON + act_scale * act
        tau_accum = np.zeros(22, dtype=np.float64)
        for _ in range(4):
            tau = np.clip(KP_CANON * (q_tgt - data.qpos[qpos_idx]) - KD_CANON * data.qvel[dof_idx], -EFFORT_LIM_CANON, EFFORT_LIM_CANON)
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dof_idx] = tau
            mujoco.mj_step(model, data)
            tau_accum += tau

        last_action = act.astype(np.float32)
        last_tau = (tau_accum / 4.0).astype(np.float32)

        if t % render_stride == 0:
            R = _quat_to_rotmat(data.qpos[3:7])
            v_b = R.T @ data.qvel[0:3]
            q = data.qpos[3:7]
            yaw = math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] ** 2 + q[3] ** 2))
            df = data.xpos[lfoot_id] - data.xpos[rfoot_id]
            lat_sep = -math.sin(yaw) * float(df[0]) + math.cos(yaw) * float(df[1])
            c = cmd_schedule[t]
            txt = f"{label} | t={t*0.02:.1f}s | cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f}) | v=({v_b[0]:+.2f},{v_b[1]:+.2f}) | fw={lat_sep*100:.1f}cm"
            for cam in cameras:
                renderer.update_scene(data, camera=cam)
                img = renderer.render()
                frames[cam].append(_annotate(img, txt) if label else img)

        o_n, e_n = _get_obs()
        hist = torch.cat([hist[:, 1:], torch.from_numpy(o_n).to(device).view(1, 1, 72)], dim=1)
        enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(e_n).to(device).view(1, 1, 97)], dim=1)
        enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

    renderer.close()
    return frames


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dgroup-ckpt",
        type=Path,
        default=Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"),
    )
    ap.add_argument(
        "--base-ckpt",
        type=Path,
        default=Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/videos"))
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = build_vis_mjmodel()

    print("Loading D_group_10500 & BASE_10500 on CPU...", flush=True)
    dg_bundle = load_checkpoint_bundle(args.dgroup_ckpt, device=args.device)
    base_bundle = load_checkpoint_bundle(args.base_ckpt, device=args.device)

    # 1. Forward 0.6 m/s (6s = 300 steps): iso_front_right + front_track
    cmd_fwd = np.zeros((300, 3), dtype=np.float32)
    cmd_fwd[:, 0] = 0.60
    print("Rendering D_group_10500 fwd_06 (iso + front)...", flush=True)
    dg_fwd = render_rollout(
        model, dg_bundle, cmd_fwd, cameras=("iso_front_right", "front_track"), label="D_group_10500", device=args.device
    )
    media.write_video(str(args.out_dir / "d_group_10500_fwd06_iso.mp4"), dg_fwd["iso_front_right"], fps=25)
    media.write_video(str(args.out_dir / "d_group_10500_fwd06_front.mp4"), dg_fwd["front_track"], fps=25)

    # 2. BASE_10500 fwd_06 + side-by-side comparison!
    print("Rendering BASE_10500 fwd_06 & side-by-side comparison...", flush=True)
    base_fwd = render_rollout(
        model, base_bundle, cmd_fwd, cameras=("iso_front_right", "front_track"), label="BASE_10500", device=args.device
    )
    sbs_iso = [np.concatenate([a, b], axis=1) for a, b in zip(base_fwd["iso_front_right"], dg_fwd["iso_front_right"])]
    sbs_front = [np.concatenate([a, b], axis=1) for a, b in zip(base_fwd["front_track"], dg_fwd["front_track"])]
    media.write_video(str(args.out_dir / "compare_base_vs_dgroup_fwd06_iso.mp4"), sbs_iso, fps=25)
    media.write_video(str(args.out_dir / "compare_base_vs_dgroup_fwd06_front.mp4"), sbs_front, fps=25)

    # 3. Omni-directional showcase (12s = 600 steps): fwd -> bwd -> lat_l -> lat_r -> yaw_l -> yaw_r
    cmd_omni = np.zeros((600, 3), dtype=np.float32)
    cmd_omni[0:100, 0] = 0.60
    cmd_omni[100:200, 0] = -0.40
    cmd_omni[200:300, 1] = 0.35
    cmd_omni[300:400, 1] = -0.35
    cmd_omni[400:500, 2] = 0.60
    cmd_omni[500:600, 2] = -0.60
    print("Rendering D_group_10500 omni showcase (12s)...", flush=True)
    dg_omni = render_rollout(
        model, dg_bundle, cmd_omni, cameras=("iso_front_right",), label="D_group_10500_omni", device=args.device
    )
    media.write_video(str(args.out_dir / "d_group_10500_omni_showcase.mp4"), dg_omni["iso_front_right"], fps=25)

    print(f"DONE! Videos saved under {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
