#!/usr/bin/env python3
"""Render Step 2 Real-Style 200 Hz side-by-side gait comparison videos: D_group_10500 vs E_group_10500.

Outputs under `/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/videos/`:
  1. `vid1_rs_unloaded_gait_d_vs_e_front_and_side.mp4`:
       2x2 grid (Top: Front View, Bottom: Side View; Left: D_group_10500, Right: E_group_10500)
       20 s Real-Style 200 Hz schedule: Stand(2s) -> fwd06(6s) -> fwd08(6s) -> bwd04(6s).
  2. `vid2_rs_omni_symmetry_d_vs_e.mp4`:
       2x2 grid (Top: 3/4 Iso View, Bottom: Front View; Left: D_group_10500, Right: E_group_10500)
       22 s Real-Style 200 Hz schedule: Stand(2s) -> lat_pos +0.35(5s) -> lat_neg -0.35(5s) -> turn_pos +0.6(5s) -> turn_neg -0.6(5s).
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy as media
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_URDF_PATH, build_q1_mjspec
from q1_supermimic.continual.payload_eval import _quat_pitch_roll_yaw
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
)
from run_ppo_wm_predeploy_acceptance import load_lightweight_policy

D_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt")
E_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt")
OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/videos")


def build_realstyle_visual_model(cfg: RealStyleSimCfg) -> mujoco.MjModel:
    """Build Real-Style 200 Hz visual MjModel with front_track, side_track, and iso_front_right cameras."""
    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=True)
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.005
    spec.option.iterations = 12
    spec.option.ls_iterations = 30

    floor_fric = float(cfg.approx_floor_friction) if cfg.enabled else 0.80
    tex = spec.add_texture(
        name="bg",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=(0.20, 0.34, 0.50),
        rgb2=(0.50, 0.62, 0.74),
        mark=mujoco.mjtMark.mjMARK_EDGE,
        markrgb=(0.82, 0.88, 0.94),
        width=512,
        height=512,
    )
    mat = spec.add_material(name="bgm", texrepeat=(20, 20), reflectance=0.25)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "bg"
    spec.worldbody.add_geom(
        name="ground_plane",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(40.0, 40.0, 0.1),
        pos=(0.0, 0.0, 0.0),
        material="bgm",
        friction=(floor_fric, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        condim=3,
    )
    spec.worldbody.add_light(
        name="l0",
        pos=(1.5, -1.5, 4.0),
        dir=(-0.25, 0.25, -1.0),
        diffuse=(0.88, 0.88, 0.88),
        specular=(0.30, 0.30, 0.30),
        castshadow=False,
    )

    pel = spec.body("pelvis")
    pel.add_camera(
        name="front_track",
        pos=(1.80, 0.0, 0.34),
        xyaxes=(0.0, 1.0, 0.0, -0.14, 0.0, 0.99),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    pel.add_camera(
        name="side_track",
        pos=(0.05, -1.85, 0.30),
        xyaxes=(1.0, 0.0, 0.0, 0.0, 0.13, 0.99),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    pel.add_camera(
        name="iso_front_right",
        pos=(1.55, -1.45, 0.65),
        xyaxes=(0.68, 0.73, 0.0, -0.22, 0.20, 0.95),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )

    j_idx_map = {jn: i for i, jn in enumerate(Q1_CANONICAL_JOINT_NAMES)}
    for j in spec.joints:
        if j.name in j_idx_map:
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
                g.friction = (floor_fric, 0.005, 0.0001)
            else:
                g.condim = 1
                g.priority = 0
                g.friction = (0.5, 0.005, 0.0001)

    m = spec.compile()
    if cfg.enabled:
        for ji, jn in enumerate(Q1_CANONICAL_JOINT_NAMES):
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
            dadr = int(m.jnt_dofadr[jid])
            m.dof_frictionloss[dadr] = float(cfg.approx_joint_frictionloss_nm[ji])
            m.dof_damping[dadr] += float(cfg.approx_joint_extra_damping[ji])
    return m


def _build_schedule(segments: list[tuple[str, float, tuple[float, float, float]]]) -> tuple[np.ndarray, list[str]]:
    cmds_l = []
    tags = []
    for name, dur_s, c in segments:
        n = int(round(dur_s * 50))
        cmds_l.append(np.tile(np.asarray(c, dtype=np.float32), (n, 1)))
        tags.extend([name] * n)
    return np.concatenate(cmds_l, axis=0), tags


def _render_policy_worker(args: tuple[str, str, list[tuple[str, float, tuple[float, float, float]]], tuple[str, str], int, str]) -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)
    ckpt_str, model_label, segments, cameras, seed, mode_tag = args
    cmds, phase_tags = _build_schedule(segments)
    n_steps = len(cmds)

    cfg = RealStyleSimCfg(enabled=True)
    model = build_realstyle_visual_model(cfg)
    stepper = RealStyleQ1Stepper(model, cfg, seed=seed)
    stepper.reset()
    policy = load_lightweight_policy(Path(ckpt_str))

    h_len = 4
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
    o0, e0, _, _ = stepper.get_onboard_obs(allow_stale=False)
    hist_np = np.repeat(o0[None, None, :], h_len, axis=1).astype(np.float32)
    enc_np = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
    mask_np = np.zeros((1, enc_len), dtype=bool)
    mask_np[0, -1] = True
    smoother = CausalContextSmoother(
        1,
        policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((1, policy.slow_enc.output_dim), dtype=torch.float32)
    idx0 = torch.tensor([0], dtype=torch.long)

    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    width, height = 480, 360
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames_by_cam: dict[str, list[np.ndarray]] = {c: [] for c in cameras}

    fell = False
    fell_t = -1.0
    prev_yaw = 0.0
    cum_yaw_deg = 0.0

    with torch.inference_mode():
        for t in range(n_steps):
            if not fell:
                o72, e97, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
                if t > 0:
                    hist_np[0, :-1] = hist_np[0, 1:]
                    hist_np[0, -1] = o72
                    enc_np[0, :-1] = enc_np[0, 1:]
                    enc_np[0, -1] = e97
                    mask_np[0, :-1] = mask_np[0, 1:]
                    mask_np[0, -1] = True
                if t == 0 or (t % ctx_int == 0):
                    z_slow = smoother.push_and_compute(
                        idx0,
                        policy.slow_enc(torch.from_numpy(enc_np), torch.from_numpy(mask_np)).float(),
                    )
                z_fast = policy.fast_enc(
                    torch.from_numpy(enc_np[:, -fast_len:]), torch.from_numpy(mask_np[:, -fast_len:])
                ).float()
                obs_d = {
                    "history": torch.from_numpy(hist_np),
                    "command": torch.from_numpy(cmds[t : t + 1].copy()),
                }
                if policy.actor_uses_ctx:
                    obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                act = np.clip(policy.actor(obs_d).float()[0].numpy(), -policy.action_bound, policy.action_bound)
                res = stepper.step_50hz(act, action_scale=policy.action_scale, action_bound=policy.action_bound)
                if res["terminated"]:
                    fell = True
                    fell_t = (t + 1) * 0.02

            R_gt = _quat_to_rotmat(stepper.data.qpos[3:7])
            v_b = R_gt.T @ stepper.data.qvel[0:3]
            w_b = stepper.data.qvel[3:6]  # MuJoCo freejoint qvel[3:6] is already body-frame!
            pitch_deg, _, yaw_deg = _quat_pitch_roll_yaw(stepper.data.qpos[3:7])
            if t == 0:
                prev_yaw = yaw_deg
            else:
                dy = yaw_deg - prev_yaw
                if dy > 180.0:
                    dy -= 360.0
                elif dy < -180.0:
                    dy += 360.0
                cum_yaw_deg += dy
                prev_yaw = yaw_deg
            dp_b = R_gt.T @ (stepper.data.xpos[lfoot_id] - stepper.data.xpos[rfoot_id])
            fw_m = float(dp_b[1])

            if t % 2 == 0:  # 25 fps
                for cam in cameras:
                    renderer.update_scene(stepper.data, camera=cam)
                    rgb = renderer.render()
                    img = Image.fromarray(rgb)
                    dr = ImageDraw.Draw(img)
                    hdr_col = (180, 30, 30) if fell else ((24, 52, 92) if "D_group" in model_label else (130, 52, 16))
                    dr.rectangle([0, 0, width, 46], fill=hdr_col)
                    cam_short = {"front_track": "FRONT", "side_track": "SIDE", "iso_front_right": "3/4 ISO"}[cam]
                    dr.text((8, 4), f"{model_label} [{cam_short}] | {phase_tags[t]}  t={t*0.02:4.1f}s", fill=(255, 255, 255))
                    if mode_tag == "gait":
                        line2 = (
                            f"FELL @ {fell_t:.2f}s"
                            if fell
                            else f"cmd vx={cmds[t,0]:+.2f} | vx={v_b[0]:+.2f} vy={v_b[1]:+.2f} | wz={math.degrees(w_b[2]):+.1f}d/s FW={fw_m:.3f}m"
                        )
                    else:
                        line2 = (
                            f"FELL @ {fell_t:.2f}s"
                            if fell
                            else f"cmd=({cmds[t,0]:+.2f},{cmds[t,1]:+.2f},{cmds[t,2]:+.2f}) | vy={v_b[1]:+.2f} wz={w_b[2]:+.2f}r/s FW={fw_m:.3f}m"
                        )
                    dr.text((8, 24), line2, fill=(238, 244, 252))
                    frames_by_cam[cam].append(np.asarray(img))

    renderer.close()
    return {"label": model_label, "frames": frames_by_cam, "fell": fell, "cum_yaw_deg": round(cum_yaw_deg, 2)}


def _compose_2x2(left_res: dict[str, Any], right_res: dict[str, Any], cam_top: str, cam_bot: str, out_path: Path) -> None:
    lt, lb = left_res["frames"][cam_top], left_res["frames"][cam_bot]
    rt, rb = right_res["frames"][cam_top], right_res["frames"][cam_bot]
    n = min(len(lt), len(lb), len(rt), len(rb))
    grid = []
    for i in range(n):
        top = np.concatenate([lt[i], rt[i]], axis=1)
        bot = np.concatenate([lb[i], rb[i]], axis=1)
        grid.append(np.concatenate([top, bot], axis=0))
    media.write_video(str(out_path), grid, fps=25)
    print(f"  [Saved] {out_path} ({len(grid)} frames @ 25 fps, {len(grid)/25:.1f}s)", flush=True)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Video 1: Real-Style 200 Hz Unloaded Gait (Front + Side): Stand -> fwd06 -> fwd08 -> bwd04 (20s)
    seg_gait = [
        ("STAND", 2.0, (0.0, 0.0, 0.0)),
        ("FWD 0.6", 6.0, (0.6, 0.0, 0.0)),
        ("FWD 0.8", 6.0, (0.8, 0.0, 0.0)),
        ("BWD -0.4", 6.0, (-0.4, 0.0, 0.0)),
    ]
    # Video 2: Real-Style 200 Hz Omnidirectional Symmetry (3/4 Iso + Front): Stand -> lat+ -> lat- -> turn+ -> turn- (22s)
    seg_omni = [
        ("STAND", 2.0, (0.0, 0.0, 0.0)),
        ("LAT LEFT +0.35", 5.0, (0.0, 0.35, 0.0)),
        ("LAT RIGHT -0.35", 5.0, (0.0, -0.35, 0.0)),
        ("TURN LEFT +0.60", 5.0, (0.0, 0.0, 0.60)),
        ("TURN RIGHT -0.60", 5.0, (0.0, 0.0, -0.60)),
    ]

    jobs = [
        (str(D_CKPT), "D_group_10500 (Ideal DR)", seg_gait, ("front_track", "side_track"), 7000, "gait"),
        (str(E_CKPT), "E_group_10500 (Real-Style DR)", seg_gait, ("front_track", "side_track"), 7000, "gait"),
        (str(D_CKPT), "D_group_10500 (Ideal DR)", seg_omni, ("iso_front_right", "front_track"), 7001, "omni"),
        (str(E_CKPT), "E_group_10500 (Real-Style DR)", seg_omni, ("iso_front_right", "front_track"), 7001, "omni"),
    ]
    print("=== Rendering 2 Real-Style 200 Hz Comparison Videos (4 parallel EGL workers) ===", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        res = pool.map(_render_policy_worker, jobs)

    p1 = OUT_DIR / "vid1_rs_unloaded_gait_d_vs_e_front_and_side.mp4"
    p2 = OUT_DIR / "vid2_rs_omni_symmetry_d_vs_e.mp4"
    _compose_2x2(res[0], res[1], "front_track", "side_track", p1)
    _compose_2x2(res[2], res[3], "iso_front_right", "front_track", p2)

    # Save 1 representative mid-clip snapshot from each video for instant visual QA
    for tag, r_l, r_r, c_t, c_b, f_idx in [
        ("vid1_preview_fwd08.png", res[0], res[1], "front_track", "side_track", 275),
        ("vid2_preview_lat_right.png", res[2], res[3], "iso_front_right", "front_track", 240),
    ]:
        top = np.concatenate([r_l["frames"][c_t][f_idx], r_r["frames"][c_t][f_idx]], axis=1)
        bot = np.concatenate([r_l["frames"][c_b][f_idx], r_r["frames"][c_b][f_idx]], axis=1)
        Image.fromarray(np.concatenate([top, bot], axis=0)).save(OUT_DIR / tag)

    print(f"[DONE in {time.perf_counter() - t0:.1f}s] Saved both videos to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
