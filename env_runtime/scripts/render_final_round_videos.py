#!/usr/bin/env python3
"""Render Final Round Payload & Gait Comparison Videos (CPU inference + EGL offscreen render)."""
from __future__ import annotations

import sys
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_gait_videos import build_vis_mjmodel, render_rollout

from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_URDF_PATH, build_q1_mjspec
from q1_supermimic.continual.payload_eval import make_command_schedule
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

FINAL_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation")
VID_DIR = FINAL_ROOT / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)


def build_vis_payload_model(mode: str, mass_kg: float = 2.5) -> mujoco.MjModel:
    spec = build_q1_mjspec(Q1_URDF_PATH, include_visuals=True)
    spec.compiler.fusestatic = False
    spec.option.timestep = 0.005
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
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=(40, 40, 0.1),
        material="bgm",
        friction=(0.8, 0.005, 0.0001),
        contype=1,
        conaffinity=1,
        condim=3,
    )
    spec.worldbody.add_light(
        name="l0", pos=(1.5, -1.5, 4.0), dir=(-0.25, 0.25, -1.0), diffuse=(0.85, 0.85, 0.85), castshadow=False
    )
    pel = spec.body("pelvis")
    pel.add_camera(
        name="side_track",
        pos=(0.05, -1.85, 0.30),
        xyaxes=(1, 0, 0, 0, 0.12, 0.99),
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    )
    for j in spec.joints:
        if j.name in Q1_CANONICAL_JOINT_NAMES:
            j.armature = 0.004

    wcoll = mode == "front_pendulum_coll"
    for body in spec.bodies:
        if body.name == "world":
            continue
        for g in body.geoms:
            if not g.name.endswith("_collision"):
                continue
            bn = body.name
            if bn in ("left_knee_link", "left_ankle_roll_link"):
                g.contype, g.conaffinity = 2, 5 | (256 if wcoll else 0)
            elif bn in ("right_knee_link", "right_ankle_roll_link"):
                g.contype, g.conaffinity = 4, 3 | (256 if wcoll else 0)
            elif bn == "left_elbow_link":
                g.contype, g.conaffinity = 8, 97
            elif bn == "right_elbow_link":
                g.contype, g.conaffinity = 16, 161
            elif bn == "pelvis":
                g.contype, g.conaffinity = 32, 25
            elif bn in ("left_hip_roll_link", "left_hip_yaw_link"):
                g.contype, g.conaffinity = 64, 9 | (256 if wcoll else 0)
            elif bn in ("right_hip_roll_link", "right_hip_yaw_link"):
                g.contype, g.conaffinity = 128, 17 | (256 if wcoll else 0)
            else:
                g.contype, g.conaffinity = 0, 1
            if bn in ("left_ankle_roll_link", "right_ankle_roll_link"):
                g.condim, g.priority, g.friction = 3, 1, (0.8, 0.005, 0.0001)

    torso = spec.body("torso_link")
    if mode == "rear_rigid":
        torso.add_geom(
            name="bracket",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(-0.03, 0.0, -0.02, -0.10, 0.0, -0.02),
            size=(0.012, 0, 0),
            rgba=(0.25, 0.25, 0.28, 1),
            mass=0.0,
            contype=0,
            conaffinity=0,
        )
        pb = torso.add_body(name="payload_body", pos=(-0.10, 0.0, -0.02))
        pb.explicitinertial = True
        pb.mass = mass_kg
        pb.inertia = (mass_kg * (0.14**2 + 0.14**2) / 12.0, mass_kg * (0.10**2 + 0.14**2) / 12.0, mass_kg * (0.10**2 + 0.14**2) / 12.0)
        pb.add_geom(
            name="payload_box",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=(0.05, 0.07, 0.07),
            rgba=(0.90, 0.20, 0.18, 0.95),
            mass=0.0,
            contype=0,
            conaffinity=0,
        )
    else:
        hx = -0.10 if mode == "rear_pendulum" else 0.08
        plen = 0.18 if mode == "rear_pendulum" else 0.26
        torso.add_geom(
            name="boom",
            type=mujoco.mjtGeom.mjGEOM_CAPSULE,
            fromto=(0.0, 0.0, 0.16, hx, 0.0, 0.16),
            size=(0.01, 0, 0),
            rgba=(0.25, 0.25, 0.28, 1),
            mass=0.0,
            contype=0,
            conaffinity=0,
        )
        piv = torso.add_body(name="pend_pivot", pos=(hx, 0.0, 0.16))
        piv.explicitinertial = True
        piv.mass = 0.02
        piv.inertia = (1e-4, 1e-4, 1e-4)
        piv.add_joint(name="pend_pitch_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 1, 0), damping=0.06, limited=True, range=(-0.95, 0.95))
        piv.add_joint(name="pend_roll_joint", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(1, 0, 0), damping=0.06, limited=True, range=(-0.95, 0.95))
        piv.add_geom(name="tether", type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=(0, 0, 0, 0, 0, -plen), size=(0.008, 0, 0), rgba=(0.95, 0.5, 0.1, 1), mass=0.0, contype=0, conaffinity=0)
        pb = piv.add_body(name="payload_body", pos=(0, 0, -plen))
        pb.explicitinertial = True
        pb.mass = mass_kg
        pb.inertia = (0.4 * mass_kg * 0.06 * 0.06,) * 3
        pb.add_geom(
            name="payload_geom",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=(0.06, 0, 0),
            rgba=(0.95, 0.25, 0.15, 1) if mode == "rear_pendulum" else (0.15, 0.72, 1.0, 1),
            mass=0.0,
            contype=256 if wcoll else 0,
            conaffinity=(2 | 4 | 64 | 128) if wcoll else 0,
        )
    return spec.compile()


def main() -> None:
    ckpts = {
        "D_group_pretrain": Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"),
        "D-Joint_s40": FINAL_ROOT / "checkpoints/D-Joint/ckpt_step040.pt",
        "D-JVP_s40": FINAL_ROOT / "checkpoints/D-JVP/ckpt_step040.pt",
        "D-Mirror-JVP_s40": FINAL_ROOT / "checkpoints/D-Mirror-JVP/ckpt_step040.pt",
    }
    bundles = {k: load_checkpoint_bundle(p, device="cpu") for k, p in ckpts.items()}

    cmd_fwd = make_command_schedule("fwd_05", 300)
    for mode, fname in (
        ("rear_rigid", "compare_final_rear_rigid_2p5kg_s40.mp4"),
        ("rear_pendulum", "compare_final_rear_pendulum_2p5kg_s40.mp4"),
        ("front_pendulum_coll", "compare_final_front_pendulum_coll_2p5kg_s40.mp4"),
    ):
        m = build_vis_payload_model(mode, mass_kg=2.5)
        panels = []
        for k in ("D_group_pretrain", "D-Joint_s40", "D-JVP_s40", "D-Mirror-JVP_s40"):
            fr = render_rollout(m, bundles[k], cmd_fwd, cameras=("side_track",), label=f"{k} ({mode})", width=400, height=300, device="cpu")["side_track"]
            panels.append(fr)
        # 2x2 grid video!
        grid = [
            np.concatenate([np.concatenate([p0, p1], axis=1), np.concatenate([p2, p3], axis=1)], axis=0)
            for p0, p1, p2, p3 in zip(*panels)
        ]
        out_p = VID_DIR / fname
        media.write_video(str(out_p), grid, fps=25)
        print(f"Saved {out_p}")

    # Also render unloaded fwd_06 front view 2x2 comparison (pretrain vs D-Joint_s40 vs D-JVP_s40 vs D-Mirror_s40)
    m_vis = build_vis_mjmodel()
    cmd_06 = np.zeros((300, 3), dtype=np.float32)
    cmd_06[:, 0] = 0.60
    panels_u = []
    for k in ("D_group_pretrain", "D-Joint_s40", "D-JVP_s40", "D-Mirror-JVP_s40"):
        fr = render_rollout(m_vis, bundles[k], cmd_06, cameras=("front_track",), label=f"{k} (unloaded fwd06)", width=400, height=300, device="cpu")["front_track"]
        panels_u.append(fr)
    grid_u = [
        np.concatenate([np.concatenate([p0, p1], axis=1), np.concatenate([p2, p3], axis=1)], axis=0)
        for p0, p1, p2, p3 in zip(*panels_u)
    ]
    out_u = VID_DIR / "compare_final_unloaded_gait_front_s40.mp4"
    media.write_video(str(out_u), grid_u, fps=25)
    print(f"Saved {out_u}")


if __name__ == "__main__":
    main()
