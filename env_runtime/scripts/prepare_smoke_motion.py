"""Prepare minimal real G1 29-DoF motion .npz from local MotionDecode CSV for SuperMimic P1 smoke test."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import axis_angle_from_quat, quat_conjugate, quat_mul, quat_slerp

SRC_CSV = Path(
    "/root/autodl-tmp/MotionDecode/samples/1.3.Basic_Gait_Category/"
    "1.3.3.Medium_Speed_Running_Sprinting/1.3.3.1.Moderate_speed_running/"
    "BG_Moderate_speed_running_00001.csv"
)
OUT_NPZ = Path("/root/autodl-tmp/supermimic_ws/env_runtime/datasets/g1_smoke_run_50hz.npz")

EXPECTED_G1_JOINTS = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]


def main() -> None:
    assert SRC_CSV.exists(), f"Missing source CSV: {SRC_CSV}"
    with SRC_CSV.open("r", encoding="utf-8") as f:
        header = [c.strip() for c in f.readline().strip().split(",")]

    csv_joints = [c.removeprefix("dof_").removesuffix("(rad)") for c in header[7:]]
    assert csv_joints == EXPECTED_G1_JOINTS, f"Joint mismatch:\n{csv_joints}\nvs\n{EXPECTED_G1_JOINTS}"
    assert header[:7] == [
        "root_pos_x(m)", "root_pos_y(m)", "root_pos_z(m)",
        "root_rot_w", "root_rot_x", "root_rot_y", "root_rot_z",
    ], f"Unexpected root header: {header[:7]}"

    # Load 120 Hz CSV, crop 2.0s..6.0s (4.0 s active running window = 481 frames @ 120Hz -> 201 frames @ 50Hz)
    raw = np.loadtxt(SRC_CSV, delimiter=",", skiprows=1, dtype=np.float32)
    input_fps = 120.0
    output_fps = 50.0
    start_idx = int(2.0 * input_fps)
    end_idx = min(raw.shape[0], int(6.0 * input_fps) + 1)
    seg = torch.from_numpy(raw[start_idx:end_idx])

    root_pos_in = seg[:, 0:3].clone()
    # Zero initial XY so robot starts near origin
    root_pos_in[:, :2] -= root_pos_in[0:1, :2]
    root_quat_in = seg[:, 3:7].clone()
    root_quat_in = root_quat_in / root_quat_in.norm(dim=-1, keepdim=True)
    dof_pos_in = seg[:, 7:36].clone()

    duration = (seg.shape[0] - 1) / input_fps
    out_dt = 1.0 / output_fps
    num_out = math.floor(duration / out_dt + 1e-6) + 1
    times = torch.arange(num_out, dtype=torch.float32) * out_dt
    phase = times / duration
    idx0 = (phase * (seg.shape[0] - 1)).floor().long()
    idx1 = torch.minimum(idx0 + 1, torch.tensor(seg.shape[0] - 1))
    blend = phase * (seg.shape[0] - 1) - idx0

    root_pos = root_pos_in[idx0] * (1.0 - blend[:, None]) + root_pos_in[idx1] * blend[:, None]
    dof_pos = dof_pos_in[idx0] * (1.0 - blend[:, None]) + dof_pos_in[idx1] * blend[:, None]
    root_quat = torch.stack(
        [quat_slerp(root_quat_in[idx0[i]], root_quat_in[idx1[i]], float(blend[i])) for i in range(num_out)],
        dim=0,
    )
    root_quat = root_quat / root_quat.norm(dim=-1, keepdim=True)

    root_lin_vel = torch.gradient(root_pos, spacing=out_dt, dim=0)[0]
    dof_vel = torch.gradient(dof_pos, spacing=out_dt, dim=0)[0]
    q_rel = quat_mul(root_quat[2:], quat_conjugate(root_quat[:-2]))
    omega = axis_angle_from_quat(q_rel) / (2.0 * out_dt)
    root_ang_vel = torch.cat([omega[:1], omega, omega[-1:]], dim=0)

    OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT_NPZ,
        fps=np.array([output_fps], dtype=np.float32),
        joint_names=np.array(EXPECTED_G1_JOINTS),
        joint_pos=dof_pos.numpy(),
        joint_vel=dof_vel.numpy(),
        root_pos_w=root_pos.numpy(),
        root_quat_w=root_quat.numpy(),
        root_lin_vel_w=root_lin_vel.numpy(),
        root_ang_vel_w=root_ang_vel.numpy(),
    )
    speed = root_lin_vel[:, :2].norm(dim=-1)
    print(f"[OK] Wrote {OUT_NPZ} ({OUT_NPZ.stat().st_size / 1024:.1f} KiB)")
    print(f"     frames={num_out}, fps={output_fps}, duration={duration:.2f}s, joints={dof_pos.shape[1]}")
    print(f"     root_z range=[{root_pos[:,2].min():.3f}, {root_pos[:,2].max():.3f}] m, "
          f"xy speed mean={speed.mean():.3f} m/s, max={speed.max():.3f} m/s")


if __name__ == "__main__":
    main()
