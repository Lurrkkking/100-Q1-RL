#!/usr/bin/env python3
"""Render Step 3 2x2 Comparison Videos (25 fps, live HUD overlay: cmd, vel, yaw, pitch, status).

Outputs under `/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe/videos/`:
  1. `vid1_round0_vs_r1_vs_r2_target_bwd_and_omni60.mp4`:
       Rear 2.5 kg pendulum 60 s continuous omni switching (`D_group` vs `E_sym R0` vs `Round 1` vs `Round 2`).
  2. `vid2_old6_torso_stress_omni60_retention.mp4`:
       Hardest old condition `old6_torso_payload` 60 s omni switching (`D_group` vs `E_sym R0` vs `Round 1` vs `Round 2`).
  3. `vid3_sequential_multi_payload_front_and_rear.mp4`:
       Sequential multi-payload (Ext B) 2x2: Top=`Rear 2.5kg` (`E_sym R0` vs `Seq-MultiLoad`),
       Bottom=`Front-Coll 2.5kg` (`Round 2 pre-ExtB` vs `Seq-MultiLoad`).
"""
from __future__ import annotations

import argparse
import json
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
from q1_supermimic.continual.payload_eval import _quat_pitch_roll_yaw
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
)
from run_ppo_wm_predeploy_acceptance import load_lightweight_policy, make_acceptance_schedule
from step3_eval_and_collect import _paired_seed, apply_command_ramp, build_step3_mjmodel

D_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt")
E_SYM_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt")
STEP3_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe")
VID_DIR = STEP3_ROOT / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)


def _draw_hud(
    frame_rgb: np.ndarray,
    title: str,
    t_s: float,
    cmd: np.ndarray,
    vx: float,
    vy: float,
    yaw_deg: float,
    pitch_deg: float,
    fell: bool,
    fall_t_s: float | None,
) -> np.ndarray:
    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    w = img.width
    draw.rectangle([0, 0, w, 46], fill=(14, 18, 26))
    status_str = f"FALLEN @ {fall_t_s:.1f}s" if (fell and fall_t_s is not None) else "OK"
    status_col = (255, 90, 90) if fell else (95, 240, 130)
    line1 = f"{title}   t={t_s:4.1f}s   [{status_str}]"
    line2 = (
        f"cmd=({cmd[0]:+.2f},{cmd[1]:+.2f},{cmd[2]:+.2f})  "
        f"v=({vx:+.2f},{vy:+.2f})  yaw={yaw_deg:+5.1f}deg  pitch={pitch_deg:+4.1f}deg"
    )
    draw.text((8, 5), line1, fill=status_col)
    draw.text((8, 25), line2, fill=(235, 240, 248))
    return np.asarray(img, dtype=np.uint8)


def _render_pane_worker(args: tuple[Any, ...]) -> list[np.ndarray]:
    ckpt_path, title, condition, suite, regime, ramp_dv_dt, seed, width, height, stride = args
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)

    pol = load_lightweight_policy(Path(ckpt_path), device="cpu")
    cfg = RealStyleSimCfg(enabled=True)
    model = build_step3_mjmodel(condition, cfg=cfg, include_visuals=True)
    stepper = RealStyleQ1Stepper(model, cfg, seed=_paired_seed(condition, regime, int(seed)))
    stepper.reset()

    cmds_raw, n_steps = make_acceptance_schedule(suite, regime)
    cmds = apply_command_ramp(cmds_raw, max_dv_dt=ramp_dv_dt) if ramp_dv_dt is not None else cmds_raw

    h_len = int(pol.history_length)
    enc_len = int(pol.slow_enc.history_length)
    fast_len = int(pol.fast_enc.history_length)
    ctx_int = 24
    all_idx = torch.arange(1, dtype=torch.long)

    o0, e0, _, _ = stepper.get_onboard_obs(allow_stale=False)
    hist_np = np.repeat(o0[None, :], h_len, axis=0)[None, :, :].astype(np.float32)
    enc_np = np.repeat(e0[None, :], enc_len, axis=0)[None, :, :].astype(np.float32)
    mask_np = np.zeros((1, enc_len), dtype=bool)
    mask_np[:, -1] = True

    smoother = CausalContextSmoother(
        1, pol.slow_enc.output_dim,
        enabled=pol.slow_enc.cfg.context_smoothing_enabled,
        beta=pol.slow_enc.cfg.context_smoothing_beta,
        num_anchors=pol.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((1, pol.slow_enc.output_dim), dtype=torch.float32)

    renderer = mujoco.Renderer(model, height=height, width=width)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    cam.distance = 2.35
    cam.azimuth = 132.0
    cam.elevation = -16.0

    frames: list[np.ndarray] = []
    fell = False
    fall_t_s: float | None = None
    last_rgb: np.ndarray | None = None
    last_vx = 0.0
    last_vy = 0.0
    last_yaw_deg = 0.0
    last_pitch_deg = 0.0

    for t in range(n_steps):
        if not fell:
            if t > 0:
                hist_np[:, :-1] = hist_np[:, 1:]
                enc_np[:, :-1] = enc_np[:, 1:]
                mask_np[:, :-1] = mask_np[:, 1:]
                mask_np[:, -1] = True
                o72, e97, _, _ = stepper.get_onboard_obs(allow_stale=True)
                hist_np[0, -1] = o72
                enc_np[0, -1] = e97

            ht = torch.from_numpy(hist_np)
            et = torch.from_numpy(enc_np)
            mt = torch.from_numpy(mask_np)
            with torch.no_grad():
                if t == 0 or (t % ctx_int == 0):
                    z_raw = pol.slow_enc(et, mt).float()
                    z_slow = smoother.push_and_compute(all_idx, z_raw)
                z_fast = pol.fast_enc(et[:, -fast_len:], mt[:, -fast_len:]).float()
                obs_d = {
                    "history": ht,
                    "command": torch.from_numpy(cmds[t]).unsqueeze(0),
                    "context": torch.cat([z_slow, z_fast], dim=-1),
                }
                act = np.clip(pol.actor(obs_d)[0].float().numpy(), -pol.action_bound, pol.action_bound)
            so = stepper.step_50hz(act.astype(np.float64), action_scale=pol.action_scale, action_bound=pol.action_bound)
            R = _quat_to_rotmat(stepper.data.qpos[3:7])
            vb = R.T @ stepper.data.qvel[0:3]
            pitch_deg, _, yaw_rad = _quat_pitch_roll_yaw(stepper.data.qpos[3:7])
            last_vx, last_vy = float(vb[0]), float(vb[1])
            last_yaw_deg, last_pitch_deg = math.degrees(yaw_rad), float(pitch_deg)
            if so["terminated"]:
                fell = True
                fall_t_s = (t + 1) * 0.02

        if t % stride == 0:
            if (not fell) or (last_rgb is None):
                renderer.update_scene(stepper.data, camera=cam)
                last_rgb = renderer.render().copy()
            hud = _draw_hud(
                last_rgb, title, t * 0.02, cmds[t], last_vx, last_vy, last_yaw_deg, last_pitch_deg, fell, fall_t_s
            )
            frames.append(hud)

    renderer.close()
    return frames


def render_2x2_video(
    out_mp4: Path,
    panes: list[tuple[Path, str, str, str, str, float | None, int]],
    *,
    width: int = 560,
    height: int = 420,
    fps: int = 25,
) -> None:
    t0 = time.time()
    stride = max(1, int(round(50 / fps)))
    worker_args = [(str(p[0]), p[1], p[2], p[3], p[4], p[5], p[6], width, height, stride) for p in panes]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        pane_frames = list(pool.map(_render_pane_worker, worker_args))

    n_f = min(len(pf) for pf in pane_frames)
    grid_frames = []
    for k in range(n_f):
        top = np.concatenate([pane_frames[0][k], pane_frames[1][k]], axis=1)
        bot = np.concatenate([pane_frames[2][k], pane_frames[3][k]], axis=1)
        grid_frames.append(np.concatenate([top, bot], axis=0))

    media.write_video(str(out_mp4), grid_frames, fps=fps)
    # Save late-episode keyframe PNG (~92%) for direct visual verification
    mid_png = out_mp4.with_suffix(".preview.png")
    Image.fromarray(grid_frames[min(len(grid_frames) - 1, int(len(grid_frames) * 0.92))]).save(mid_png)
    print(f"[VIDEO OK] {out_mp4.name} ({len(grid_frames)} frames @ {fps}fps, {out_mp4.stat().st_size/1024:.0f} KB, {time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--vid1-ramp", type=float, default=None, help="Optional ramp dv/dt for vid1 (default: instant step omni60)")
    args = ap.parse_args()

    r1_j = json.loads((STEP3_ROOT / "task2_round1" / "audit" / "round1_eval20_summary.json").read_text(encoding="utf-8"))
    r2_j = json.loads((STEP3_ROOT / "task3_r2_ood_multiload" / "audit" / "round2_eval20_summary.json").read_text(encoding="utf-8"))
    eb_j = json.loads((STEP3_ROOT / "task3_r2_ood_multiload" / "audit" / "extB_sequential_multiload_audit.json").read_text(encoding="utf-8"))

    r1_ckpt = Path(r1_j["selected_r1_for_r2"]["ckpt"])
    r2_ckpt = Path(r2_j["selected_r2_best"]["ckpt"])
    eb_ckpt = Path(eb_j["selected_extB_best"]["ckpt"])

    # Video 1: Rear 2.5 kg omni60 (D_group vs E_sym R0 vs Round 1 vs Round 2)
    render_2x2_video(
        VID_DIR / "vid1_round0_vs_r1_vs_r2_target_bwd_and_omni60.mp4",
        [
            (D_CKPT, "D_group_10500 (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", args.vid1_ramp, args.seed),
            (E_SYM_CKPT, "E_sym Round 0 (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", args.vid1_ramp, args.seed),
            (r1_ckpt, "Round 1 Adapted (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", args.vid1_ramp, args.seed),
            (r2_ckpt, "Round 2 Adapted (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", args.vid1_ramp, args.seed),
        ],
    )

    # Video 2: Old-6 Torso Payload 60s omni60 retention (D_group vs E_sym R0 vs Round 1 vs Round 2)
    render_2x2_video(
        VID_DIR / "vid2_old6_torso_stress_omni60_retention.mp4",
        [
            (D_CKPT, "D_group_10500 (Old6 Torso)", "old6_torso_payload", "omni60", "omni60_switch", None, args.seed),
            (E_SYM_CKPT, "E_sym Round 0 (Old6 Torso)", "old6_torso_payload", "omni60", "omni60_switch", None, args.seed),
            (r1_ckpt, "Round 1 Adapted (Old6 Torso)", "old6_torso_payload", "omni60", "omni60_switch", None, args.seed),
            (r2_ckpt, "Round 2 Adapted (Old6 Torso)", "old6_torso_payload", "omni60", "omni60_switch", None, args.seed),
        ],
    )

    # Video 3: Sequential Multi-Payload (Ext B) on Rear 2.5kg & Front-Coll 2.5kg (omni60 instant step)
    render_2x2_video(
        VID_DIR / "vid3_sequential_multi_payload_front_and_rear.mp4",
        [
            (E_SYM_CKPT, "E_sym R0 (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", None, args.seed),
            (eb_ckpt, "Seq-MultiLoad ExtB (Rear 2.5kg)", "rear_pendulum_2p5kg", "omni60", "omni60_switch", None, args.seed),
            (r2_ckpt, "Round 2 pre-ExtB (Front-Coll 2.5kg)", "front_pendulum_coll_2p5kg", "omni60", "omni60_switch", None, args.seed),
            (eb_ckpt, "Seq-MultiLoad ExtB (Front-Coll 2.5kg)", "front_pendulum_coll_2p5kg", "omni60", "omni60_switch", None, args.seed),
        ],
    )


if __name__ == "__main__":
    main()
