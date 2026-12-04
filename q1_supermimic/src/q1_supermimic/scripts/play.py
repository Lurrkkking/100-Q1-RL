"""Playback trained Q1 SuperMimic policy (offscreen MP4 video or Viser web viewer)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mediapy as media
import mujoco
import numpy as np
import torch
import tyro
from tensordict import TensorDict

from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import load_models_for_eval


@dataclass
class PlayCliCfg:
    checkpoint: str
    mode: Literal["video", "viser"] = "video"
    output_video: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/q1_play.mp4"
    vx: float = 0.6
    vy: float = 0.0
    wz: float = 0.0
    duration_s: float = 8.0
    device: str = "cuda:0"


@torch.no_grad()
def main() -> None:
    cli = tyro.cli(PlayCliCfg)
    actor, _, _, base_cfg, hist_len, _, _ = load_models_for_eval(Path(cli.checkpoint), cli.device)
    actor.eval()

    env_cfg = Q1VelocityEnvCfg(
        num_envs=1,
        physics_dt=base_cfg.physics_dt,
        decimation=base_cfg.decimation,
        episode_length_s=cli.duration_s + 2.0,
        use_ideal_pd=base_cfg.use_ideal_pd,
        include_visuals=True,
        action_scale=base_cfg.action_scale,
        action_bound=base_cfg.action_bound,
        init_pos_z=base_cfg.init_pos_z,
        reward=base_cfg.reward,
    )
    env = Q1VelocityEnv(env_cfg, device=cli.device)
    cmd = torch.tensor([[cli.vx, cli.vy, cli.wz]], device=cli.device)
    env.set_fixed_commands(cmd)
    obs = env.reset()
    hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)

    steps = int(round(cli.duration_s / env.step_dt))
    if cli.mode == "video":
        renderer = mujoco.Renderer(env.sim.mj_model, height=480, width=640)
        mj_data = mujoco.MjData(env.sim.mj_model)
        frames: list[np.ndarray] = []
        for s in range(steps):
            td = TensorDict(
                {"history": hist, "command": cmd, "phase_clock": obs["phase_clock"]},
                batch_size=[1],
                device=cli.device,
            )
            act = actor(td)
            obs, _, term, trunc, _ = env.step(act)
            if hist_len > 1:
                shifted = torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                hist = torch.where((term | trunc).view(-1, 1, 1), obs["actor"].unsqueeze(1), shifted)
            else:
                hist = obs["actor"].unsqueeze(1)
            if s % 2 == 0:
                mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                mj_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
                mujoco.mj_forward(env.sim.mj_model, mj_data)
                renderer.update_scene(mj_data, camera="robot/track")
                frames.append(renderer.render())
        out_p = Path(cli.output_video)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        media.write_video(str(out_p), frames, fps=25)
        renderer.close()
        print(f"[OK] Saved rollout video to {out_p} ({len(frames)} frames @ 25fps)")
    else:
        import time
        import viser
        from mjviser import ViserMujocoScene

        server = viser.ViserServer()
        mj_data = mujoco.MjData(env.sim.mj_model)
        scene = ViserMujocoScene.create(server, env.sim.mj_model)
        s_vx = server.gui.add_slider("vx (m/s)", -0.5, 1.0, 0.05, cli.vx)
        s_vy = server.gui.add_slider("vy (m/s)", -0.4, 0.4, 0.05, cli.vy)
        s_wz = server.gui.add_slider("wz (rad/s)", -0.8, 0.8, 0.05, cli.wz)
        print("[INFO] Viser viewer running; Ctrl-C to stop.")
        while True:
            cmd[0, 0], cmd[0, 1], cmd[0, 2] = s_vx.value, s_vy.value, s_wz.value
            env.set_fixed_commands(cmd)
            td = TensorDict(
                {"history": hist, "command": cmd, "phase_clock": obs["phase_clock"]},
                batch_size=[1],
                device=cli.device,
            )
            act = actor(td)
            obs, _, term, trunc, _ = env.step(act)
            if hist_len > 1:
                shifted = torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                hist = torch.where((term | trunc).view(-1, 1, 1), obs["actor"].unsqueeze(1), shifted)
            else:
                hist = obs["actor"].unsqueeze(1)
            mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            mujoco.mj_forward(env.sim.mj_model, mj_data)
            scene.update(mj_data)
            time.sleep(env.step_dt)


if __name__ == "__main__":
    main()
