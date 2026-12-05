"""Playback trained Q1 SuperMimic (+ Fleet V1 Encoder) policy (MP4 video or Viser viewer)."""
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

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle


@dataclass
class PlayCliCfg:
    checkpoint: str
    mode: Literal["video", "viser"] = "video"
    output_video: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/q1_play.mp4"
    dr_preset: str | None = None
    vx: float = 0.6
    vy: float = 0.0
    wz: float = 0.0
    duration_s: float = 8.0
    device: str = "cuda:0"


@torch.no_grad()
def main() -> None:
    cli = tyro.cli(PlayCliCfg)
    b = load_checkpoint_bundle(Path(cli.checkpoint), cli.device)
    actor = b.actor
    base_cfg = b.env_cfg
    hist_len = b.history_length
    history_encoder = b.history_encoder
    fast_encoder = b.fast_encoder
    actor.eval()
    if history_encoder is not None:
        history_encoder.eval()
    if fast_encoder is not None:
        fast_encoder.eval()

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
        dr=Q1DRCfg(enabled=False, eval_preset=cli.dr_preset),
    )
    env = Q1VelocityEnv(env_cfg, device=cli.device)
    cmd = torch.tensor([[cli.vx, cli.vy, cli.wz]], device=cli.device)
    env.set_fixed_commands(cmd)
    obs = env.reset()
    hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)

    use_enc = history_encoder is not None
    use_fast = fast_encoder is not None
    enc_len = history_encoder.history_length if history_encoder is not None else 64
    fast_len = fast_encoder.history_length if fast_encoder is not None else 16
    ctx_interval = max(1, history_encoder.cfg.context_update_interval_steps) if history_encoder is not None else 24
    enc_hist = None
    enc_mask = None
    z_dyn = None
    z_fast = None
    ctx_smoother = None
    env0 = torch.zeros(1, dtype=torch.long, device=cli.device)
    if use_enc and history_encoder is not None:
        f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
        enc_hist = f0.unsqueeze(1).repeat(1, enc_len, 1)
        enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=cli.device)
        enc_mask[:, -1] = True
        z_dyn = torch.zeros((1, history_encoder.output_dim), device=cli.device)
        ctx_smoother = CausalContextSmoother(
            1,
            history_encoder.output_dim,
            enabled=history_encoder.cfg.context_smoothing_enabled,
            beta=history_encoder.cfg.context_smoothing_beta,
            num_anchors=history_encoder.cfg.context_smoothing_num_anchors,
            device=cli.device,
        )

    steps = int(round(cli.duration_s / env.step_dt))
    if cli.mode == "video":
        renderer = mujoco.Renderer(env.sim.mj_model, height=480, width=640)
        mj_data = mujoco.MjData(env.sim.mj_model)
        frames: list[np.ndarray] = []
        for s in range(steps):
            if use_enc and history_encoder is not None and enc_hist is not None and enc_mask is not None:
                if s % ctx_interval == 0:
                    z_raw = history_encoder(enc_hist, enc_mask)
                    z_dyn = ctx_smoother.push_and_compute(env0, z_raw) if ctx_smoother is not None else z_raw
                if use_fast and fast_encoder is not None:
                    z_fast = fast_encoder(enc_hist[:, -fast_len:, :], enc_mask[:, -fast_len:])
            td_f: dict[str, torch.Tensor] = {"history": hist, "command": cmd}
            if actor.phase_dim > 0:
                td_f["phase_clock"] = obs["phase_clock"]
            if actor.context_dim > 0 and z_dyn is not None:
                td_f["context"] = torch.cat([z_dyn, z_fast], dim=-1) if (use_fast and z_fast is not None) else z_dyn
            act = actor(TensorDict(td_f, batch_size=[1], device=cli.device))
            obs, _, term, trunc, _ = env.step(act)
            done_b = (term | trunc).bool()
            if hist_len > 1:
                shifted = torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                hist = torch.where(done_b.view(-1, 1, 1), obs["actor"].unsqueeze(1), shifted)
            else:
                hist = obs["actor"].unsqueeze(1)
            if use_enc and enc_hist is not None and enc_mask is not None:
                fn = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
                enc_hist = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
                reset_m = torch.zeros_like(enc_mask)
                reset_m[:, -1] = True
                enc_mask = torch.where(
                    done_b.unsqueeze(-1),
                    reset_m,
                    torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=cli.device)], dim=1),
                )
                if ctx_smoother is not None:
                    ctx_smoother.reset(done_b)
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
        print(f"[OK] Saved rollout video to {out_p} ({len(frames)} frames @ 25fps, dr={cli.dr_preset or 'nominal'})")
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
        s = 0
        while True:
            cmd[0, 0], cmd[0, 1], cmd[0, 2] = s_vx.value, s_vy.value, s_wz.value
            env.set_fixed_commands(cmd)
            if use_enc and history_encoder is not None and enc_hist is not None and enc_mask is not None:
                if s % ctx_interval == 0:
                    z_raw = history_encoder(enc_hist, enc_mask)
                    z_dyn = ctx_smoother.push_and_compute(env0, z_raw) if ctx_smoother is not None else z_raw
                if use_fast and fast_encoder is not None:
                    z_fast = fast_encoder(enc_hist[:, -fast_len:, :], enc_mask[:, -fast_len:])
            td_f = {"history": hist, "command": cmd}
            if actor.phase_dim > 0:
                td_f["phase_clock"] = obs["phase_clock"]
            if actor.context_dim > 0 and z_dyn is not None:
                td_f["context"] = torch.cat([z_dyn, z_fast], dim=-1) if (use_fast and z_fast is not None) else z_dyn
            act = actor(TensorDict(td_f, batch_size=[1], device=cli.device))
            obs, _, term, trunc, _ = env.step(act)
            done_b = (term | trunc).bool()
            if hist_len > 1:
                shifted = torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1)
                hist = torch.where(done_b.view(-1, 1, 1), obs["actor"].unsqueeze(1), shifted)
            else:
                hist = obs["actor"].unsqueeze(1)
            if use_enc and enc_hist is not None and enc_mask is not None:
                fn = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
                enc_hist = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
                reset_m = torch.zeros_like(enc_mask)
                reset_m[:, -1] = True
                enc_mask = torch.where(
                    done_b.unsqueeze(-1),
                    reset_m,
                    torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=cli.device)], dim=1),
                )
                if ctx_smoother is not None:
                    ctx_smoother.reset(done_b)
            mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
            mujoco.mj_forward(env.sim.mj_model, mj_data)
            scene.update(mj_data)
            s += 1
            time.sleep(env.step_dt)


if __name__ == "__main__":
    main()
