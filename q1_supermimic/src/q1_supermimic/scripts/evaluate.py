"""Independent mjlab evaluation & open-loop WM audit for Q1 SuperMimic policies.

Evaluates:
- 5 velocity command regimes: stand, forward, backward, lateral, turn.
- Velocity tracking RMSE (vx, vy, wz), survival time, fall rate.
- Action rate, joint-limit saturation rate, torque saturation rate.
- Actual real-env task reward rate & optional AMP reward rate vs imagined reward rate (model exploitation check).
- WM 1-step, 8-step (0.16 s), and 16-step (0.32 s) open-loop prediction RMSE per channel.
- Optional offscreen MP4 rollout video using Q1 CAD visual meshes.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import mediapy as media
import mujoco
import numpy as np
import torch
import tyro
from supermimic.models import Dynamics
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.context_provider import NominalConstantContextProvider
from q1_supermimic.algo.q1_models import Q1TaskActor
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.amp.amp_module import AMPConfig, AMPModule
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv

EVAL_REGIMES: dict[str, tuple[float, float, float]] = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.60, 0.0, 0.0),
    "backward": (-0.35, 0.0, 0.0),
    "lateral_l": (0.0, 0.30, 0.0),
    "lateral_r": (0.0, -0.30, 0.0),
    "turn_l": (0.20, 0.0, 0.60),
    "turn_r": (0.0, 0.0, -0.60),
}


@torch.no_grad()
def evaluate_policy_and_wm(
    *,
    actor: Q1TaskActor,
    dynamics: Dynamics,
    context_provider: NominalConstantContextProvider,
    env_cfg: Q1VelocityEnvCfg,
    history_length: int,
    amp_module: AMPModule | None = None,
    device: str = "cuda:0",
    envs_per_regime: int = 8,
    eval_steps: int = 400,  # 8.0 s @ 50 Hz
    render_video_path: Path | None = None,
) -> dict:
    """Run independent deterministic evaluation in a fresh Q1 mjlab environment."""
    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    eval_cfg = Q1VelocityEnvCfg(
        num_envs=num_envs,
        physics_dt=env_cfg.physics_dt,
        decimation=env_cfg.decimation,
        episode_length_s=eval_steps * env_cfg.step_dt + 2.0,
        use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=(render_video_path is not None),
        action_scale=env_cfg.action_scale,
        action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z,
        reward=env_cfg.reward,
    )
    env = Q1VelocityEnv(eval_cfg, device=device)

    cmd_tensor = torch.zeros((num_envs, 3), device=device)
    for r_idx, rname in enumerate(regime_names):
        lo = r_idx * envs_per_regime
        hi = lo + envs_per_regime
        cmd_tensor[lo:hi] = torch.tensor(EVAL_REGIMES[rname], device=device)
    env.set_fixed_commands(cmd_tensor)
    obs = env.reset()

    actor.eval()
    dynamics.eval()
    if amp_module is not None:
        amp_module.eval()

    # Clean deterministic history (NO observation noise during eval)
    hist = obs["actor"].unsqueeze(1).repeat(1, history_length, 1)

    alive_mask = torch.ones(num_envs, dtype=torch.bool, device=device)
    surv_steps = torch.zeros(num_envs, dtype=torch.float32, device=device)
    vx_err_sq_sum = torch.zeros(num_envs, device=device)
    vy_err_sq_sum = torch.zeros(num_envs, device=device)
    wz_err_sq_sum = torch.zeros(num_envs, device=device)
    act_rate_sum = torch.zeros(num_envs, device=device)
    jlim_sat_sum = torch.zeros(num_envs, device=device)
    tau_sat_sum = torch.zeros(num_envs, device=device)
    task_rew_sum = torch.zeros(num_envs, device=device)
    amp_rew_sum = torch.zeros(num_envs, device=device)
    count_alive = torch.zeros(num_envs, device=device)

    # Record trajectory window for open-loop WM evaluation (steps 20..60)
    rec_states: list[torch.Tensor] = []
    rec_actions: list[torch.Tensor] = []
    rec_prev_actions: list[torch.Tensor] = []
    rec_actor_obs: list[torch.Tensor] = []
    rec_gait_phase: list[torch.Tensor] = []
    rec_alive: list[torch.Tensor] = []

    # Optional offscreen video renderer (CPU MjData mirror of env 0..N forward regime)
    renderer = None
    mj_data_vis = None
    video_frames: list[np.ndarray] = []
    vis_env_idx = envs_per_regime  # first 'forward' env
    if render_video_path is not None:
        renderer = mujoco.Renderer(env.sim.mj_model, height=480, width=640)
        mj_data_vis = mujoco.MjData(env.sim.mj_model)

    prev_amp_feat = (
        extract_q1_amp_features_from_full_state(obs["full_state"], env.fk, env.default_joint_pos)
        if (amp_module is not None and amp_module.cfg.enabled)
        else None
    )

    lo_j, hi_j = env.hard_joint_pos_limits.unbind(-1)
    mid_j = 0.5 * (lo_j + hi_j)
    half_j = 0.5 * (hi_j - lo_j)

    for step_idx in range(eval_steps):
        curr_full = obs["full_state"]
        curr_actor = obs["actor"]
        curr_phase = obs["gait_phase"]
        curr_clock = obs["phase_clock"]
        prev_act = env.last_action.clone()

        td = TensorDict(
            {"history": hist, "command": cmd_tensor, "phase_clock": curr_clock},
            batch_size=[num_envs],
            device=device,
        )
        actions = actor(td)

        if 20 <= step_idx < 60:
            rec_states.append(curr_full.clone())
            rec_actions.append(actions.clone())
            rec_prev_actions.append(prev_act.clone())
            rec_actor_obs.append(curr_actor.clone())
            rec_gait_phase.append(curr_phase.clone())
            rec_alive.append(alive_mask.clone())

        next_obs, reward, terminated, truncated, extras = env.step(actions)
        post_rep = extras["post_step_rep_state"]
        post_full = extras["post_step_full_state"]
        max_tau = extras["max_substep_torque"]

        v_b = post_rep[:, 4:7]
        w_b = post_rep[:, 7:10]
        qj = post_rep[:, 10:32]

        if prev_amp_feat is not None and amp_module is not None:
            curr_amp_feat = extract_q1_amp_features_from_full_state(post_full, env.fk, env.default_joint_pos)
            amp_r = amp_module.compute_reward(prev_amp_feat, curr_amp_feat, cmd_tensor, env.step_dt)
            prev_amp_feat = torch.where(
                (terminated | truncated).unsqueeze(-1),
                extract_q1_amp_features_from_full_state(next_obs["full_state"], env.fk, env.default_joint_pos),
                curr_amp_feat,
            )
        else:
            amp_r = torch.zeros_like(reward)

        m = alive_mask.float()
        surv_steps += m
        count_alive += m
        vx_err_sq_sum += m * ((v_b[:, 0] - cmd_tensor[:, 0]) ** 2)
        vy_err_sq_sum += m * ((v_b[:, 1] - cmd_tensor[:, 1]) ** 2)
        wz_err_sq_sum += m * ((w_b[:, 2] - cmd_tensor[:, 2]) ** 2)
        act_rate_sum += m * torch.norm(actions - prev_act, dim=-1)
        jlim_sat_sum += m * ((torch.abs(qj - mid_j) > 0.95 * half_j).float().mean(dim=-1))
        tau_sat_sum += m * ((max_tau >= 0.95 * env.effort_limits).float().mean(dim=-1))
        task_rew_sum += m * reward
        amp_rew_sum += m * amp_r

        # Freeze first-fall tracking per env
        alive_mask = alive_mask & ~terminated

        # Advance history
        if history_length > 1:
            shifted = torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1)
            done_mask = (terminated | truncated).view(-1, 1, 1)
            hist = torch.where(done_mask, next_obs["actor"].unsqueeze(1), shifted)
        else:
            hist = next_obs["actor"].unsqueeze(1)
        obs = next_obs

        if renderer is not None and mj_data_vis is not None and step_idx % 2 == 0 and step_idx < 300:
            # Render 25 fps (every 2nd 50 Hz step) for 6 s
            mj_data_vis.qpos[:] = env.sim.data.qpos[vis_env_idx].cpu().numpy()
            mj_data_vis.qvel[:] = env.sim.data.qvel[vis_env_idx].cpu().numpy()
            mujoco.mj_forward(env.sim.mj_model, mj_data_vis)
            renderer.update_scene(mj_data_vis, camera="robot/track")
            video_frames.append(renderer.render())

    if renderer is not None and render_video_path is not None and video_frames:
        render_video_path.parent.mkdir(parents=True, exist_ok=True)
        media.write_video(str(render_video_path), video_frames, fps=25)
        renderer.close()

    # Aggregate per-regime metrics
    denom = count_alive.clamp(min=1.0)
    per_regime = {}
    for r_idx, rname in enumerate(regime_names):
        lo = r_idx * envs_per_regime
        hi = lo + envs_per_regime
        sl = slice(lo, hi)
        per_regime[rname] = {
            "cmd": list(EVAL_REGIMES[rname]),
            "fall_rate": round(float((~alive_mask[sl]).float().mean().item()), 4),
            "survival_s": round(float(surv_steps[sl].mean().item() * env.step_dt), 3),
            "vx_rmse": round(float(torch.sqrt(vx_err_sq_sum[sl].sum() / denom[sl].sum()).item()), 4),
            "vy_rmse": round(float(torch.sqrt(vy_err_sq_sum[sl].sum() / denom[sl].sum()).item()), 4),
            "wz_rmse": round(float(torch.sqrt(wz_err_sq_sum[sl].sum() / denom[sl].sum()).item()), 4),
            "action_rate_l2": round(float((act_rate_sum[sl] / denom[sl]).mean().item()), 4),
            "joint_limit_sat_pct": round(float((jlim_sat_sum[sl] / denom[sl]).mean().item() * 100.0), 3),
            "torque_sat_pct": round(float((tau_sat_sum[sl] / denom[sl]).mean().item() * 100.0), 3),
            "real_task_reward_rate": round(float((task_rew_sum[sl] / denom[sl]).mean().item() / env.step_dt), 4),
            "real_amp_reward_rate": round(float((amp_rew_sum[sl] / denom[sl]).mean().item() / env.step_dt), 4),
        }

    overall = {
        "fall_rate": round(float((~alive_mask).float().mean().item()), 4),
        "survival_s": round(float(surv_steps.mean().item() * env.step_dt), 3),
        "vx_rmse": round(float(torch.sqrt(vx_err_sq_sum.sum() / denom.sum()).item()), 4),
        "vy_rmse": round(float(torch.sqrt(vy_err_sq_sum.sum() / denom.sum()).item()), 4),
        "wz_rmse": round(float(torch.sqrt(wz_err_sq_sum.sum() / denom.sum()).item()), 4),
        "lin_xy_rmse": round(float(torch.sqrt((vx_err_sq_sum.sum() + vy_err_sq_sum.sum()) / (2.0 * denom.sum())).item()), 4),
        "action_rate_l2": round(float((act_rate_sum / denom).mean().item()), 4),
        "joint_limit_sat_pct": round(float((jlim_sat_sum / denom).mean().item() * 100.0), 3),
        "torque_sat_pct": round(float((tau_sat_sum / denom).mean().item() * 100.0), 3),
        "real_task_reward_rate": round(float((task_rew_sum / denom).mean().item() / env.step_dt), 4),
        "real_amp_reward_rate": round(float((amp_rew_sum / denom).mean().item() / env.step_dt), 4),
    }

    # Open-loop WM prediction audit (1-step, 8-step, 16-step) + Imagined vs Real reward gap!
    wm_audit = {}
    if len(rec_states) >= 20:
        states_seq = torch.stack(rec_states, dim=1)       # (N, T, 57)
        actions_seq = torch.stack(rec_actions, dim=1)     # (N, T, 22)
        alive_seq = torch.stack(rec_alive, dim=1)         # (N, T)
        valid_env = alive_seq[:, :17].all(dim=1)
        if valid_env.any():
            s_v = states_seq[valid_env]
            a_v = actions_seq[valid_env]
            n_v = s_v.shape[0]
            ctx_v = context_provider.get_context(n_v, device)
            gt_rep = compute_gencoord_state(s_v)
            aux = s_v[:, 0, :7]
            rep = gt_rep[:, 0]
            preds = []
            for k in range(16):
                aux, rep = dynamics(rep, a_v[:, k], aux, ctx_v)
                preds.append(rep)
            pred_seq = torch.stack(preds, dim=1)  # (n_v, 16, 54)
            gt_next = gt_rep[:, 1:17]

            for h in (1, 8, 16):
                pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[:, :h])
                gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[:, :h])
                wm_audit[f"open_loop_h{h}"] = {
                    "height_rmse_m": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item()), 5),
                    "ori_g_rmse": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
                    "lin_vel_rmse_mps": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                    "ang_vel_rmse_rps": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
                    "joint_pos_rmse_rad": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                    "joint_vel_rmse_rps": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
                }

            # Imagined closed-loop reward rate from the same start states (exploitation check!)
            rep_obj = make_q1_gencoord_representation(
                env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, eval_cfg.decimation, device
            )
            wm_env = TaskWorldModelEnv(
                dynamics=dynamics,
                representation=rep_obj,
                fk=env.fk,
                default_joint_pos=env.default_joint_pos,
                soft_joint_pos_limits=env.soft_joint_pos_limits,
                posture_weights=env.posture_weights,
                reward_cfg=eval_cfg.reward,
                history_length=history_length,
                amp_module=amp_module,
                use_phase_clock_obs=(actor.phase_dim > 0),
            )
            start_idx = max(0, history_length - 1)
            start_batch = TensorDict(
                {
                    "state": s_v[:, start_idx],
                    "prev_action": torch.stack(rec_prev_actions, dim=1)[valid_env, start_idx],
                    "command": cmd_tensor[valid_env],
                    "gait_phase": torch.stack(rec_gait_phase, dim=1)[valid_env, start_idx],
                    "sim_ctx": ctx_v,
                },
                batch_size=[n_v],
                device=device,
            )
            if history_length > 1:
                sw = torch.stack(rec_actor_obs, dim=1)[valid_env, :history_length]
                start_batch = start_batch.set("sensor_window", sw).set(
                    "pad_mask", torch.zeros((n_v, history_length), dtype=torch.bool, device=device)
                )
            obs_i = wm_env.reset(start_batch)
            img_task_sum = 0.0
            img_amp_sum = 0.0
            for _ in range(16):
                a_i = actor(obs_i)
                obs_i, _, _, tr, ar = wm_env.step(a_i)
                img_task_sum += float(tr.mean().item())
                img_amp_sum += float(ar.mean().item())
            img_task_rate = img_task_sum / (16 * env.step_dt)
            img_amp_rate = img_amp_sum / (16 * env.step_dt)
            wm_audit["imagined_task_reward_rate_h16"] = round(img_task_rate, 4)
            wm_audit["imagined_amp_reward_rate_h16"] = round(img_amp_rate, 4)
            wm_audit["imagination_minus_real_task_gap"] = round(
                img_task_rate - overall["real_task_reward_rate"], 4
            )

    env.close()
    return {
        "overall": overall,
        "per_regime": per_regime,
        "wm_open_loop_audit": wm_audit,
        "video_path": str(render_video_path) if render_video_path is not None else None,
    }


@dataclass
class EvalCliCfg:
    checkpoint: str
    output_json: str | None = None
    video_path: str | None = None
    envs_per_regime: int = 8
    eval_steps: int = 400
    device: str = "cuda:0"


def load_models_for_eval(ckpt_path: Path, device: str = "cuda:0"):
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = payload["config"]
    env_d = cfg_d["env"]
    from q1_supermimic.env.task_reward import Q1TaskRewardCfg

    rew_cfg = Q1TaskRewardCfg(**env_d["reward"])
    env_cfg = Q1VelocityEnvCfg(
        num_envs=1,
        physics_dt=env_d["physics_dt"],
        decimation=env_d["decimation"],
        use_ideal_pd=env_d["use_ideal_pd"],
        action_scale=env_d["action_scale"],
        action_bound=env_d["action_bound"],
        init_pos_z=env_d["init_pos_z"],
        reward=rew_cfg,
    )
    # Build tiny env to obtain representation metadata
    tmp_env = Q1VelocityEnv(env_cfg, device=device)
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        device,
    )
    ctx = NominalConstantContextProvider(int(cfg_d["context_dim"])).to(device)
    ctx.load_state_dict(payload["context_provider"])
    dyn = Dynamics(
        representation=rep,
        num_actions=22,
        sim_ctx_dim=ctx.output_dim,
        action_scale=tmp_env.action_scale,
        action_offset=tmp_env.action_offset,
        hidden_dims=tuple(cfg_d["dynamics_hidden_dims"]),
    ).to(device)
    dyn.load_state_dict(payload["dynamics"])

    hist_len = int(cfg_d["history_length"])
    if "use_phase_clock_obs" in cfg_d:
        use_phase_clock_obs = bool(cfg_d["use_phase_clock_obs"])
    else:
        # Backward-compat with legacy v1/v2 checkpoints without explicit key
        use_phase_clock_obs = int(payload["actor"]["cmd_encoder.0.weight"].shape[1]) > 3
    actor = Q1TaskActor(
        obs_dim=72,
        cmd_dim=3,
        action_dim=22,
        history_length=hist_len,
        hidden_dims=tuple(cfg_d["actor_hidden_dims"]),
        action_bound=env_cfg.action_bound,
        phase_dim=2 if use_phase_clock_obs else 0,
    ).to(device)
    actor.load_state_dict(payload["actor"])

    amp_module = None
    if cfg_d.get("amp", {}).get("enabled", False) and "amp_module" in payload:
        amp_d = dict(cfg_d["amp"])
        amp_d["expert_paths"] = tuple(amp_d["expert_paths"])
        amp_d["hidden_dims"] = tuple(amp_d["hidden_dims"])
        amp_module = AMPModule(AMPConfig(**amp_d), device=device)
        amp_module.load_state_dict(payload["amp_module"])

    tmp_env.close()
    return actor, dyn, ctx, env_cfg, hist_len, amp_module, payload.get("counters", {})


def main() -> None:
    cli = tyro.cli(EvalCliCfg)
    ckpt = Path(cli.checkpoint)
    actor, dyn, ctx, env_cfg, hist_len, amp_module, counters = load_models_for_eval(ckpt, cli.device)
    res = evaluate_policy_and_wm(
        actor=actor,
        dynamics=dyn,
        context_provider=ctx,
        env_cfg=env_cfg,
        history_length=hist_len,
        amp_module=amp_module,
        device=cli.device,
        envs_per_regime=cli.envs_per_regime,
        eval_steps=cli.eval_steps,
        render_video_path=Path(cli.video_path) if cli.video_path else None,
    )
    res["checkpoint"] = str(ckpt)
    res["counters"] = counters
    text = json.dumps(res, indent=2)
    print(text)
    if cli.output_json:
        out_p = Path(cli.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text)


if __name__ == "__main__":
    main()
