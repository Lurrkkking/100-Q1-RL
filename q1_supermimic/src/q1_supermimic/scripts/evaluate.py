"""Independent mjlab evaluation & open-loop WM audit for Q1 SuperMimic (+ Fleet V1 Encoder).

Supports:
- 7 velocity regimes (stand, forward, backward, lateral_l/r, turn_l/r) + optional dynamic cmd switch.
- Deterministic DR eval presets (nominal, friction_low/high, torso/arm/leg payload, heldout_*).
- Sample-and-hold 24-step History Context Encoder inference (with Correct / Zero / Shuffled modes).
- WM 1 / 8 / 16 / 24-step open-loop prediction RMSE per channel + imagined-vs-real reward gap.
- Optional offscreen MP4 rollout video.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mediapy as media
import mujoco
import numpy as np
import torch
import tyro
from supermimic.models import Dynamics
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.context_provider import NominalConstantContextProvider
from q1_supermimic.algo.history_encoder import (
    CausalContextSmoother,
    FastContextEncoder,
    FastEncoderCfg,
    HistoryContextEncoder,
    HistoryEncoderCfg,
)
from q1_supermimic.algo.q1_models import FastLatentDynamics, FastLatentDynamicsCfg, Q1TaskActor
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.amp.amp_module import AMPConfig, AMPModule
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_reward import Q1TaskRewardCfg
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
    history_encoder: HistoryContextEncoder | None = None,
    fast_encoder: FastContextEncoder | None = None,
    latent_dynamics: FastLatentDynamics | None = None,
    amp_module: AMPModule | None = None,
    device: str = "cuda:0",
    envs_per_regime: int = 8,
    eval_steps: int = 400,  # 8.0 s @ 50 Hz
    dr_preset: str | None = None,
    context_mode: Literal["correct", "zero", "shuffled"] = "correct",
    fast_context_mode: Literal["correct", "zero", "frozen", "shuffled"] = "correct",
    override_context: torch.Tensor | None = None,
    dynamic_cmd_switch: bool = False,
    render_video_path: Path | None = None,
) -> dict:
    """Run independent deterministic evaluation in a fresh Q1 mjlab environment."""
    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    eval_dr = Q1DRCfg(enabled=False, eval_preset=dr_preset) if dr_preset is not None else Q1DRCfg(enabled=False)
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
        dr=eval_dr,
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
    if history_encoder is not None:
        history_encoder.eval()
    if fast_encoder is not None:
        fast_encoder.eval()
    if latent_dynamics is not None:
        latent_dynamics.eval()
    if amp_module is not None:
        amp_module.eval()

    # Clean deterministic actor history (NO observation noise during eval)
    hist = obs["actor"].unsqueeze(1).repeat(1, history_length, 1)

    # Sample-and-hold (+ optional V2b causal smoothing) 64-frame Slow Encoder + 50 Hz 16-frame Fast Encoder
    use_enc = history_encoder is not None
    use_fast = fast_encoder is not None
    enc_len = history_encoder.history_length if history_encoder is not None else 64
    fast_len = fast_encoder.history_length if fast_encoder is not None else 16
    ctx_interval = max(1, history_encoder.cfg.context_update_interval_steps) if history_encoder is not None else 24
    enc_hist = None
    enc_mask = None
    z_dyn = None
    z_fast: torch.Tensor | None = None
    z_fast_frozen_ref: torch.Tensor | None = None
    ctx_smoother = None
    all_env_ids = torch.arange(num_envs, device=device, dtype=torch.long)
    if use_enc and history_encoder is not None:
        f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
        enc_hist = f0.unsqueeze(1).repeat(1, enc_len, 1)
        enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
        enc_mask[:, -1] = True
        z_dyn = torch.zeros((num_envs, history_encoder.output_dim), device=device)
        if use_fast and fast_encoder is not None:
            z_fast = torch.zeros((num_envs, fast_encoder.output_dim), device=device)
        ctx_smoother = CausalContextSmoother(
            num_envs,
            history_encoder.output_dim,
            enabled=history_encoder.cfg.context_smoothing_enabled,
            beta=history_encoder.cfg.context_smoothing_beta,
            num_anchors=history_encoder.cfg.context_smoothing_num_anchors,
            device=device,
        )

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

    # Record trajectory window for open-loop WM evaluation (steps 72..120 -> full 64-frame history!)
    wm_rec_start = min(max(72, enc_len), max(20, eval_steps - 32))
    wm_rec_end = min(wm_rec_start + 30, eval_steps)
    rec_states: list[torch.Tensor] = []
    rec_actions: list[torch.Tensor] = []
    rec_prev_actions: list[torch.Tensor] = []
    rec_actor_obs: list[torch.Tensor] = []
    rec_gait_phase: list[torch.Tensor] = []
    rec_alive: list[torch.Tensor] = []
    rec_z_at_start: torch.Tensor | None = None
    rec_z_fast_seq: list[torch.Tensor] = []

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

    # Optional dynamic command switching schedule (for P9.C multi-dynamics robustness)
    switch_schedule = [
        (0, (0.60, 0.0, 0.0)),
        (100, (0.0, 0.30, 0.0)),
        (200, (0.20, 0.0, 0.60)),
        (300, (-0.35, 0.0, 0.0)),
    ]

    for step_idx in range(eval_steps):
        if dynamic_cmd_switch:
            for s_t, c_val in switch_schedule:
                if step_idx == s_t:
                    cmd_tensor[:] = torch.tensor(c_val, device=device)
                    env.set_fixed_commands(cmd_tensor)

        curr_full = obs["full_state"]
        curr_actor = obs["actor"]
        curr_phase = obs["gait_phase"]
        curr_clock = obs["phase_clock"]
        prev_act = env.last_action.clone()

        # Sample-and-hold Slow Dynamics Context update every `ctx_interval` steps
        if use_enc and history_encoder is not None and enc_hist is not None and enc_mask is not None and z_dyn is not None:
            if step_idx % ctx_interval == 0:
                if override_context is not None and not use_fast:
                    z_dyn = override_context.to(device=device, dtype=torch.float32)
                    if z_dyn.shape[0] == 1:
                        z_dyn = z_dyn.expand(num_envs, -1).contiguous()
                elif context_mode == "zero":
                    z_dyn.zero_()
                else:
                    z_new = history_encoder(enc_hist, enc_mask)
                    if context_mode == "shuffled":
                        perm = torch.roll(torch.arange(num_envs, device=device), shifts=envs_per_regime)
                        z_new = z_new[perm]
                    z_dyn = ctx_smoother.push_and_compute(all_env_ids, z_new) if ctx_smoother is not None else z_new

            # 50 Hz Fast Context update every control step (Fleet V3)
            if use_fast and fast_encoder is not None:
                z_fast_raw = fast_encoder(enc_hist[:, -fast_len:, :], enc_mask[:, -fast_len:])
                if fast_context_mode == "zero":
                    z_fast = torch.zeros_like(z_fast_raw)
                elif fast_context_mode == "frozen":
                    # Freeze fast context at the first steady-state refresh (or step 72 / step 0)
                    if z_fast_frozen_ref is None or step_idx == min(72, eval_steps // 4):
                        z_fast_frozen_ref = z_fast_raw.clone()
                    z_fast = z_fast_frozen_ref
                elif fast_context_mode == "shuffled":
                    perm = torch.roll(torch.arange(num_envs, device=device), shifts=envs_per_regime)
                    z_fast = z_fast_raw[perm]
                else:
                    z_fast = z_fast_raw

        td_fields: dict[str, torch.Tensor] = {"history": hist, "command": cmd_tensor}
        if actor.phase_dim > 0:
            td_fields["phase_clock"] = curr_clock
        if actor.context_dim > 0 and z_dyn is not None:
            if use_fast and z_fast is not None:
                if override_context is not None:
                    z_ov_all = override_context.to(device=device, dtype=torch.float32)
                    td_fields["context"] = z_ov_all.expand(num_envs, -1).contiguous() if z_ov_all.shape[0] == 1 else z_ov_all
                else:
                    td_fields["context"] = torch.cat([z_dyn, z_fast], dim=-1)
            else:
                td_fields["context"] = z_dyn
        td = TensorDict(td_fields, batch_size=[num_envs], device=device)
        actions = actor(td)

        if wm_rec_start <= step_idx < wm_rec_end:
            if step_idx == wm_rec_start and use_enc and history_encoder is not None and enc_hist is not None and enc_mask is not None:
                if context_mode == "zero":
                    rec_z_at_start = torch.zeros((num_envs, history_encoder.output_dim), device=device)
                elif override_context is not None and not use_fast:
                    z_ov = override_context.to(device=device, dtype=torch.float32)
                    rec_z_at_start = z_ov.expand(num_envs, -1).clone() if z_ov.shape[0] == 1 else z_ov.clone()
                elif ctx_smoother is not None and ctx_smoother.enabled:
                    rec_z_at_start = z_dyn.clone()
                else:
                    rec_z_at_start = z_dyn.clone() if z_dyn is not None else history_encoder(enc_hist, enc_mask).clone()
            if use_fast and fast_encoder is not None and enc_hist is not None and enc_mask is not None:
                # Record true 50 Hz fast latent at every step in the WM audit window
                rec_z_fast_seq.append(fast_encoder(enc_hist[:, -fast_len:, :], enc_mask[:, -fast_len:]).clone())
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

        alive_mask = alive_mask & ~terminated
        done_b = (terminated | truncated).bool()

        # Advance actor proprio history
        if history_length > 1:
            shifted = torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1)
            hist = torch.where(done_b.view(-1, 1, 1), next_obs["actor"].unsqueeze(1), shifted)
        else:
            hist = next_obs["actor"].unsqueeze(1)

        # Advance 64-frame encoder history & validity mask
        if use_enc and enc_hist is not None and enc_mask is not None:
            f_next = torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], dim=-1)
            shifted_eh = torch.cat([enc_hist[:, 1:], f_next.unsqueeze(1)], dim=1)
            enc_hist = torch.where(done_b.view(-1, 1, 1), f_next.unsqueeze(1), shifted_eh)
            ones_col = torch.ones((num_envs, 1), dtype=torch.bool, device=device)
            shifted_em = torch.cat([enc_mask[:, 1:], ones_col], dim=1)
            reset_em = torch.zeros_like(enc_mask)
            reset_em[:, -1] = True
            enc_mask = torch.where(done_b.unsqueeze(-1), reset_em, shifted_em)
            if ctx_smoother is not None:
                ctx_smoother.reset(done_b)

        obs = next_obs

        if renderer is not None and mj_data_vis is not None and step_idx % 2 == 0 and step_idx < 300:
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

    # Open-loop WM prediction audit (1, 8, 16, 24 steps) + Imagined vs Real reward gap
    wm_audit = {}
    if len(rec_states) >= 25:
        states_seq = torch.stack(rec_states, dim=1)
        actions_seq = torch.stack(rec_actions, dim=1)
        alive_seq = torch.stack(rec_alive, dim=1)
        valid_env = alive_seq[:, :25].all(dim=1)
        if valid_env.any():
            s_v = states_seq[valid_env]
            a_v = actions_seq[valid_env]
            n_v = s_v.shape[0]
            ctx_v = rec_z_at_start[valid_env] if rec_z_at_start is not None else context_provider.get_context(n_v, device)
            gt_rep = compute_gencoord_state(s_v)
            aux = s_v[:, 0, :7]
            rep = gt_rep[:, 0]
            preds = []
            preds_zf = []
            use_sf_wm = use_fast and latent_dynamics is not None and len(rec_z_fast_seq) >= 25
            zf_gt_seq = torch.stack(rec_z_fast_seq, dim=1)[valid_env] if use_sf_wm else None
            zf_cur = zf_gt_seq[:, 0].clone() if zf_gt_seq is not None else None
            for k in range(24):
                if use_sf_wm and latent_dynamics is not None and zf_cur is not None:
                    ctx_step = torch.cat([ctx_v, zf_cur], dim=-1)
                    next_aux, next_rep = dynamics(rep, a_v[:, k], aux, ctx_step)
                    next_zf = latent_dynamics(rep, a_v[:, k], ctx_v, zf_cur)
                    aux, rep, zf_cur = next_aux, next_rep, next_zf
                    preds_zf.append(zf_cur)
                else:
                    aux, rep = dynamics(rep, a_v[:, k], aux, ctx_v)
                preds.append(rep)
            pred_seq = torch.stack(preds, dim=1)  # (n_v, 24, 54)
            gt_next = gt_rep[:, 1:25]
            pred_zf_seq = torch.stack(preds_zf, dim=1) if preds_zf else None

            for h in (1, 8, 16, 24):
                pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[:, :h])
                gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[:, :h])
                entry = {
                    "height_rmse_m": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item()), 5),
                    "ori_g_rmse": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
                    "lin_vel_rmse_mps": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                    "ang_vel_rmse_rps": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
                    "joint_pos_rmse_rad": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                    "joint_vel_rmse_rps": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
                }
                if pred_zf_seq is not None and zf_gt_seq is not None:
                    entry["fast_latent_rmse"] = round(
                        float(torch.sqrt(((pred_zf_seq[:, :h] - zf_gt_seq[:, 1 : 1 + h]) ** 2).mean()).item()),
                        5,
                    )
                wm_audit[f"open_loop_h{h}"] = entry

            # Imagined closed-loop reward rate from the same start states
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
                actor_uses_context=(actor.context_dim > 0),
                latent_dynamics=latent_dynamics if use_sf_wm else None,
            )
            start_idx = max(0, history_length - 1)
            sb_fields: dict[str, torch.Tensor] = {
                "state": s_v[:, start_idx],
                "prev_action": torch.stack(rec_prev_actions, dim=1)[valid_env, start_idx],
                "command": cmd_tensor[valid_env],
                "gait_phase": torch.stack(rec_gait_phase, dim=1)[valid_env, start_idx],
                "sim_ctx": ctx_v,
            }
            if use_sf_wm and zf_gt_seq is not None:
                sb_fields["z_slow"] = ctx_v
                sb_fields["z_fast"] = zf_gt_seq[:, start_idx]
                sb_fields["sim_ctx"] = torch.cat([ctx_v, zf_gt_seq[:, start_idx]], dim=-1)
            start_batch = TensorDict(sb_fields, batch_size=[n_v], device=device)
            if history_length > 1:
                sw = torch.stack(rec_actor_obs, dim=1)[valid_env, :history_length]
                start_batch = start_batch.set("sensor_window", sw).set(
                    "pad_mask", torch.zeros((n_v, history_length), dtype=torch.bool, device=device)
                )
            obs_i = wm_env.reset(start_batch)
            img_task_sum = 0.0
            img_amp_sum = 0.0
            for _ in range(24):
                a_i = actor(obs_i)
                obs_i, _, _, tr, ar = wm_env.step(a_i)
                img_task_sum += float(tr.mean().item())
                img_amp_sum += float(ar.mean().item())
            img_task_rate = img_task_sum / (24 * env.step_dt)
            img_amp_rate = img_amp_sum / (24 * env.step_dt)
            wm_audit["imagined_task_reward_rate_h24"] = round(img_task_rate, 4)
            wm_audit["imagined_amp_reward_rate_h24"] = round(img_amp_rate, 4)
            wm_audit["imagination_minus_real_task_gap"] = round(
                img_task_rate - overall["real_task_reward_rate"], 4
            )

    env.close()
    return {
        "dr_preset": dr_preset or "nominal",
        "context_mode": context_mode,
        "fast_context_mode": fast_context_mode if use_fast else "none",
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
    dr_preset: str | None = None
    context_mode: Literal["correct", "zero", "shuffled"] = "correct"
    fast_context_mode: Literal["correct", "zero", "frozen", "shuffled"] = "correct"
    dynamic_cmd_switch: bool = False
    envs_per_regime: int = 8
    eval_steps: int = 400
    device: str = "cuda:0"


@dataclass
class EvalModelBundle:
    """Loaded checkpoint bundle supporting V1, V2, and V3 (Slow-Fast) models."""

    actor: Q1TaskActor
    dynamics: Dynamics
    context_provider: NominalConstantContextProvider
    env_cfg: Q1VelocityEnvCfg
    history_length: int
    amp_module: AMPModule | None
    counters: dict
    history_encoder: HistoryContextEncoder | None
    fast_encoder: FastContextEncoder | None = None
    latent_dynamics: FastLatentDynamics | None = None
    config: dict | None = None


def load_checkpoint_bundle(ckpt_path: Path, device: str = "cuda:0") -> EvalModelBundle:
    """Load full V1/V2/V3 checkpoint bundle (including optional V3 Fast Encoder & Latent Dynamics)."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = payload["config"]
    env_d = cfg_d["env"]

    rew_dict = dict(env_d["reward"])
    if "use_gait_phase_reward" not in rew_dict:
        rew_dict["use_gait_phase_reward"] = True
    if "w_torso_vel_align" not in rew_dict:
        rew_dict["w_torso_vel_align"] = 0.0
    for k in ("w_torso_ori_xy", "w_torso_ang_vel_xy", "w_foot_impact"):
        if k not in rew_dict:
            rew_dict[k] = 0.0
    rew_cfg = Q1TaskRewardCfg(**rew_dict)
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

    # Optional Fleet V1/V2/V3 Slow History Context Encoder
    history_encoder: HistoryContextEncoder | None = None
    enc_d = cfg_d.get("encoder", {})
    if enc_d.get("enabled", False) and "history_encoder" in payload:
        valid_enc_fields = set(HistoryEncoderCfg.__dataclass_fields__.keys())
        enc_kw = {k: v for k, v in enc_d.items() if k in valid_enc_fields}
        if "dilations" in enc_kw:
            enc_kw["dilations"] = tuple(enc_kw["dilations"])
        history_encoder = HistoryContextEncoder(HistoryEncoderCfg(**enc_kw)).to(device)
        history_encoder.load_state_dict(payload["history_encoder"])

    # Optional Fleet V3 Fast Context Encoder + Fast Latent Dynamics Head (fail-fast if enabled in cfg but missing weights)
    fast_encoder: FastContextEncoder | None = None
    latent_dynamics: FastLatentDynamics | None = None
    fenc_d = cfg_d.get("fast_encoder", {})
    if fenc_d.get("enabled", False):
        if "fast_encoder" not in payload:
            raise KeyError(f"V3 checkpoint {ckpt_path} has fast_encoder.enabled=True but missing 'fast_encoder' state_dict")
        valid_fenc_fields = set(FastEncoderCfg.__dataclass_fields__.keys())
        fenc_kw = {k: v for k, v in fenc_d.items() if k in valid_fenc_fields}
        if "dilations" in fenc_kw:
            fenc_kw["dilations"] = tuple(fenc_kw["dilations"])
        fast_encoder = FastContextEncoder(FastEncoderCfg(**fenc_kw)).to(device)
        fast_encoder.load_state_dict(payload["fast_encoder"])

    slow_ctx_dim = history_encoder.output_dim if history_encoder is not None else ctx.output_dim
    fast_ctx_dim = fast_encoder.output_dim if fast_encoder is not None else 0
    eff_ctx_dim = slow_ctx_dim + fast_ctx_dim

    if fast_encoder is not None:
        if "latent_dynamics" not in payload:
            raise KeyError(f"V3 checkpoint {ckpt_path} has fast_encoder.enabled=True but missing 'latent_dynamics' state_dict")
        ld_d = cfg_d.get("latent_dynamics", {})
        valid_ld_fields = set(FastLatentDynamicsCfg.__dataclass_fields__.keys())
        ld_kw = {k: v for k, v in ld_d.items() if k in valid_ld_fields}
        if "hidden_dims" in ld_kw:
            ld_kw["hidden_dims"] = tuple(ld_kw["hidden_dims"])
        ld_cfg = FastLatentDynamicsCfg(**ld_kw)
        latent_dynamics = FastLatentDynamics(
            rep_state_dim=rep.rep_state_dim,
            num_actions=22,
            slow_ctx_dim=slow_ctx_dim,
            fast_ctx_dim=fast_ctx_dim,
            action_scale=tmp_env.action_scale,
            action_offset=tmp_env.action_offset,
            hidden_dims=ld_cfg.hidden_dims,
            latent_bound=ld_cfg.latent_bound,
            latent_norm=ld_cfg.latent_norm,
        ).to(device)
        latent_dynamics.load_state_dict(payload["latent_dynamics"])

    hist_len = int(cfg_d["history_length"])
    actor_mlp_in = int(payload["actor"]["mlp.0.weight"].shape[1])
    inferred_actor_ctx = max(0, actor_mlp_in - (hist_len * 72 + 64))
    actor_uses_ctx_cfg = bool(cfg_d.get("actor_uses_context", True))
    actor_ctx_dim = (
        eff_ctx_dim
        if (history_encoder is not None and actor_uses_ctx_cfg and inferred_actor_ctx > 0)
        else inferred_actor_ctx
    )

    dyn = Dynamics(
        representation=rep,
        num_actions=22,
        sim_ctx_dim=eff_ctx_dim,
        action_scale=tmp_env.action_scale,
        action_offset=tmp_env.action_offset,
        hidden_dims=tuple(cfg_d["dynamics_hidden_dims"]),
    ).to(device)
    dyn.load_state_dict(payload["dynamics"])

    if "use_phase_clock_obs" in cfg_d:
        use_phase_clock_obs = bool(cfg_d["use_phase_clock_obs"])
    else:
        use_phase_clock_obs = int(payload["actor"]["cmd_encoder.0.weight"].shape[1]) > 3
    actor = Q1TaskActor(
        obs_dim=72,
        cmd_dim=3,
        action_dim=22,
        history_length=hist_len,
        hidden_dims=tuple(cfg_d["actor_hidden_dims"]),
        action_bound=env_cfg.action_bound,
        phase_dim=2 if use_phase_clock_obs else 0,
        context_dim=actor_ctx_dim,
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
    return EvalModelBundle(
        actor=actor,
        dynamics=dyn,
        context_provider=ctx,
        env_cfg=env_cfg,
        history_length=hist_len,
        amp_module=amp_module,
        counters=payload.get("counters", {}),
        history_encoder=history_encoder,
        fast_encoder=fast_encoder,
        latent_dynamics=latent_dynamics,
        config=cfg_d,
    )


def load_models_for_eval(ckpt_path: Path, device: str = "cuda:0"):
    """Backward-compatible 8-tuple loader for V1/V2 evaluation scripts."""
    b = load_checkpoint_bundle(ckpt_path, device=device)
    return b.actor, b.dynamics, b.context_provider, b.env_cfg, b.history_length, b.amp_module, b.counters, b.history_encoder


def main() -> None:
    cli = tyro.cli(EvalCliCfg)
    ckpt = Path(cli.checkpoint)
    b = load_checkpoint_bundle(ckpt, cli.device)
    res = evaluate_policy_and_wm(
        actor=b.actor,
        dynamics=b.dynamics,
        context_provider=b.context_provider,
        env_cfg=b.env_cfg,
        history_length=b.history_length,
        history_encoder=b.history_encoder,
        fast_encoder=b.fast_encoder,
        latent_dynamics=b.latent_dynamics,
        amp_module=b.amp_module,
        device=cli.device,
        envs_per_regime=cli.envs_per_regime,
        eval_steps=cli.eval_steps,
        dr_preset=cli.dr_preset,
        context_mode=cli.context_mode,
        fast_context_mode=cli.fast_context_mode,
        dynamic_cmd_switch=cli.dynamic_cmd_switch,
        render_video_path=Path(cli.video_path) if cli.video_path else None,
    )
    res["checkpoint"] = str(ckpt)
    res["counters"] = b.counters
    text = json.dumps(res, indent=2)
    print(text)
    if cli.output_json:
        out_p = Path(cli.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text)


if __name__ == "__main__":
    main()
