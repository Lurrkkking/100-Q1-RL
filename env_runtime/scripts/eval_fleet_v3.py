"""Comprehensive Unified Fleet V3 vs V2a Evaluation & Diagnostics Suite (Section 10 + Independent Review).

Evaluates matched scratch V3 (`q1_fleet_v3_slowfast_10000`) and V2a baseline
(`q1_fleet_v2a_walkamp_upright_10000`) with strict methodological controls:
  1. Deterministic per-preset evaluation seed (`eval_seed`) + 95% CI across envs
  2. All 8 standard DR presets (including nominal) + 4 dynamic command switching presets
  3. 4 Eval-only extreme OOD stress tests (zero training DR changes)
  4. Noisy-sensor locomotion evaluation variant (matching deployable proprio/torque/IMU noise)
  5. Dual-policy held-out WM cross-evaluation (2x2 matrix: collected by V2a AND by V3!)
  6. Physical WM 1/8/24-step RMSE under Slow & Fast interventions:
     - Primary functional diagnostics: `correct`, `fast_mean` (dataset mean), `fast_frozen`, `fast_shuffled`
     - Slow identification: `slow_same_dyn_shuffled`, `slow_cross_dyn_shuffled`, `slow_zero`
     - OOD stress test only: `fast_zero` (explicitly labeled as OOD stress test, NOT primary proof)
     - Slow anchor alignment audit: `t_anc = t0` vs stale mid-interval `t_anc = t0 - 12`
  7. Fast latent 1/8/24-step recursive prediction vs persistence baseline (`z_fast_0`) + `rel_rmse/gt_std`
  8. Pre-LN raw stats (`mean/std/abs_max`), post-LN per-dim batch std, centered covariance spectrum
     (noting D-1=7 zero-mean manifold cap for LayerNorm(8)), drift (d1/d8/d24/d72), DR linear-probe R^2,
     and gait-phase AC coupling probe
  9. Actor-only closed-loop Fast Context interventions (`correct / mean / frozen / shuffled / zero_ood`)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS, Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_reward import compute_q1_fk_bodies
from q1_supermimic.scripts.evaluate import (
    EVAL_REGIMES,
    EvalModelBundle,
    load_checkpoint_bundle,
)

ALL_DR_PRESETS = [
    "nominal",
    "friction_low",
    "friction_high",
    "torso_payload",
    "arm_payload",
    "leg_payload",
    "heldout_low_friction",
    "heldout_heavy_combined",
]

DYN_SWITCH_PRESETS = ["nominal", "friction_low", "torso_payload", "heldout_heavy_combined"]
DYN_SWITCH_SCHEDULE = [
    (0, (0.60, 0.0, 0.0)),
    (100, (0.0, 0.30, 0.0)),
    (200, (0.20, 0.0, 0.60)),
    (300, (-0.35, 0.0, 0.0)),
]

# Eval-only extreme OOD stress tests (registered strictly for offline evaluation, never in training)
EXTREME_OOD_PRESETS: dict[str, dict[str, object]] = {
    "ood_ice_friction": {
        "friction": 0.25,
        "base_com_offset": (0.0, 0.0, 0.0),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "ood_heavy_torso_3p5kg": {
        "friction": 0.55,
        "base_com_offset": (0.025, 0.0, 0.01),
        "torso_mass": 3.50,
        "torso_pos": (-0.04, 0.0, 0.16),
        "l_arm_mass": 0.0,
        "l_arm_pos": (0.17, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.0,
        "r_leg_pos": (0.0, 0.0, -0.08),
    },
    "ood_asym_limb_heavy": {
        "friction": 0.60,
        "base_com_offset": (0.030, -0.020, 0.020),
        "torso_mass": 0.0,
        "torso_pos": (0.0, 0.0, 0.12),
        "l_arm_mass": 0.80,
        "l_arm_pos": (0.20, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 1.10,
        "r_leg_pos": (0.0, 0.0, -0.10),
    },
    "ood_extreme_combined": {
        "friction": 0.30,
        "base_com_offset": (0.030, -0.015, 0.020),
        "torso_mass": 3.00,
        "torso_pos": (-0.04, 0.02, 0.16),
        "l_arm_mass": 0.70,
        "l_arm_pos": (0.20, 0.0, 0.0),
        "r_arm_mass": 0.0,
        "r_arm_pos": (0.17, 0.0, 0.0),
        "l_leg_mass": 0.0,
        "l_leg_pos": (0.0, 0.0, -0.08),
        "r_leg_mass": 0.90,
        "r_leg_pos": (0.0, 0.0, -0.10),
    },
}


def _register_eval_ood_presets() -> None:
    for k, v in EXTREME_OOD_PRESETS.items():
        if k not in Q1_DR_EVAL_PRESETS:
            Q1_DR_EVAL_PRESETS[k] = v


def _ci95(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return round(float(1.96 * values.std(ddof=1) / np.sqrt(len(values))), 4)


@torch.no_grad()
def eval_locomotion_preset(
    bundle: EvalModelBundle,
    preset: str,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 8,
    eval_steps: int = 400,
    eval_seed: int = 42,
    dynamic_cmd_switch: bool = False,
    add_sensor_noise: bool = False,
    slow_mode: str = "correct",
    fast_mode: str = "correct",
    fast_mean_vec: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run deterministic seeded locomotion + smoothness + slip evaluation for one DR preset.

    ``fast_mode`` supports:
      - ``"correct"``: normal 50 Hz FastContextEncoder
      - ``"mean"``: replace ``z_fast`` with empirical mean vector ``fast_mean_vec`` (primary non-OOD ablation)
      - ``"frozen"``: freeze ``z_fast`` at step 72 steady-state value
      - ``"shuffled"``: cross-regime roll permutation of ``z_fast``
      - ``"zero"``: zero vector (explicitly an OOD stress test for LayerNorm latent!)
    """
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval() if bundle.history_encoder is not None else None
    fast_enc = bundle.fast_encoder.eval() if bundle.fast_encoder is not None else None
    env_cfg = bundle.env_cfg
    hist_len = bundle.history_length

    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    eval_cfg = Q1VelocityEnvCfg(
        num_envs=num_envs,
        physics_dt=env_cfg.physics_dt,
        decimation=env_cfg.decimation,
        episode_length_s=eval_steps * env_cfg.step_dt + 2.0,
        use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False,
        action_scale=env_cfg.action_scale,
        action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z,
        reward=env_cfg.reward,
        dr=Q1DRCfg(enabled=False, eval_preset=preset),
    )
    env = Q1VelocityEnv(eval_cfg, device=device)

    rep_noise = None
    if add_sensor_noise:
        rep_noise = make_q1_gencoord_representation(
            env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, eval_cfg.decimation, device
        )

    cmd_tensor = torch.zeros((num_envs, 3), device=device)
    for r_idx, rname in enumerate(regime_names):
        lo, hi = r_idx * envs_per_regime, (r_idx + 1) * envs_per_regime
        cmd_tensor[lo:hi] = torch.tensor(EVAL_REGIMES[rname], device=device)
    env.set_fixed_commands(cmd_tensor)
    obs = env.reset()

    def _obs_actor(o: dict[str, torch.Tensor]) -> torch.Tensor:
        if add_sensor_noise and rep_noise is not None:
            return rep_noise.add_proprio_noise(o["actor"])
        return o["actor"]

    def _obs_enc_frame(o: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], dim=-1)
        if add_sensor_noise and rep_noise is not None and slow_enc is not None:
            return add_encoder_sensor_noise(
                raw, rep_noise, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
        return raw

    hist = _obs_actor(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_len = slow_enc.history_length if slow_enc is not None else 64
    fast_len = fast_enc.history_length if fast_enc is not None else 16
    ctx_interval = max(1, slow_enc.cfg.context_update_interval_steps) if slow_enc is not None else 24

    f0 = _obs_enc_frame(obs)
    enc_hist = f0.unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device) if slow_enc is not None else None
    z_fast = torch.zeros((num_envs, fast_enc.output_dim), device=device) if fast_enc is not None else None
    z_fast_frozen_ref: torch.Tensor | None = None
    z_fast_mean_t = fast_mean_vec.to(device=device, dtype=torch.float32).view(1, -1) if fast_mean_vec is not None else None
    ctx_smoother = (
        CausalContextSmoother(
            num_envs,
            slow_enc.output_dim,
            enabled=slow_enc.cfg.context_smoothing_enabled,
            beta=slow_enc.cfg.context_smoothing_beta,
            num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
            device=device,
        )
        if slow_enc is not None
        else None
    )
    all_ids = torch.arange(num_envs, device=device, dtype=torch.long)

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    surv_steps = torch.zeros(num_envs, device=device)
    vx_sq = torch.zeros(num_envs, device=device)
    vy_sq = torch.zeros(num_envs, device=device)
    wz_sq = torch.zeros(num_envs, device=device)
    rew_sum = torch.zeros(num_envs, device=device)
    count_alive = torch.zeros(num_envs, device=device)
    jlim_sum = torch.zeros(num_envs, device=device)
    tau_sum = torch.zeros(num_envs, device=device)

    act_rates_list: list[torch.Tensor] = []
    act_jerks_list: list[torch.Tensor] = []
    slip_list: list[torch.Tensor] = []
    roll_list: list[torch.Tensor] = []
    pitch_list: list[torch.Tensor] = []
    refresh_rates: list[torch.Tensor] = []
    hold_rates: list[torch.Tensor] = []

    lo_j, hi_j = env.hard_joint_pos_limits.unbind(-1)
    mid_j = 0.5 * (lo_j + hi_j)
    half_j = 0.5 * (hi_j - lo_j)

    prev_a = torch.zeros((num_envs, 22), device=device)
    prev_da = torch.zeros((num_envs, 22), device=device)

    for s in range(eval_steps):
        if dynamic_cmd_switch:
            for st, cval in DYN_SWITCH_SCHEDULE:
                if s == st:
                    cmd_tensor[:] = torch.tensor(cval, device=device)
                    env.set_fixed_commands(cmd_tensor)

        is_refresh = (s % ctx_interval == 0)
        if slow_enc is not None and z_slow is not None and is_refresh:
            if slow_mode == "zero":
                z_slow.zero_()
            else:
                zs_new = slow_enc(enc_hist, enc_mask)
                if slow_mode == "shuffled":
                    perm = torch.roll(all_ids, shifts=envs_per_regime)
                    zs_new = zs_new[perm]
                z_slow = ctx_smoother.push_and_compute(all_ids, zs_new) if ctx_smoother is not None else zs_new

        if fast_enc is not None:
            zf_raw = fast_enc(enc_hist[:, -fast_len:, :], enc_mask[:, -fast_len:])
            if fast_mode == "zero":
                z_fast = torch.zeros_like(zf_raw)
            elif fast_mode == "mean":
                assert z_fast_mean_t is not None, "fast_mode='mean' requires fast_mean_vec"
                z_fast = z_fast_mean_t.expand(num_envs, -1).contiguous()
            elif fast_mode == "frozen":
                if z_fast_frozen_ref is None or s == 72:
                    z_fast_frozen_ref = zf_raw.clone()
                z_fast = z_fast_frozen_ref
            elif fast_mode == "shuffled":
                perm = torch.roll(all_ids, shifts=envs_per_regime)
                z_fast = zf_raw[perm]
            else:
                z_fast = zf_raw

        td_f: dict[str, torch.Tensor] = {"history": hist, "command": cmd_tensor}
        if actor.context_dim > 0 and z_slow is not None:
            td_f["context"] = torch.cat([z_slow, z_fast], dim=-1) if z_fast is not None else z_slow
        actions = actor(TensorDict(td_f, batch_size=[num_envs], device=device))

        da = actions - prev_a
        act_rate = torch.norm(da, dim=-1)
        act_jerk = torch.norm(da - prev_da, dim=-1) / (env.step_dt ** 2)

        next_obs, reward, term, trunc, extras = env.step(actions)
        post_rep = extras["post_step_rep_state"]
        post_full = extras["post_step_full_state"]
        max_tau = extras["max_substep_torque"]

        v_b = post_rep[:, 4:7]
        w_b = post_rep[:, 7:10]
        g_b = post_rep[:, 1:4]
        qj = post_rep[:, 10:32]

        body_kin = compute_q1_fk_bodies(post_full[:, :7], post_rep, env.fk)
        foot_pos = body_kin[0][:, :2, :]
        foot_vel = body_kin[2][:, :2, :]
        sole_z = foot_pos[:, :, 2] - 0.0325
        in_contact = (sole_z < 0.025).float()
        foot_xy_spd = torch.norm(foot_vel[:, :, :2], dim=-1)
        slip_per_env = (foot_xy_spd * in_contact).sum(dim=-1) / in_contact.sum(dim=-1).clamp(min=1.0)

        m = alive.float()
        surv_steps += m
        count_alive += m
        vx_sq += m * ((v_b[:, 0] - cmd_tensor[:, 0]) ** 2)
        vy_sq += m * ((v_b[:, 1] - cmd_tensor[:, 1]) ** 2)
        wz_sq += m * ((w_b[:, 2] - cmd_tensor[:, 2]) ** 2)
        rew_sum += m * reward
        jlim_sum += m * ((torch.abs(qj - mid_j) > 0.95 * half_j).float().mean(dim=-1))
        tau_sum += m * ((max_tau >= 0.95 * env.effort_limits).float().mean(dim=-1))

        if s >= 24 and alive.any():
            am = alive
            act_rates_list.append(act_rate[am].cpu())
            if s >= 25:
                act_jerks_list.append(act_jerk[am].cpu())
            slip_list.append(slip_per_env[am].cpu())
            roll_list.append(torch.rad2deg(torch.asin(g_b[am, 1].clamp(-1, 1))).cpu())
            pitch_list.append(torch.rad2deg(torch.asin((-g_b[am, 0]).clamp(-1, 1))).cpu())
            if s >= 72:
                if is_refresh:
                    refresh_rates.append(act_rate[am].cpu())
                else:
                    hold_rates.append(act_rate[am].cpu())

        prev_da = da.clone()
        prev_a = actions.clone()
        alive = alive & ~term
        done_b = (term | trunc).bool()

        next_act_obs = _obs_actor(next_obs)
        shifted = torch.cat([hist[:, 1:], next_act_obs.unsqueeze(1)], dim=1)
        hist = torch.where(done_b.view(-1, 1, 1), next_act_obs.unsqueeze(1), shifted)

        fn = _obs_enc_frame(next_obs)
        enc_hist = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(done_b.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))
        if ctx_smoother is not None:
            ctx_smoother.reset(done_b)
        obs = next_obs

    env.close()
    denom = count_alive.clamp(min=1.0)
    ar_all = torch.cat(act_rates_list).numpy() if act_rates_list else np.zeros(1)
    aj_all = torch.cat(act_jerks_list).numpy() if act_jerks_list else np.zeros(1)
    sl_all = torch.cat(slip_list).numpy() if slip_list else np.zeros(1)
    rl_all = torch.cat(roll_list).numpy() if roll_list else np.zeros(1)
    pt_all = torch.cat(pitch_list).numpy() if pitch_list else np.zeros(1)
    ref_mean = float(torch.cat(refresh_rates).mean().item()) if refresh_rates else 0.0
    hld_mean = float(torch.cat(hold_rates).mean().item()) if hold_rates else 1e-6

    per_env_vx_rmse = torch.sqrt(vx_sq / denom).cpu().numpy()
    per_env_rew_rate = (rew_sum / denom / env_cfg.step_dt).cpu().numpy()

    return {
        "preset": preset,
        "eval_seed": eval_seed,
        "noisy_sensors": add_sensor_noise,
        "fall_rate": round(float((~alive).float().mean().item()), 4),
        "survival_s": round(float(surv_steps.mean().item() * env_cfg.step_dt), 3),
        "vx_rmse": round(float(torch.sqrt(vx_sq.sum() / denom.sum()).item()), 4),
        "vx_rmse_ci95": _ci95(per_env_vx_rmse),
        "vy_rmse": round(float(torch.sqrt(vy_sq.sum() / denom.sum()).item()), 4),
        "wz_rmse": round(float(torch.sqrt(wz_sq.sum() / denom.sum()).item()), 4),
        "lin_xy_rmse": round(float(torch.sqrt((vx_sq.sum() + vy_sq.sum()) / (2.0 * denom.sum())).item()), 4),
        "task_reward_rate": round(float(per_env_rew_rate.mean()), 4),
        "task_reward_ci95": _ci95(per_env_rew_rate),
        "act_rate_mean": round(float(ar_all.mean()), 4),
        "act_rate_p95": round(float(np.percentile(ar_all, 95)), 4),
        "act_rate_p99": round(float(np.percentile(ar_all, 99)), 4),
        "act_jerk_mean": round(float(aj_all.mean()), 1),
        "foot_slip_mps": round(float(sl_all.mean()), 4),
        "torso_roll_std_deg": round(float(rl_all.std()), 3),
        "torso_pitch_std_deg": round(float(pt_all.std()), 3),
        "jlim_sat_pct": round(float((jlim_sum / denom).mean().item() * 100.0), 3),
        "tau_sat_pct": round(float((tau_sum / denom).mean().item() * 100.0), 3),
        "refresh_to_hold_ratio": round(ref_mean / max(hld_mean, 1e-6), 3),
    }


@torch.no_grad()
def build_or_load_v3_heldout_dataset(
    collector_ckpt: Path,
    dataset_path: Path,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    seed: int = 2026,
) -> dict[str, Any]:
    """Collect a deterministic shared held-out dataset across all 8 DR presets x 7 cmds.

    Records BOTH anchor-aligned slices (t0=96, 168) AND a mid-interval S&H slice (t0=108,
    whose active 24-step S&H anchor is t_anc=96, lag=12) so we can directly quantify
    the Slow anchor alignment effect (`t_anc = t0` vs `t_anc = t0 - 12`).
    """
    if dataset_path.exists():
        return torch.load(dataset_path, map_location="cpu", weights_only=False)

    print(f"[DATASET] Collecting held-out trajectory dataset with {collector_ckpt.parent.parent.name} -> {dataset_path}", flush=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    b = load_checkpoint_bundle(collector_ckpt, device=device)
    actor = b.actor.eval()
    slow_enc = b.history_encoder.eval()
    fast_enc = b.fast_encoder.eval() if b.fast_encoder is not None else None
    assert slow_enc is not None

    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    T_total = 220

    all_s25, all_a24, all_sh, all_sm, all_fs, all_fm = [], [], [], [], [], []
    all_sh_stale12 = []  # Slow history at t0 - 12 (for Slow anchor alignment audit)
    all_pidx, all_cidx, all_dr = [], [], []
    traj_frames, traj_states, traj_pidx, traj_cidx, traj_dr = [], [], [], [], []

    for p_idx, pname in enumerate(ALL_DR_PRESETS):
        p_spec = Q1_DR_EVAL_PRESETS[pname]
        dr_vec = torch.tensor(
            [
                float(p_spec["friction"]),
                float(p_spec["base_com_offset"][0]),
                float(p_spec["torso_mass"]),
                float(p_spec["l_arm_mass"]),
                float(p_spec["l_leg_mass"]),
                float(p_spec["r_leg_mass"]),
            ],
            dtype=torch.float32,
        )
        eval_cfg = Q1VelocityEnvCfg(
            num_envs=num_envs,
            physics_dt=b.env_cfg.physics_dt,
            decimation=b.env_cfg.decimation,
            episode_length_s=T_total * b.env_cfg.step_dt + 2.0,
            use_ideal_pd=b.env_cfg.use_ideal_pd,
            action_scale=b.env_cfg.action_scale,
            action_bound=b.env_cfg.action_bound,
            init_pos_z=b.env_cfg.init_pos_z,
            reward=b.env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=pname),
        )
        env = Q1VelocityEnv(eval_cfg, device=device)
        cmd_tensor = torch.zeros((num_envs, 3), device=device)
        c_idx_env = torch.zeros(num_envs, dtype=torch.long)
        for r_idx, rname in enumerate(regime_names):
            lo, hi = r_idx * envs_per_regime, (r_idx + 1) * envs_per_regime
            cmd_tensor[lo:hi] = torch.tensor(EVAL_REGIMES[rname], device=device)
            c_idx_env[lo:hi] = r_idx
        env.set_fixed_commands(cmd_tensor)
        obs = env.reset()

        hist = obs["actor"].unsqueeze(1).repeat(1, b.history_length, 1)
        f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
        enc_hist = f0.unsqueeze(1).repeat(1, 64, 1)
        enc_mask = torch.zeros((num_envs, 64), dtype=torch.bool, device=device)
        enc_mask[:, -1] = True
        z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
        z_fast = torch.zeros((num_envs, fast_enc.output_dim), device=device) if fast_enc is not None else None
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)

        rec_s, rec_a, rec_f = [], [], []
        for t in range(T_total):
            if t % 24 == 0:
                z_slow = slow_enc(enc_hist, enc_mask)
            if fast_enc is not None:
                z_fast = fast_enc(enc_hist[:, -16:, :], enc_mask[:, -16:])
            ctx_a = torch.cat([z_slow, z_fast], dim=-1) if z_fast is not None else z_slow
            act = actor(TensorDict({"history": hist, "command": cmd_tensor, "context": ctx_a}, batch_size=[num_envs], device=device))

            rec_s.append(obs["full_state"].cpu())
            rec_a.append(act.cpu())
            rec_f.append(torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1).cpu())

            next_obs, _, term, trunc, _ = env.step(act)
            alive = alive & ~(term | trunc)
            hist = torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1)
            fn = torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], dim=-1)
            enc_hist = torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1)
            enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1)
            obs = next_obs

        env.close()
        S_all = torch.stack(rec_s, dim=1)
        A_all = torch.stack(rec_a, dim=1)
        F_all = torch.stack(rec_f, dim=1)
        ok = alive.cpu()
        S_ok, A_ok, F_ok = S_all[ok], A_all[ok], F_all[ok]
        c_ok = c_idx_env[ok]
        n_ok = S_ok.shape[0]

        traj_frames.append(F_ok)
        traj_states.append(S_ok)
        traj_pidx.append(torch.full((n_ok,), p_idx, dtype=torch.long))
        traj_cidx.append(c_ok)
        traj_dr.append(dr_vec.unsqueeze(0).expand(n_ok, -1))

        # Two steady-state slices (t0 = 108 and t0 = 180 -> both have full 64-frame history at t0 AND at t0-12!)
        for t0 in (108, 180):
            all_s25.append(S_ok[:, t0 : t0 + 25])
            all_a24.append(A_ok[:, t0 : t0 + 24])
            all_sh.append(F_ok[:, t0 - 63 : t0 + 1])
            all_sh_stale12.append(F_ok[:, t0 - 12 - 63 : t0 - 12 + 1])
            all_sm.append(torch.ones((n_ok, 64), dtype=torch.bool))
            all_fs.append(F_ok[:, t0 - 15 : t0 + 25])
            all_fm.append(torch.ones((n_ok, 40), dtype=torch.bool))
            all_pidx.append(torch.full((n_ok,), p_idx, dtype=torch.long))
            all_cidx.append(c_ok)
            all_dr.append(dr_vec.unsqueeze(0).expand(n_ok, -1))

    ds = {
        "collector": str(collector_ckpt),
        "states_25": torch.cat(all_s25, dim=0),
        "actions_24": torch.cat(all_a24, dim=0),
        "slow_enc_hist": torch.cat(all_sh, dim=0),
        "slow_enc_hist_stale12": torch.cat(all_sh_stale12, dim=0),
        "slow_enc_mask": torch.cat(all_sm, dim=0),
        "fast_seq_40": torch.cat(all_fs, dim=0),
        "fast_seq_mask": torch.cat(all_fm, dim=0),
        "preset_idx": torch.cat(all_pidx, dim=0),
        "cmd_idx": torch.cat(all_cidx, dim=0),
        "dr_params": torch.cat(all_dr, dim=0),
        "traj_frames": torch.cat(traj_frames, dim=0),
        "traj_states": torch.cat(traj_states, dim=0),
        "traj_preset_idx": torch.cat(traj_pidx, dim=0),
        "traj_cmd_idx": torch.cat(traj_cidx, dim=0),
        "traj_dr_params": torch.cat(traj_dr, dim=0),
        "presets": list(ALL_DR_PRESETS),
        "regimes": list(EVAL_REGIMES.keys()),
    }
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ds, dataset_path)
    print(f"[DATASET] Saved {ds['states_25'].shape[0]} slices & {ds['traj_frames'].shape[0]} episodes.", flush=True)
    return ds


def _effective_rank_and_spectrum(Z: np.ndarray, *, active_thresh: float = 0.05, is_layernorm: bool = False) -> dict[str, Any]:
    std_per_dim = Z.std(axis=0)
    active = int((std_per_dim > active_thresh).sum())
    Zc = Z - Z.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Zc, full_matrices=False)
    eig = (s ** 2) / max(Z.shape[0] - 1, 1)
    p = eig / max(eig.sum(), 1e-12)
    p_nz = p[p > 1e-12]
    eff_rank = float(np.exp(-(p_nz * np.log(p_nz)).sum()))
    max_possible_rank = int(Z.shape[1] - 1) if is_layernorm else int(Z.shape[1])
    return {
        "dim": int(Z.shape[1]),
        "max_manifold_rank": max_possible_rank,
        "active_dims_gt_0p05": active,
        "per_dim_batch_std": [round(float(x), 4) for x in std_per_dim],
        "std_mean": round(float(std_per_dim.mean()), 4),
        "std_min": round(float(std_per_dim.min()), 4),
        "std_max": round(float(std_per_dim.max()), 4),
        "centered_cov_eigvals": [round(float(x), 5) for x in eig],
        "pca_effective_rank": round(eff_rank, 3),
        "pca_rank_ratio_of_manifold": round(eff_rank / max(max_possible_rank, 1), 3),
    }


def _ridge_r2(X: np.ndarray, y: np.ndarray, alpha: float = 1e-2) -> float:
    n = X.shape[0]
    if np.std(y) < 1e-8:
        return 0.0
    idx = np.arange(n)
    rng = np.random.default_rng(42)
    rng.shuffle(idx)
    folds = np.array_split(idx, 5)
    preds = np.zeros_like(y, dtype=np.float64)
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        X_tr = np.hstack([X[tr], np.ones((len(tr), 1))])
        X_va = np.hstack([X[va], np.ones((len(va), 1))])
        reg = alpha * np.eye(X_tr.shape[1])
        reg[-1, -1] = 0.0
        w = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ y[tr])
        preds[va] = X_va @ w
    ss_res = np.sum((y - preds) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return round(float(1.0 - ss_res / max(ss_tot, 1e-12)), 4)


@torch.no_grad()
def _extract_fast_pre_ln_raw(fast_enc, history: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Extract raw head output BEFORE LayerNorm / tanh bounding for pre-norm collapse audit."""
    B, T, _ = history.shape
    x_n = fast_enc.input_normalizer(history) * fast_enc.feature_mask
    m = valid_mask.to(device=history.device, dtype=x_n.dtype).unsqueeze(-1)
    x_n = x_n * m
    x_in = torch.cat([x_n, m], dim=-1).transpose(1, 2).contiguous()
    h = torch.nn.functional.silu(fast_enc.stem_norm(fast_enc.stem(x_in)))
    for blk in fast_enc.blocks:
        h = blk(h)
    return fast_enc.head(h[:, :, -1])


@torch.no_grad()
def eval_wm_and_latent_diagnostics(
    bundle: EvalModelBundle,
    ds: dict[str, Any],
    *,
    device: str = "cuda:0",
    label: str = "model",
) -> tuple[dict[str, Any], torch.Tensor | None]:
    """Evaluate 1/8/24-step Physical WM, Fast Latent recursive error, Slow anchor sensitivity,
    & Slow/Fast pre-LN/post-LN latent diagnostics. Also returns empirical ``fast_mean_vec``."""
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval() if bundle.history_encoder is not None else None
    fast_enc = bundle.fast_encoder.eval() if bundle.fast_encoder is not None else None
    lat_dyn = bundle.latent_dynamics.eval() if bundle.latent_dynamics is not None else None
    assert slow_enc is not None

    s25 = ds["states_25"].to(device)
    a24 = ds["actions_24"].to(device)
    sh = ds["slow_enc_hist"].to(device)
    sh_s12 = ds["slow_enc_hist_stale12"].to(device)
    sm = ds["slow_enc_mask"].to(device)
    fs40 = ds["fast_seq_40"].to(device)
    fm40 = ds["fast_seq_mask"].to(device)
    pidx = ds["preset_idx"].numpy()
    cidx = ds["cmd_idx"].numpy()
    N = s25.shape[0]

    gt_rep = compute_gencoord_state(s25)
    gt_next = gt_rep[:, 1:25]

    z_slow = slow_enc(sh, sm)
    z_slow_stale12 = slow_enc(sh_s12, sm)
    use_sf = fast_enc is not None and lat_dyn is not None

    zf_gt = None
    zf_mean_vec: torch.Tensor | None = None
    if use_sf:
        assert fast_enc is not None
        fw = fs40.unfold(1, 16, 1).transpose(-1, -2).contiguous()
        fm = fm40.unfold(1, 16, 1).contiguous()
        zf_gt = fast_enc(fw.reshape(N * 25, 16, 97), fm.reshape(N * 25, 16)).view(N, 25, -1)
        zf_mean_vec = zf_gt.mean(dim=(0, 1)).detach().clone()

    rng = np.random.default_rng(123)
    same_dyn_perm = np.arange(N)
    cross_dyn_perm = np.arange(N)
    for i in range(N):
        same_pool = np.where((pidx == pidx[i]) & (cidx == cidx[i]) & (np.arange(N) != i))[0]
        if len(same_pool) > 0:
            same_dyn_perm[i] = rng.choice(same_pool)
        cross_pool = np.where((pidx != pidx[i]) & (cidx == cidx[i]))[0]
        if len(cross_pool) > 0:
            cross_dyn_perm[i] = rng.choice(cross_pool)
    same_perm_t = torch.from_numpy(same_dyn_perm).to(device)
    cross_perm_t = torch.from_numpy(cross_dyn_perm).to(device)

    def _run_wm_mode(zs_in: torch.Tensor, zf_mode: str = "recursive") -> dict[str, Any]:
        aux = s25[:, 0, :7]
        rep = gt_rep[:, 0]
        preds_rep = []
        preds_zf = []
        zf_cur = None
        if use_sf:
            assert zf_gt is not None and zf_mean_vec is not None
            if zf_mode == "zero_ood":
                zf_cur = torch.zeros_like(zf_gt[:, 0])
            elif zf_mode == "mean":
                zf_cur = zf_mean_vec.unsqueeze(0).expand(N, -1).contiguous()
            elif zf_mode == "shuffled":
                zf_cur = zf_gt[cross_perm_t, 0]
            else:
                zf_cur = zf_gt[:, 0]

        for k in range(24):
            if use_sf and lat_dyn is not None and zf_cur is not None:
                ctx_k = torch.cat([zs_in, zf_cur], dim=-1)
                next_aux, next_rep = dyn(rep, a24[:, k], aux, ctx_k)
                if zf_mode == "recursive":
                    next_zf = lat_dyn(rep, a24[:, k], zs_in, zf_cur)
                elif zf_mode == "frozen":
                    next_zf = zf_cur
                elif zf_mode == "mean":
                    assert zf_mean_vec is not None
                    next_zf = zf_mean_vec.unsqueeze(0).expand(N, -1).contiguous()
                elif zf_mode == "zero_ood":
                    next_zf = torch.zeros_like(zf_cur)
                elif zf_mode == "shuffled":
                    next_zf = zf_gt[cross_perm_t, k + 1]
                else:
                    next_zf = zf_cur
                aux, rep, zf_cur = next_aux, next_rep, next_zf
                preds_zf.append(zf_cur)
            else:
                aux, rep = dyn(rep, a24[:, k], aux, zs_in)
            preds_rep.append(rep)

        pred_seq = torch.stack(preds_rep, dim=1)
        out_m: dict[str, Any] = {}
        for h in (1, 8, 24):
            pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[:, :h])
            gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[:, :h])
            out_m[f"h{h}"] = {
                "height_mm": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item() * 1000.0), 3),
                "ori_g": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
                "lin_vel": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                "ang_vel": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
                "joint_pos": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                "joint_vel": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
            }
        if use_sf and zf_gt is not None and preds_zf and zf_mode == "recursive":
            pzf = torch.stack(preds_zf, dim=1)
            gzf = zf_gt[:, 1:25]
            zf0_const = zf_gt[:, 0:1].expand_as(gzf)
            fl_res = {}
            for h in (1, 8, 24):
                rmse = float(torch.sqrt(((pzf[:, :h] - gzf[:, :h]) ** 2).mean()).item())
                persist_rmse = float(torch.sqrt(((zf0_const[:, :h] - gzf[:, :h]) ** 2).mean()).item())
                gt_std = float(gzf[:, :h].std(dim=0).mean().item())
                cos = float(torch.nn.functional.cosine_similarity(pzf[:, h - 1], gzf[:, h - 1], dim=-1).mean().item())
                fl_res[f"h{h}"] = {
                    "rmse": round(rmse, 5),
                    "persistence_baseline_rmse": round(persist_rmse, 5),
                    "improvement_vs_persistence_pct": round((1.0 - rmse / max(persist_rmse, 1e-8)) * 100.0, 2),
                    "rel_rmse_over_gt_batch_std": round(rmse / max(gt_std, 1e-8), 4),
                    "step_h_cosine_sim": round(cos, 4),
                    "pred_batch_std_at_h": round(float(pzf[:, h - 1].std(dim=0).mean().item()), 4),
                    "gt_batch_std_at_h": round(float(gzf[:, h - 1].std(dim=0).mean().item()), 4),
                }
            out_m["fast_latent_recursive"] = fl_res
        return out_m

    wm_modes: dict[str, Any] = {
        "correct": _run_wm_mode(z_slow, "recursive"),
        "slow_anchor_stale12": _run_wm_mode(z_slow_stale12, "recursive"),
        "slow_same_dyn_shuffled": _run_wm_mode(z_slow[same_perm_t], "recursive"),
        "slow_cross_dyn_shuffled": _run_wm_mode(z_slow[cross_perm_t], "recursive"),
        "slow_zero_ood": _run_wm_mode(torch.zeros_like(z_slow), "recursive"),
    }
    if use_sf:
        wm_modes["fast_mean"] = _run_wm_mode(z_slow, "mean")
        wm_modes["fast_frozen"] = _run_wm_mode(z_slow, "frozen")
        wm_modes["fast_shuffled"] = _run_wm_mode(z_slow, "shuffled")
        wm_modes["fast_zero_ood"] = _run_wm_mode(z_slow, "zero_ood")

    # Continuous trajectory Slow & Fast latent diagnostics (t = 64..219)
    TF = ds["traj_frames"].to(device)
    TS = ds["traj_states"].to(device)
    tpidx = ds["traj_preset_idx"].numpy()
    tdr = ds["traj_dr_params"].numpy()
    M = TF.shape[0]
    t_steps = list(range(64, 220))

    z_slow_seq, z_fast_seq, z_fast_raw_seq = [], [], []
    for t in t_steps:
        hs = TF[:, t - 63 : t + 1]
        ms = torch.ones((M, 64), dtype=torch.bool, device=device)
        z_slow_seq.append(slow_enc(hs, ms).cpu())
        if fast_enc is not None:
            hf = TF[:, t - 15 : t + 1]
            mf = torch.ones((M, 16), dtype=torch.bool, device=device)
            z_fast_seq.append(fast_enc(hf, mf).cpu())
            z_fast_raw_seq.append(_extract_fast_pre_ln_raw(fast_enc, hf, mf).cpu())

    Zs = torch.stack(z_slow_seq, dim=1).numpy()
    latent_diag: dict[str, Any] = {}

    def _temporal_stats(Z_seq: np.ndarray, *, is_layernorm: bool = False) -> dict[str, Any]:
        flat = Z_seq.reshape(-1, Z_seq.shape[-1])
        stats = _effective_rank_and_spectrum(flat, is_layernorm=is_layernorm)
        for lag in (1, 8, 24, 72):
            if lag < Z_seq.shape[1]:
                diffs = np.linalg.norm(Z_seq[:, lag:] - Z_seq[:, :-lag], axis=-1)
                stats[f"drift_l2_d{lag}"] = round(float(diffs.mean()), 4)
        ep_means = Z_seq.mean(axis=1)
        preset_means = np.stack([ep_means[tpidx == p].mean(axis=0) for p in range(len(ALL_DR_PRESETS))])
        between_dr_var = float(preset_means.var(axis=0).mean())
        within_ep_var = float(Z_seq.var(axis=1).mean())
        stats["between_dr_var"] = round(between_dr_var, 5)
        stats["within_ep_var"] = round(within_ep_var, 5)
        stats["dr_to_temporal_snr"] = round(float(np.sqrt(between_dr_var / max(within_ep_var, 1e-12))), 3)

        dr_names = ["friction", "base_com_x", "torso_mass", "l_arm_mass", "l_leg_mass", "r_leg_mass"]
        stats["dr_linear_probe_r2"] = {dr_names[j]: _ridge_r2(ep_means, tdr[:, j]) for j in range(len(dr_names))}

        Z_ac = (Z_seq - Z_seq.mean(axis=1, keepdims=True)).reshape(-1, Z_seq.shape[-1])
        S_sub = TS[:, 64:220].cpu().numpy()
        gait_hip_diff = (S_sub[:, :, 7 + 0] - S_sub[:, :, 7 + 6]).reshape(-1)
        gait_knee_diff = (S_sub[:, :, 7 + 3] - S_sub[:, :, 7 + 9]).reshape(-1)
        vz_world = S_sub[:, :, 31].reshape(-1)
        sub = slice(None, None, 4)
        stats["gait_phase_ac_probe_r2"] = {
            "hip_pitch_L_minus_R": _ridge_r2(Z_ac[sub], gait_hip_diff[sub]),
            "knee_L_minus_R": _ridge_r2(Z_ac[sub], gait_knee_diff[sub]),
            "base_vz": _ridge_r2(Z_ac[sub], vz_world[sub]),
        }
        return stats

    latent_diag["slow_context"] = _temporal_stats(Zs, is_layernorm=False)
    if z_fast_seq:
        is_ln = bool(fast_enc is not None and fast_enc.latent_norm == "layernorm")
        Zf = torch.stack(z_fast_seq, dim=1).numpy()
        Zf_raw = torch.stack(z_fast_raw_seq, dim=1).numpy().reshape(-1, Zf.shape[-1])
        latent_diag["fast_context"] = _temporal_stats(Zf, is_layernorm=is_ln)
        latent_diag["fast_pre_ln_raw"] = {
            "mean": round(float(Zf_raw.mean()), 4),
            "std_overall": round(float(Zf_raw.std()), 4),
            "per_dim_batch_std": [round(float(x), 4) for x in Zf_raw.std(axis=0)],
            "abs_max": round(float(np.abs(Zf_raw).max()), 4),
        }
        zs_flat = Zs.reshape(-1, Zs.shape[-1])
        zf_flat = Zf.reshape(-1, Zf.shape[-1])
        r2_f_from_s = [_ridge_r2(zs_flat[::8], zf_flat[::8, j]) for j in range(zf_flat.shape[1])]
        latent_diag["slow_fast_redundancy_r2_mean"] = round(float(np.mean(r2_f_from_s)), 4)

    print(
        f"  [{label}] WM h8(v={wm_modes['correct']['h8']['lin_vel']}, qj={wm_modes['correct']['h8']['joint_pos']}) "
        f"h24(v={wm_modes['correct']['h24']['lin_vel']}, qj={wm_modes['correct']['h24']['joint_pos']}) | "
        f"Slow active={latent_diag['slow_context']['active_dims_gt_0p05']}/16 SNR={latent_diag['slow_context']['dr_to_temporal_snr']}",
        flush=True,
    )
    if "fast_context" in latent_diag:
        fl = wm_modes["correct"].get("fast_latent_recursive", {})
        print(
            f"  [{label}] Fast active={latent_diag['fast_context']['active_dims_gt_0p05']}/8 "
            f"rank={latent_diag['fast_context']['pca_effective_rank']}/{latent_diag['fast_context']['max_manifold_rank']} "
            f"d1={latent_diag['fast_context']['drift_l2_d1']} | "
            f"FastPred h8={fl.get('h8',{}).get('rmse')} vs persist={fl.get('h8',{}).get('persistence_baseline_rmse')} "
            f"({fl.get('h8',{}).get('improvement_vs_persistence_pct')}%)",
            flush=True,
        )
    return {"wm_shared_eval": wm_modes, "latent_diagnostics": latent_diag}, zf_mean_vec


@dataclass
class EvalV3CliCfg:
    v3_checkpoint: str
    v2a_checkpoint: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_walkamp_upright_10000/checkpoints/checkpoint_latest.pt"
    output_dir: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/eval_v3_vs_v2a"
    envs_per_regime: int = 8
    eval_steps: int = 400
    eval_seed: int = 42
    device: str = "cuda:0"


def main() -> None:
    _register_eval_ood_presets()
    cli = tyro.cli(EvalV3CliCfg)
    out_dir = Path(cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    v3_ckpt = Path(cli.v3_checkpoint)
    v2a_ckpt = Path(cli.v2a_checkpoint)

    # Dual-policy held-out datasets (eliminates single-collector distribution bias!)
    ds_v2a = build_or_load_v3_heldout_dataset(
        v2a_ckpt, out_dir / "shared_heldout_wm_v2a_collector.pt", device=cli.device, envs_per_regime=4, seed=2026
    )
    ds_v3 = build_or_load_v3_heldout_dataset(
        v3_ckpt, out_dir / "shared_heldout_wm_v3_collector.pt", device=cli.device, envs_per_regime=4, seed=2027
    )

    models = {
        "v3_slowfast_10k": load_checkpoint_bundle(v3_ckpt, device=cli.device),
        "v2a_matched_10k": load_checkpoint_bundle(v2a_ckpt, device=cli.device),
    }

    report: dict[str, Any] = {
        "v3_checkpoint": str(v3_ckpt),
        "v2a_checkpoint": str(v2a_ckpt),
        "eval_seed": cli.eval_seed,
        "datasets": {
            "v2a_collector": str(out_dir / "shared_heldout_wm_v2a_collector.pt"),
            "v3_collector": str(out_dir / "shared_heldout_wm_v3_collector.pt"),
        },
        "models": {},
    }

    for mname, bundle in models.items():
        print(f"\n================ Evaluating {mname} ================", flush=True)
        mres: dict[str, Any] = {
            "counters": bundle.counters,
            "dr_presets": {},
            "dyn_switch": {},
            "extreme_ood": {},
            "noisy_sensor_eval": {},
        }
        # 1 & 2. All 8 standard DR presets (fixed deterministic seed per preset)
        for p_idx, p in enumerate(ALL_DR_PRESETS):
            r = eval_locomotion_preset(
                bundle, p, device=cli.device, envs_per_regime=cli.envs_per_regime,
                eval_steps=cli.eval_steps, eval_seed=cli.eval_seed + p_idx,
            )
            mres["dr_presets"][p] = r
            print(f"  [DR:{p:22s}] fall={r['fall_rate']:.3f} vx={r['vx_rmse']:.4f}±{r['vx_rmse_ci95']:.4f} vy={r['vy_rmse']:.4f} wz={r['wz_rmse']:.4f} act={r['act_rate_mean']:.3f}(P99={r['act_rate_p99']:.3f}) slip={r['foot_slip_mps']:.3f} refR={r['refresh_to_hold_ratio']:.2f}x", flush=True)

        # 2b. Dynamic command switching across 4 presets
        for p_idx, p in enumerate(DYN_SWITCH_PRESETS):
            r = eval_locomotion_preset(
                bundle, p, device=cli.device, envs_per_regime=cli.envs_per_regime,
                eval_steps=cli.eval_steps, eval_seed=cli.eval_seed + 100 + p_idx, dynamic_cmd_switch=True,
            )
            mres["dyn_switch"][p] = r
            print(f"  [SW:{p:22s}] fall={r['fall_rate']:.3f} vx={r['vx_rmse']:.4f} vy={r['vy_rmse']:.4f} wz={r['wz_rmse']:.4f} act={r['act_rate_mean']:.3f}", flush=True)

        # 3. Extreme OOD stress tests (eval-only)
        for p_idx, p in enumerate(EXTREME_OOD_PRESETS):
            r = eval_locomotion_preset(
                bundle, p, device=cli.device, envs_per_regime=cli.envs_per_regime,
                eval_steps=cli.eval_steps, eval_seed=cli.eval_seed + 200 + p_idx,
            )
            mres["extreme_ood"][p] = r
            print(f"  [OOD:{p:21s}] fall={r['fall_rate']:.3f} surv={r['survival_s']:.2f}s vx={r['vx_rmse']:.4f} vy={r['vy_rmse']:.4f} wz={r['wz_rmse']:.4f} act={r['act_rate_mean']:.3f}", flush=True)

        # 4. Noisy-sensor robustness eval variant (matching training sensor noise)
        for p_idx, p in enumerate(("nominal", "torso_payload", "heldout_heavy_combined")):
            r = eval_locomotion_preset(
                bundle, p, device=cli.device, envs_per_regime=cli.envs_per_regime,
                eval_steps=cli.eval_steps, eval_seed=cli.eval_seed + 300 + p_idx, add_sensor_noise=True,
            )
            mres["noisy_sensor_eval"][p] = r
            print(f"  [NOISY:{p:19s}] fall={r['fall_rate']:.3f} vx={r['vx_rmse']:.4f} vy={r['vy_rmse']:.4f} wz={r['wz_rmse']:.4f} act={r['act_rate_mean']:.3f}", flush=True)

        for grp_name, grp in [("dr8_mean", mres["dr_presets"]), ("dyn_switch4_mean", mres["dyn_switch"]), ("ood4_mean", mres["extreme_ood"])]:
            keys = ["fall_rate", "survival_s", "vx_rmse", "vy_rmse", "wz_rmse", "lin_xy_rmse", "task_reward_rate", "act_rate_mean", "act_rate_p95", "act_rate_p99", "act_jerk_mean", "foot_slip_mps", "torso_roll_std_deg", "refresh_to_hold_ratio"]
            mres[grp_name] = {k: round(float(np.mean([v[k] for v in grp.values()])), 4) for k in keys}

        # 5, 6, 7, 9. Dual-policy 2x2 cross-evaluation on BOTH held-out datasets
        print(f"  -- Cross-eval on V2a-collected held-out trajectories --", flush=True)
        res_on_v2a_ds, zf_mean_v2a = eval_wm_and_latent_diagnostics(bundle, ds_v2a, device=cli.device, label=f"{mname}@ds_v2a")
        print(f"  -- Cross-eval on V3-collected held-out trajectories --", flush=True)
        res_on_v3_ds, zf_mean_v3 = eval_wm_and_latent_diagnostics(bundle, ds_v3, device=cli.device, label=f"{mname}@ds_v3")
        mres["cross_eval_on_v2a_dataset"] = res_on_v2a_ds
        mres["cross_eval_on_v3_dataset"] = res_on_v3_ds

        # 8. Actor-only closed-loop Fast Context interventions (correct / mean / frozen / shuffled / zero_ood)
        if bundle.fast_encoder is not None and zf_mean_v3 is not None:
            interventions: dict[str, Any] = {}
            for p_idx, p in enumerate(("nominal", "torso_payload", "heldout_heavy_combined")):
                interventions[p] = {}
                for fmode in ("correct", "mean", "frozen", "shuffled", "zero"):
                    r = eval_locomotion_preset(
                        bundle, p, device=cli.device, envs_per_regime=cli.envs_per_regime,
                        eval_steps=cli.eval_steps, eval_seed=cli.eval_seed + 400 + p_idx,
                        fast_mode=fmode, fast_mean_vec=zf_mean_v3,
                    )
                    tag = "zero_ood" if fmode == "zero" else fmode
                    interventions[p][tag] = r
                    print(f"  [FAST_INT {p:22s} | {tag:8s}] fall={r['fall_rate']:.3f} vx={r['vx_rmse']:.4f} vy={r['vy_rmse']:.4f} wz={r['wz_rmse']:.4f} act={r['act_rate_mean']:.3f} slip={r['foot_slip_mps']:.3f}", flush=True)
            mres["fast_context_interventions"] = interventions

        report["models"][mname] = mres

    # Legacy V2 shared_heldout_wm_dataset.pt check for historical continuity
    legacy_ds_path = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/shared_heldout_wm_dataset.pt")
    if legacy_ds_path.exists():
        print("\n================ Legacy V2 Shared WM Dataset Check ================", flush=True)
        lds = torch.load(legacy_ds_path, map_location="cpu", weights_only=False)
        report["legacy_v2_shared_wm"] = {}
        for mname, bundle in models.items():
            dyn = bundle.dynamics.eval()
            slow_enc = bundle.history_encoder.eval()
            fast_enc = bundle.fast_encoder.eval() if bundle.fast_encoder is not None else None
            lat_dyn = bundle.latent_dynamics.eval() if bundle.latent_dynamics is not None else None
            assert slow_enc is not None
            s25 = lds["states_25"].to(cli.device)
            a24 = lds["actions_24"].to(cli.device)
            eh = lds["enc_hist"].to(cli.device)
            em = lds["enc_mask"].to(cli.device)
            gt_rep = compute_gencoord_state(s25)
            zs = slow_enc(eh, em)
            zf = fast_enc(eh[:, -16:, :], em[:, -16:]) if fast_enc is not None else None
            aux, rep = s25[:, 0, :7], gt_rep[:, 0]
            preds = []
            for k in range(24):
                if zf is not None and lat_dyn is not None:
                    naux, nrep = dyn(rep, a24[:, k], aux, torch.cat([zs, zf], dim=-1))
                    zf = lat_dyn(rep, a24[:, k], zs, zf)
                    aux, rep = naux, nrep
                else:
                    aux, rep = dyn(rep, a24[:, k], aux, zs)
                preds.append(rep)
            pseq = torch.stack(preds, dim=1)
            gt_n = gt_rep[:, 1:25]
            lres = {}
            for h in (1, 8, 24):
                pz, pg, pv, pw, pq, pvj = decompose_rep_state(pseq[:, :h])
                gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_n[:, :h])
                lres[f"h{h}"] = {
                    "height_mm": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item() * 1000.0), 3),
                    "lin_vel": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                    "joint_pos": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                }
            report["legacy_v2_shared_wm"][mname] = lres
            print(f"  [LEGACY_DS {mname}] h8={lres['h8']} | h24={lres['h24']}", flush=True)

    out_json = out_dir / "fleet_v3_eval_report.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\n[DONE] Saved full Fleet V3 vs V2a evaluation report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
