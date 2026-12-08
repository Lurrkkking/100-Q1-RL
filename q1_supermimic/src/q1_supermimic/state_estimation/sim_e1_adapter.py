"""MuJoCo-to-E1/RTS 200 Hz Sensor Adapter & Paired SIM_GT / SIM_E1 / SIM_RTS Collector.

Single-source-of-truth library module backed strictly by:
  - `q1_supermimic.state_estimation.{q1_kinematics,e0_kinematic,e1_ekf,adapter,rts_smoother}`
  - `q1_supermimic.continual.{collector,pool}`

Zero GT base velocity, zero GT root position, and zero GT contact labels ever enter E1/RTS.
All 200 Hz substeps are captured directly from MuJoCo physics (`dt = 0.005 s`, `decimation = 4`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.continual.collector import (
    ShiftSpec,
    _sample_cmd_row,
    apply_shift_to_env,
    ensure_ood_presets_registered,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    compute_episode_starts,
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_reward import (
    compute_phase_clock,
    compute_q1_hard_termination,
    compute_q1_task_reward,
)
from q1_supermimic.scripts.evaluate import EVAL_REGIMES
from supermimic.utils.gencoord_helpers import compute_gencoord_state

from .adapter import integrate_episode_local_pose
from .complementary_imu import (
    COMP_RTS_IMU_FC1P5_LP15_CFG,
    CompIMUCfg,
    build_state57_from_comp_torch,
    run_e1_rts_comp_200hz,
)
from .e0_kinematic import E0Cfg, E0KinematicEstimator
from .e1_ekf import E1Cfg, E1ContactEKF, quat_wxyz_to_R
from .q1_kinematics import DEFAULT_Q1_URDF
from .rts_smoother import (
    RTS_ADAPT_S15_CFG,
    RTSCfg,
    build_state57_from_rts_torch,
    get_cached_q1_leg_kinematics,
    run_e1_rts_200hz_torch,
)

# Canonical production E1 configuration matching real-robot export (`sigma_vel = 0.05`)
E1_PROD_CFG = E1Cfg(sigma_vel=0.05)


def env_step_capturing_200hz(
    env: Q1VelocityEnv,
    raw_actions: torch.Tensor,
    *,
    prev_action_hold_substeps: int = 0,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
    dict[str, np.ndarray],
]:
    """Exact mirror of `Q1VelocityEnv.step()` capturing every 200 Hz substep sensor frame.

    When `prev_action_hold_substeps == 0`, physics is bit-for-bit identical to `Q1VelocityEnv.step()`.
    """
    actions = torch.clamp(
        raw_actions.to(device=env.device, dtype=torch.float32),
        -env.cfg.action_bound,
        env.cfg.action_bound,
    )
    prev_action = env.last_action.clone()
    pre_step_cmd = env.commands.clone()

    q_target_new = env.default_joint_pos.unsqueeze(0) + env.cfg.action_scale * actions
    q_target_prev = env.default_joint_pos.unsqueeze(0) + env.cfg.action_scale * prev_action

    dec = int(env.cfg.decimation)
    N = int(env.num_envs)
    sub_q = np.zeros((N, dec, 22), dtype=np.float64)
    sub_dq = np.zeros((N, dec, 22), dtype=np.float64)
    sub_w_b = np.zeros((N, dec, 3), dtype=np.float64)
    sub_a_b = np.zeros((N, dec, 3), dtype=np.float64)
    sub_quat = np.zeros((N, dec, 4), dtype=np.float64)
    sub_tau = np.zeros((N, dec, 22), dtype=np.float64)
    sub_gt_v_b = np.zeros((N, dec, 3), dtype=np.float64)

    max_tau = torch.zeros_like(actions)
    tau_sum = torch.zeros_like(actions)
    for s in range(dec):
        q_tgt = q_target_prev if s < prev_action_hold_substeps else q_target_new
        env.robot.set_joint_position_target(q_tgt)
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(env.cfg.physics_dt)
        cur_tau = env.robot.data.actuator_force
        tau_sum = tau_sum + cur_tau
        max_tau = torch.maximum(max_tau, cur_tau.abs())

        d = env.robot.data
        sub_q[:, s] = d.joint_pos.detach().cpu().numpy()
        sub_dq[:, s] = d.joint_vel.detach().cpu().numpy()
        sub_w_b[:, s] = d.root_link_ang_vel_b.detach().cpu().numpy()
        sub_a_b[:, s] = env.get_imu_accel().detach().cpu().numpy()
        sub_quat[:, s] = d.root_link_quat_w.detach().cpu().numpy()
        sub_tau[:, s] = cur_tau.detach().cpu().numpy()
        sub_gt_v_b[:, s] = d.root_link_lin_vel_b.detach().cpu().numpy()

    env.last_applied_torque = tau_sum / float(dec)
    env.last_action = actions.clone()
    env.episode_length_buf += 1
    env.cmd_timer += 1
    if env.cfg.reward.use_gait_phase_reward:
        env.gait_phase = (env.gait_phase + env.cfg.reward.gait_freq * env.step_dt) % 1.0
    post_gait_phase = env.gait_phase.clone()

    post_full_state = env.get_full_state()
    post_aux = post_full_state[:, :7]
    post_rep = compute_gencoord_state(post_full_state)

    reward, reward_terms = compute_q1_task_reward(
        aux_state=post_aux,
        rep_state=post_rep,
        action=actions,
        last_action=prev_action,
        cmd=pre_step_cmd,
        fk=env.fk,
        default_joint_pos=env.default_joint_pos,
        soft_joint_pos_limits=env.soft_joint_pos_limits,
        posture_weights=env.posture_weights,
        cfg=env.cfg.reward,
        dt=env.step_dt,
        gait_phase=post_gait_phase if env.cfg.reward.use_gait_phase_reward else None,
    )
    env.last_reward_terms = reward_terms

    terminated = compute_q1_hard_termination(post_rep, env.cfg.reward)
    truncated = (env.episode_length_buf >= env.max_episode_length) & (~terminated)
    done = terminated | truncated

    resample_ids = torch.nonzero((env.cmd_timer >= env._cmd_resample_steps) & (~done), as_tuple=False).squeeze(-1)
    if resample_ids.numel() > 0:
        env._sample_commands(resample_ids)

    done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
    if done_ids.numel() > 0:
        env._reset_idx(done_ids)

    extras = {
        "post_step_full_state": post_full_state,
        "post_step_rep_state": post_rep,
        "post_step_gait_phase": post_gait_phase,
        "post_step_phase_clock": compute_phase_clock(post_gait_phase, pre_step_cmd),
        "pre_step_cmd": pre_step_cmd,
        "reward_terms": reward_terms,
        "max_abs_torque": max_tau,
        "mean_applied_torque": env.last_applied_torque.clone(),
        "step_action": actions,
        "prev_action": prev_action,
    }
    sub_200hz = {
        "q": sub_q,
        "dq": sub_dq,
        "w_b": sub_w_b,
        "a_b": sub_a_b,
        "quat": sub_quat,
        "tau": sub_tau,
        "gt_v_b": sub_gt_v_b,
    }
    return env.get_observations(), reward, terminated, truncated, extras, sub_200hz


@torch.no_grad()
def run_authoritative_e1_on_200hz_sim(
    q_200: np.ndarray,
    dq_200: np.ndarray,
    w_b_200: np.ndarray,
    a_b_200: np.ndarray,
    quat_200: np.ndarray,
    t_200: np.ndarray,
    reset_200: np.ndarray,
    sample_idx_50: np.ndarray,
    q_50: np.ndarray,
    dq_50: np.ndarray,
    w_b_50: np.ndarray,
    quat_50: np.ndarray,
    reset_50: np.ndarray,
    *,
    dt_50: float = 0.02,
    ekf_cfg: E1Cfg | None = None,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
) -> dict[str, np.ndarray]:
    """Run canonical 200 Hz `E1ContactEKF` (`sigma_vel=0.05` default) + 50 Hz SO(3) pose integration."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        kin = get_cached_q1_leg_kinematics(urdf_path, dtype=torch.float64, device="cpu")
        cfg = ekf_cfg or E1_PROD_CFG

        q_t = torch.from_numpy(np.asarray(q_200, dtype=np.float64))
        dq_t = torch.from_numpy(np.asarray(dq_200, dtype=np.float64))
        w_t = torch.from_numpy(np.asarray(w_b_200, dtype=np.float64))
        a_t = torch.from_numpy(np.asarray(a_b_200, dtype=np.float64))
        R_t = quat_wxyz_to_R(torch.from_numpy(np.asarray(quat_200, dtype=np.float64)))
        t_t = torch.from_numpy(np.asarray(t_200, dtype=np.float64))
        rst_t = torch.from_numpy(np.asarray(reset_200, dtype=bool))
        down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
        g_t = (R_t.transpose(-1, -2) @ down).squeeze(-1)

        e0 = E0KinematicEstimator(kin, E0Cfg(lpf_alpha=1.0))
        pf = e0.per_foot(q_t, dq_t, w_t, g_t)
        o0 = e0.run_sequence(q_t, dq_t, w_t, g_t, reset=rst_t)

        ekf = E1ContactEKF(cfg)
        o1 = ekf.run_sequence(
            t_t,
            w_t,
            a_t,
            pf["p_sole"],
            o0["contact_p"],
            R_t,
            o0["height"],
            reset=rst_t,
            v_feet=pf["v_feet"],
        )

        ci = torch.from_numpy(np.asarray(sample_idx_50, dtype=np.int64))
        v_b_t = o1["v_b"][:, ci]
        v_b_std_t = torch.diagonal(o1["cov_v_b"][:, ci], dim1=-2, dim2=-1).clamp(min=1e-9).sqrt()
        z_est_t = o1["p_w"][:, ci, 2]
        slip_t = o1["slip"][:, ci]
        reinit_t = o1["reinit"][:, ci]
        contact_prob_t = o0["contact_p"][:, ci]
        ba_t = o1["ba"][:, ci]
        bg_t = o1["bg"][:, ci]

        slip_any = slip_t.any(dim=-1)
        conf_t = (
            torch.exp(-torch.linalg.norm(v_b_std_t[:, :, :2], dim=-1) / 0.12)
            * (1.0 - 0.5 * slip_any.to(torch.float64))
        ).to(torch.float32)
        valid_t = (
            torch.isfinite(v_b_t).all(dim=-1)
            & (torch.linalg.norm(v_b_t, dim=-1) < 5.0)
            & (z_est_t > 0.10)
            & (z_est_t < 0.85)
            & (~reinit_t)
        )

        q50_t = torch.from_numpy(np.asarray(q_50, dtype=np.float64))
        dq50_t = torch.from_numpy(np.asarray(dq_50, dtype=np.float64))
        wb50_t = torch.from_numpy(np.asarray(w_b_50, dtype=np.float64))
        R_ahrs_50 = quat_wxyz_to_R(torch.from_numpy(np.asarray(quat_50, dtype=np.float64)))
        rst50_t = torch.from_numpy(np.asarray(reset_50, dtype=bool))

        p_w, q_w, R_wb = integrate_episode_local_pose(
            v_b=v_b_t,
            w_b=wb50_t,
            R_ahrs=R_ahrs_50,
            z_est=z_est_t,
            dt=dt_50,
            reset=rst50_t,
            substep_coeff=0.625,
            ahrs_tilt_gain=0.05,
        )
        v_w = (R_wb @ v_b_t.unsqueeze(-1)).squeeze(-1)
        w_w = (R_wb @ wb50_t.unsqueeze(-1)).squeeze(-1)
        state_57 = torch.cat([p_w, q_w, q50_t, v_w, w_w, dq50_t], dim=-1).to(torch.float32)

        return {
            "state_57": state_57.numpy(),
            "v_b": v_b_t.to(torch.float32).numpy(),
            "v_b_std": v_b_std_t.to(torch.float32).numpy(),
            "z_est": z_est_t.to(torch.float32).numpy(),
            "conf": conf_t.numpy(),
            "valid": valid_t.numpy(),
            "contact_prob": contact_prob_t.to(torch.float32).numpy(),
            "slip": slip_t.numpy(),
            "reinit": reinit_t.numpy(),
            "ba": ba_t.to(torch.float32).numpy(),
            "bg": bg_t.to(torch.float32).numpy(),
        }
    finally:
        torch.set_num_threads(prev_threads)


@torch.no_grad()
def run_rts_on_200hz_sim(
    q_200: np.ndarray | torch.Tensor,
    dq_200: np.ndarray | torch.Tensor,
    w_b_200: np.ndarray | torch.Tensor,
    a_b_200: np.ndarray | torch.Tensor,
    quat_200: np.ndarray | torch.Tensor,
    t_200: np.ndarray | torch.Tensor,
    reset_200: np.ndarray | torch.Tensor,
    sample_idx_50: np.ndarray | torch.Tensor,
    q_50: np.ndarray | torch.Tensor,
    dq_50: np.ndarray | torch.Tensor,
    w_b_50: np.ndarray | torch.Tensor,
    quat_50: np.ndarray | torch.Tensor,
    reset_50: np.ndarray | torch.Tensor,
    *,
    dt_50: float = 0.02,
    rts_cfg: RTSCfg = RTS_ADAPT_S15_CFG,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    """Run offline 200 Hz `RTS_adapt_s15` + 50 Hz SO(3) pose re-integration on a 200 Hz sim stream."""
    rts_out = run_e1_rts_200hz_torch(
        t_200=t_200,
        q_200=q_200,
        dq_200=dq_200,
        w_b_200=w_b_200,
        a_b_200=a_b_200,
        quat_200=quat_200,
        reset_200=reset_200,
        cfg=rts_cfg,
        urdf_path=urdf_path,
        device=device,
        dtype=dtype,
    )
    res = build_state57_from_rts_torch(
        rts_out=rts_out,
        q_50=q_50,
        dq_50=dq_50,
        w_b_50=w_b_50,
        quat_50=quat_50,
        reset_50=reset_50,
        sample_idx_50=sample_idx_50,
        dt_50=dt_50,
        reintegrate_pos=True,
        device=device,
    )
    res["rts_raw"] = rts_out
    return res


@torch.no_grad()
def run_comp_on_200hz_sim(
    *,
    q_200: np.ndarray | torch.Tensor,
    dq_200: np.ndarray | torch.Tensor,
    w_b_200: np.ndarray | torch.Tensor,
    a_b_200: np.ndarray | torch.Tensor,
    quat_200: np.ndarray | torch.Tensor,
    t_200: np.ndarray | torch.Tensor,
    reset_200: np.ndarray | torch.Tensor,
    sample_idx_50: np.ndarray | torch.Tensor,
    q_50: np.ndarray | torch.Tensor,
    dq_50: np.ndarray | torch.Tensor,
    w_b_50: np.ndarray | torch.Tensor,
    quat_50: np.ndarray | torch.Tensor,
    reset_50: np.ndarray | torch.Tensor,
    dt_50: float = 0.02,
    comp_cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
    rts_precomputed: dict[str, torch.Tensor | np.ndarray] | None = None,
    include_e1: bool = False,
    urdf_path: Path | str = DEFAULT_Q1_URDF,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> dict[str, Any]:
    """Run offline 200 Hz `Comp_RTS_IMU` + 50 Hz SO(3) pose re-integration on a 200 Hz sim stream."""
    comp_out = run_e1_rts_comp_200hz(
        t_200=t_200,
        q_200=q_200,
        dq_200=dq_200,
        w_b_200=w_b_200,
        a_b_200=a_b_200,
        quat_200=quat_200,
        reset_200=reset_200,
        cfg=comp_cfg,
        include_e1=include_e1,
        rts_precomputed=rts_precomputed,
        urdf_path=urdf_path,
        device=device,
        dtype=dtype,
    )
    res = build_state57_from_comp_torch(
        comp_out=comp_out,
        q_50=q_50,
        dq_50=dq_50,
        w_b_50=w_b_50,
        quat_50=quat_50,
        reset_50=reset_50,
        sample_idx_50=sample_idx_50,
        dt_50=dt_50,
        reintegrate_pos=True,
        device=device,
    )
    res["comp_raw"] = comp_out
    return res


@torch.no_grad()
def collect_paired_sim_gt_and_e1(
    bundle: Any,
    spec: ShiftSpec,
    *,
    num_envs: int = 6,
    steps: int = 500,
    device: str = "cuda:0",
    seed: int = 1200,
    fixed_commands: torch.Tensor | None = None,
    piecewise_cmds: bool = True,
    cmd_switch_interval: int = 100,
    noisy_obs: bool = False,
    prev_action_hold_substeps: int = 0,
    sensor_noise_cfg: dict[str, float] | None = None,
    imu_acc_4substep_mean: bool = False,
    include_rts: bool = False,
    rts_cfg: RTSCfg = RTS_ADAPT_S15_CFG,
    include_comp: bool = False,
    comp_cfg: CompIMUCfg = COMP_RTS_IMU_FC1P5_LP15_CFG,
    rts_device: str = "cpu",
) -> dict[str, Any]:
    """Collect exact same-trajectory paired `SIM_GT`, `SIM_E1`, optional `SIM_RTS`, and optional `SIM_COMP`."""
    ensure_ood_presets_registered()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng_np = np.random.default_rng(seed + 999)

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    env_cfg = bundle.env_cfg
    hist_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))

    cfg = Q1VelocityEnvCfg(
        num_envs=num_envs,
        physics_dt=env_cfg.physics_dt,
        decimation=env_cfg.decimation,
        episode_length_s=steps * env_cfg.step_dt + 2.0,
        use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False,
        action_scale=env_cfg.action_scale,
        action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z,
        reward=env_cfg.reward,
        dr=Q1DRCfg(enabled=False, eval_preset=spec.dr_preset),
    )
    env = Q1VelocityEnv(cfg, device=device)
    apply_shift_to_env(env, spec)
    regimes = list(EVAL_REGIMES.values())
    cmd_gen = torch.Generator(device="cpu").manual_seed(seed + 13)
    if fixed_commands is not None:
        cmd = fixed_commands.to(device).clone()
        piecewise_cmds = False
    else:
        cmd = torch.zeros((num_envs, 3), device=device)
        for e in range(num_envs):
            cmd[e] = torch.tensor(regimes[e % len(regimes)], device=device)
    env.set_fixed_commands(cmd)
    rep = make_q1_gencoord_representation(
        env.default_joint_pos, env.soft_joint_pos_limits, env.fk, device=device
    )
    obs = env.reset()

    def _oa(o: dict[str, torch.Tensor]) -> torch.Tensor:
        return rep.add_proprio_noise(o["actor"]) if noisy_obs else o["actor"]

    def _oe(o: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], dim=-1)
        if noisy_obs:
            return add_encoder_sensor_noise(
                raw, rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std
            )
        return raw

    B = num_envs
    T = steps
    dec = int(env.cfg.decimation)
    physics_dt = float(env.cfg.physics_dt)

    gt_state_57 = torch.zeros((B, T, 57), dtype=torch.float32)
    enc97 = torch.zeros((B, T, 97), dtype=torch.float32)
    actor72 = torch.zeros((B, T, 72), dtype=torch.float32)
    action_buf = torch.zeros((B, T, 22), dtype=torch.float32)
    prev_action_buf = torch.zeros((B, T, 22), dtype=torch.float32)
    command_buf = torch.zeros((B, T, 3), dtype=torch.float32)
    terminated_buf = torch.zeros((B, T), dtype=torch.bool)
    truncated_buf = torch.zeros((B, T), dtype=torch.bool)
    reset_50 = np.zeros((B, T), dtype=bool)
    timestamp_buf = torch.zeros((B, T), dtype=torch.float32)
    episode_id_buf = torch.zeros((B, T), dtype=torch.long)
    refresh_buf = torch.zeros((B, T), dtype=torch.bool)

    q_50 = np.zeros((B, T, 22), dtype=np.float64)
    dq_50 = np.zeros((B, T, 22), dtype=np.float64)
    w_b_50 = np.zeros((B, T, 3), dtype=np.float64)
    quat_50 = np.zeros((B, T, 4), dtype=np.float64)

    T200 = 1 + T * dec
    q_200 = np.zeros((B, T200, 22), dtype=np.float64)
    dq_200 = np.zeros((B, T200, 22), dtype=np.float64)
    w_b_200 = np.zeros((B, T200, 3), dtype=np.float64)
    a_b_200 = np.zeros((B, T200, 3), dtype=np.float64)
    quat_200 = np.zeros((B, T200, 4), dtype=np.float64)
    t_200 = np.tile(np.arange(T200, dtype=np.float64) * physics_dt, (B, 1))
    reset_200 = np.zeros((B, T200), dtype=bool)
    reset_200[:, 0] = True
    reset_50[:, 0] = True

    d0 = env.robot.data
    q_200[:, 0] = d0.joint_pos.detach().cpu().numpy()
    dq_200[:, 0] = d0.joint_vel.detach().cpu().numpy()
    w_b_200[:, 0] = d0.root_link_ang_vel_b.detach().cpu().numpy()
    a_b_200[:, 0] = env.get_imu_accel().detach().cpu().numpy()
    quat_200[:, 0] = d0.root_link_quat_w.detach().cpu().numpy()

    hist = _oa(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_hist = _oe(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((B, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((B, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(
        B,
        slow_enc.output_dim,
        enabled=slow_enc.cfg.context_smoothing_enabled,
        beta=slow_enc.cfg.context_smoothing_beta,
        num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
        device=device,
    )
    ctx_steps = torch.zeros(B, dtype=torch.long, device=device)
    ctx_need = torch.ones(B, dtype=torch.bool, device=device)
    last_sub_a_mean = a_b_200[:, 0].copy()

    for t in range(T):
        if piecewise_cmds and t > 0 and t % cmd_switch_interval == 0:
            for e in range(B):
                if e % 2 == 0:
                    cmd[e] = torch.tensor(regimes[(e + t // cmd_switch_interval) % len(regimes)], device=device)
            rand_mask = torch.arange(B) % 2 == 1
            cmd[rand_mask] = _sample_cmd_row(int(rand_mask.sum()), env_cfg, cmd_gen, device)
            env.set_fixed_commands(cmd)
            obs["command"] = env.commands.clone()

        ref_m = ctx_need | (ctx_steps >= ctx_int)
        if ref_m.any():
            idx = torch.nonzero(ref_m, as_tuple=False).squeeze(-1)
            z_slow[idx] = smoother.push_and_compute(idx, slow_enc(enc_hist[idx], enc_mask[idx]).float())
            ctx_steps[idx] = 0
            ctx_need[idx] = False
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        actions = actor(
            TensorDict(
                {"history": hist, "command": obs["command"], "context": torch.cat([z_slow, z_fast], dim=-1)},
                batch_size=[B],
                device=device,
            )
        ).float()
        actions_clamped = torch.clamp(actions, -env.cfg.action_bound, env.cfg.action_bound)

        gt_state_57[:, t] = obs["full_state"].cpu()
        actor72[:, t] = obs["actor"].cpu()
        imu_for_enc = (
            torch.from_numpy(last_sub_a_mean).to(device=device, dtype=torch.float32)
            if imu_acc_4substep_mean
            else obs["imu_accel"]
        )
        enc97[:, t] = torch.cat([obs["actor"], obs["motor_torque"], imu_for_enc], dim=-1).cpu()
        action_buf[:, t] = actions_clamped.cpu()
        prev_action_buf[:, t] = obs["actor"][:, 50:72].cpu()
        command_buf[:, t] = obs["command"].cpu()
        timestamp_buf[:, t] = obs["timestamp"].cpu()
        episode_id_buf[:, t] = obs["episode_id"].cpu()
        refresh_buf[:, t] = ref_m.cpu()

        d_pre = env.robot.data
        q_50[:, t] = d_pre.joint_pos.detach().cpu().numpy()
        dq_50[:, t] = d_pre.joint_vel.detach().cpu().numpy()
        w_b_50[:, t] = d_pre.root_link_ang_vel_b.detach().cpu().numpy()
        quat_50[:, t] = d_pre.root_link_quat_w.detach().cpu().numpy()

        next_obs, _, term, trunc, _, sub = env_step_capturing_200hz(
            env, actions, prev_action_hold_substeps=prev_action_hold_substeps
        )
        terminated_buf[:, t] = term.cpu()
        truncated_buf[:, t] = trunc.cpu()
        last_sub_a_mean = sub["a_b"].mean(axis=1)

        base_i = t * dec + 1
        q_200[:, base_i : base_i + dec] = sub["q"]
        dq_200[:, base_i : base_i + dec] = sub["dq"]
        w_b_200[:, base_i : base_i + dec] = sub["w_b"]
        a_b_200[:, base_i : base_i + dec] = sub["a_b"]
        quat_200[:, base_i : base_i + dec] = sub["quat"]

        done = (term | trunc).bool()
        if done.any() and (t + 1 < T):
            done_np = done.cpu().numpy()
            reset_50[done_np, t + 1] = True
            reset_200[done_np, (t + 1) * dec] = True
            d_rst = env.robot.data
            q_200[done_np, (t + 1) * dec] = d_rst.joint_pos.detach().cpu().numpy()[done_np]
            dq_200[done_np, (t + 1) * dec] = d_rst.joint_vel.detach().cpu().numpy()[done_np]
            w_b_200[done_np, (t + 1) * dec] = d_rst.root_link_ang_vel_b.detach().cpu().numpy()[done_np]
            a_b_200[done_np, (t + 1) * dec] = env.get_imu_accel().detach().cpu().numpy()[done_np]
            quat_200[done_np, (t + 1) * dec] = d_rst.root_link_quat_w.detach().cpu().numpy()[done_np]

        na = _oa(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], dim=1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(
            done.unsqueeze(-1),
            rm,
            torch.cat([enc_mask[:, 1:], torch.ones((B, 1), dtype=torch.bool, device=device)], dim=1),
        )
        ctx_steps = torch.where(done, torch.zeros_like(ctx_steps), ctx_steps + 1)
        ctx_need = ctx_need | done
        smoother.reset(done)
        obs = next_obs

    env.close()

    q_200_in, dq_200_in, w_b_200_in, a_b_200_in = q_200.copy(), dq_200.copy(), w_b_200.copy(), a_b_200.copy()
    q_50_in, dq_50_in, w_b_50_in = q_50.copy(), dq_50.copy(), w_b_50.copy()
    if sensor_noise_cfg:
        if sensor_noise_cfg.get("q_std", 0.0) > 0:
            n_q = rng_np.normal(0.0, sensor_noise_cfg["q_std"], size=q_200_in.shape)
            q_200_in += n_q
            q_50_in += n_q[:, ::dec][:, :T]
        if sensor_noise_cfg.get("dq_std", 0.0) > 0:
            n_dq = rng_np.normal(0.0, sensor_noise_cfg["dq_std"], size=dq_200_in.shape)
            dq_200_in += n_dq
            dq_50_in += n_dq[:, ::dec][:, :T]
        if sensor_noise_cfg.get("gyro_std", 0.0) > 0:
            n_w = rng_np.normal(0.0, sensor_noise_cfg["gyro_std"], size=w_b_200_in.shape)
            w_b_200_in += n_w
            w_b_50_in += n_w[:, ::dec][:, :T]
        if sensor_noise_cfg.get("acc_std", 0.0) > 0:
            a_b_200_in += rng_np.normal(0.0, sensor_noise_cfg["acc_std"], size=a_b_200_in.shape)

    sample_idx_50 = np.arange(T, dtype=np.int64) * dec
    e1_out = run_authoritative_e1_on_200hz_sim(
        q_200=q_200_in,
        dq_200=dq_200_in,
        w_b_200=w_b_200_in,
        a_b_200=a_b_200_in,
        quat_200=quat_200,
        t_200=t_200,
        reset_200=reset_200,
        sample_idx_50=sample_idx_50,
        q_50=q_50_in,
        dq_50=dq_50_in,
        w_b_50=w_b_50_in,
        quat_50=quat_50,
        reset_50=reset_50,
        dt_50=float(env_cfg.step_dt),
    )

    reset_t = torch.from_numpy(reset_50)
    starts = compute_episode_starts(reset_t)
    truncated_buf[:, -1] = True

    shared = {
        "enc97": enc97,
        "actor72": actor72,
        "action": action_buf,
        "prev_action": prev_action_buf,
        "command": command_buf,
        "starts": starts,
        "terminated": terminated_buf,
        "truncated": truncated_buf,
        "context_refresh_anchor": refresh_buf,
        "timestamp": timestamp_buf,
        "episode_id": episode_id_buf,
        "step_convention": STEP_CONVENTION_PRE,
    }
    sim_gt_dict = {
        **shared,
        "state_57": gt_state_57,
        "conf": torch.ones((B, T), dtype=torch.float32),
        "valid": torch.ones((B, T), dtype=torch.bool),
        "provenance": PROVENANCE_SIM_GT,
    }
    sim_e1_dict = {
        **shared,
        "state_57": torch.from_numpy(e1_out["state_57"]),
        "conf": torch.from_numpy(e1_out["conf"]),
        "valid": torch.from_numpy(e1_out["valid"]),
        "provenance": PROVENANCE_REAL_EST,
        "est_v_b_e1": torch.from_numpy(e1_out["v_b"]),
        "est_v_b_std": torch.from_numpy(e1_out["v_b_std"]),
        "est_z_e1": torch.from_numpy(e1_out["z_est"]),
        "est_contact_prob": torch.from_numpy(e1_out["contact_prob"]),
        "est_slip": torch.from_numpy(e1_out["slip"]),
        "est_reinit": torch.from_numpy(e1_out["reinit"]),
    }

    result: dict[str, Any] = {
        "sim_gt": sim_gt_dict,
        "sim_e1": sim_e1_dict,
        "e1_diag_raw": e1_out,
        "stream_200hz": {
            "q_200": q_200_in,
            "dq_200": dq_200_in,
            "w_b_200": w_b_200_in,
            "a_b_200": a_b_200_in,
            "quat_200": quat_200,
            "t_200": t_200,
            "reset_200": reset_200,
            "q_50": q_50_in,
            "dq_50": dq_50_in,
            "w_b_50": w_b_50_in,
            "quat_50": quat_50,
            "reset_50": reset_50,
        },
        "meta": {
            "spec": spec.name,
            "num_envs": B,
            "steps": T,
            "seed": seed,
            "prev_action_hold_substeps": prev_action_hold_substeps,
            "terminated_count": int(terminated_buf.sum().item()),
            "e1_valid_frac": float(e1_out["valid"].mean()),
            "e1_conf_mean": float(e1_out["conf"].mean()),
            "e1_slip_rate": float(e1_out["slip"].any(-1).mean()),
            "e1_reinit_count": int(e1_out["reinit"].sum()),
        },
    }

    rts_res: dict[str, Any] | None = None
    if include_rts:
        rts_res = run_rts_on_200hz_sim(
            q_200=q_200_in,
            dq_200=dq_200_in,
            w_b_200=w_b_200_in,
            a_b_200=a_b_200_in,
            quat_200=quat_200,
            t_200=t_200,
            reset_200=reset_200,
            sample_idx_50=sample_idx_50,
            q_50=q_50_in,
            dq_50=dq_50_in,
            w_b_50=w_b_50_in,
            quat_50=quat_50,
            reset_50=reset_50,
            dt_50=float(env_cfg.step_dt),
            rts_cfg=rts_cfg,
            device=rts_device,
            dtype=torch.float64,
        )
        result["sim_rts"] = {
            **shared,
            "state_57": rts_res["state_57"].cpu(),
            "conf": rts_res["conf_50"].cpu(),
            "valid": rts_res["valid_50"].cpu(),
            "provenance": PROVENANCE_REAL_EST,
            "est_v_b_e1": torch.from_numpy(e1_out["v_b"]),
            "est_v_b_rts": rts_res["v_b_50"].cpu(),
            "est_v_b_std": rts_res["v_b_std_50"].cpu(),
            "est_z_rts": rts_res["z_50"].cpu(),
            "est_contact_prob": rts_res["contact_prob_50"].cpu(),
            "est_slip": rts_res["slip_50"].cpu(),
            "est_reinit": rts_res["reinit_50"].cpu(),
        }
        result["rts_diag_raw"] = rts_res

    if include_comp:
        rts_pre = (
            rts_res["rts_raw"]
            if (rts_res is not None and comp_cfg.rts_cfg == rts_cfg)
            else None
        )
        comp_res = run_comp_on_200hz_sim(
            q_200=q_200_in,
            dq_200=dq_200_in,
            w_b_200=w_b_200_in,
            a_b_200=a_b_200_in,
            quat_200=quat_200,
            t_200=t_200,
            reset_200=reset_200,
            sample_idx_50=sample_idx_50,
            q_50=q_50_in,
            dq_50=dq_50_in,
            w_b_50=w_b_50_in,
            quat_50=quat_50,
            reset_50=reset_50,
            dt_50=float(env_cfg.step_dt),
            comp_cfg=comp_cfg,
            rts_precomputed=rts_pre,
            include_e1=False,
            device=rts_device,
            dtype=torch.float64,
        )
        result["sim_comp"] = {
            **shared,
            "state_57": comp_res["state_57"].cpu(),
            "conf": comp_res["conf_50"].cpu(),
            "valid": comp_res["valid_50"].cpu(),
            "provenance": PROVENANCE_REAL_EST,
            "estimator_type": comp_cfg.name,
            "est_v_b_e1": torch.from_numpy(e1_out["v_b"]),
            "est_v_b_rts": comp_res["v_b_rts_50"].cpu(),
            "est_v_b_comp": comp_res["v_b_comp_50"].cpu(),
            "est_v_b_std": comp_res["v_b_std_50"].cpu(),
            "est_z_comp": comp_res["z_50"].cpu(),
            "est_contact_prob": comp_res["contact_prob_50"].cpu(),
            "est_slip": comp_res["slip_50"].cpu(),
            "est_reinit": comp_res["reinit_50"].cpu(),
        }
        result["comp_diag_raw"] = comp_res
    return result


__all__ = [
    "E1_PROD_CFG",
    "env_step_capturing_200hz",
    "run_authoritative_e1_on_200hz_sim",
    "run_rts_on_200hz_sim",
    "run_comp_on_200hz_sim",
    "collect_paired_sim_gt_and_e1",
]
