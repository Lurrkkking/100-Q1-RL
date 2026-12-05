"""Collect a state-estimation dataset with the FROZEN Fleet V3 policy (no training, no V3 edits).

For each physical condition (8 standard DR presets + 4 eval-only extreme OOD presets) it runs the
V3 actor + slow/fast encoders exactly like ``eval_fleet_v3.eval_locomotion_preset`` and records:

  200 Hz (every physics substep):  q, dq, actuator torque, IMU gyro, IMU accelerometer (specific
      force at imu_in_pelvis)  -> ESTIMATOR INPUTS
      GT root pos/quat/lin_vel_w/ang_vel_w, GT foot-sphere centre pos/vel -> GT (eval/supervision only)
  50 Hz (control):  raw actions, commands (analysis only), GT reward, terminated/reset flags.

Command modes per env: fixed regimes (stand/forward/backward/lateral/turn), random piecewise
commands with transitions/standing, and the eval DynSwitch schedule (DynSwitch presets only).
Two policy-observation variants: clean, and training-style noisy policy observations.

GT and estimator inputs are stored under separate keys ("sens/*" vs "gt/*").
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
from tensordict import TensorDict

import mujoco

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS, Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.env.task_reward import compute_q1_hard_termination, compute_q1_task_reward
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_checkpoint_bundle
from supermimic.utils.gencoord_helpers import compute_gencoord_state

import importlib.util
import sys

_spec = importlib.util.spec_from_file_location(
    "eval_fleet_v3", str(Path(__file__).resolve().parents[1] / "eval_fleet_v3.py")
)
_ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_fleet_v3"] = _ev
_spec.loader.exec_module(_ev)
ALL_DR_PRESETS = _ev.ALL_DR_PRESETS
DYN_SWITCH_PRESETS = _ev.DYN_SWITCH_PRESETS
DYN_SWITCH_SCHEDULE = _ev.DYN_SWITCH_SCHEDULE
EXTREME_OOD_PRESETS = _ev.EXTREME_OOD_PRESETS
_ev._register_eval_ood_presets()


@dataclass
class Cli:
    checkpoint: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    out_dir: str = "env_runtime/runs/state_estimation/dataset_v1"
    device: str = "cuda:0"
    steps: int = 500                 # 10 s at 50 Hz
    envs_per_regime: int = 4         # fixed-command envs per regime (7 regimes)
    random_envs: int = 28
    dynswitch_envs: int = 16
    seed: int = 7000
    presets: str = "all"             # comma list or 'all'
    policy_noise_variants: str = "clean,noisy"
    random_cmd_interval_s: float = 2.5


def _foot_sphere_geom_rows(env: Q1VelocityEnv) -> list[int]:
    names = list(env.robot.geom_names)
    rows = []
    for side in ("left", "right"):
        cand = [i for i, n in enumerate(names) if n.startswith(f"{side}_ankle_roll_link_sphere") or f"{side}_ankle_roll_link_sphere" in n]
        assert len(cand) == 4, (side, cand, names)
        rows += cand
    return rows


def _sensor_adr(env: Q1VelocityEnv, name: str) -> int:
    for n in (f"robot/{name}", name):
        sid = mujoco.mj_name2id(env.sim.mj_model, mujoco.mjtObj.mjOBJ_SENSOR, n)
        if sid >= 0:
            return int(env.sim.mj_model.sensor_adr[sid])
    raise RuntimeError(name)


def step_and_record(env: Q1VelocityEnv, raw_actions: torch.Tensor, rec: dict, geom_rows, gyro_adr, acc_adr):
    """Exact replica of Q1VelocityEnv.step (q1_velocity_env.py:370-449) + per-substep recording."""
    cfg = env.cfg
    actions = torch.clamp(raw_actions.to(device=env.device, dtype=torch.float32), -cfg.action_bound, cfg.action_bound)
    prev_action = env.last_action.clone()
    pre_step_cmd = env.commands.clone()
    q_target = env.default_joint_pos.unsqueeze(0) + cfg.action_scale * actions
    max_tau = torch.zeros_like(actions)
    tau_sum = torch.zeros_like(actions)
    d = env.robot.data
    for _ in range(cfg.decimation):
        env.robot.set_joint_position_target(q_target)
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(cfg.physics_dt)
        cur_tau = d.actuator_force
        tau_sum = tau_sum + cur_tau
        max_tau = torch.maximum(max_tau, cur_tau.abs())
        sd = env.sim.data.sensordata
        rec["sens/q"].append(d.joint_pos.clone())
        rec["sens/dq"].append(d.joint_vel.clone())
        rec["sens/tau"].append(cur_tau.clone())
        rec["sens/gyro"].append(sd[:, gyro_adr:gyro_adr + 3].clone())
        rec["sens/acc"].append(sd[:, acc_adr:acc_adr + 3].clone())
        rec["gt/root_pos"].append((d.root_link_pos_w - env.scene.env_origins).clone())
        rec["gt/root_quat"].append(d.root_link_quat_w.clone())
        rec["gt/root_lin_vel_w"].append(d.root_link_lin_vel_w.clone())
        rec["gt/root_ang_vel_w"].append(d.root_link_ang_vel_w.clone())
        rec["gt/sphere_pos_w"].append((d.geom_pos_w[:, geom_rows] - env.scene.env_origins[:, None]).clone())
        rec["gt/sphere_vel_w"].append(d.geom_lin_vel_w[:, geom_rows].clone())
    env.last_applied_torque = tau_sum / float(cfg.decimation)
    env.last_action = actions.clone()
    env.episode_length_buf += 1
    env.cmd_timer += 1
    if cfg.reward.use_gait_phase_reward:
        env.gait_phase = (env.gait_phase + cfg.reward.gait_freq * env.step_dt) % 1.0
    post_gait_phase = env.gait_phase.clone()
    post_full_state = env.get_full_state()
    post_aux = post_full_state[:, :7]
    post_rep = compute_gencoord_state(post_full_state)
    reward, reward_terms = compute_q1_task_reward(
        aux_state=post_aux, rep_state=post_rep, action=actions, last_action=prev_action, cmd=pre_step_cmd,
        fk=env.fk, default_joint_pos=env.default_joint_pos, soft_joint_pos_limits=env.soft_joint_pos_limits,
        posture_weights=env.posture_weights, cfg=cfg.reward, dt=env.step_dt,
        gait_phase=post_gait_phase if cfg.reward.use_gait_phase_reward else None,
    )
    env.last_reward_terms = reward_terms
    terminated = compute_q1_hard_termination(post_rep, cfg.reward)
    truncated = (env.episode_length_buf >= env.max_episode_length) & ~terminated
    done = terminated | truncated
    resample_ids = torch.nonzero((env.cmd_timer >= env._cmd_resample_steps) & ~done, as_tuple=False).squeeze(-1)
    if resample_ids.numel() > 0:
        env._sample_commands(resample_ids)
    reset_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
    if reset_ids.numel() > 0:
        env._reset_idx(reset_ids)
    next_obs = env.get_observations()
    rec["ctrl/action"].append(actions.clone())
    rec["ctrl/prev_action"].append(prev_action.clone())
    rec["ctrl/command"].append(pre_step_cmd.clone())
    rec["ctrl/reward_gt"].append(reward.clone())
    rec["ctrl/r_track_lin_gt"].append(reward_terms["track_lin_vel"].clone())
    rec["ctrl/terminated"].append(terminated.clone())
    rec["ctrl/truncated"].append(truncated.clone())
    rec["gt/post_full_state"].append(post_full_state.clone())
    return next_obs, reward, terminated, truncated


@torch.no_grad()
def run_condition(bundle, preset: str, policy_noise: bool, cli: Cli, seed: int, out_path: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    env_cfg = bundle.env_cfg
    hist_len = bundle.history_length
    device = cli.device
    regimes = list(EVAL_REGIMES.keys())
    n_fixed = len(regimes) * cli.envs_per_regime
    n_dyn = cli.dynswitch_envs if preset in DYN_SWITCH_PRESETS else 0
    num_envs = n_fixed + cli.random_envs + n_dyn
    eval_cfg = Q1VelocityEnvCfg(
        num_envs=num_envs, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
        episode_length_s=cli.steps * env_cfg.step_dt + 2.0, use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False, action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward, dr=Q1DRCfg(enabled=False, eval_preset=preset),
    )
    env = Q1VelocityEnv(eval_cfg, device=device)
    geom_rows = _foot_sphere_geom_rows(env)
    gyro_adr = _sensor_adr(env, "imu_ang_vel")
    acc_adr = _sensor_adr(env, "imu_lin_acc")
    rep_noise = make_q1_gencoord_representation(env.default_joint_pos, env.soft_joint_pos_limits, env.fk,
                                                env.step_dt, eval_cfg.decimation, device)

    # ---- command schedules (commands are NEVER given to estimators) ----
    cmd_mode = torch.zeros(num_envs, dtype=torch.long)  # 0 fixed, 1 random piecewise, 2 dynswitch
    regime_idx = torch.full((num_envs,), -1, dtype=torch.long)
    cmd = torch.zeros(num_envs, 3, device=device)
    for r, rn in enumerate(regimes):
        sl = slice(r * cli.envs_per_regime, (r + 1) * cli.envs_per_regime)
        cmd[sl] = torch.tensor(EVAL_REGIMES[rn], device=device)
        regime_idx[sl] = r
    rand_sl = slice(n_fixed, n_fixed + cli.random_envs)
    cmd_mode[rand_sl] = 1
    dyn_sl = slice(n_fixed + cli.random_envs, num_envs)
    cmd_mode[dyn_sl] = 2
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)

    def sample_random(n):
        lo_x, hi_x = env_cfg.cmd_vx_range
        lo_y, hi_y = env_cfg.cmd_vy_range
        lo_w, hi_w = env_cfg.cmd_wz_range
        c = torch.stack([torch.empty(n).uniform_(lo_x, hi_x, generator=gen),
                         torch.empty(n).uniform_(lo_y, hi_y, generator=gen),
                         torch.empty(n).uniform_(lo_w, hi_w, generator=gen)], -1)
        u = torch.rand(n, generator=gen)
        stand = u < 0.2
        single = (u >= 0.2) & (u < 0.5)
        axis = torch.randint(0, 3, (n,), generator=gen)
        keep = torch.nn.functional.one_hot(axis, 3).float()
        c = torch.where(single[:, None], c * keep, c)
        c[stand] = 0.0
        return c.to(device)

    cmd[rand_sl] = sample_random(cli.random_envs)
    rand_interval = int(round(cli.random_cmd_interval_s / env.step_dt))
    env.set_fixed_commands(cmd)
    obs = env.reset()

    def obs_actor(o):
        return rep_noise.add_proprio_noise(o["actor"]) if policy_noise else o["actor"]

    def obs_enc(o):
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], -1)
        if policy_noise:
            return add_encoder_sensor_noise(raw, rep_noise, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        return raw

    hist = obs_actor(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_len, fast_len = slow_enc.history_length, fast_enc.history_length
    ctx_interval = max(1, slow_enc.cfg.context_update_interval_steps)
    enc_hist = obs_enc(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(num_envs, slow_enc.output_dim, enabled=slow_enc.cfg.context_smoothing_enabled,
                                     beta=slow_enc.cfg.context_smoothing_beta,
                                     num_anchors=slow_enc.cfg.context_smoothing_num_anchors, device=device)
    all_ids = torch.arange(num_envs, device=device)
    keys = ["sens/q", "sens/dq", "sens/tau", "sens/gyro", "sens/acc", "gt/root_pos", "gt/root_quat",
            "gt/root_lin_vel_w", "gt/root_ang_vel_w", "gt/sphere_pos_w", "gt/sphere_vel_w",
            "ctrl/action", "ctrl/prev_action", "ctrl/command", "ctrl/reward_gt", "ctrl/r_track_lin_gt",
            "ctrl/terminated", "ctrl/truncated", "gt/post_full_state"]
    rec: dict[str, list] = {k: [] for k in keys}
    reset_flag = [torch.ones(num_envs, dtype=torch.bool, device=device)]  # first ctrl step of an episode

    for s in range(cli.steps):
        changed = False
        if n_dyn:
            for st, cval in DYN_SWITCH_SCHEDULE:
                if s == st:
                    cmd[dyn_sl] = torch.tensor(cval, device=device)
                    changed = True
        if s > 0 and s % rand_interval == 0:
            cmd[rand_sl] = sample_random(cli.random_envs)
            changed = True
        if changed:
            env.set_fixed_commands(cmd)
        if s % ctx_interval == 0:
            z_slow = smoother.push_and_compute(all_ids, slow_enc(enc_hist, enc_mask))
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:])
        actions = actor(TensorDict({"history": hist, "command": cmd, "context": torch.cat([z_slow, z_fast], -1)},
                                   batch_size=[num_envs], device=device))
        next_obs, _, term, trunc = step_and_record(env, actions, rec, geom_rows, gyro_adr, acc_adr)
        done = (term | trunc).bool()
        reset_flag.append(done.clone())
        na = obs_actor(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], 1))
        fn = obs_enc(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], 1))
        rm = torch.zeros_like(enc_mask); rm[:, -1] = True
        enc_mask = torch.where(done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], 1))
        smoother.reset(done)
    env.close()

    out = {}
    for k, v in rec.items():
        out[k] = torch.stack(v, 1).cpu()  # (E, T or 4T, ...)
    out["ctrl/reset"] = torch.stack(reset_flag[:-1], 1).cpu()  # True at first ctrl step of each episode
    meta = {
        "preset": preset, "preset_params": {k: (list(v) if isinstance(v, tuple) else v) for k, v in Q1_DR_EVAL_PRESETS[preset].items()},
        "is_extreme_ood": preset in EXTREME_OOD_PRESETS, "policy_noise": policy_noise, "seed": seed,
        "num_envs": num_envs, "steps": cli.steps, "physics_dt": env_cfg.physics_dt, "decimation": env_cfg.decimation,
        "regimes": regimes, "checkpoint": cli.checkpoint, "robot_mass_kg": float(env.sim.mj_model.body_mass[env.robot.indexing.body_ids.cpu().numpy()].sum()),
        "default_joint_pos": env.default_joint_pos.cpu().tolist(),
        "foot_sphere_geom_names": [env.robot.geom_names[i] for i in geom_rows],
        "sphere_radius": 0.008,
    }
    out["meta/cmd_mode"] = cmd_mode
    out["meta/regime_idx"] = regime_idx
    torch.save({"data": out, "meta": meta}, out_path)
    return meta


def main(cli: Cli) -> None:
    out_dir = Path(cli.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_checkpoint_bundle(Path(cli.checkpoint), device=cli.device)
    presets = (ALL_DR_PRESETS + list(EXTREME_OOD_PRESETS)) if cli.presets == "all" else cli.presets.split(",")
    variants = cli.policy_noise_variants.split(",")
    manifest = []
    for vi, var in enumerate(variants):
        for pi, p in enumerate(presets):
            path = out_dir / f"{p}__{var}.pt"
            if path.exists():
                print(f"[skip] {path}", flush=True)
                continue
            t0 = time.time()
            meta = run_condition(bundle, p, var == "noisy", cli, cli.seed + 100 * vi + pi, path)
            meta["file"] = str(path)
            manifest.append(meta)
            print(f"[done] {p} {var} envs={meta['num_envs']} {time.time() - t0:.1f}s mass={meta['robot_mass_kg']:.2f}", flush=True)
    with open(out_dir / "manifest.json", "a") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")


if __name__ == "__main__":
    main(tyro.cli(Cli))
