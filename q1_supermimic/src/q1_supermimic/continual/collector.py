"""Frozen-policy PRE-step SIM_GT replay collector, shift specs, and live MuJoCo evaluator.

Unified strictly on the main/10500 `q1_supermimic` codebase (including armcoll self-collision
filter, walk-only AMP, and exact `q1_runner.py` Slow S&H refresh semantics).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.continual.pool import (
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    compute_episode_starts,
)
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS, Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import EVAL_REGIMES

OLD_DR_PRESETS: list[str] = [
    "nominal",
    "friction_low",
    "friction_high",
    "torso_payload",
    "arm_payload",
    "leg_payload",
]

RETENTION_PRESETS: list[str] = ["nominal", "friction_low", "torso_payload"]

# Eval/adaptation-only OOD base preset (never injected into V3 pretraining)
OOD_HEAVY_TORSO_3P5KG: dict[str, object] = {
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
}


def ensure_ood_presets_registered() -> None:
    if "ood_heavy_torso_3p5kg" not in Q1_DR_EVAL_PRESETS:
        Q1_DR_EVAL_PRESETS["ood_heavy_torso_3p5kg"] = dict(OOD_HEAVY_TORSO_3P5KG)


@dataclass(frozen=True)
class ShiftSpec:
    name: str
    dr_preset: str
    friction_override: float | None = None
    kp_scale_left_leg: float = 1.0
    kp_scale_right_leg: float = 1.0
    kd_scale_legs: float = 1.0
    effort_scale_left_leg: float = 1.0
    effort_scale_right_leg: float = 1.0
    extra_leg_damping: float = 0.0
    torso_mass_override: float | None = None
    torso_pos_override: tuple[float, float, float] | None = None
    com_x_override: float | None = None


TARGET_SHIFTS: dict[str, ShiftSpec] = {
    "shift_heavy_6kg_com": ShiftSpec(
        "shift_heavy_6kg_com",
        "ood_heavy_torso_3p5kg",
        torso_mass_override=6.0,
        torso_pos_override=(0.06, 0.0, 0.18),
        com_x_override=0.04,
    ),
    "shift_weak_0p65_damp": ShiftSpec(
        "shift_weak_0p65_damp",
        "ood_heavy_torso_3p5kg",
        torso_mass_override=2.5,
        kp_scale_left_leg=0.65,
        kp_scale_right_leg=0.65,
        effort_scale_left_leg=0.70,
        effort_scale_right_leg=0.70,
        extra_leg_damping=0.8,
    ),
    "shift_ultra_ice_0p15_heavy": ShiftSpec(
        "shift_ultra_ice_0p15_heavy",
        "ood_heavy_torso_3p5kg",
        friction_override=0.15,
        torso_mass_override=4.0,
    ),
}


def apply_shift_to_env(env: Q1VelocityEnv, spec: ShiftSpec) -> None:
    """Apply evaluation/adaptation-only physical shift cleanly onto an already-constructed Q1VelocityEnv."""
    ensure_ood_presets_registered()
    if spec.friction_override is not None:
        m = env.sim.model
        f = float(spec.friction_override)
        for i, gn in enumerate(env.robot.geom_names):
            if "ankle" in gn or "sphere" in gn or "box" in gn:
                gid = int(env.robot.indexing.geom_ids[i].item())
                m.geom_friction[:, gid, 0] = f
        m.geom_friction[:, 0, 0] = f

    if spec.torso_mass_override is not None and env.dr is not None:
        p = dict(Q1_DR_EVAL_PRESETS[spec.dr_preset])
        p["torso_mass"] = float(spec.torso_mass_override)
        if spec.torso_pos_override is not None:
            p["torso_pos"] = spec.torso_pos_override
        if spec.com_x_override is not None:
            bc = list(p["base_com_offset"])  # type: ignore[arg-type]
            bc[0] = float(spec.com_x_override)
            p["base_com_offset"] = tuple(bc)
        Q1_DR_EVAL_PRESETS["_tmp_shift"] = p
        env.dr._apply_preset(torch.arange(env.num_envs, device=env.device, dtype=torch.long), "_tmp_shift")
        if spec.friction_override is not None:
            m = env.sim.model
            f = float(spec.friction_override)
            for i, gn in enumerate(env.robot.geom_names):
                if "ankle" in gn or "sphere" in gn or "box" in gn:
                    gid = int(env.robot.indexing.geom_ids[i].item())
                    m.geom_friction[:, gid, 0] = f
            m.geom_friction[:, 0, 0] = f

    if (
        spec.kp_scale_left_leg != 1.0
        or spec.kp_scale_right_leg != 1.0
        or spec.kd_scale_legs != 1.0
        or spec.effort_scale_left_leg != 1.0
        or spec.effort_scale_right_leg != 1.0
    ):
        jnames = list(env.robot.joint_names)
        l_set = set(jnames[0:6])
        r_set = set(jnames[6:12])
        for act in env.robot.actuators:
            anames = list(act.target_names)
            for local_i, jn in enumerate(anames):
                if jn in l_set:
                    if hasattr(act, "stiffness") and act.stiffness is not None:
                        act.stiffness[:, local_i] *= spec.kp_scale_left_leg
                    if hasattr(act, "damping") and act.damping is not None:
                        act.damping[:, local_i] *= spec.kd_scale_legs
                    if hasattr(act, "effort_limit") and act.effort_limit is not None:
                        act.effort_limit[:, local_i] *= spec.effort_scale_left_leg
                elif jn in r_set:
                    if hasattr(act, "stiffness") and act.stiffness is not None:
                        act.stiffness[:, local_i] *= spec.kp_scale_right_leg
                    if hasattr(act, "damping") and act.damping is not None:
                        act.damping[:, local_i] *= spec.kd_scale_legs
                    if hasattr(act, "effort_limit") and act.effort_limit is not None:
                        act.effort_limit[:, local_i] *= spec.effort_scale_right_leg

    if spec.extra_leg_damping > 0.0:
        leg_vadr = env.robot.indexing.joint_v_adr[:12]
        env.sim.model.dof_damping[:, leg_vadr] += float(spec.extra_leg_damping)


def _sample_cmd_row(n: int, env_cfg: Q1VelocityEnvCfg, gen: torch.Generator, device: str) -> torch.Tensor:
    lo_x, hi_x = env_cfg.cmd_vx_range
    lo_y, hi_y = env_cfg.cmd_vy_range
    lo_w, hi_w = env_cfg.cmd_wz_range
    c = torch.stack(
        [
            torch.empty(n).uniform_(lo_x, hi_x, generator=gen),
            torch.empty(n).uniform_(lo_y, hi_y, generator=gen),
            torch.empty(n).uniform_(lo_w, hi_w, generator=gen),
        ],
        dim=-1,
    )
    u = torch.rand(n, generator=gen)
    stand = u < 0.15
    single = (u >= 0.15) & (u < 0.50)
    axis = torch.randint(0, 3, (n,), generator=gen)
    keep = torch.nn.functional.one_hot(axis, 3).float()
    c = torch.where(single[:, None], c * keep, c)
    c[stand] = 0.0
    return c.to(device)


@torch.no_grad()
def collect_pre_step_sim_gt(
    bundle,
    spec: ShiftSpec,
    *,
    num_envs: int,
    steps: int,
    seed: int,
    device: str = "cuda:0",
    piecewise_cmds: bool = True,
    cmd_switch_interval: int = 100,
    preset_id: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect canonical PRE-step SIM_GT trajectories using frozen 10500 policy (clean deterministic obs).

    Exact contract at every step ``s``:
      - Records PRE-step ``state_57``, ``actor72``, ``enc97``, ``prev_action``, ``command``,
        ``timestamp``, ``episode_id``, ``context_refresh_anchor`` BEFORE ``env.step(actions)``.
      - Records clamped ``action`` computed by frozen 10500 (Actor + Slow/Fast Encoders + Normalizers).
      - Records ``terminated`` & ``truncated`` returned by ``env.step(actions)``.
      - Guarantees ``state_57[t+1] == post_step_full_state[t]`` on every non-done transition!
    """
    ensure_ood_presets_registered()
    torch.manual_seed(seed)
    np.random.seed(seed)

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
    gen = torch.Generator(device="cpu").manual_seed(seed + 13)

    cmd = torch.zeros((num_envs, 3), device=device)
    for e in range(num_envs):
        cmd[e] = torch.tensor(regimes[e % len(regimes)], device=device)
    env.set_fixed_commands(cmd)
    obs = env.reset()

    def _enc_frame(o: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], dim=-1)

    hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
    enc_hist = _enc_frame(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(
        num_envs,
        slow_enc.output_dim,
        enabled=slow_enc.cfg.context_smoothing_enabled,
        beta=slow_enc.cfg.context_smoothing_beta,
        num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
        device=device,
    )
    ctx_steps_since_refresh = torch.zeros(num_envs, dtype=torch.long, device=device)
    ctx_need_refresh = torch.ones(num_envs, dtype=torch.bool, device=device)

    rec: dict[str, list[torch.Tensor]] = {
        "state_57": [],
        "enc97": [],
        "actor72": [],
        "motor_torque": [],
        "imu_accel": [],
        "action": [],
        "prev_action": [],
        "command": [],
        "terminated": [],
        "truncated": [],
        "reset": [],
        "timestamp": [],
        "episode_id": [],
        "context_refresh_anchor": [],
    }

    is_ep_start = torch.ones(num_envs, dtype=torch.bool, device=device)
    max_transition_mismatch = 0.0
    prev_post_state: torch.Tensor | None = None
    prev_not_done: torch.Tensor | None = None

    for s in range(steps):
        if piecewise_cmds and s > 0 and s % cmd_switch_interval == 0:
            for e in range(num_envs):
                if e % 2 == 0:
                    cmd[e] = torch.tensor(regimes[(e + s // cmd_switch_interval) % len(regimes)], device=device)
            rand_mask = torch.arange(num_envs) % 2 == 1
            cmd[rand_mask] = _sample_cmd_row(int(rand_mask.sum()), env_cfg, gen, device)
            env.set_fixed_commands(cmd)
            # Refresh obs["command"] to reflect updated fixed commands BEFORE policy/recording
            obs["command"] = env.commands.clone()

        pre_state = obs["full_state"].clone()
        pre_actor = obs["actor"].clone()
        pre_torque = obs["motor_torque"].clone()
        pre_acc = obs["imu_accel"].clone()
        pre_enc = torch.cat([pre_actor, pre_torque, pre_acc], dim=-1)
        pre_prev_act = env.last_action.clone()
        pre_cmd = obs["command"].clone()
        pre_ts = obs["timestamp"].clone().double()
        pre_ep = obs["episode_id"].clone().long()

        # Verify continuity with previous step's post_step_full_state on non-done envs
        if prev_post_state is not None and prev_not_done is not None and prev_not_done.any():
            m_err = float((pre_state[prev_not_done] - prev_post_state[prev_not_done]).abs().max().item())
            max_transition_mismatch = max(max_transition_mismatch, m_err)

        # Exact q1_runner.py Slow S&H refresh logic (refreshes at ep start & every ctx_int steps)
        refresh_mask = ctx_need_refresh | (ctx_steps_since_refresh >= ctx_int)
        if refresh_mask.any():
            idx = torch.nonzero(refresh_mask, as_tuple=False).squeeze(-1)
            z_new = slow_enc(enc_hist[idx], enc_mask[idx]).float()
            z_eff = smoother.push_and_compute(idx, z_new)
            z_slow[idx] = z_eff
            ctx_steps_since_refresh[idx] = 0
            ctx_need_refresh[idx] = False

        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        actions = actor(
            TensorDict(
                {"history": hist, "command": pre_cmd, "context": torch.cat([z_slow, z_fast], dim=-1)},
                batch_size=[num_envs],
                device=device,
            )
        ).float()
        actions = torch.clamp(actions, -env_cfg.action_bound, env_cfg.action_bound)

        next_obs, _, term, trunc, extras = env.step(actions)
        done = (term | trunc).bool()
        # Mark final collected step as truncated so no transition crosses past T-1
        trunc_rec = trunc.bool().clone()
        if s == steps - 1:
            trunc_rec[:] = True

        rec["state_57"].append(pre_state.cpu())
        rec["enc97"].append(pre_enc.cpu())
        rec["actor72"].append(pre_actor.cpu())
        rec["motor_torque"].append(pre_torque.cpu())
        rec["imu_accel"].append(pre_acc.cpu())
        rec["action"].append(actions.cpu())
        rec["prev_action"].append(pre_prev_act.cpu())
        rec["command"].append(pre_cmd.cpu())
        rec["terminated"].append(term.bool().cpu())
        rec["truncated"].append(trunc_rec.cpu())
        rec["reset"].append(is_ep_start.cpu())
        rec["timestamp"].append(pre_ts.cpu())
        rec["episode_id"].append(pre_ep.cpu())
        rec["context_refresh_anchor"].append(refresh_mask.cpu())

        prev_post_state = extras["post_step_full_state"].clone()
        prev_not_done = ~done
        is_ep_start = done.clone()

        na = next_obs["actor"]
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], dim=1))
        fn = _enc_frame(next_obs)
        enc_hist = torch.where(
            done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1)
        )
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(
            done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1)
        )
        ctx_steps_since_refresh = torch.where(done, torch.zeros_like(ctx_steps_since_refresh), ctx_steps_since_refresh + 1)
        ctx_need_refresh = ctx_need_refresh | done
        smoother.reset(done)
        obs = next_obs

    body_ids = env.robot.indexing.body_ids
    robot_mass_kg = float(env.sim.model.body_mass[0, body_ids].sum().item())
    env.close()

    reset_t = torch.stack(rec["reset"], dim=1)
    starts_t = compute_episode_starts(reset_t)
    pack: dict[str, Any] = {k: torch.stack(v, dim=1) for k, v in rec.items()}
    pack["starts"] = starts_t
    pack["valid"] = torch.ones((num_envs, steps), dtype=torch.bool)
    pack["conf"] = torch.ones((num_envs, steps), dtype=torch.float32)
    pack["dr_preset_id"] = torch.full((num_envs,), int(preset_id), dtype=torch.long)

    diag: dict[str, Any] = {
        "spec": spec.name,
        "dr_preset": spec.dr_preset,
        "num_envs": int(num_envs),
        "steps": int(steps),
        "transitions": int(num_envs * steps),
        "terminated_count": int(pack["terminated"].sum().item()),
        "robot_mass_kg": round(robot_mass_kg, 4),
        "max_pre_next_state_mismatch": round(max_transition_mismatch, 8),
    }
    return pack, diag


@torch.no_grad()
def verify_policy_action_consistency(
    bundle,
    pool: ExperiencePool,
    *,
    max_samples: int = 2048,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify recorded actions in `pool` match offline full 10500 policy inference (Actor + Slow/Fast Encoders)."""
    device = pool.device
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(bundle.env_cfg.action_bound)

    B, T = pool.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    n_total = B * T
    n_check = min(max_samples, n_total)
    flat_idx = torch.randperm(n_total, generator=gen, device=device)[:n_check]
    b = flat_idx // T
    t = flat_idx % T

    slow_t = pool.locate_slow_anchor(b, t, interval_steps=ctx_int)
    swin, smask = pool.gather_causal_window(pool.enc97, b, slow_t, L_s)
    fwin, fmask = pool.gather_causal_window(pool.enc97, b, t, L_f)
    awin, _ = pool.gather_causal_window(pool.actor72, b, t, H_a)
    cmd = pool.command[b, t]
    a_rec = pool.action[b, t]

    z_s = slow_enc(swin, smask).float()
    z_f = fast_enc(fwin, fmask).float()
    a_pred = actor(
        TensorDict({"history": awin, "command": cmd, "context": torch.cat([z_s, z_f], dim=-1)}, batch_size=[n_check], device=device)
    ).float()
    a_pred = torch.clamp(a_pred, -bound, bound)

    diff = (a_pred - a_rec).abs()
    max_d = float(diff.max().item())
    p99_d = float(torch.quantile(diff.reshape(-1), 0.99).item())
    mean_d = float(diff.mean().item())
    return {
        "n_checked": int(n_check),
        "max_abs_diff": max_d,
        "p99_abs_diff": p99_d,
        "mean_abs_diff": mean_d,
        "passed": bool(max_d < 1e-3 and p99_d < 2e-4 and mean_d < 5e-5),
    }


def concat_sim_packs(
    packs: list[dict[str, Any]],
    *,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    tensor_keys = [k for k, v in packs[0].items() if torch.is_tensor(v)]
    out: dict[str, Any] = {k: torch.cat([p[k] for p in packs], dim=0) for k in tensor_keys}
    out["step_convention"] = STEP_CONVENTION_PRE
    out["provenance"] = PROVENANCE_SIM_GT
    out["metadata"] = dict(metadata)
    return out


def build_shift_eval_env(
    env_cfg: Q1VelocityEnvCfg,
    spec: ShiftSpec,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    eval_steps: int = 300,
):
    ensure_ood_presets_registered()
    regimes = list(EVAL_REGIMES.keys())
    num_envs = len(regimes) * envs_per_regime
    cfg = Q1VelocityEnvCfg(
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
        dr=Q1DRCfg(enabled=False, eval_preset=spec.dr_preset),
    )
    env = Q1VelocityEnv(cfg, device=device)
    apply_shift_to_env(env, spec)
    rep = make_q1_gencoord_representation(
        env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, cfg.decimation, device
    )
    cmd = torch.zeros((num_envs, 3), device=device)
    for ri, rn in enumerate(regimes):
        cmd[ri * envs_per_regime : (ri + 1) * envs_per_regime] = torch.tensor(EVAL_REGIMES[rn], device=device)
    return env, rep, cmd


@torch.no_grad()
def eval_shift_policy_live(
    bundle,
    spec: ShiftSpec,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    eval_steps: int = 300,
    noisy_obs: bool = True,
    seed: int = 2026,
    cached_env: tuple | None = None,
) -> dict[str, Any]:
    """Evaluate Actor + Slow/Fast Encoders in live MuJoCo physics under `spec`."""
    torch.manual_seed(seed)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    env_cfg = bundle.env_cfg
    hist_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))

    if cached_env is not None:
        env, rep, cmd = cached_env
    else:
        env, rep, cmd = build_shift_eval_env(
            env_cfg, spec, device=device, envs_per_regime=envs_per_regime, eval_steps=eval_steps
        )
    num_envs = env.num_envs
    env.set_fixed_commands(cmd)
    obs = env.reset()

    def _oa(o: dict[str, torch.Tensor]) -> torch.Tensor:
        return rep.add_proprio_noise(o["actor"]) if noisy_obs else o["actor"]

    def _oe(o: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], dim=-1)
        if noisy_obs:
            return add_encoder_sensor_noise(raw, rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        return raw

    hist = _oa(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_hist = _oe(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(
        num_envs,
        slow_enc.output_dim,
        enabled=slow_enc.cfg.context_smoothing_enabled,
        beta=slow_enc.cfg.context_smoothing_beta,
        num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
        device=device,
    )
    ctx_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ctx_need = torch.ones(num_envs, dtype=torch.bool, device=device)

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    surv = torch.zeros(num_envs, device=device)
    vx_sq = torch.zeros(num_envs, device=device)
    vy_sq = torch.zeros(num_envs, device=device)
    wz_sq = torch.zeros(num_envs, device=device)
    rew_sum = torch.zeros(num_envs, device=device)
    cnt = torch.zeros(num_envs, device=device)

    for _ in range(eval_steps):
        ref_m = ctx_need | (ctx_steps >= ctx_int)
        if ref_m.any():
            idx = torch.nonzero(ref_m, as_tuple=False).squeeze(-1)
            z_slow[idx] = smoother.push_and_compute(idx, slow_enc(enc_hist[idx], enc_mask[idx]).float())
            ctx_steps[idx] = 0
            ctx_need[idx] = False
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        actions = actor(
            TensorDict({"history": hist, "command": cmd, "context": torch.cat([z_slow, z_fast], dim=-1)}, batch_size=[num_envs], device=device)
        ).float()
        next_obs, reward, term, trunc, extras = env.step(actions)
        post_rep = extras["post_step_rep_state"]
        v_b, w_b = post_rep[:, 4:7], post_rep[:, 7:10]
        m = alive.float()
        surv += m
        cnt += m
        vx_sq += m * (v_b[:, 0] - cmd[:, 0]) ** 2
        vy_sq += m * (v_b[:, 1] - cmd[:, 1]) ** 2
        wz_sq += m * (w_b[:, 2] - cmd[:, 2]) ** 2
        rew_sum += m * reward

        alive = alive & ~term
        done = (term | trunc).bool()
        na = _oa(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], dim=1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(
            done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1)
        )
        ctx_steps = torch.where(done, torch.zeros_like(ctx_steps), ctx_steps + 1)
        ctx_need = ctx_need | done
        smoother.reset(done)

    if cached_env is None:
        env.close()

    denom = cnt.clamp(min=1.0)
    return {
        "name": spec.name,
        "fall_pct": round(float((~alive).float().mean() * 100.0), 2),
        "surv_s": round(float(surv.mean() * env_cfg.step_dt), 3),
        "vx_rmse": round(float(torch.sqrt(vx_sq.sum() / denom.sum())), 4),
        "vy_rmse": round(float(torch.sqrt(vy_sq.sum() / denom.sum())), 4),
        "wz_rmse": round(float(torch.sqrt(wz_sq.sum() / denom.sum())), 4),
        "rew_rate": round(float((rew_sum / denom / env_cfg.step_dt).mean()), 3),
    }
