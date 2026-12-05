"""Screen severe physical OOD / sim-to-real-gap regimes for genuine V3 adaptation headroom.

Evaluation-only script: NEVER modifies base V3 training DR, reward, or architecture.
Applies physical perturbations directly to the eval env's MuJoCo model / actuator gains so we can
identify physically meaningful regimes where frozen V3_init clearly degrades (fall rate, tracking,
reward, and WM h8 prediction error) yet remains recoverable by continual adaptation.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS, Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_checkpoint_bundle
from supermimic.utils.gencoord_helpers import decompose_rep_state

_spec = importlib.util.spec_from_file_location(
    "eval_fleet_v3", str(Path(__file__).resolve().parents[1] / "eval_fleet_v3.py")
)
_ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_fleet_v3"] = _ev
_spec.loader.exec_module(_ev)
_ev._register_eval_ood_presets()


# Eval/adaptation-only candidate physical shift specs (never injected into V3 pretraining).
@dataclass(frozen=True)
class ShiftSpec:
    name: str
    dr_preset: str                     # base Q1_DR_EVAL_PRESETS entry (mass / CoM / friction)
    friction_override: float | None = None
    kp_scale_left_leg: float = 1.0
    kp_scale_right_leg: float = 1.0
    kd_scale_legs: float = 1.0
    effort_scale_left_leg: float = 1.0
    effort_scale_right_leg: float = 1.0
    extra_leg_damping: float = 0.0     # added passive joint dof_damping [Nms/rad]
    torso_mass_override: float | None = None
    torso_pos_override: tuple[float, float, float] | None = None
    com_x_override: float | None = None


CANDIDATES: list[ShiftSpec] = [
    ShiftSpec("nominal", "nominal"),
    ShiftSpec("ood_ice_friction", "ood_ice_friction"),
    ShiftSpec("ood_heavy_torso_3p5kg", "ood_heavy_torso_3p5kg"),
    ShiftSpec("ood_extreme_combined", "ood_extreme_combined"),
    ShiftSpec("shift_ultra_ice_0p12", "ood_ice_friction", friction_override=0.12),
    ShiftSpec("shift_ultra_ice_0p15_heavy", "ood_heavy_torso_3p5kg", friction_override=0.15, torso_mass_override=4.0),
    ShiftSpec("shift_heavy_6kg_com", "ood_heavy_torso_3p5kg", torso_mass_override=6.0, torso_pos_override=(0.06, 0.0, 0.18), com_x_override=0.04),
    ShiftSpec("shift_weak_legs_0p50", "nominal", kp_scale_left_leg=0.50, kp_scale_right_leg=0.50, effort_scale_left_leg=0.55, effort_scale_right_leg=0.55),
    ShiftSpec("shift_asym_weak_rleg", "ood_heavy_torso_3p5kg", torso_mass_override=3.0, kp_scale_right_leg=0.45, effort_scale_right_leg=0.45, extra_leg_damping=1.0),
    ShiftSpec("shift_realgap_combined", "ood_heavy_torso_3p5kg", friction_override=0.18, torso_mass_override=4.5, torso_pos_override=(0.05, 0.02, 0.16), kp_scale_left_leg=0.60, kp_scale_right_leg=0.50, kd_scale_legs=0.70, effort_scale_left_leg=0.65, effort_scale_right_leg=0.55, extra_leg_damping=0.8),
    ShiftSpec("shift_stiff_damped_ice", "ood_ice_friction", friction_override=0.14, kp_scale_left_leg=0.55, kp_scale_right_leg=0.55, extra_leg_damping=1.5),
]


def apply_shift_to_env(env: Q1VelocityEnv, spec: ShiftSpec) -> None:
    """Apply evaluation-only physical shift cleanly onto an already-constructed Q1VelocityEnv."""
    # 1. Optional friction override on all foot collision geoms
    if spec.friction_override is not None:
        m = env.sim.model
        f = float(spec.friction_override)
        # Update all robot collision geoms + ground plane slide friction
        gnames = list(env.robot.geom_names)
        for i, gn in enumerate(gnames):
            if "ankle" in gn or "sphere" in gn or "box" in gn:
                gid = int(env.robot.indexing.geom_ids[i].item())
                m.geom_friction[:, gid, 0] = f
        # Also set ground geom 0 sliding friction so MuJoCo max(f1,f2) uses f!
        m.geom_friction[:, 0, 0] = f

    # 2. Optional heavier torso payload / CoM override (re-uses Q1DomainRandomizer helper!)
    if spec.torso_mass_override is not None and env.dr is not None:
        p = dict(Q1_DR_EVAL_PRESETS[spec.dr_preset])
        p["torso_mass"] = float(spec.torso_mass_override)
        if spec.torso_pos_override is not None:
            p["torso_pos"] = spec.torso_pos_override
        if spec.com_x_override is not None:
            bc = list(p["base_com_offset"])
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

    # 3. Actuator kp / kd / effort scaling for left leg (0..5) and right leg (6..11)
    if (spec.kp_scale_left_leg != 1.0 or spec.kp_scale_right_leg != 1.0
            or spec.kd_scale_legs != 1.0 or spec.effort_scale_left_leg != 1.0
            or spec.effort_scale_right_leg != 1.0):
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

    # 4. Passive joint damping on legs (0..11)
    if spec.extra_leg_damping > 0.0:
        leg_vadr = env.robot.indexing.joint_v_adr[:12]
        env.sim.model.dof_damping[:, leg_vadr] += float(spec.extra_leg_damping)


def build_shift_eval_env(env_cfg, spec: ShiftSpec, device: str = "cuda:0", envs_per_regime: int = 4, eval_steps: int = 300):
    regimes = list(EVAL_REGIMES.keys())
    num_envs = len(regimes) * envs_per_regime
    cfg = Q1VelocityEnvCfg(
        num_envs=num_envs, physics_dt=env_cfg.physics_dt, decimation=env_cfg.decimation,
        episode_length_s=eval_steps * env_cfg.step_dt + 2.0, use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False, action_scale=env_cfg.action_scale, action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z, reward=env_cfg.reward,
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
def eval_shift(
    bundle,
    spec: ShiftSpec,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    eval_steps: int = 300,
    cached_env: tuple | None = None,
) -> dict[str, Any]:
    torch.manual_seed(2026)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    dyn = bundle.dynamics.eval()
    ldyn = bundle.latent_dynamics.eval()
    env_cfg = bundle.env_cfg
    hist_len = bundle.history_length

    if cached_env is not None:
        env, rep, cmd = cached_env
        num_envs = env.num_envs
    else:
        env, rep, cmd = build_shift_eval_env(env_cfg, spec, device=device, envs_per_regime=envs_per_regime, eval_steps=eval_steps)
        num_envs = env.num_envs
    env.set_fixed_commands(cmd)
    obs = env.reset()

    def _oa(o): return rep.add_proprio_noise(o["actor"])
    def _oe(o):
        raw = torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], -1)
        return add_encoder_sensor_noise(raw, rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)

    hist = _oa(obs).unsqueeze(1).repeat(1, hist_len, 1)
    enc_len, fast_len = slow_enc.history_length, fast_enc.history_length
    ctx_int = max(1, slow_enc.cfg.context_update_interval_steps)
    enc_hist = _oe(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(num_envs, slow_enc.output_dim, enabled=slow_enc.cfg.context_smoothing_enabled,
                                     beta=slow_enc.cfg.context_smoothing_beta,
                                     num_anchors=slow_enc.cfg.context_smoothing_num_anchors, device=device)
    all_ids = torch.arange(num_envs, device=device)

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    surv = torch.zeros(num_envs, device=device)
    vx_sq = torch.zeros(num_envs, device=device)
    vy_sq = torch.zeros(num_envs, device=device)
    wz_sq = torch.zeros(num_envs, device=device)
    rew_sum = torch.zeros(num_envs, device=device)
    cnt = torch.zeros(num_envs, device=device)

    # Record trajectory to score WM 8-step open-loop error
    states_rec, act_rec, enc_rec, alive_rec = [], [], [], []
    for s in range(eval_steps):
        if s % ctx_int == 0:
            z_slow = smoother.push_and_compute(all_ids, slow_enc(enc_hist, enc_mask))
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:])
        actions = actor(TensorDict({"history": hist, "command": cmd, "context": torch.cat([z_slow, z_fast], -1)},
                                   batch_size=[num_envs], device=device))
        next_obs, reward, term, trunc, extras = env.step(actions)
        post_rep = extras["post_step_rep_state"]
        post_full = extras["post_step_full_state"]
        states_rec.append(post_full.clone())
        act_rec.append(actions.clone())
        enc_rec.append(torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], -1).clone())
        alive_rec.append(alive.clone())

        v_b, w_b = post_rep[:, 4:7], post_rep[:, 7:10]
        m = alive.float()
        surv += m; cnt += m
        vx_sq += m * (v_b[:, 0] - cmd[:, 0]) ** 2
        vy_sq += m * (v_b[:, 1] - cmd[:, 1]) ** 2
        wz_sq += m * (w_b[:, 2] - cmd[:, 2]) ** 2
        rew_sum += m * reward

        alive = alive & ~term
        done = (term | trunc).bool()
        na = _oa(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], 1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], 1))
        rm = torch.zeros_like(enc_mask); rm[:, -1] = True
        enc_mask = torch.where(done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], 1))
        smoother.reset(done)
        obs = next_obs

    # Quick WM h8 error on alive windows starting at t0 = 80, 140, 200
    S_all = torch.stack(states_rec, 1)  # (E, T, 57)
    A_all = torch.stack(act_rec, 1)
    E_all = torch.stack(enc_rec, 1)
    Al_all = torch.stack(alive_rec, 1)
    wm_v_errs, wm_qj_errs = [], []
    for t0 in (80, 140, 200):
        ok = Al_all[:, t0 + 8]
        if ok.sum() < 2:
            continue
        seq_s = S_all[ok, t0 : t0 + 9]
        seq_a = A_all[ok, t0 + 1 : t0 + 9]
        ar = rep.represent(seq_s)
        aa = rep.extract_aux_state(seq_s)
        sw = E_all[ok, t0 - 63 : t0 + 1]
        fw = E_all[ok, t0 - 15 : t0 + 1]
        zs = slow_enc(sw, torch.ones(sw.shape[:2], dtype=torch.bool, device=device)).float()
        zf = fast_enc(fw, torch.ones(fw.shape[:2], dtype=torch.bool, device=device)).float()
        cr, ca, cz = ar[:, 0], aa[:, 0], zf
        pr = []
        for k in range(8):
            ca, cr = dyn(cr, seq_a[:, k], ca, torch.cat([zs, cz], -1))
            cz = ldyn(cr, seq_a[:, k], zs, cz)
            pr.append(cr)
        pr = torch.stack(pr, 1)
        _, _, pv, _, pq, _ = decompose_rep_state(pr)
        _, _, gv, _, gq, _ = decompose_rep_state(ar[:, 1:9])
        wm_v_errs.append((pv[..., :2] - gv[..., :2]).pow(2).mean())
        wm_qj_errs.append((pq - gq).pow(2).mean())

    if cached_env is None:
        env.close()
    denom = cnt.clamp(min=1.0)
    return {
        "name": spec.name,
        "fall_pct": round(float((~alive).float().mean() * 100.0), 1),
        "surv_s": round(float(surv.mean() * env_cfg.step_dt), 2),
        "vx_rmse": round(float(torch.sqrt(vx_sq.sum() / denom.sum())), 4),
        "vy_rmse": round(float(torch.sqrt(vy_sq.sum() / denom.sum())), 4),
        "wz_rmse": round(float(torch.sqrt(wz_sq.sum() / denom.sum())), 4),
        "rew_rate": round(float((rew_sum / denom / env_cfg.step_dt).mean()), 3),
        "wm_h8_vxy": round(float(torch.stack(wm_v_errs).mean().sqrt()), 4) if wm_v_errs else float("nan"),
        "wm_h8_qj": round(float(torch.stack(wm_qj_errs).mean().sqrt()), 4) if wm_qj_errs else float("nan"),
    }


def main():
    ckpt = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt")
    bundle = load_checkpoint_bundle(ckpt, device="cuda:0")
    out = []
    print(f"{'Candidate':28s} {'fall%':>6s} {'surv':>5s} {'vx':>6s} {'vy':>6s} {'wz':>6s} {'rew':>6s} {'wm_v8':>7s} {'wm_q8':>7s}", flush=True)
    for spec in CANDIDATES:
        r = eval_shift(bundle, spec)
        out.append(r)
        print(f"{r['name']:28s} {r['fall_pct']:6.1f} {r['surv_s']:5.2f} {r['vx_rmse']:6.4f} {r['vy_rmse']:6.4f} {r['wz_rmse']:6.4f} {r['rew_rate']:6.3f} {r['wm_h8_vxy']:7.4f} {r['wm_h8_qj']:7.4f}", flush=True)
    out_p = Path("env_runtime/runs/fewshot_continual/headroom_screen.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(out_p, "w"), indent=2)


if __name__ == "__main__":
    main()
