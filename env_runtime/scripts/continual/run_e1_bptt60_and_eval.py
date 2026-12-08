#!/usr/bin/env python3
"""Pure-E1 REAL_EST 60-Step BPTT (from approved post_wm_ckpt.pt) + Full Closed-Loop MuJoCo & Real-Start Evaluation.

Strictly follows the approved Continual Learning R2 protocol:
  1. Loads already-admitted post_wm_ckpt.pt directly (NO WM retraining!).
  2. Verifies bit-for-bit weight provenance:
     - Actor, Critic, AMP, ContextProvider == original 10500
     - Dynamics, LatentDynamics, Slow/Fast Encoders == 300-step E1 WM updated (NOT 10500, NOT R1)
     - WM & Encoders stay bit-for-bit frozen across all 60 BPTT steps.
  3. Exact BPTT recipe (NO LR reduction, NO Anchor increase):
     - bptt_steps=60, bptt_batch=512, bptt_horizon=24
     - actor_lr=1e-4, critic_lr=2e-4
     - 50% new 10500 SIM_GT (72k) + 50% pure E1 REAL_EST
     - anchor_weight=2.0, dual-pool SIM + REAL (anchor_new_fraction=0.5)
  4. Saves complete checkpoints (Actor, Critic, WM, Encoders, AMP, ContextProvider) at step0/5/15/30/45/60.
  5. Instability guard at each saved step: immediately stops BPTT if Nominal fall_pct > 5% or severe overspeed/pitching.
  6. Comprehensive MuJoCo closed-loop evaluation (Nominal 9 regimes, 6 original DR presets + ood_heavy_torso_3p5kg)
     and Real E1 history start audit (Actor drift + H=24 imagined velocity tracking).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

import q1_supermimic
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.continual.collector import (
    OLD_DR_PRESETS,
    ShiftSpec,
    apply_shift_to_env,
    ensure_ood_presets_registered,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_bptt_starts,
    normalize_step_convention,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    save_continual_checkpoint,
    train_anchored_bptt,
)
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_checkpoint_bundle

DEFAULT_BASE_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_POST_WM_CKPT = "/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_wm_only_full/post_wm_ckpt.pt"
DEFAULT_R1_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_continual_r1_real_mocap_10500_20261206/updated_ckpt.pt"
)
DEFAULT_SIM_TRAIN = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"
DEFAULT_SIM_VAL = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt"
DEFAULT_REAL_E1 = "/root/autodl-tmp/fleet_v3_continual_r2/real_est_e1"
DEFAULT_OUT_DIR = "/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_bptt60_20261206"

NOMINAL_EXTENDED_REGIMES: dict[str, tuple[float, float, float]] = {
    **EVAL_REGIMES,
    "fwd08": (0.80, 0.0, 0.0),
    "combo": (0.40, 0.20, 0.40),
}

DR_EVAL_PRESETS: list[str] = list(OLD_DR_PRESETS) + ["ood_heavy_torso_3p5kg"]


class BPTTInstabilityAbort(RuntimeError):
    """Raised when an intermediate checkpoint triggers the closed-loop instability guard."""

    def __init__(self, step: int, reason: str, metrics: dict[str, Any]) -> None:
        super().__init__(f"BPTT instability guard triggered at step{step}: {reason}")
        self.step = step
        self.reason = reason
        self.metrics = metrics


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _sd_hash(sd: dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k]
        if torch.is_tensor(v):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _discover_e1_sessions(root: Path) -> list[Path]:
    npzs = sorted(root.rglob("*.npz"))
    if not npzs:
        raise FileNotFoundError(f"No E1 .npz found under {root}")
    for npz in npzs:
        meta_p = npz.with_suffix(".meta.json")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        assert meta.get("data_provenance") == "REAL", f"Non-REAL provenance in {meta_p}"
        assert meta.get("state_supervision_type") == PROVENANCE_REAL_EST, f"Non-REAL_EST in {meta_p}"
        assert normalize_step_convention(meta.get("step_convention")) == STEP_CONVENTION_PRE
    return npzs


def _audit_e1_bptt_starts(npzs: list[Path], pool: ExperiencePool, min_age: int = 16) -> dict[str, Any]:
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    bb_wm24, _ = pool.valid_wm_starts(24, 64, respect_valid=True)
    ubuntu_total = 0
    per_sess = {}
    for p in npzs:
        d = np.load(p, allow_pickle=True)
        n_ub = int(len(d["valid_bptt24_starts"])) if "valid_bptt24_starts" in d else 0
        ubuntu_total += n_ub
        per_sess[p.name] = {
            "T": int(d["valid"].size),
            "valid_frames": int(d["valid"].sum()),
            "ubuntu_valid_bptt24_starts": n_ub,
        }
    isolation = {}
    for name, L in (("actor4", 4), ("fast16", 16), ("slow64", 64)):
        _, m = pool.gather_causal_window(pool.enc97, bb, tt, L)
        offs = torch.arange(-L + 1, 1, device=pool.device, dtype=torch.long)
        idx = (tt[:, None] + offs[None, :]).clamp(min=0)
        bexp = bb[:, None]
        same_s = bool(((pool.starts[bexp, idx] == pool.starts[bb, tt][:, None]) | (~m)).all().item())
        same_e = bool(((pool.episode_id[bexp, idx] == pool.episode_id[bb, tt][:, None]) | (~m)).all().item())
        link_ok = bool(((pool.bad_csum[bexp, idx] == pool.bad_csum[bb, tt][:, None]) | (~m)).all().item())
        assert same_s and same_e and link_ok, f"Causal boundary violation in {name}"
        isolation[name] = {
            "all_same_start": same_s,
            "all_same_ep": same_e,
            "all_link_ok": link_ok,
            "mean_valid_len": round(float(m.float().sum(dim=1).mean().item()), 2),
        }
    return {
        "ubuntu_valid_bptt24_starts_total": ubuntu_total,
        "pool_valid_wm_starts_h24_age64": int(bb_wm24.numel()),
        "pool_valid_bptt_starts_age16": int(bb.numel()),
        "difference_explanation": (
            "Ubuntu 1100 = full 24-step real future rollout window + age>=64 (matches pool.valid_wm_starts(24,64)=1101); "
            "pool 1771 = imagined rollout start initialization (valid[t0]==True, age>=16, strict causal isolation)."
        ),
        "causal_boundary_isolation": isolation,
        "per_session": per_sess,
    }


def _build_eval_env(
    env_cfg: Q1VelocityEnvCfg,
    dr_preset: str,
    regimes: dict[str, tuple[float, float, float]],
    *,
    envs_per_regime: int,
    eval_steps: int,
    device: str,
):
    ensure_ood_presets_registered()
    regime_names = list(regimes.keys())
    num_envs = len(regime_names) * envs_per_regime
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
        dr=Q1DRCfg(enabled=False, eval_preset=dr_preset),
    )
    env = Q1VelocityEnv(cfg, device=device)
    apply_shift_to_env(env, ShiftSpec(dr_preset, dr_preset))
    rep = make_q1_gencoord_representation(
        env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, cfg.decimation, device
    )
    cmd = torch.zeros((num_envs, 3), device=device)
    for ri, rn in enumerate(regime_names):
        cmd[ri * envs_per_regime : (ri + 1) * envs_per_regime] = torch.tensor(regimes[rn], device=device)
    return env, rep, cmd, regime_names


@torch.no_grad()
def eval_policy_detailed(
    bundle,
    cached_env: tuple,
    *,
    envs_per_regime: int,
    eval_steps: int,
    noisy_obs: bool = True,
    seed: int = 2026,
    include_per_regime: bool = True,
) -> dict[str, Any]:
    """Comprehensive closed-loop MuJoCo evaluation including R1 overspeed/pitching & torque/joint-limit metrics."""
    torch.manual_seed(seed)
    env, rep, cmd, regime_names = cached_env
    device = env.device
    num_envs = env.num_envs
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    env_cfg = bundle.env_cfg
    hist_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(env_cfg.action_bound)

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
    cnt = torch.zeros(num_envs, device=device)
    rew_sum = torch.zeros(num_envs, device=device)
    vx_sq = torch.zeros(num_envs, device=device)
    vy_sq = torch.zeros(num_envs, device=device)
    wz_sq = torch.zeros(num_envs, device=device)
    vx_err_sum = torch.zeros(num_envs, device=device)
    vy_err_sum = torch.zeros(num_envs, device=device)
    wz_err_sum = torch.zeros(num_envs, device=device)
    vx_max = torch.full((num_envs,), -1e9, device=device)
    vxy_max = torch.zeros(num_envs, device=device)
    pitch_abs_max = torch.zeros(num_envs, device=device)
    pitch_fwd_max = torch.full((num_envs,), -1e9, device=device)
    z_min = torch.full((num_envs,), 1e9, device=device)
    act_abs_sum = torch.zeros(num_envs, device=device)
    act_abs_max = torch.zeros(num_envs, device=device)
    tau_abs_sum = torch.zeros(num_envs, device=device)
    tau_sat_sum = torch.zeros(num_envs, device=device)
    jlim_sat_sum = torch.zeros(num_envs, device=device)

    vx_series = []
    alive_series = []
    effort_lim = env.effort_limits.to(device).unsqueeze(0)  # (1, 22)
    q_lo = env.soft_joint_pos_limits[:, 0].to(device).unsqueeze(0)
    q_hi = env.soft_joint_pos_limits[:, 1].to(device).unsqueeze(0)

    for _ in range(eval_steps):
        ref_m = ctx_need | (ctx_steps >= ctx_int)
        if ref_m.any():
            idx = torch.nonzero(ref_m, as_tuple=False).squeeze(-1)
            z_slow[idx] = smoother.push_and_compute(idx, slow_enc(enc_hist[idx], enc_mask[idx]).float())
            ctx_steps[idx] = 0
            ctx_need[idx] = False
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        actions = actor(
            TensorDict(
                {"history": hist, "command": cmd, "context": torch.cat([z_slow, z_fast], dim=-1)},
                batch_size=[num_envs],
                device=device,
            )
        ).float()
        actions = torch.clamp(actions, -bound, bound)

        next_obs, reward, term, trunc, extras = env.step(actions)
        post_rep = extras["post_step_rep_state"]
        post_full = extras["post_step_full_state"]
        max_tau = extras["max_substep_torque"]  # (N, 22)

        v_b = post_rep[:, 4:7]
        w_b = post_rep[:, 7:10]
        q_j = post_full[:, 7:29]
        root_z = post_full[:, 2]
        quat = post_full[:, 3:7]  # w, x, y, z
        sin_p = (2.0 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1])).clamp(-1.0, 1.0)
        pitch_deg = torch.asin(sin_p) * (180.0 / math.pi)

        m = alive.float()
        surv += m
        cnt += m
        rew_sum += m * reward
        vx_e = v_b[:, 0] - cmd[:, 0]
        vy_e = v_b[:, 1] - cmd[:, 1]
        wz_e = w_b[:, 2] - cmd[:, 2]
        vx_sq += m * (vx_e ** 2)
        vy_sq += m * (vy_e ** 2)
        wz_sq += m * (wz_e ** 2)
        vx_err_sum += m * vx_e
        vy_err_sum += m * vy_e
        wz_err_sum += m * wz_e

        vx_max = torch.where(alive, torch.maximum(vx_max, v_b[:, 0]), vx_max)
        vxy_max = torch.where(alive, torch.maximum(vxy_max, torch.linalg.norm(v_b[:, :2], dim=-1)), vxy_max)
        pitch_abs_max = torch.where(alive, torch.maximum(pitch_abs_max, pitch_deg.abs()), pitch_abs_max)
        pitch_fwd_max = torch.where(alive, torch.maximum(pitch_fwd_max, pitch_deg), pitch_fwd_max)
        z_min = torch.where(alive, torch.minimum(z_min, root_z), z_min)

        a_abs = actions.abs()
        act_abs_sum += m * a_abs.mean(dim=-1)
        act_abs_max = torch.where(alive, torch.maximum(act_abs_max, a_abs.amax(dim=-1)), act_abs_max)
        tau_abs_sum += m * max_tau.mean(dim=-1)
        tau_sat = (max_tau >= 0.95 * effort_lim).float().mean(dim=-1)
        tau_sat_sum += m * tau_sat
        jlim_sat = ((q_j <= q_lo) | (q_j >= q_hi)).float().mean(dim=-1)
        jlim_sat_sum += m * jlim_sat

        vx_series.append(v_b[:, 0].detach())
        alive_series.append(alive.detach())

        alive = alive & ~term
        done = (term | trunc).bool()
        na = _oa(next_obs)
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], dim=1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(
            done.unsqueeze(-1),
            rm,
            torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1),
        )
        ctx_steps = torch.where(done, torch.zeros_like(ctx_steps), ctx_steps + 1)
        ctx_need = ctx_need | done
        smoother.reset(done)

    vx_mat = torch.stack(vx_series, dim=0)  # (T, N)
    alive_mat = torch.stack(alive_series, dim=0)  # (T, N)

    def _agg(sl: slice) -> dict[str, Any]:
        c = cnt[sl].clamp(min=1.0)
        cs = c.sum()
        vx_vals = vx_mat[:, sl][alive_mat[:, sl]]
        vx_p99 = float(torch.quantile(vx_vals, 0.99).item()) if vx_vals.numel() > 0 else 0.0
        return {
            "fall_pct": round(float((~alive[sl]).float().mean().item() * 100.0), 2),
            "surv_s": round(float(surv[sl].mean().item() * env_cfg.step_dt), 3),
            "rew_rate": round(float((rew_sum[sl] / c / env_cfg.step_dt).mean().item()), 3),
            "vx_rmse": round(float(torch.sqrt(vx_sq[sl].sum() / cs).item()), 4),
            "vy_rmse": round(float(torch.sqrt(vy_sq[sl].sum() / cs).item()), 4),
            "wz_rmse": round(float(torch.sqrt(wz_sq[sl].sum() / cs).item()), 4),
            "vx_bias": round(float((vx_err_sum[sl].sum() / cs).item()), 4),
            "vy_bias": round(float((vy_err_sum[sl].sum() / cs).item()), 4),
            "wz_bias": round(float((wz_err_sum[sl].sum() / cs).item()), 4),
            "vx_peak_max": round(float(vx_max[sl].max().item()), 4),
            "vx_peak_p99": round(vx_p99, 4),
            "vxy_peak_max": round(float(vxy_max[sl].max().item()), 4),
            "pitch_abs_max_deg": round(float(pitch_abs_max[sl].max().item()), 2),
            "pitch_fwd_max_deg": round(float(pitch_fwd_max[sl].max().item()), 2),
            "base_z_min_m": round(float(z_min[sl].min().item()), 4),
            "act_abs_mean": round(float((act_abs_sum[sl].sum() / cs).item()), 4),
            "act_abs_max": round(float(act_abs_max[sl].max().item()), 4),
            "tau_abs_mean_nm": round(float((tau_abs_sum[sl].sum() / cs).item()), 3),
            "tau_sat_pct": round(float((tau_sat_sum[sl].sum() / cs).item() * 100.0), 3),
            "jlim_sat_pct": round(float((jlim_sat_sum[sl].sum() / cs).item() * 100.0), 3),
        }

    out: dict[str, Any] = {"overall": _agg(slice(0, num_envs))}
    if include_per_regime:
        per_r = {}
        for ri, rn in enumerate(regime_names):
            per_r[rn] = _agg(slice(ri * envs_per_regime, (ri + 1) * envs_per_regime))
        out["per_regime"] = per_r
    return out


@torch.no_grad()
def eval_real_starts_and_imagination(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    pool: ExperiencePool,
    *,
    horizon: int = 24,
    min_age: int = 16,
    max_starts: int = 512,
    seed: int = 901,
) -> dict[str, Any]:
    """Compare actor output vs frozen 10500 teacher & run H=24 imagined rollout velocity tracking on identical starts."""
    device = pool.device
    bb, tt = pool.valid_bptt_starts(min_age, respect_valid=True)
    n_avail = int(bb.numel())
    n_eval = min(max_starts, n_avail)
    gen = torch.Generator(device=device).manual_seed(seed)
    idx = torch.randperm(n_avail, generator=gen, device=device)[:n_eval]
    bb_s, tt_s = bb[idx], tt[idx]

    L_s = int(bundle.history_encoder.history_length)
    L_f = int(bundle.fast_encoder.history_length)
    H_a = int(bundle.history_length)
    st = extract_bptt_starts(pool, bb_s, tt_s, L_s, L_f, H_a, align_slow_anchor=True, slow_interval=24)

    actor_cur = bundle.actor.eval()
    slow_cur = bundle.history_encoder.eval()
    fast_cur = bundle.fast_encoder.eval()
    actor_ref = ref_bundle.actor.eval()
    slow_ref = ref_bundle.history_encoder.eval()
    fast_ref = ref_bundle.fast_encoder.eval()

    zs_cur = slow_cur(st["enc_history"], st["enc_valid_mask"]).float()
    zf_cur = fast_cur(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()
    zs_ref = slow_ref(st["enc_history"], st["enc_valid_mask"]).float()
    zf_ref = fast_ref(st["fast_enc_history"], st["fast_enc_valid_mask"]).float()

    td_cur = TensorDict(
        {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)},
        batch_size=[n_eval],
        device=device,
    )
    td_ref_full = TensorDict(
        {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)},
        batch_size=[n_eval],
        device=device,
    )
    td_ref_same_enc = TensorDict(
        {"history": st["sensor_window"], "command": st["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)},
        batch_size=[n_eval],
        device=device,
    )
    a_cur = actor_cur(td_cur).float()
    a_ref_full = actor_ref(td_ref_full).float()
    a_ref_same = actor_ref(td_ref_same_enc).float()

    d_full = a_cur - a_ref_full
    d_same = a_cur - a_ref_same

    # Imagined H=24 rollout under bundle's WM
    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics.eval(),
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=H_a,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics.eval(),
        use_torch_compile=False,
    )
    td_start = TensorDict(
        {
            "state": st["state"],
            "prev_action": st["prev_action"],
            "command": st["command"],
            "sensor_window": st["sensor_window"],
            "pad_mask": st["pad_mask"],
            "z_slow": zs_cur,
            "z_fast": zf_cur,
            "sim_ctx": torch.cat([zs_cur, zf_cur], dim=-1),
        },
        batch_size=[n_eval],
        device=device,
    )
    obs = wm_env.reset(td_start)
    ret = torch.zeros(n_eval, device=device)
    surv = torch.ones(n_eval, device=device)
    cmd = st["command"]
    vx_list, vy_list, wz_list, act_list = [], [], [], []
    gamma = 0.99
    for t in range(horizon):
        a = actor_cur(obs).float()
        next_obs, rew, term_p, _, _ = wm_env.step(a)
        ret = ret + (gamma ** t) * surv * rew
        surv = surv * (1.0 - term_p)
        rep_s = wm_env.rep_state  # post-step rep state
        vx_list.append(rep_s[:, 4])
        vy_list.append(rep_s[:, 5])
        wz_list.append(rep_s[:, 9])
        act_list.append(a.abs().mean(dim=-1))
        obs = next_obs

    vx_t = torch.stack(vx_list, dim=1)  # (N, H)
    vy_t = torch.stack(vy_list, dim=1)
    wz_t = torch.stack(wz_list, dim=1)
    vx_err = vx_t - cmd[:, 0:1]
    vy_err = vy_t - cmd[:, 1:2]
    wz_err = wz_t - cmd[:, 2:3]

    return {
        "n_starts_avail": n_avail,
        "n_starts_eval": n_eval,
        "cmd_vx_mean": round(float(cmd[:, 0].mean().item()), 4),
        "action_diff_vs_10500_full": {
            "mae": round(float(d_full.abs().mean().item()), 5),
            "rmse": round(float(d_full.pow(2).mean().sqrt().item()), 5),
            "max": round(float(d_full.abs().max().item()), 5),
            "norm_base": round(float(a_ref_full.pow(2).mean().sqrt().item()), 5),
            "norm_cur": round(float(a_cur.pow(2).mean().sqrt().item()), 5),
        },
        "action_diff_pure_actor_same_enc": {
            "mae": round(float(d_same.abs().mean().item()), 5),
            "rmse": round(float(d_same.pow(2).mean().sqrt().item()), 5),
            "max": round(float(d_same.abs().max().item()), 5),
        },
        "imagined_h24": {
            "return_no_bootstrap": round(float(ret.mean().item()), 4),
            "survival_end": round(float(surv.mean().item()), 4),
            "vx_mean": round(float(vx_t.mean().item()), 4),
            "vx_peak_max": round(float(vx_t.max().item()), 4),
            "vx_rmse": round(float(vx_err.pow(2).mean().sqrt().item()), 4),
            "vx_bias": round(float(vx_err.mean().item()), 4),
            "vy_mean": round(float(vy_t.mean().item()), 4),
            "vy_rmse": round(float(vy_err.pow(2).mean().sqrt().item()), 4),
            "wz_rmse": round(float(wz_err.pow(2).mean().sqrt().item()), 4),
            "act_abs_mean": round(float(torch.stack(act_list).mean().item()), 4),
        },
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run pure-E1 60-step BPTT from post_wm_ckpt.pt + full closed-loop eval")
    p.add_argument("--base-ckpt", default=DEFAULT_BASE_CKPT)
    p.add_argument("--post-wm-ckpt", default=DEFAULT_POST_WM_CKPT)
    p.add_argument("--r1-ckpt", default=DEFAULT_R1_CKPT)
    p.add_argument("--hist-sim-train", default=DEFAULT_SIM_TRAIN)
    p.add_argument("--hist-sim-val", default=DEFAULT_SIM_VAL)
    p.add_argument("--real-e1-root", default=DEFAULT_REAL_E1)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--bptt-steps", type=int, default=60)
    p.add_argument("--bptt-batch", type=int, default=512)
    p.add_argument("--bptt-horizon", type=int, default=24)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--anchor-weight", type=float, default=2.0)
    p.add_argument("--anchor-new-fraction", type=float, default=0.5)
    p.add_argument("--new-fraction", type=float, default=0.5)
    p.add_argument("--save-steps", default="0,5,15,30,45,60")
    p.add_argument("--seed", type=int, default=142)
    p.add_argument("--skip-bptt", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy import: {pkg_path}"

    t0_all = time.perf_counter()
    device = args.device
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_steps = tuple(sorted({int(x) for x in args.save_steps.split(",") if x.strip()}))

    base_ckpt = Path(args.base_ckpt)
    post_wm_ckpt = Path(args.post_wm_ckpt)
    r1_ckpt = Path(args.r1_ckpt)

    print(f"[init] q1_supermimic={pkg_path}", flush=True)
    print(f"[init] base_ckpt={base_ckpt}", flush=True)
    print(f"[init] post_wm_ckpt={post_wm_ckpt}", flush=True)

    # 1. Strict provenance verification
    base_raw = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    post_raw = torch.load(post_wm_ckpt, map_location="cpu", weights_only=False)
    r1_raw = torch.load(r1_ckpt, map_location="cpu", weights_only=False) if r1_ckpt.exists() else {}

    prov_hashes: dict[str, dict[str, Any]] = {}
    for k in ("actor", "critic", "amp_module", "context_provider", "dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
        hb = _sd_hash(base_raw[k])
        hp = _sd_hash(post_raw[k])
        hr = _sd_hash(r1_raw[k]) if k in r1_raw else None
        prov_hashes[k] = {
            "base_10500": hb,
            "post_wm": hp,
            "r1": hr,
            "eq_base": hb == hp,
            "eq_r1": (hp == hr) if hr is not None else False,
        }
    assert prov_hashes["actor"]["eq_base"] and not prov_hashes["actor"]["eq_r1"]
    assert prov_hashes["critic"]["eq_base"]
    assert prov_hashes["amp_module"]["eq_base"]
    assert prov_hashes["context_provider"]["eq_base"]
    for k in ("dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
        assert not prov_hashes[k]["eq_base"], f"{k} was not updated in post_wm_ckpt!"
        assert not prov_hashes[k]["eq_r1"], f"{k} matches R1!"
    print("[provenance] All pre-BPTT weight provenance assertions PASSED.", flush=True)

    # 2. Load bundles & pools
    ref_bundle = load_checkpoint_bundle(base_ckpt, device=device)
    bundle = load_checkpoint_bundle(post_wm_ckpt, device=device)
    payload_post_wm = torch.load(post_wm_ckpt, map_location=device, weights_only=False)
    env_cfg = bundle.env_cfg

    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
        ),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        device,
    )

    hist_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_train), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )
    sim_val_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_val), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )
    e1_npzs = _discover_e1_sessions(Path(args.real_e1_root))
    e1_pool = build_pool_from_npz_sessions(
        e1_npzs, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    ep1_pool = build_pool_from_npz_sessions(
        [e1_npzs[0]], provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    ep2_pool = build_pool_from_npz_sessions(
        [e1_npzs[1]], provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )

    starts_audit = _audit_e1_bptt_starts(e1_npzs, e1_pool, min_age=16)
    print(
        f"[starts_audit] ubuntu_bptt24={starts_audit['ubuntu_valid_bptt24_starts_total']} "
        f"pool_wm24_age64={starts_audit['pool_valid_wm_starts_h24_age64']} "
        f"pool_bptt_age16={starts_audit['pool_valid_bptt_starts_age16']} (isolation OK)",
        flush=True,
    )

    # 3. Stage A: 60-step BPTT with intermediate full checkpoint saving & instability guard
    bptt_summary: dict[str, Any] = {}
    saved_ckpts: dict[str, Path] = {}
    aborted_info: dict[str, Any] | None = None

    if not args.skip_bptt:
        guard_env = _build_eval_env(env_cfg, "nominal", EVAL_REGIMES, envs_per_regime=4, eval_steps=300, device=device)

        def _on_save_step(step: int, bnd, critic_mod):
            tag = f"step{step}"
            ckpt_p = ckpt_dir / f"ckpt_step{step:03d}.pt"
            save_continual_checkpoint(
                payload_post_wm,
                bnd,
                critic_mod,
                ckpt_p,
                counters_update={
                    "continual_stage": "real_est_e1_bptt60",
                    "bptt_step": int(step),
                    "wm_steps": 300,
                    "source_post_wm_ckpt": str(post_wm_ckpt),
                },
            )
            saved_ckpts[tag] = ckpt_p
            # Fast Nominal closed-loop stability guard
            g = eval_policy_detailed(bnd, guard_env, envs_per_regime=4, eval_steps=300, noisy_obs=True, seed=2026)
            ov = g["overall"]
            fw = g["per_regime"]["forward"]
            print(
                f"  [guard {tag:6s}] NOM fall={ov['fall_pct']:5.1f}% rew={ov['rew_rate']:.3f} "
                f"vx_rmse={ov['vx_rmse']:.4f} | FWD vx_rmse={fw['vx_rmse']:.4f} vx_bias={fw['vx_bias']:+.4f} "
                f"vx_peak={fw['vx_peak_max']:.3f} pitch_fwd={fw['pitch_fwd_max_deg']:.1f}deg -> saved {ckpt_p.name}",
                flush=True,
            )
            if step > 0:
                reasons = []
                if ov["fall_pct"] > 5.0:
                    reasons.append(f"nominal_fall_pct={ov['fall_pct']:.1f}% > 5%")
                if fw["vx_bias"] > 0.18:
                    reasons.append(f"fwd_vx_bias={fw['vx_bias']:+.4f} > +0.18")
                if fw["vx_rmse"] > 0.18:
                    reasons.append(f"fwd_vx_rmse={fw['vx_rmse']:.4f} > 0.18")
                if ov["pitch_fwd_max_deg"] > 28.0:
                    reasons.append(f"pitch_fwd_max_deg={ov['pitch_fwd_max_deg']:.1f} > 28deg")
                if reasons:
                    raise BPTTInstabilityAbort(step, "; ".join(reasons), {"overall": ov, "forward": fw})
            return {"ckpt_path": str(ckpt_p), "guard_overall": ov, "guard_forward": fw}

        bptt_cfg = ContinualBPTTCfg(
            bptt_steps=args.bptt_steps,
            bptt_batch=args.bptt_batch,
            bptt_horizon=args.bptt_horizon,
            actor_lr=args.actor_lr,
            critic_lr=args.critic_lr,
            new_start_fraction=args.new_fraction,
            anchor_weight=args.anchor_weight,
            anchor_batch=args.bptt_batch,
            anchor_new_fraction=args.anchor_new_fraction,
            seed=args.seed,
        )
        print(
            f"[bptt] Starting {bptt_cfg.bptt_steps} steps | batch={bptt_cfg.bptt_batch} H={bptt_cfg.bptt_horizon} "
            f"actor_lr={bptt_cfg.actor_lr} critic_lr={bptt_cfg.critic_lr} anchor_w={bptt_cfg.anchor_weight} "
            f"new_frac={bptt_cfg.new_start_fraction} anc_new_frac={bptt_cfg.anchor_new_fraction}",
            flush=True,
        )
        try:
            bptt_res = train_anchored_bptt(
                bundle,
                ref_bundle,
                rep,
                tmp_env,
                payload_post_wm,
                hist_pool,
                e1_pool,
                bptt_cfg,
                save_actor_steps=save_steps,
                save_actor_callback=_on_save_step,
            )
            bptt_summary = {
                "completed": True,
                "bptt_time_s": bptt_res["bptt_time_s"],
                "bptt_log": bptt_res["bptt_log"],
                "saved_callbacks": bptt_res["saved_callbacks"],
            }
            # Verify WM & Encoders stayed bit-for-bit frozen, while Actor & Critic updated!
            frozen_check = {}
            for k, mod in (
                ("dynamics", bundle.dynamics),
                ("latent_dynamics", bundle.latent_dynamics),
                ("history_encoder", bundle.history_encoder),
                ("fast_encoder", bundle.fast_encoder),
            ):
                h_after = _sd_hash(mod.state_dict())
                frozen_check[k] = {"pre_bptt": prov_hashes[k]["post_wm"], "post_bptt": h_after, "unchanged": h_after == prov_hashes[k]["post_wm"]}
                assert frozen_check[k]["unchanged"], f"Frozen module {k} mutated during BPTT!"
            actor_h_after = _sd_hash(bundle.actor.state_dict())
            critic_h_after = _sd_hash(bptt_res["critic"].state_dict())
            frozen_check["actor_updated"] = actor_h_after != prov_hashes["actor"]["post_wm"]
            frozen_check["critic_updated"] = critic_h_after != prov_hashes["critic"]["post_wm"]
            assert frozen_check["actor_updated"] and frozen_check["critic_updated"]
            bptt_summary["frozen_and_update_check"] = frozen_check
            print(
                f"[bptt] Completed {args.bptt_steps} steps in {bptt_res['bptt_time_s']}s. "
                f"WM/Encoders bit-frozen=True, Actor updated=True, Critic updated=True.",
                flush=True,
            )
        except BPTTInstabilityAbort as exc:
            aborted_info = {"step": exc.step, "reason": exc.reason, "metrics": exc.metrics}
            bptt_summary = {"completed": False, "aborted": aborted_info}
            print(f"[bptt] ABORTED by instability guard at step{exc.step}: {exc.reason}", flush=True)
    else:
        for s in save_steps:
            p_c = ckpt_dir / f"ckpt_step{s:03d}.pt"
            if p_c.exists():
                saved_ckpts[f"step{s}"] = p_c
        bptt_summary = {"skipped_bptt": True}

    # 4. Stage B: Full Closed-Loop MuJoCo + Real-Start Evaluation across 10500 baseline and all saved checkpoints
    print("\n[eval] Building cached MuJoCo evaluation environments...", flush=True)
    nom_env = _build_eval_env(env_cfg, "nominal", NOMINAL_EXTENDED_REGIMES, envs_per_regime=8, eval_steps=400, device=device)
    dr_envs = {
        pr: _build_eval_env(env_cfg, pr, EVAL_REGIMES, envs_per_regime=4, eval_steps=300, device=device)
        for pr in DR_EVAL_PRESETS
    }

    eval_targets: list[tuple[str, Path]] = [("base_10500", base_ckpt)] + [
        (f"step{s}", saved_ckpts[f"step{s}"]) for s in save_steps if f"step{s}" in saved_ckpts
    ]

    eval_results: dict[str, Any] = {}
    for tag, ckpt_p in eval_targets:
        t_e = time.perf_counter()
        bnd = ref_bundle if tag == "base_10500" else load_checkpoint_bundle(ckpt_p, device=device)

        nom_res = eval_policy_detailed(bnd, nom_env, envs_per_regime=8, eval_steps=400, noisy_obs=True, seed=2026, include_per_regime=True)
        dr_res = {}
        for pr in DR_EVAL_PRESETS:
            dr_res[pr] = eval_policy_detailed(
                bnd, dr_envs[pr], envs_per_regime=4, eval_steps=300, noisy_obs=True, seed=2026, include_per_regime=False
            )["overall"]

        old6_rew = sum(dr_res[pr]["rew_rate"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)
        old6_fall = sum(dr_res[pr]["fall_pct"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)
        old6_vx = sum(dr_res[pr]["vx_rmse"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)

        real_ep1 = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, ep1_pool, horizon=24, min_age=16, max_starts=512, seed=901)
        real_ep2 = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, ep2_pool, horizon=24, min_age=16, max_starts=512, seed=902)
        sim_val_img = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, sim_val_pool, horizon=24, min_age=16, max_starts=512, seed=903)

        eval_results[tag] = {
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": _sha256_file(ckpt_p),
            "nominal_9regimes_8s": nom_res,
            "dr_presets_6s": dr_res,
            "old6_dr_mean": {
                "rew_rate": round(old6_rew, 3),
                "fall_pct": round(old6_fall, 2),
                "vx_rmse": round(old6_vx, 4),
            },
            "real_starts_ep1_unloaded": real_ep1,
            "real_starts_ep2_payload": real_ep2,
            "sim_val_starts": sim_val_img,
            "eval_wall_s": round(time.perf_counter() - t_e, 2),
        }
        ov = nom_res["overall"]
        fw = nom_res["per_regime"]["forward"]
        fw8 = nom_res["per_regime"]["fwd08"]
        ood = dr_res["ood_heavy_torso_3p5kg"]
        print(
            f"  [eval {tag:10s}] NOM9 fall={ov['fall_pct']:4.1f}% rew={ov['rew_rate']:.3f} vx={ov['vx_rmse']:.4f} "
            f"pitch={ov['pitch_fwd_max_deg']:4.1f}deg | FWD06 bias={fw['vx_bias']:+.4f} peak={fw['vx_peak_max']:.3f} | "
            f"FWD08 bias={fw8['vx_bias']:+.4f} peak={fw8['vx_peak_max']:.3f} | OLD6 fall={old6_fall:4.1f}% rew={old6_rew:.3f} | "
            f"OOD3.5kg fall={ood['fall_pct']:4.1f}% rew={ood['rew_rate']:.3f} | "
            f"EP2_img vx_bias={real_ep2['imagined_h24']['vx_bias']:+.4f} act_mae={real_ep2['action_diff_vs_10500_full']['mae']:.4f}",
            flush=True,
        )

    # Compute old-regime retention rates vs base_10500
    base_old6_rew = eval_results["base_10500"]["old6_dr_mean"]["rew_rate"]
    base_nom_rew = eval_results["base_10500"]["nominal_9regimes_8s"]["overall"]["rew_rate"]
    for tag, res in eval_results.items():
        res["old6_retention_pct"] = round(100.0 * res["old6_dr_mean"]["rew_rate"] / max(base_old6_rew, 1e-6), 2)
        res["nom9_retention_pct"] = round(100.0 * res["nominal_9regimes_8s"]["overall"]["rew_rate"] / max(base_nom_rew, 1e-6), 2)

    report = {
        "ok": aborted_info is None,
        "aborted": aborted_info,
        "q1_supermimic_path": pkg_path,
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
        "config": {
            "base_ckpt": str(base_ckpt),
            "post_wm_ckpt": str(post_wm_ckpt),
            "hist_sim_train": str(args.hist_sim_train),
            "hist_sim_val": str(args.hist_sim_val),
            "real_e1_root": str(args.real_e1_root),
            "bptt_steps": args.bptt_steps,
            "bptt_batch": args.bptt_batch,
            "bptt_horizon": args.bptt_horizon,
            "actor_lr": args.actor_lr,
            "critic_lr": args.critic_lr,
            "anchor_weight": args.anchor_weight,
            "anchor_new_fraction": args.anchor_new_fraction,
            "new_fraction": args.new_fraction,
            "save_steps": list(save_steps),
            "seed": args.seed,
        },
        "provenance_hashes": prov_hashes,
        "e1_bptt_starts_audit": starts_audit,
        "bptt": bptt_summary,
        "evaluation": eval_results,
    }
    report_path = out_dir / "eval_all_checkpoints.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[done] Saved full report -> {report_path} (wall={report['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
