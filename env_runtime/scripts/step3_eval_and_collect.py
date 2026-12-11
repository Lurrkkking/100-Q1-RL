#!/usr/bin/env python3
"""Step 3 Unified 20-Seed Parallel Evaluator & Quasi-Real-Robot Safe Collector.

Provides:
  1. `make_ood_hardware_cfg()`: OOD hardware mismatch `RealStyleSimCfg` (15 ms delay, 16 ms torque lag,
     L/R knee kp_scale 0.62/0.70, knee Coulomb friction 2.4 Nm, 17 Hz chassis ringing).
  2. `apply_command_ramp(cmds, max_dv_dt=2.0, max_dw_dt=3.0)`: onboard physically reasonable command
     slew limiter for dual-protocol (instant-step vs 2.0 m/s^2 ramp) long-horizon evaluation.
  3. `eval_checkpoint_parallel(...)`: 16-CPU parallel 20-seed evaluator covering:
       - `RS Old-6 60s` & `RS Old-3 60s`
       - `RS Unloaded`: `steady30_bwd04` (with |yaw|), `rep30_ss_bwd`, `long120_mixed`, `omni6` (`RS lat_asym`)
       - `RS Target (rear_pendulum_2p5kg)`: `steady30_bwd04`, `rep30_ss_bwd`, `rep30_ss_fwd` (Key-3),
         `omni60` (instant & ramp), `long120_mixed` (instant & ramp), `long120_bwd_stress` (instant & ramp)
       - Optional `front_pendulum_coll_2p5kg` and `OOD_Hardware_Rear2p5kg` suites.
  4. `collect_step3_quasi_real_pool(...)`: quasi-real-robot 200 Hz collector with 1–5 Hz band-limited
     smooth OU leg excitation, >8 ms stale & fallen filtering, zero-seam `rts_chunk_id`, locked velocity
     estimator (ZERO target GT leakage!), 2x full-trajectory mirror augmentation, and LOSO identifiability.
"""
from __future__ import annotations

import copy
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
if str(REPO_ROOT / "q1_supermimic" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
if str(REPO_ROOT / "env_runtime" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror, ensure_pool_chunk_ids
from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, STEP_CONVENTION_PRE
from q1_supermimic.continual.real_ingest import (
    audit_pool_identifiability_loso,
    audit_pool_seams_and_contracts,
    detect_fallen_or_prone_frames,
    sha256_short,
)
from q1_supermimic.continual.realstyle_sim import (
    DEFAULT_APPROX_FRICTIONLOSS_NM,
    DEFAULT_REAL_KP_SCALE,
    EFFORT_LIM_CANON,
    REALSTYLE_EVAL_REGIMES,
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_pitch_roll_yaw,
    _quat_to_rotmat,
    build_realstyle_mjmodel,
)
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M
from q1_supermimic.state_estimation.complementary_imu import (
    COMP_CONFIGS,
    build_state57_from_comp_torch,
    run_e1_rts_comp_200hz,
)
from q1_supermimic.state_estimation.rts_smoother import (
    RTS_ADAPT_S15_CFG,
    build_state57_from_rts_torch,
    run_e1_rts_200hz_torch,
)
from run_ppo_wm_predeploy_acceptance import (
    CONDITION_SEED_OFFSET,
    OLD6_CONDITIONS,
    REGIME_SEED_OFFSET,
    _compute_sym_pairs,
    build_acceptance_mjmodel,
    load_lightweight_policy,
    make_acceptance_schedule,
)

EVAL_SEEDS_20: tuple[int, ...] = tuple(9001 + 100 * i for i in range(20))  # 9001..10901
HARD_OLD3: tuple[str, ...] = ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")


def make_ood_hardware_cfg() -> RealStyleSimCfg:
    """Out-of-envelope residual hardware mismatch cfg for Step 3 Ext A."""
    kp = list(DEFAULT_REAL_KP_SCALE)
    kp[3] = 0.62  # left_knee_joint
    kp[9] = 0.70  # right_knee_joint
    fric = list(DEFAULT_APPROX_FRICTIONLOSS_NM)
    fric[3] = 2.40  # left_knee_joint
    fric[9] = 2.40  # right_knee_joint
    return RealStyleSimCfg(
        name="ood_hardware_v1",
        enabled=True,
        action_delay_substeps=3,      # 15 ms (> E_group max 10 ms)
        torque_lag_tau_s=0.016,       # 16 ms (> E_group max 12 ms)
        kp_scale=tuple(kp),
        approx_joint_frictionloss_nm=tuple(fric),
        impact_ring_freq_hz=17.0,     # 17 Hz (< E_group min 22 Hz)
    )


def apply_command_ramp(
    cmds: np.ndarray,
    *,
    max_dv_dt: float = 2.0,
    max_dw_dt: float = 3.0,
    dt: float = 0.02,
) -> np.ndarray:
    """Apply onboard physically reasonable command rate-limiter (`|dv/dt| <= max_dv_dt`)."""
    c = np.asarray(cmds, dtype=np.float32)
    out = np.zeros_like(c, dtype=np.float32)
    if len(c) == 0:
        return out
    out[0] = c[0]
    dv = float(max_dv_dt) * float(dt)
    dw = float(max_dw_dt) * float(dt)
    for t in range(1, len(c)):
        out[t, 0] = out[t - 1, 0] + float(np.clip(c[t, 0] - out[t - 1, 0], -dv, dv))
        out[t, 1] = out[t - 1, 1] + float(np.clip(c[t, 1] - out[t - 1, 1], -dv, dv))
        out[t, 2] = out[t - 1, 2] + float(np.clip(c[t, 2] - out[t - 1, 2], -dw, dw))
    return out


def build_step3_mjmodel(
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(enabled=True),
    *,
    include_visuals: bool = False,
) -> mujoco.MjModel:
    if condition in ("unloaded", "rear_pendulum_2p5kg", "front_pendulum_2p5kg", "front_pendulum_coll_2p5kg"):
        return build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=include_visuals)
    return build_acceptance_mjmodel(condition, cfg=cfg, include_visuals=include_visuals)


def _paired_seed(condition: str, regime: str, eval_seed: int) -> int:
    c_off = CONDITION_SEED_OFFSET.get(
        condition,
        70001 if condition == "front_pendulum_coll_2p5kg" else 80009,
    )
    r_off = REGIME_SEED_OFFSET.get(regime, abs(hash(regime)) % 9973)
    return int(eval_seed) + int(c_off) + int(r_off)


@torch.no_grad()
def _run_batched_step3_episodes(
    policy,
    model: mujoco.MjModel,
    cfg: RealStyleSimCfg,
    condition: str,
    suite: str,
    regime: str,
    eval_seeds: list[int],
    *,
    ramp_dv_dt: float | None = None,
) -> list[dict[str, Any]]:
    cmds_raw, eval_steps = make_acceptance_schedule(suite, regime)
    cmds = apply_command_ramp(cmds_raw, max_dv_dt=ramp_dv_dt) if ramp_dv_dt is not None else cmds_raw
    B = len(eval_seeds)
    h_len = int(policy.history_length)
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = 24
    bound = float(policy.action_bound)
    act_scale = float(policy.action_scale)

    steppers = [RealStyleQ1Stepper(model, cfg, seed=_paired_seed(condition, regime, s)) for s in eval_seeds]
    for st in steppers:
        st.reset()

    obs0 = [st.get_onboard_obs(allow_stale=False) for st in steppers]
    hist_np = np.stack([np.repeat(o[0][None, :], h_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    enc_np = np.stack([np.repeat(o[1][None, :], enc_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    mask_np = np.zeros((B, enc_len), dtype=bool)
    mask_np[:, -1] = True

    smoother = CausalContextSmoother(
        B,
        policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((B, policy.slow_enc.output_dim), dtype=torch.float32)
    all_idx = torch.arange(B, dtype=torch.long)

    vx_buf = np.zeros((B, eval_steps), dtype=np.float32)
    vy_buf = np.zeros((B, eval_steps), dtype=np.float32)
    wz_buf = np.zeros((B, eval_steps), dtype=np.float32)
    pitch_buf = np.zeros((B, eval_steps), dtype=np.float32)
    fw_buf = np.zeros((B, eval_steps), dtype=np.float32)
    yaw_init = np.zeros(B, dtype=np.float64)
    yaw_end = np.zeros(B, dtype=np.float64)

    alive = [True] * B
    fell = [False] * B
    steps_done = [0] * B
    n_leg_contacts = [0] * B

    for t in range(eval_steps):
        if not any(alive):
            break
        if t > 0:
            hist_np[:, :-1] = hist_np[:, 1:]
            enc_np[:, :-1] = enc_np[:, 1:]
            mask_np[:, :-1] = mask_np[:, 1:]
            mask_np[:, -1] = True

        for i in range(B):
            if not alive[i]:
                continue
            o72, e97, _, _ = steppers[i].get_onboard_obs(allow_stale=(t > 0))
            if t > 0:
                hist_np[i, -1] = o72
                enc_np[i, -1] = e97

        ht = torch.from_numpy(hist_np)
        et = torch.from_numpy(enc_np)
        mt = torch.from_numpy(mask_np)
        if t == 0 or (t % ctx_int == 0):
            z_raw = policy.slow_enc(et, mt).float()
            z_slow = smoother.push_and_compute(all_idx, z_raw)
        z_fast = policy.fast_enc(et[:, -fast_len:], mt[:, -fast_len:]).float()

        cmd_t = torch.from_numpy(np.broadcast_to(cmds[t], (B, 3)).copy())
        obs_dict: dict[str, torch.Tensor] = {"history": ht, "command": cmd_t}
        if policy.actor_uses_ctx:
            obs_dict["context"] = torch.cat([z_slow, z_fast], dim=-1)
        acts = np.clip(policy.actor(obs_dict).float().numpy(), -bound, bound)

        for i in range(B):
            if not alive[i]:
                continue
            st = steppers[i]
            so = st.step_50hz(acts[i].astype(np.float64), action_scale=act_scale, action_bound=bound)
            n_leg_contacts[i] += int(so["n_payload_leg_contacts"])
            R = _quat_to_rotmat(st.data.qpos[3:7])
            vb = R.T @ st.data.qvel[0:3]
            wb = st.data.qvel[3:6]
            pitch_deg, _, yaw = _quat_pitch_roll_yaw(st.data.qpos[3:7])
            if t == 50:
                yaw_init[i] = yaw
            yaw_end[i] = yaw
            vx_buf[i, t] = float(vb[0])
            vy_buf[i, t] = float(vb[1])
            wz_buf[i, t] = float(wb[2])
            pitch_buf[i, t] = float(abs(pitch_deg))
            lf_p = st.data.xpos[st.lfoot_id]
            rf_p = st.data.xpos[st.rfoot_id]
            fw_buf[i, t] = float(abs((R.T @ (lf_p - rf_p))[1]))
            steps_done[i] = t + 1
            if so["terminated"]:
                fell[i] = True
                alive[i] = False

    out = []
    for i in range(B):
        n = max(steps_done[i], 1)
        sl = slice(min(50, n - 1), n) if n > 50 else slice(0, n)
        vx_e = vx_buf[i, sl] - cmds[sl, 0]
        vy_e = vy_buf[i, sl] - cmds[sl, 1]
        vx_rmse = float(np.sqrt(np.mean(vx_e * vx_e)))
        vy_rmse = float(np.sqrt(np.mean(vy_e * vy_e)))
        # Compute unwrapped yaw rate deg/s from wz_buf over steady window [1.0s..end]
        yaw_rate_deg_s = float(np.degrees(np.mean(wz_buf[i, sl])))
        out.append(
            {
                "eval_seed": int(eval_seeds[i]),
                "condition": condition,
                "suite": suite,
                "regime": regime,
                "ramp_dv_dt": ramp_dv_dt,
                "fell": bool(fell[i]),
                "surv_s": round(steps_done[i] * 0.02, 2),
                "total_s": round(eval_steps * 0.02, 2),
                "vx_rmse": round(vx_rmse, 5),
                "vy_rmse": round(vy_rmse, 5),
                "vy_mean": round(float(np.mean(vy_buf[i, sl])), 5),
                "wz_mean": round(float(np.mean(wz_buf[i, sl])), 5),
                "yaw_rate_deg_s": round(yaw_rate_deg_s, 4),
                "p99_pitch_deg": round(float(np.percentile(pitch_buf[i, :n], 99)), 2),
                "foot_width_mean_m": round(float(np.mean(fw_buf[i, :n])), 5),
                "foot_width_lt12_pct": round(100.0 * float(np.mean(fw_buf[i, :n] < 0.12)), 3),
                "n_payload_leg_contacts": int(n_leg_contacts[i]),
            }
        )
    return out


# Worker function for multiprocessing
def _eval_worker(task: tuple[Any, ...]) -> tuple[str, list[dict[str, Any]]]:
    ckpt_path, cfg_dict, tag, condition, suite, regime, seeds, ramp_dv_dt = task
    torch.set_num_threads(1)
    pol = load_lightweight_policy(Path(ckpt_path), device="cpu")
    cfg = RealStyleSimCfg(**cfg_dict)
    model = build_step3_mjmodel(condition, cfg=cfg)
    eps = _run_batched_step3_episodes(
        pol, model, cfg, condition, suite, regime, list(seeds), ramp_dv_dt=ramp_dv_dt
    )
    return tag, eps


def _agg_eps(eps: list[dict[str, Any]]) -> dict[str, Any]:
    if not eps:
        return {}
    falls = np.array([1.0 if e["fell"] else 0.0 for e in eps], dtype=np.float64)
    survs = np.array([float(e["surv_s"]) for e in eps], dtype=np.float64)
    vxs = np.array([float(e["vx_rmse"]) for e in eps], dtype=np.float64)
    p99s = np.array([float(e["p99_pitch_deg"]) for e in eps], dtype=np.float64)
    fws = np.array([float(e["foot_width_mean_m"]) for e in eps], dtype=np.float64)
    yaws = np.array([float(e["yaw_rate_deg_s"]) for e in eps], dtype=np.float64)
    return {
        "n_eps": len(eps),
        "fall_pct": round(100.0 * float(falls.mean()), 2),
        "fall_std_eval_pct": round(100.0 * float(falls.std(ddof=1)) if len(falls) > 1 else 0.0, 2),
        "surv_s_mean": round(float(survs.mean()), 2),
        "vx_rmse": round(float(vxs.mean()), 5),
        "p99_pitch_deg": round(float(p99s.mean()), 2),
        "foot_width_mean_m": round(float(fws.mean()), 5),
        "yaw_signed_deg_s": round(float(yaws.mean()), 3),
        "abs_yaw_deg_s": round(float(np.abs(yaws).mean()), 3),
    }


def _compute_lat_asym_from_omni6(eps_lat_l: list[dict[str, Any]], eps_lat_r: list[dict[str, Any]]) -> dict[str, float]:
    by_seed_l = {e["eval_seed"]: abs(float(e["vy_mean"])) for e in eps_lat_l}
    by_seed_r = {e["eval_seed"]: abs(float(e["vy_mean"])) for e in eps_lat_r}
    asyms = []
    for s in sorted(set(by_seed_l) & set(by_seed_r)):
        vl, vr = by_seed_l[s], by_seed_r[s]
        asyms.append(100.0 * abs(vl - vr) / max(0.5 * (vl + vr), 1e-4))
    arr = np.asarray(asyms, dtype=np.float64)
    return {
        "lat_asym_pct_mean": round(float(arr.mean()), 3) if len(arr) else 0.0,
        "lat_asym_pct_std_eval": round(float(arr.std(ddof=1)), 3) if len(arr) > 1 else 0.0,
    }


def eval_checkpoint_step3(
    ckpt_path: Path,
    *,
    mode: str = "full_r1",
    eval_seeds: tuple[int, ...] = EVAL_SEEDS_20,
    sim_cfg: RealStyleSimCfg | None = None,
    n_workers: int = 14,
) -> dict[str, Any]:
    """Run parallel 20-seed Step 3 evaluation on a checkpoint.

    Modes:
      - `target_only_20s`: Round 0 baseline on `rear_pendulum_2p5kg` (Key-3 + omni60 + long120_mixed + long120_bwd_stress, both instant & 2.0 ramp).
      - `it0_old3`: Fast `RS Old-3 60s` (20 seeds) for Task 2.3 `it0` gate.
      - `full_r1`: Full Round 1 acceptance (`RS Old-6 60s`, `RS Old-3 60s`, `RS Unloaded` bwd30/rep30_bwd/long120/lat_asym, `RS Target` Key-3 + omni60 + long120_mixed + long120_bwd_stress instant & ramp).
      - `ood_ext_a`: OOD hardware `rear_pendulum_2p5kg` + OOD `unloaded` + standard `RS Old-6 60s`!
      - `multi_load_ext_b`: `RS Old-6 60s` + `RS Unloaded` + `rear_pendulum_2p5kg` + `front_pendulum_coll_2p5kg`!
    """
    t0 = time.time()
    base_cfg = sim_cfg if sim_cfg is not None else RealStyleSimCfg(enabled=True)
    base_d = {k: v for k, v in base_cfg.to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}
    std_d = {k: v for k, v in RealStyleSimCfg(enabled=True).to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}

    # Split 20 seeds into chunks of 5 across workers for crisp load balancing
    seed_chunks = [eval_seeds[i : i + 5] for i in range(0, len(eval_seeds), 5)]
    tasks: list[tuple[Any, ...]] = []

    def _add(tag: str, cond: str, suite: str, reg: str, cfg_d: dict[str, Any], ramp: float | None = None) -> None:
        for ch in seed_chunks:
            tasks.append((str(ckpt_path), cfg_d, tag, cond, suite, reg, ch, ramp))

    if mode == "it0_old3":
        for cond in HARD_OLD3:
            _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch", std_d)
    elif mode == "target_only_20s":
        c = "rear_pendulum_2p5kg"
        _add("tgt_steady30_bwd04", c, "steady30", "steady30_bwd04", base_d)
        _add("tgt_rep30_ss_bwd", c, "rep30_ss", "rep30_ss_bwd", base_d)
        _add("tgt_rep30_ss_fwd", c, "rep30_ss", "rep30_ss_fwd", base_d)
        _add("tgt_omni60_step", c, "omni60", "omni60_switch", base_d, None)
        _add("tgt_omni60_ramp2", c, "omni60", "omni60_switch", base_d, 2.0)
        _add("tgt_long120_mixed_step", c, "long120", "long120_mixed", base_d, None)
        _add("tgt_long120_mixed_ramp2", c, "long120", "long120_mixed", base_d, 2.0)
        _add("tgt_long120_bwd_step", c, "long120", "long120_bwd_stress", base_d, None)
        _add("tgt_long120_bwd_ramp2", c, "long120", "long120_bwd_stress", base_d, 2.0)
    elif mode == "full_r1":
        for cond in OLD6_CONDITIONS:
            _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch", std_d)
        _add("unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04", std_d)
        _add("unl_rep30_ss_bwd", "unloaded", "rep30_ss", "rep30_ss_bwd", std_d)
        _add("unl_long120_mixed", "unloaded", "long120", "long120_mixed", std_d)
        _add("unl_omni6_lat_l", "unloaded", "omni6", "lat_l", std_d)
        _add("unl_omni6_lat_r", "unloaded", "omni6", "lat_r", std_d)
        c = "rear_pendulum_2p5kg"
        _add("tgt_steady30_bwd04", c, "steady30", "steady30_bwd04", std_d)
        _add("tgt_rep30_ss_bwd", c, "rep30_ss", "rep30_ss_bwd", std_d)
        _add("tgt_rep30_ss_fwd", c, "rep30_ss", "rep30_ss_fwd", std_d)
        _add("tgt_omni60_step", c, "omni60", "omni60_switch", std_d, None)
        _add("tgt_omni60_ramp2", c, "omni60", "omni60_switch", std_d, 2.0)
        _add("tgt_long120_mixed_step", c, "long120", "long120_mixed", std_d, None)
        _add("tgt_long120_mixed_ramp2", c, "long120", "long120_mixed", std_d, 2.0)
        _add("tgt_long120_bwd_step", c, "long120", "long120_bwd_stress", std_d, None)
        _add("tgt_long120_bwd_ramp2", c, "long120", "long120_bwd_stress", std_d, 2.0)
    elif mode == "ood_ext_a":
        # OOD hardware rear 2.5 kg + OOD hardware unloaded + standard RealStyle Old-6 60s
        for cond in OLD6_CONDITIONS:
            _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch", std_d)
        _add("ood_unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04", base_d)
        _add("ood_unl_omni60_step", "unloaded", "omni60", "omni60_switch", base_d, None)
        _add("ood_unl_long120_mixed", "unloaded", "long120", "long120_mixed", base_d, None)
        _add("ood_unl_omni6_lat_l", "unloaded", "omni6", "lat_l", base_d)
        _add("ood_unl_omni6_lat_r", "unloaded", "omni6", "lat_r", base_d)
        c = "rear_pendulum_2p5kg"
        _add("ood_tgt_steady30_bwd04", c, "steady30", "steady30_bwd04", base_d)
        _add("ood_tgt_rep30_ss_bwd", c, "rep30_ss", "rep30_ss_bwd", base_d)
        _add("ood_tgt_rep30_ss_fwd", c, "rep30_ss", "rep30_ss_fwd", base_d)
        _add("ood_tgt_omni60_step", c, "omni60", "omni60_switch", base_d, None)
        _add("ood_tgt_omni60_ramp2", c, "omni60", "omni60_switch", base_d, 2.0)
    elif mode == "multi_load_ext_b":
        for cond in OLD6_CONDITIONS:
            _add(f"rs_old6_60s::{cond}", cond, "omni60", "omni60_switch", std_d)
        _add("unl_steady30_bwd04", "unloaded", "steady30", "steady30_bwd04", std_d)
        _add("unl_long120_mixed", "unloaded", "long120", "long120_mixed", std_d)
        _add("unl_omni6_lat_l", "unloaded", "omni6", "lat_l", std_d)
        _add("unl_omni6_lat_r", "unloaded", "omni6", "lat_r", std_d)
        for pfx, c in (("rear", "rear_pendulum_2p5kg"), ("front", "front_pendulum_coll_2p5kg")):
            _add(f"{pfx}_steady30_bwd04", c, "steady30", "steady30_bwd04", std_d)
            _add(f"{pfx}_rep30_ss_bwd", c, "rep30_ss", "rep30_ss_bwd", std_d)
            _add(f"{pfx}_rep30_ss_fwd", c, "rep30_ss", "rep30_ss_fwd", std_d)
            _add(f"{pfx}_omni60_step", c, "omni60", "omni60_switch", std_d, None)
            _add(f"{pfx}_omni60_ramp2", c, "omni60", "omni60_switch", std_d, 2.0)
            _add(f"{pfx}_long120_mixed_ramp2", c, "long120", "long120_mixed", std_d, 2.0)
    else:
        raise ValueError(f"Unknown mode={mode!r}")

    ctx = mp.get_context("spawn")
    raw_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with ctx.Pool(processes=min(n_workers, len(tasks))) as pool:
        for tag, eps in pool.imap_unordered(_eval_worker, tasks):
            raw_by_tag[tag].extend(eps)

    res: dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "mode": mode,
        "n_eval_seeds": len(eval_seeds),
        "wall_s": round(time.time() - t0, 2),
        "metrics": {},
    }
    for tag, eps in sorted(raw_by_tag.items()):
        res["metrics"][tag] = _agg_eps(eps)

    # Convenience composite aggregates
    old6_eps = [e for c in OLD6_CONDITIONS for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])]
    old3_eps = [e for c in HARD_OLD3 for e in raw_by_tag.get(f"rs_old6_60s::{c}", [])]
    if old6_eps:
        res["rs_old6_60s"] = _agg_eps(old6_eps)
    if old3_eps:
        res["rs_old3_60s"] = _agg_eps(old3_eps)

    if "unl_omni6_lat_l" in raw_by_tag and "unl_omni6_lat_r" in raw_by_tag:
        res["rs_symmetry"] = _compute_lat_asym_from_omni6(raw_by_tag["unl_omni6_lat_l"], raw_by_tag["unl_omni6_lat_r"])
    if "ood_unl_omni6_lat_l" in raw_by_tag and "ood_unl_omni6_lat_r" in raw_by_tag:
        res["ood_rs_symmetry"] = _compute_lat_asym_from_omni6(
            raw_by_tag["ood_unl_omni6_lat_l"], raw_by_tag["ood_unl_omni6_lat_r"]
        )

    for pfx, key in (("tgt", "target_key3"), ("ood_tgt", "ood_target_key3"), ("rear", "rear_key3"), ("front", "front_key3")):
        k3 = (
            raw_by_tag.get(f"{pfx}_steady30_bwd04", [])
            + raw_by_tag.get(f"{pfx}_rep30_ss_bwd", [])
            + raw_by_tag.get(f"{pfx}_rep30_ss_fwd", [])
        )
        if k3:
            res[key] = _agg_eps(k3)

    return res


# ---------------------------------------------------------------------------
# Quasi-Real-Robot Safe Collector (Round 1, Round 2, Ext A, Ext B)
# ---------------------------------------------------------------------------
def _make_bandlimited_ou_noise(
    T: int,
    dim: int,
    sigma: float,
    clip_rad: float,
    rng: np.random.Generator,
    *,
    dt: float = 0.02,
    f_lo_hz: float = 1.0,
    f_hi_hz: float = 5.0,
) -> np.ndarray:
    """Generate smooth 1–5 Hz band-limited OU perturbation on leg joints with exact stationary std = sigma."""
    if sigma <= 0.0:
        return np.zeros((T, dim), dtype=np.float64)
    # 1st-order LP at f_hi_hz + 1st-order HP at f_lo_hz -> clean zero-mean 1–5 Hz smooth excitation
    a_lp = math.exp(-2.0 * math.pi * f_hi_hz * dt)
    a_hp = math.exp(-2.0 * math.pi * f_lo_hz * dt)
    w = rng.normal(0.0, 1.0, size=(T + 200, dim))
    lp = np.zeros_like(w)
    hp = np.zeros_like(w)
    for t in range(1, len(w)):
        lp[t] = a_lp * lp[t - 1] + math.sqrt(1.0 - a_lp * a_lp) * w[t]
        hp[t] = a_hp * (hp[t - 1] + lp[t] - lp[t - 1])
    sig = hp[200:]
    std_emp = np.maximum(np.std(sig, axis=0, keepdims=True), 1e-6)
    sig = sig * (float(sigma) / std_emp)
    return np.clip(sig, -float(clip_rad), float(clip_rad))


def build_round1_command_schedules() -> list[tuple[str, np.ndarray]]:
    """6 trajectories x 45 s (2,250 steps @ 50 Hz = 4.5 min total), zero-cmd < 12%, gentle ramp <= 1.2 m/s^2."""
    T = 2250  # 45.0 s
    schedules: list[tuple[str, np.ndarray]] = []

    def _from_waypoints(wps: list[tuple[float, float, float, float]], ramp: float = 1.2) -> np.ndarray:
        raw = np.zeros((T, 3), dtype=np.float32)
        t_cur = 0
        for dur_s, vx, vy, wz in wps:
            n = int(round(dur_s * 50))
            t_end = min(T, t_cur + n)
            raw[t_cur:t_end] = (vx, vy, wz)
            t_cur = t_end
        return apply_command_ramp(raw, max_dv_dt=ramp, max_dw_dt=2.2)

    # T1: fwd 0.5/0.7 + repeated start-stop + gentle bwd
    schedules.append((
        "r1_t1_fwd_ss_bwd",
        _from_waypoints([
            (2.0, 0.0, 0.0, 0.0), (5.0, 0.5, 0.0, 0.0), (5.0, 0.7, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0),
            (4.0, 0.5, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0), (5.0, -0.4, 0.0, 0.0), (4.5, 0.5, 0.0, 0.0),
            (5.0, -0.4, 0.0, 0.0), (4.5, 0.7, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0),
        ]),
    ))
    # T2: bwd -0.4 repeated start-stop & gentle fwd/bwd reversals (<= 1.2 m/s^2)
    schedules.append((
        "r1_t2_bwd_ss_rev",
        _from_waypoints([
            (1.5, 0.0, 0.0, 0.0), (5.5, -0.4, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0), (5.5, -0.4, 0.0, 0.0),
            (4.5, 0.5, 0.0, 0.0), (5.0, -0.4, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0), (5.0, -0.4, 0.0, 0.0),
            (5.0, 0.6, 0.0, 0.0), (5.0, -0.4, 0.0, 0.0), (3.5, 0.5, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0),
        ]),
    ))
    # T3: lateral +-0.35 + gentle lat reversals + fwd/lat blend
    schedules.append((
        "r1_t3_lat_rev",
        _from_waypoints([
            (1.5, 0.0, 0.0, 0.0), (5.0, 0.0, 0.35, 0.0), (5.0, 0.0, -0.35, 0.0), (4.5, 0.0, 0.35, 0.0),
            (1.5, 0.0, 0.0, 0.0), (5.0, 0.0, -0.35, 0.0), (4.5, 0.4, 0.25, 0.0), (4.5, 0.4, -0.25, 0.0),
            (4.5, -0.35, 0.2, 0.0), (4.5, -0.35, -0.2, 0.0), (3.0, 0.0, 0.35, 0.0), (1.5, 0.0, 0.0, 0.0),
        ]),
    ))
    # T4: yaw +-0.6 + curved fwd/bwd turns
    schedules.append((
        "r1_t4_yaw_curves",
        _from_waypoints([
            (1.5, 0.0, 0.0, 0.0), (5.0, 0.0, 0.0, 0.6), (5.0, 0.0, 0.0, -0.6), (5.0, 0.5, 0.0, 0.45),
            (5.0, 0.5, 0.0, -0.45), (1.5, 0.0, 0.0, 0.0), (4.5, -0.4, 0.0, 0.4), (4.5, -0.4, 0.0, -0.4),
            (4.5, 0.0, 0.0, 0.6), (4.5, 0.0, 0.0, -0.6), (2.5, 0.5, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0),
        ]),
    ))
    # T5: mixed omni + repeated fwd/bwd & lat reversals
    schedules.append((
        "r1_t5_omni_rev_a",
        _from_waypoints([
            (1.5, 0.0, 0.0, 0.0), (4.5, 0.7, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0), (4.0, 0.0, 0.35, 0.0),
            (4.0, 0.0, -0.35, 0.0), (4.0, 0.0, 0.0, 0.6), (4.5, 0.5, 0.0, -0.4), (4.5, -0.4, 0.0, 0.0),
            (1.5, 0.0, 0.0, 0.0), (4.5, 0.6, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0), (3.0, 0.0, 0.3, 0.0),
        ]),
    ))
    # T6: mirrored mixed omni + repeated bwd start-stop
    schedules.append((
        "r1_t6_omni_rev_b",
        _from_waypoints([
            (1.5, 0.0, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0), (4.5, 0.7, 0.0, 0.0), (4.0, 0.0, -0.35, 0.0),
            (4.0, 0.0, 0.35, 0.0), (4.0, 0.0, 0.0, -0.6), (4.5, 0.5, 0.0, 0.4), (4.5, -0.4, 0.0, 0.0),
            (1.5, 0.0, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0), (4.5, 0.5, 0.0, 0.0), (3.0, 0.0, -0.3, 0.0),
        ]),
    ))
    return schedules


def build_round2_high_dynamic_schedules() -> list[tuple[str, np.ndarray]]:
    """5 trajectories x 42 s (2,100 steps @ 50 Hz = 3.5 min total) with 2.0-2.5 m/s^2 & instant step reversals."""
    T = 2100  # 42.0 s
    schedules: list[tuple[str, np.ndarray]] = []

    def _build(wps: list[tuple[float, float, float, float]], ramp: float | None) -> np.ndarray:
        raw = np.zeros((T, 3), dtype=np.float32)
        t_cur = 0
        for dur_s, vx, vy, wz in wps:
            n = int(round(dur_s * 50))
            t_end = min(T, t_cur + n)
            raw[t_cur:t_end] = (vx, vy, wz)
            t_cur = t_end
        return apply_command_ramp(raw, max_dv_dt=ramp, max_dw_dt=3.5) if ramp is not None else raw

    # R2-T1: fast ramp 2.2 m/s^2 fwd 0.8 <-> bwd -0.4 reversals + sharp stops
    schedules.append((
        "r2_t1_fast_ramp2p2_fb",
        _build([
            (1.0, 0.0, 0.0, 0.0), (4.0, 0.8, 0.0, 0.0), (4.0, -0.4, 0.0, 0.0), (4.0, 0.7, 0.0, 0.0),
            (4.0, -0.4, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), (4.0, 0.8, 0.0, 0.0), (4.0, -0.4, 0.0, 0.0),
            (3.5, 0.5, 0.0, 0.4), (4.0, -0.4, 0.0, 0.0), (4.0, 0.6, 0.0, -0.4), (3.5, -0.4, 0.0, 0.0),
        ], ramp=2.2),
    ))
    # R2-T2: fast ramp 2.5 m/s^2 omni60-style high-dynamic switching
    schedules.append((
        "r2_t2_fast_ramp2p5_omni",
        _build([
            (1.0, 0.0, 0.0, 0.0), (3.5, 0.5, 0.0, 0.0), (3.5, 0.8, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0),
            (3.5, 0.0, 0.35, 0.0), (3.5, 0.0, -0.35, 0.0), (3.5, 0.0, 0.0, 0.6), (3.5, 0.0, 0.0, -0.6),
            (4.0, 0.6, 0.0, 0.4), (4.0, -0.4, 0.0, 0.0), (4.0, 0.8, 0.0, 0.0), (4.5, -0.4, 0.0, 0.0),
        ], ramp=2.5),
    ))
    # R2-T3: INSTANT step fwd/bwd & start-stop reversals (zero ramp)
    schedules.append((
        "r2_t3_instant_step_fb",
        _build([
            (1.0, 0.0, 0.0, 0.0), (3.5, 0.6, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0),
            (3.5, -0.4, 0.0, 0.0), (3.5, 0.6, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0), (3.5, 0.8, 0.0, 0.0),
            (3.5, -0.4, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), (4.0, 0.5, 0.0, 0.4), (4.5, -0.4, 0.0, 0.0),
            (4.5, 0.6, 0.0, 0.0),
        ], ramp=None),
    ))
    # R2-T4: INSTANT step omni switching (lat + yaw + bwd stress)
    schedules.append((
        "r2_t4_instant_step_omni",
        _build([
            (1.0, 0.0, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0), (3.5, 0.0, 0.35, 0.0), (3.5, 0.0, -0.35, 0.0),
            (3.5, 0.0, 0.0, 0.6), (3.5, 0.0, 0.0, -0.6), (4.0, 0.5, 0.0, -0.4), (4.0, -0.4, 0.0, 0.0),
            (3.5, 0.8, 0.0, 0.0), (4.0, -0.4, 0.0, 0.0), (4.0, 0.0, 0.35, 0.0), (4.0, -0.4, 0.0, 0.0),
        ], ramp=None),
    ))
    # R2-T5: repeated bwd endurance + instant start-stop + sharp fwd/bwd
    schedules.append((
        "r2_t5_bwd_stress_step",
        _build([
            (1.0, 0.0, 0.0, 0.0), (6.0, -0.4, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0),
            (1.5, 0.0, 0.0, 0.0), (3.5, -0.4, 0.0, 0.0), (3.5, 0.6, 0.0, 0.0), (4.0, -0.4, 0.0, 0.0),
            (3.5, 0.0, -0.35, 0.0), (3.5, 0.0, 0.35, 0.0), (3.5, 0.0, 0.0, -0.6), (3.5, 0.0, 0.0, 0.6),
            (3.5, -0.4, 0.0, 0.0),
        ], ramp=None),
    ))
    return schedules


def build_nominal_anchor_1p5min_schedules() -> list[tuple[str, np.ndarray]]:
    """3 trajectories x 30 s (1.5 min total) omnidirectional nominal anchor for Ext A."""
    r1 = build_round1_command_schedules()
    return [
        ("ood_nom_t1", r1[0][1][:1500].copy()),
        ("ood_nom_t2", r1[2][1][:1500].copy()),
        ("ood_nom_t3", r1[3][1][:1500].copy()),
    ]


def build_front_coll_4min_schedules() -> list[tuple[str, np.ndarray]]:
    """6 trajectories x 40 s (4.0 min total) for Ext B `front_pendulum_coll_2p5kg`."""
    r1 = build_round1_command_schedules()
    return [(f"front_t{i+1}", c[:2000].copy()) for i, (_, c) in enumerate(r1)]


def _collect_single_traj_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    ckpt_path, cfg_dict, condition, traj_name, cmds, ou_sigma, ou_clip, seed = args
    torch.set_num_threads(1)
    pol = load_lightweight_policy(Path(ckpt_path), device="cpu")
    cfg = RealStyleSimCfg(**cfg_dict)
    model = build_step3_mjmodel(condition, cfg=cfg)
    stepper = RealStyleQ1Stepper(model, cfg, seed=seed)

    T50 = int(cmds.shape[0])
    T200 = T50 * 4 + 1
    rng = np.random.default_rng(seed + 10007)
    ou_noise = _make_bandlimited_ou_noise(T50, 12, ou_sigma, ou_clip, rng)

    L_s = int(pol.slow_enc.history_length)
    L_f = int(pol.fast_enc.history_length)
    H_a = int(pol.history_length)
    ctx_int = 24
    all_idx = torch.arange(1, dtype=torch.long)

    f0 = stepper.reset()
    smoother = CausalContextSmoother(
        1, pol.slow_enc.output_dim,
        enabled=pol.slow_enc.cfg.context_smoothing_enabled,
        beta=pol.slow_enc.cfg.context_smoothing_beta,
        num_anchors=pol.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    obs_hist = np.zeros((1, H_a, 72), dtype=np.float32)
    enc_hist = np.zeros((1, L_s, 97), dtype=np.float32)
    enc_mask = np.zeros((1, L_s), dtype=bool)
    z_slow = torch.zeros((1, pol.slow_enc.output_dim), dtype=torch.float32)

    t_200 = np.arange(T200, dtype=np.float64) * 0.005
    q_200 = np.zeros((T200, 22), dtype=np.float64)
    dq_200 = np.zeros((T200, 22), dtype=np.float64)
    w_b_200 = np.zeros((T200, 3), dtype=np.float64)
    a_b_200 = np.zeros((T200, 3), dtype=np.float64)
    quat_200 = np.zeros((T200, 4), dtype=np.float64)
    reset_200 = np.zeros(T200, dtype=bool)
    reset_200[0] = True
    q_200[0], dq_200[0], w_b_200[0], a_b_200[0], quat_200[0] = (
        f0["q"], f0["dq"], f0["w_b"], f0["a_b"], f0["quat"]
    )

    actor72 = np.zeros((T50, 72), dtype=np.float32)
    enc97 = np.zeros((T50, 97), dtype=np.float32)
    action = np.zeros((T50, 22), dtype=np.float32)
    prev_action = np.zeros((T50, 22), dtype=np.float32)
    q_50 = np.zeros((T50, 22), dtype=np.float64)
    dq_50 = np.zeros((T50, 22), dtype=np.float64)
    w_b_50 = np.zeros((T50, 3), dtype=np.float64)
    quat_50 = np.zeros((T50, 4), dtype=np.float64)
    starts = np.zeros(T50, dtype=np.int64)
    terminated = np.zeros(T50, dtype=bool)
    truncated = np.zeros(T50, dtype=bool)
    stale_obs = np.zeros(T50, dtype=bool)
    obs_delay_ms = np.zeros(T50, dtype=np.float32)

    cur_start = 0
    n_falls = 0
    need_reset_next = False

    for t in range(T50):
        if need_reset_next:
            f_r = stepper.reset()
            smoother.reset(all_idx)
            cur_start = t
            i_r = t * 4
            reset_200[i_r] = True
            q_200[i_r], dq_200[i_r], w_b_200[i_r], a_b_200[i_r], quat_200[i_r] = (
                f_r["q"], f_r["dq"], f_r["w_b"], f_r["a_b"], f_r["quat"]
            )
            need_reset_next = False

        is_ep_start = (t == cur_start)
        o72, e97, sf, is_stale = stepper.get_onboard_obs(allow_stale=(not is_ep_start))
        actor72[t] = o72
        enc97[t] = e97
        prev_action[t] = o72[50:72]
        q_50[t] = sf["q"]
        dq_50[t] = sf["dq"]
        w_b_50[t] = sf["w_b"]
        quat_50[t] = sf["quat"]
        starts[t] = cur_start
        stale_obs[t] = is_stale
        obs_delay_ms[t] = 25.0 if is_stale else 5.0

        if is_ep_start:
            obs_hist[0, :] = o72[None, :]
            enc_hist[0, :] = e97[None, :]
            enc_mask[0, :] = False
            enc_mask[0, -1] = True
        else:
            obs_hist[0, :-1] = obs_hist[0, 1:]
            obs_hist[0, -1] = o72
            enc_hist[0, :-1] = enc_hist[0, 1:]
            enc_hist[0, -1] = e97
            enc_mask[0, :-1] = enc_mask[0, 1:]
            enc_mask[0, -1] = True

        et = torch.from_numpy(enc_hist)
        mt = torch.from_numpy(enc_mask)
        with torch.no_grad():
            if is_ep_start or ((t - cur_start) % ctx_int == 0):
                z_raw = pol.slow_enc(et, mt).float()
                z_slow = smoother.push_and_compute(all_idx, z_raw)
            z_fast = pol.fast_enc(et[:, -L_f:], mt[:, -L_f:]).float()
            obs_d = {
                "history": torch.from_numpy(obs_hist),
                "command": torch.from_numpy(cmds[t]).unsqueeze(0),
                "context": torch.cat([z_slow, z_fast], dim=-1),
            }
            a_det = pol.actor(obs_d)[0].float().numpy().astype(np.float64)

        a_exec = a_det.copy()
        a_exec[:12] += ou_noise[t]
        a_exec = np.clip(a_exec, -pol.action_bound, pol.action_bound)
        action[t] = a_exec.astype(np.float32)

        so = stepper.step_50hz(a_exec, action_scale=pol.action_scale, action_bound=pol.action_bound)
        i0 = t * 4 + 1
        q_200[i0 : i0 + 4] = so["sub_q"]
        dq_200[i0 : i0 + 4] = so["sub_dq"]
        w_b_200[i0 : i0 + 4] = so["sub_w_b"]
        a_b_200[i0 : i0 + 4] = so["sub_a_b"]
        quat_200[i0 : i0 + 4] = so["sub_quat"]

        if so["terminated"]:
            terminated[t] = True
            n_falls += 1
            need_reset_next = True

    truncated[-1] = True
    return {
        "traj_name": traj_name,
        "n_falls": n_falls,
        "t_200": t_200,
        "q_200": q_200,
        "dq_200": dq_200,
        "w_b_200": w_b_200,
        "a_b_200": a_b_200,
        "quat_200": quat_200,
        "reset_200": reset_200,
        "actor72": actor72,
        "enc97": enc97,
        "action": action,
        "prev_action": prev_action,
        "command": cmds.astype(np.float32),
        "q_50": q_50,
        "dq_50": dq_50,
        "w_b_50": w_b_50,
        "quat_50": quat_50,
        "starts": starts,
        "terminated": terminated,
        "truncated": truncated,
        "stale_obs": stale_obs,
        "obs_delay_ms": obs_delay_ms,
    }


def collect_step3_quasi_real_pool(
    ckpt_path: Path,
    condition: str,
    schedules: list[tuple[str, np.ndarray]],
    out_pt_path: Path,
    *,
    vel_method: str,
    sim_cfg: RealStyleSimCfg = RealStyleSimCfg(enabled=True),
    ou_sigma: float = 0.06,
    ou_clip: float = 0.12,
    mirror_augment: bool = True,
    base_seed: int = 31001,
    n_workers: int = 8,
    est_device: str = "cuda:0",
) -> dict[str, Any]:
    """Collect quasi-real 200 Hz pool with ZERO target-load GT leakage -> locked vel -> clean -> 2x mirror -> audit."""
    t0 = time.time()
    cfg_d = {k: v for k, v in sim_cfg.to_dict().items() if k in RealStyleSimCfg.__dataclass_fields__}
    worker_args = [
        (str(ckpt_path), cfg_d, condition, name, cmds, float(ou_sigma), float(ou_clip), base_seed + i * 137)
        for i, (name, cmds) in enumerate(schedules)
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(n_workers, len(worker_args))) as pool:
        recs = list(pool.map(_collect_single_traj_worker, worker_args))

    B = len(recs)
    T50 = int(recs[0]["actor72"].shape[0])
    assert all(int(r["actor72"].shape[0]) == T50 for r in recs)

    t_200 = np.stack([r["t_200"] for r in recs], axis=0)
    q_200 = np.stack([r["q_200"] for r in recs], axis=0)
    dq_200 = np.stack([r["dq_200"] for r in recs], axis=0)
    w_b_200 = np.stack([r["w_b_200"] for r in recs], axis=0)
    a_b_200 = np.stack([r["a_b_200"] for r in recs], axis=0)
    quat_200 = np.stack([r["quat_200"] for r in recs], axis=0)
    reset_200 = np.stack([r["reset_200"] for r in recs], axis=0)

    q_50 = np.stack([r["q_50"] for r in recs], axis=0)
    dq_50 = np.stack([r["dq_50"] for r in recs], axis=0)
    w_b_50 = np.stack([r["w_b_50"] for r in recs], axis=0)
    quat_50 = np.stack([r["quat_50"] for r in recs], axis=0)
    starts_np = np.stack([r["starts"] for r in recs], axis=0)
    reset_50 = np.zeros((B, T50), dtype=bool)
    reset_50[:, 0] = True
    reset_50[:, 1:] = starts_np[:, 1:] != starts_np[:, :-1]
    ci_50 = np.arange(T50, dtype=np.int64) * 4

    dev = est_device if (str(est_device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    if vel_method in COMP_CONFIGS:
        comp_out = run_e1_rts_comp_200hz(
            t_200=t_200, q_200=q_200, dq_200=dq_200, w_b_200=w_b_200,
            a_b_200=a_b_200, quat_200=quat_200, reset_200=reset_200,
            cfg=COMP_CONFIGS[vel_method], include_e1=False, device=dev, dtype=torch.float64,
        )
        s_out = build_state57_from_comp_torch(
            comp_out, q_50=q_50, dq_50=dq_50, w_b_50=w_b_50, quat_50=quat_50,
            reset_50=reset_50, sample_idx_50=ci_50, device="cpu",
        )
        v_b_rts = s_out["v_b_rts_50"]
        v_b_comp = s_out["v_b_comp_50"]
    else:
        rts_out = run_e1_rts_200hz_torch(
            t_200=t_200, q_200=q_200, dq_200=dq_200, w_b_200=w_b_200,
            a_b_200=a_b_200, quat_200=quat_200, reset_200=reset_200,
            cfg=RTS_ADAPT_S15_CFG, device=dev, dtype=torch.float64,
        )
        s_out = build_state57_from_rts_torch(
            rts_out, q_50=q_50, dq_50=dq_50, w_b_50=w_b_50, quat_50=quat_50,
            reset_50=reset_50, sample_idx_50=ci_50, device="cpu",
        )
        v_b_rts = s_out["v_b_50"]
        v_b_comp = v_b_rts.clone()

    state_57 = s_out["state_57"].float()
    conf = s_out["conf_50"].float()
    est_reinit = s_out["reinit_50"].bool()

    actor72_np = np.stack([r["actor72"] for r in recs], axis=0)
    term_np = np.stack([r["terminated"] for r in recs], axis=0)
    trunc_np = np.stack([r["truncated"] for r in recs], axis=0)
    stale_np = np.stack([r["stale_obs"] for r in recs], axis=0)
    delay_np = np.stack([r["obs_delay_ms"] for r in recs], axis=0)

    valid_np = np.ones((B, T50), dtype=bool)
    fallen_total = 0
    for b in range(B):
        f_m = detect_fallen_or_prone_frames(
            actor72_np[b, :, 0:3],
            root_z=state_57[b, :, 2].numpy(),
            terminated=term_np[b],
            max_tilt_deg=42.0,
            pre_fall_margin=5,
        )
        fallen_total += int(f_m.sum())
        valid_np[b] = (~stale_np[b]) & (~f_m) & np.all(np.isfinite(state_57[b].numpy()), axis=-1)
        term_np[b] = term_np[b] | f_m

    pool_dict: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": PROVENANCE_REAL_EST,
        "vel_method": vel_method,
        "condition": condition,
        "ou_sigma": float(ou_sigma),
        "session_ids": [r["traj_name"] for r in recs],
        "session_lengths": [T50] * B,
        "state_57": state_57,
        "enc97": torch.from_numpy(np.stack([r["enc97"] for r in recs], axis=0)).float(),
        "actor72": torch.from_numpy(actor72_np).float(),
        "action": torch.from_numpy(np.stack([r["action"] for r in recs], axis=0)).float(),
        "prev_action": torch.from_numpy(np.stack([r["prev_action"] for r in recs], axis=0)).float(),
        "command": torch.from_numpy(np.stack([r["command"] for r in recs], axis=0)).float(),
        "starts": torch.from_numpy(starts_np).long(),
        "terminated": torch.from_numpy(term_np).bool(),
        "truncated": torch.from_numpy(trunc_np).bool(),
        "valid": torch.from_numpy(valid_np).bool(),
        "sample_valid": torch.from_numpy(valid_np).bool(),
        "conf": conf,
        "timestamp": torch.arange(T50, dtype=torch.float64)[None, :].expand(B, T50).clone() * 0.02,
        "est_reinit": est_reinit,
        "stale_obs": torch.from_numpy(stale_np).bool(),
        "obs_delay_ms": torch.from_numpy(delay_np).float(),
        "est_v_b_rts": v_b_rts.float(),
        "est_v_b_comp": v_b_comp.float(),
    }
    rts_cid, ep_id = ensure_pool_chunk_ids(pool_dict)
    pool_dict["rts_chunk_id"] = rts_cid
    pool_dict["episode_id"] = ep_id

    ident_audit = audit_pool_identifiability_loso(pool_dict, only_original_if_mirrored=True)
    final_dict = augment_pool_dict_with_mirror(pool_dict) if mirror_augment else pool_dict
    seam_audit = audit_pool_seams_and_contracts(final_dict, max_obs_age_ms=8.0)

    v_m = final_dict["valid"].bool()
    cmd_v = final_dict["command"][v_m]
    out_pt_path = Path(out_pt_path)
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(final_dict, out_pt_path)

    return {
        "out_pt_path": str(out_pt_path),
        "out_pt_sha256": sha256_short(out_pt_path),
        "condition": condition,
        "sim_cfg_name": sim_cfg.name,
        "vel_method": vel_method,
        "ou_sigma": float(ou_sigma),
        "mirror_augmented": bool(mirror_augment),
        "n_trajs_raw": B,
        "n_trajs_final": int(final_dict["state_57"].shape[0]),
        "collection_total_falls": int(sum(r["n_falls"] for r in recs)),
        "stale_frames_filtered_raw": int(stale_np.sum()),
        "fallen_frames_filtered_raw": fallen_total,
        "zero_cmd_frac_pct": round(100.0 * float((cmd_v.norm(dim=-1) < 0.05).float().mean().item()), 2),
        "cmd_vy_mean": round(float(cmd_v[:, 1].mean().item()), 6),
        "cmd_wz_mean": round(float(cmd_v[:, 2].mean().item()), 6),
        "seam_and_contract_audit": seam_audit,
        "identifiability_loso_audit": ident_audit,
        "wall_s": round(time.time() - t0, 2),
    }


def merge_pool_dicts_disjoint(pool_paths: list[Path], out_pt_path: Path) -> dict[str, Any]:
    """Merge multiple PRE-step `.pt` pools along dim=0 (zero-padding T if needed) with strictly disjoint IDs."""
    dicts = [torch.load(p, map_location="cpu", weights_only=False) for p in pool_paths]
    max_T = max(int(d["state_57"].shape[1]) for d in dicts)
    tensor_keys = [
        "state_57", "enc97", "actor72", "action", "prev_action", "command",
        "starts", "terminated", "truncated", "valid", "sample_valid", "conf",
        "timestamp", "est_reinit", "stale_obs", "obs_delay_ms",
        "est_v_b_rts", "est_v_b_comp", "rts_chunk_id", "episode_id",
    ]
    out: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": dicts[0].get("provenance", PROVENANCE_REAL_EST),
        "vel_method": dicts[0].get("vel_method", "unknown"),
        "session_ids": [],
        "session_lengths": [],
        "merged_from": [str(p) for p in pool_paths],
    }
    cid_off = 0
    ep_off = 0
    padded_chunks: dict[str, list[torch.Tensor]] = {k: [] for k in tensor_keys}

    for d in dicts:
        B, T = d["state_57"].shape[:2]
        rcid, eid = ensure_pool_chunk_ids(d)
        rcid_s = torch.where(rcid > 0, rcid + cid_off, rcid)
        eid_s = torch.where(eid > 0, eid + ep_off, eid)
        cid_off = int(rcid_s.max().item())
        ep_off = int(eid_s.max().item())
        d_local = dict(d)
        d_local["rts_chunk_id"] = rcid_s
        d_local["episode_id"] = eid_s

        out["session_ids"].extend(d.get("session_ids", [f"traj_{i}" for i in range(B)]))
        out["session_lengths"].extend(d.get("session_lengths", [T] * B))

        for k in tensor_keys:
            if k not in d_local or not torch.is_tensor(d_local[k]):
                continue
            v = d_local[k]
            if T < max_T:
                pad_shape = (B, max_T - T, *v.shape[2:])
                fill = True if k in ("terminated", "truncated") else (False if v.dtype == torch.bool else 0)
                v = torch.cat([v, torch.full(pad_shape, fill, dtype=v.dtype)], dim=1)
            padded_chunks[k].append(v)

    for k, lst in padded_chunks.items():
        if len(lst) == len(dicts):
            out[k] = torch.cat(lst, dim=0)

    seam_audit = audit_pool_seams_and_contracts(out, max_obs_age_ms=8.0)
    out_pt_path = Path(out_pt_path)
    out_pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_pt_path)
    return {
        "out_pt_path": str(out_pt_path),
        "out_pt_sha256": sha256_short(out_pt_path),
        "n_trajs_merged": int(out["state_57"].shape[0]),
        "seam_and_contract_audit": seam_audit,
    }
