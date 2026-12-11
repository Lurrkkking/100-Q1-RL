#!/usr/bin/env python3
"""Step 2 Task 4: Comprehensive E_group_10500 vs D_group_10500 Benchmark & Real-Domain Alignment Audit.

Covers every quantitative requirement in Task 4:
  4.1 Gait quality & individual asymmetry robustness (GPU Ideal + CPU Real-Style 20 paired seeds):
      - Foot width (<12cm %, <d0 %, mean m), fwd05 / fwd08 / bwd04 yaw drift (deg/s), lat_asym (%).
  4.2 Real-Style 200 Hz long-horizon stability margin (20 paired seeds) + 1.25x Over-Envelope Stress:
      - Unloaded (steady30_fwd05, steady30_fwd08, steady30_bwd04, rep30_ss_bwd, long120_mixed).
      - All Old-6 (omni60) -> RS Old-6 60s & RS Old-3 60s fall rate + vx_rmse, plus Ideal Old-6 cross-check.
      - 1.25x Over-Envelope Stress Test (delay=10ms, tau_lag=12ms, floor_fric=0.85, torso_payload, omni60, 20 seeds).
  4.3 Domain-shock elimination & real `.q1bin` alignment audit:
      - Native WM0 open-loop H1/H8/H24 on IdealO6, D-RSO6, E-RSO6, REAL4 (real_holdout4), REAL10 (real_challenge10).
      - WM step-0 `loss_state` & `grad_norm_pred` domain-shock test (85% RS Old-6 GT+RTS + 15% Scale B Mir2x).
      - Real-to-Sim kNN median distance ratio (`nn_ratio_p50`, `inside_p95_frac`) in `z_slow` & `z_fast`
        on `real_train22`, `real_holdout4`, `real_challenge10` against each model's own sim training pool.

Saves:
  - `/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/audit/task4_e_vs_d_full_audit.json`
  - `/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/tables/step2_e_vs_d_summary.csv`
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.collector import (
    OLD_DR_PRESETS,
    ShiftSpec,
    build_shift_eval_env,
)
from q1_supermimic.continual.diagnostics import eval_wm_horizons
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.realstyle_sim import (
    IDEAL_SIM_CFG,
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
)
from q1_supermimic.continual.trainer import ContinualWMCfg
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

from audit_5_6_identifiability_coverage import (
    extract_slow_fast_latents,
    knn_overlap_distance,
    load_pt_trajs,
    load_real_splits,
)
from run_final_mechanism_validation import (
    DGROUP_10500_CKPT,
    DG_SIM_GT_TRAIN,
    DG_SIM_GT_VAL,
    DG_SIM_RTS_TRAIN,
    _eval_old6,
    _load_real_pools,
    train_continual_wm_3pool_optional_jvp,
)
from run_ppo_wm_predeploy_acceptance import (
    OLD6_CONDITIONS,
    _compute_sym_pairs,
    build_acceptance_mjmodel,
    load_lightweight_policy,
    paired_episode_seed,
    run_batched_episodes,
)

EGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
STEP1_DS = Path("/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix/datasets")
STEP2_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain")
STEP2_DS = STEP2_ROOT / "datasets"
AUDIT_DIR = STEP2_ROOT / "audit"
TABLE_DIR = STEP2_ROOT / "tables"

HARD_OLD3 = ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")
EVAL_SEEDS_20: tuple[int, ...] = tuple(9001 + 100 * i for i in range(20))

STRESS_125X_CFG = RealStyleSimCfg(
    name="realstyle_1p25x_stress",
    enabled=True,
    action_delay_substeps=2,      # 10 ms delay (2x nominal RealStyle)
    torque_lag_tau_s=0.012,       # 12 ms actuator torque lag (1.5x nominal RealStyle)
    approx_floor_friction=0.85,   # High friction 0.85
)


def _build_stress_125x_model() -> mujoco.MjModel:
    m = build_acceptance_mjmodel("old6_torso_payload", cfg=STRESS_125X_CFG, include_visuals=False)
    # Explicitly enforce high floor/foot friction = 0.85 (override old6_torso_payload's default 0.80)
    g_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    if g_gid >= 0:
        m.geom_friction[g_gid, 0] = 0.85
    lfoot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) in (lfoot_bid, rfoot_bid):
            m.geom_friction[gid, 0] = 0.85
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


def _run_steady30_gait_cpu(
    policy,
    model: mujoco.MjModel,
    cfg: RealStyleSimCfg,
    vx_cmd: float,
    regime_name: str,
    eval_seeds: list[int],
) -> list[dict[str, Any]]:
    """Run 30 s steady-velocity CPU Real-Style rollout recording foot_width (<12cm, mean) & yaw drift."""
    eval_steps = 1500
    cmds = np.zeros((eval_steps, 3), dtype=np.float32)
    cmds[:, 0] = float(vx_cmd)
    B = len(eval_seeds)
    seed_off = 2003 if vx_cmd == 0.50 else (2053 if vx_cmd == 0.80 else 2137)
    steppers = [RealStyleQ1Stepper(model, cfg=cfg, seed=int(s) + seed_off) for s in eval_seeds]
    for st in steppers:
        st.reset()

    h_len = policy.history_length
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
    bound = policy.action_bound
    act_scale = policy.action_scale

    obs0 = [st.get_onboard_obs(allow_stale=False) for st in steppers]
    hist_np = np.stack([np.repeat(o[0][None, :], h_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    enc_np = np.stack([np.repeat(o[1][None, :], enc_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    mask_np = np.zeros((B, enc_len), dtype=bool)
    mask_np[:, -1] = True

    smoother = CausalContextSmoother(
        B, policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((B, policy.slow_enc.output_dim), dtype=torch.float32)
    all_idx = torch.arange(B, dtype=torch.long)

    vx_buf = np.zeros((B, eval_steps), dtype=np.float32)
    wz_buf = np.zeros((B, eval_steps), dtype=np.float32)
    fw_buf = np.zeros((B, eval_steps), dtype=np.float32)
    alive = [True] * B
    fell = [False] * B
    steps_done = [0] * B

    with torch.inference_mode():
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
            et = torch.from_numpy(enc_np)
            mt = torch.from_numpy(mask_np)
            if t == 0 or (t % ctx_int == 0):
                z_raw = policy.slow_enc(et, mt).float()
                z_slow = smoother.push_and_compute(all_idx, z_raw)
            z_fast = policy.fast_enc(et[:, -fast_len:], mt[:, -fast_len:]).float()
            obs_d: dict[str, torch.Tensor] = {
                "history": torch.from_numpy(hist_np),
                "command": torch.from_numpy(np.broadcast_to(cmds[t], (B, 3)).copy()),
            }
            if policy.actor_uses_ctx:
                obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
            acts = np.clip(policy.actor(obs_d).float().numpy(), -bound, bound)

            for i in range(B):
                if not alive[i]:
                    continue
                out = steppers[i].step_50hz(acts[i].astype(np.float64), action_scale=act_scale, action_bound=bound)
                st = steppers[i]
                R = _quat_to_rotmat(st.data.qpos[3:7])
                v_b = R.T @ st.data.qvel[0:3]
                w_b = st.data.qvel[3:6]
                lf = st.data.xpos[st.lfoot_id]
                rf = st.data.xpos[st.rfoot_id]
                df_b = R.T @ (lf - rf)
                vx_buf[i, t] = float(v_b[0])
                wz_buf[i, t] = float(w_b[2])
                fw_buf[i, t] = abs(float(df_b[1]))
                steps_done[i] = t + 1
                if bool(out["terminated"]):
                    fell[i] = True
                    alive[i] = False

    rows = []
    for i in range(B):
        n = max(steps_done[i], 1)
        s0 = 50 if n > 60 else 0
        fws = fw_buf[i, :n].astype(np.float64)
        wzs = wz_buf[i, s0:n].astype(np.float64)
        vxs = vx_buf[i, :n].astype(np.float64)
        yaw_deg_s = float(math.degrees(np.mean(wzs)))
        rows.append({
            "regime": regime_name,
            "eval_seed": eval_seeds[i],
            "fell": bool(fell[i]),
            "surv_s": round(n * 0.02, 2),
            "vx_rmse": round(float(np.sqrt(np.mean((vxs - vx_cmd) ** 2))), 5),
            "yaw_deg_s": round(yaw_deg_s, 4),
            "abs_yaw_deg_s": round(abs(yaw_deg_s), 4),
            "foot_width_mean_m": round(float(np.mean(fws)), 5),
            "foot_width_p05_m": round(float(np.percentile(fws, 5)), 5),
            "foot_width_below_12cm_pct": round(100.0 * float(np.mean(fws < 0.12)), 4),
            "foot_width_below_d0_pct": round(100.0 * float(np.mean(fws < 0.181113)), 3),
        })
    return rows


def _cpu_eval_worker(args: tuple[str, str, list[int]]) -> dict[str, Any]:
    """Run one chunk of CPU Real-Style + Stress-1.25x + Ideal evaluations for one model."""
    model_name, ckpt_path_str, seeds_chunk = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    policy = load_lightweight_policy(Path(ckpt_path_str), device="cpu")
    rs_cfg = RealStyleSimCfg(enabled=True)
    id_cfg = IDEAL_SIM_CFG

    rs_models: dict[str, mujoco.MjModel] = {
        "unloaded": build_acceptance_mjmodel("unloaded", cfg=rs_cfg, include_visuals=False),
        **{c: build_acceptance_mjmodel(c, cfg=rs_cfg, include_visuals=False) for c in OLD6_CONDITIONS},
    }
    stress_model = _build_stress_125x_model()

    # 1. Standard Real-Style tasks (unloaded + Old-6 + omni6 symmetry)
    tasks = [
        ("unloaded", "steady30", "steady30_fwd05"),
        ("unloaded", "steady30", "steady30_bwd04"),
        ("unloaded", "rep30_ss", "rep30_ss_bwd"),
        ("unloaded", "long120", "long120_mixed"),
        ("unloaded", "omni6", "lat_l"),
        ("unloaded", "omni6", "lat_r"),
        ("unloaded", "omni6", "yaw_p"),
        ("unloaded", "omni6", "yaw_m"),
    ] + [(c, "omni60", "omni60_switch") for c in OLD6_CONDITIONS]

    episodes = []
    for cond, suite, reg in tasks:
        eps, _ = run_batched_episodes(policy, rs_models[cond], rs_cfg, cond, suite, reg, seeds_chunk)
        for e in eps:
            e["sim_mode"] = "realstyle"
            episodes.append(e)

    # 2. 1.25x Over-Envelope Stress Test (10ms delay + 12ms lag + 0.85 fric + torso_payload 60s switch)
    st_eps, _ = run_batched_episodes(policy, stress_model, STRESS_125X_CFG, "old6_torso_payload", "omni60", "omni60_switch", seeds_chunk)
    for e in st_eps:
        e["sim_mode"] = "stress_125x"
        e["condition"] = "stress_125x_torso"
        episodes.append(e)

    # 3. Dedicated CPU Real-Style gait audit (fwd05, fwd08, bwd04 with exact <12cm foot width & yaw drift)
    gait_rows = []
    for vx_c, rname in ((0.50, "rs_steady30_fwd05"), (0.80, "rs_steady30_fwd08"), (-0.40, "rs_steady30_bwd04")):
        gait_rows.extend(_run_steady30_gait_cpu(policy, rs_models["unloaded"], rs_cfg, vx_c, rname, seeds_chunk))

    # 4. CPU Ideal Old-6 cross-check (only on first seed chunk)
    ideal_eps = []
    if seeds_chunk[0] == EVAL_SEEDS_20[0]:
        for c in OLD6_CONDITIONS:
            im = build_acceptance_mjmodel(c, cfg=id_cfg, include_visuals=False)
            ie, _ = run_batched_episodes(policy, im, id_cfg, c, "omni60", "omni60_switch", [EVAL_SEEDS_20[0]])
            for e in ie:
                e["sim_mode"] = "ideal"
                ideal_eps.append(e)

    return {
        "model_name": model_name,
        "episodes": episodes,
        "gait_rows": gait_rows,
        "ideal_episodes": ideal_eps,
    }


def _summarize_cpu_model(all_eps: list[dict[str, Any]], gait_rows: list[dict[str, Any]], ideal_eps: list[dict[str, Any]]) -> dict[str, Any]:
    def _stat(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {}
        return {
            "n_eps": len(sub),
            "fall_pct": round(100.0 * float(np.mean([e["fell"] for e in sub])), 2),
            "surv_s_mean": round(float(np.mean([e["surv_s"] for e in sub])), 2),
            "vx_rmse_alive": round(float(np.mean([e["vx_rmse_alive"] for e in sub])), 5),
            "vx_rmse_pen": round(float(np.mean([e["vx_rmse_pen"] for e in sub])), 5),
            "p99_pitch_deg": round(float(np.mean([e["p99_abs_pitch_deg"] for e in sub])), 2),
            "foot_width_mean_m": round(float(np.mean([e["foot_width_mean_m"] for e in sub])), 5),
        }

    rs_eps = [e for e in all_eps if e["sim_mode"] == "realstyle"]
    st_eps = [e for e in all_eps if e["sim_mode"] == "stress_125x"]

    lat_pairs = _compute_sym_pairs(rs_eps, "unloaded", "omni6", "lat_l", "lat_r")
    yaw_pairs = _compute_sym_pairs(rs_eps, "unloaded", "omni6", "yaw_p", "yaw_m")

    gait_by_reg = {}
    for rn in ("rs_steady30_fwd05", "rs_steady30_fwd08", "rs_steady30_bwd04"):
        sub = [r for r in gait_rows if r["regime"] == rn]
        gait_by_reg[rn] = {
            "fall_pct": round(100.0 * float(np.mean([r["fell"] for r in sub])), 2),
            "vx_rmse": round(float(np.mean([r["vx_rmse"] for r in sub])), 5),
            "yaw_signed_deg_s": round(float(np.mean([r["yaw_deg_s"] for r in sub])), 4),
            "abs_yaw_deg_s": round(float(np.mean([r["abs_yaw_deg_s"] for r in sub])), 4),
            "foot_width_mean_m": round(float(np.mean([r["foot_width_mean_m"] for r in sub])), 5),
            "foot_width_p05_m": round(float(np.mean([r["foot_width_p05_m"] for r in sub])), 5),
            "foot_width_below_12cm_pct": round(float(np.mean([r["foot_width_below_12cm_pct"] for r in sub])), 4),
            "foot_width_below_d0_pct": round(float(np.mean([r["foot_width_below_d0_pct"] for r in sub])), 3),
        }

    return {
        "rs_old6_60s": _stat([e for e in rs_eps if e["condition"] in OLD6_CONDITIONS]),
        "rs_old3_60s": _stat([e for e in rs_eps if e["condition"] in HARD_OLD3]),
        "rs_old6_per_preset": {c: _stat([e for e in rs_eps if e["condition"] == c]) for c in OLD6_CONDITIONS},
        "rs_unl_steady30_fwd05": _stat([e for e in rs_eps if e["condition"] == "unloaded" and e["regime"] == "steady30_fwd05"]),
        "rs_unl_steady30_bwd04": _stat([e for e in rs_eps if e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04"]),
        "rs_unl_rep30_bwd": _stat([e for e in rs_eps if e["condition"] == "unloaded" and e["regime"] == "rep30_ss_bwd"]),
        "rs_unl_long120_mixed": _stat([e for e in rs_eps if e["condition"] == "unloaded" and e["regime"] == "long120_mixed"]),
        "rs_stress_125x_60s": _stat(st_eps),
        "rs_symmetry": {
            "lat_asym_pct_mean": round(float(np.mean(lat_pairs)), 3),
            "lat_asym_pct_std_eval": round(float(np.std(lat_pairs, ddof=1)), 3) if len(lat_pairs) > 1 else 0.0,
            "yaw_asym_pct_mean": round(float(np.mean(yaw_pairs)), 3),
        },
        "rs_gait_steady30": gait_by_reg,
        "ideal_cpu_old6_60s": _stat(ideal_eps),
        "ideal_cpu_old3_60s": _stat([e for e in ideal_eps if e["condition"] in HARD_OLD3]),
    }


def run_gpu_wm0_domain_shock_and_real_audit(device: str = "cuda:0") -> dict[str, Any]:
    print("=== Running GPU Gait/Old-6, WM0 Open-Loop, Step-0 Shock, and Real kNN Alignment Audit ===", flush=True)
    models = {
        "D_group_10500": DGROUP_10500_CKPT,
        "E_group_10500": EGROUP_10500_CKPT,
    }

    # 1. GPU Ideal Gait Symmetry & GPU Ideal Old-6
    gpu_gait = {}
    gpu_old6 = {}
    b_ref = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    env_cache: dict[str, Any] = {
        p: build_shift_eval_env(b_ref.env_cfg, ShiftSpec(p, p), device=device)
        for p in OLD_DR_PRESETS
    }
    del b_ref
    for mname, ckpt in models.items():
        gpu_gait[mname] = evaluate_gait_and_symmetry(ckpt, device=device)
        b = load_checkpoint_bundle(ckpt, device=device)
        gpu_old6[mname] = _eval_old6(b, env_cache, device)
    for item in env_cache.values():
        item[0].close()

    def _fix_legacy_rso6_ang_vel(d_raw: dict[str, Any]) -> dict[str, Any]:
        """In-memory fix for Step 1 legacy RealStyle GT pools collected before `get_true_state57` world-frame fix."""
        d_out = dict(d_raw)
        s57 = d_raw["state_57"].clone().float()
        q = s57[..., 3:7]
        w, x, y, z = q.unbind(-1)
        R = torch.stack([
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1),
        ], dim=-2)
        # Legacy get_true_state57 stored R^T @ w_b; canonical GenCoord stores w_w = R @ w_b = R @ (R @ w_legacy)
        w_b_true = torch.einsum("...ij,...j->...i", R, s57[..., 32:35])
        s57[..., 32:35] = torch.einsum("...ij,...j->...i", R, w_b_true)
        d_out["state_57"] = s57
        return d_out

    # 2. Load validation pools: IdealO6, D-RSO6 (raw Step1 + w_w-fixed), E-RSO6 (GT & RTS), REAL4, REAL10
    p_ideal_val = build_pool_from_dict(
        torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    d_rso6_raw_dict = torch.load(STEP1_DS / "rs_old6_dgroup10500_sim_gt_val_24k_prestep.pt", map_location="cpu", weights_only=False)
    p_d_rso6_val = build_pool_from_dict(
        _fix_legacy_rso6_ang_vel(d_rso6_raw_dict),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    p_d_rso6_val_legacy_raw = build_pool_from_dict(
        d_rso6_raw_dict,
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    p_e_rso6_val = build_pool_from_dict(
        torch.load(STEP2_DS / "e_group_10500_realstyle_sim_gt_val_24k_prestep.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    p_e_rso6_rts_val = build_pool_from_dict(
        torch.load(STEP2_DS / "e_group_10500_realstyle_sim_rts_val_24k_prestep.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    _, p_real4, p_real10 = _load_real_pools(device=device)

    val_banks = {
        "ideal_old6_val": p_ideal_val,
        "d_rso6_val": p_d_rso6_val,
        "d_rso6_val_legacy_raw": p_d_rso6_val_legacy_raw,
        "e_rso6_val": p_e_rso6_val,
        "e_rso6_rts_val": p_e_rso6_rts_val,
        "real_holdout4": p_real4,
        "real_challenge10": p_real10,
    }

    wm0_open_loop: dict[str, Any] = {}
    for mname, ckpt in models.items():
        b = load_checkpoint_bundle(ckpt, device=device)
        tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=b.env_cfg.reward), device=device)
        rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
        wm0_open_loop[mname] = {}
        for bn, pool in val_banks.items():
            ev = eval_wm_horizons(b, rep, pool, horizons=(1, 8, 24), max_windows=512, seed=2026)
            wm0_open_loop[mname][bn] = ev
        tmp_env.close()
        print(
            f"  [WM0 {mname}] IdealO6 H24={wm0_open_loop[mname]['ideal_old6_val']['h24']['vxy']:.4f} | "
            f"D-RSO6 H24={wm0_open_loop[mname]['d_rso6_val']['h24']['vxy']:.4f} | "
            f"E-RSO6 H24={wm0_open_loop[mname]['e_rso6_val']['h24']['vxy']:.4f} | "
            f"REAL4 H1/8/24={wm0_open_loop[mname]['real_holdout4']['h1']['vxy']:.4f}/{wm0_open_loop[mname]['real_holdout4']['h8']['vxy']:.4f}/{wm0_open_loop[mname]['real_holdout4']['h24']['vxy']:.4f} | "
            f"REAL10 H1/8/24={wm0_open_loop[mname]['real_challenge10']['h1']['vxy']:.4f}/{wm0_open_loop[mname]['real_challenge10']['h8']['vxy']:.4f}/{wm0_open_loop[mname]['real_challenge10']['h24']['vxy']:.4f}",
            flush=True,
        )

    # 3. Direct WM Step-0 Domain-Shock Audit (same Step 1 85:15 = 42.5% RS GT + 42.5% RS RTS + 15% Scale B Mir2x)
    scale_b_mir = build_pool_from_dict(
        torch.load(STEP1_DS / "rear_pendulum_2p5kg_scale_b_train_sim_rts_mir2x.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    shock_specs = {
        "D_group_on_D_RS_Old6_legacy_raw": (
            DGROUP_10500_CKPT,
            STEP1_DS / "rs_old6_dgroup10500_sim_gt_train_72k_prestep.pt",
            STEP1_DS / "rs_old6_dgroup10500_sim_rts_train_72k_prestep.pt",
            STEP1_DS / "jvp_bank_realstyle_sim_gt.pt",
            False,
        ),
        "D_group_on_D_RS_Old6": (
            DGROUP_10500_CKPT,
            STEP1_DS / "rs_old6_dgroup10500_sim_gt_train_72k_prestep.pt",
            STEP1_DS / "rs_old6_dgroup10500_sim_rts_train_72k_prestep.pt",
            STEP1_DS / "jvp_bank_realstyle_sim_gt.pt",
            True,
        ),
        "E_group_on_E_RS_Old6": (
            EGROUP_10500_CKPT,
            STEP2_DS / "e_group_10500_realstyle_sim_gt_train_72k_prestep.pt",
            STEP2_DS / "e_group_10500_realstyle_sim_rts_train_72k_prestep.pt",
            STEP2_DS / "e_group_10500_jvp_bank_realstyle_sim_gt.pt",
            False,
        ),
        "D_group_on_Ideal_Old6_ref": (
            DGROUP_10500_CKPT,
            DG_SIM_GT_TRAIN,
            DG_SIM_RTS_TRAIN,
            Path("/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/datasets/jvp_bank_sim_gt.pt"),
            False,
        ),
    }
    step0_shock: dict[str, Any] = {}
    for sname, (ckpt, p_gt_f, p_rts_f, p_jvp_f, fix_legacy_w) in shock_specs.items():
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        b = load_checkpoint_bundle(ckpt, device=device)
        tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=b.env_cfg.reward), device=device)
        rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
        gt_d = torch.load(p_gt_f, map_location="cpu", weights_only=False)
        if fix_legacy_w:
            gt_d = _fix_legacy_rso6_ang_vel(gt_d)
        p_gt = build_pool_from_dict(gt_d, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
        p_rts = build_pool_from_dict(torch.load(p_rts_f, map_location="cpu", weights_only=False), label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device)
        jvp_bank = {
            k: (v.to(device) if torch.is_tensor(v) else v)
            for k, v in torch.load(p_jvp_f, map_location="cpu", weights_only=False).items()
        }
        wm_cfg = ContinualWMCfg(
            wm_steps=2,
            wm_batch=256,
            wm_lr=1e-4,
            wm_horizon=8,
            new_fraction=0.15,
            sim_rts_fraction=0.425,
            seed=42,
        )
        res_wm = train_continual_wm_3pool_optional_jvp(
            b, rep, payload["config"]["wm"], p_gt, p_rts, scale_b_mir, wm_cfg,
            jvp_bank=jvp_bank, lam_jvp=0.05, jvp_batch=32, jvp_eps=0.01,
        )
        h0 = res_wm["loss_hist"][0]
        g0 = res_wm["jvp_grad_telemetry"][0]
        step0_shock[sname] = {
            "step0_loss_state": h0["loss_state"],
            "step0_loss_fast": h0["loss_fast"],
            "step0_loss_total": h0["loss_total"],
            "step0_grad_norm_pred": g0["grad_norm_pred"],
            "step0_loss_jvp_raw": h0["loss_jvp_raw"],
        }
        tmp_env.close()
        del p_gt, p_rts, b, payload
        torch.cuda.empty_cache()
        print(f"  [Step-0 Shock] {sname:28s} | loss_state={h0['loss_state']:.5f} grad_norm={g0['grad_norm_pred']:.5f}", flush=True)

    # 4. Real-to-Sim kNN Median Distance Ratio in z_slow and z_fast spaces (exact Part-2 methodology)
    real_splits = load_real_splits()
    dg_rts_trajs = load_pt_trajs(DG_SIM_RTS_TRAIN, max_b=36)
    d_rs_rts_trajs = load_pt_trajs(STEP1_DS / "rs_old6_dgroup10500_sim_rts_train_72k_prestep.pt", max_b=36)
    e_rs_rts_trajs = load_pt_trajs(STEP2_DS / "e_group_10500_realstyle_sim_rts_train_72k_prestep.pt", max_b=36)

    knn_audit: dict[str, Any] = {}
    for mname, ckpt, ref_trajs_map in (
        ("D_group_10500", DGROUP_10500_CKPT, {"own_ideal_dg_rts": dg_rts_trajs, "d_realstyle_rts": d_rs_rts_trajs}),
        ("E_group_10500", EGROUP_10500_CKPT, {"own_e_realstyle_rts": e_rs_rts_trajs}),
    ):
        lat = {}
        for rname, rtrajs in ref_trajs_map.items():
            zs, zf = extract_slow_fast_latents(rtrajs, ckpt, max_samples=3500)
            lat[rname] = {"z_slow": zs, "z_fast": zf}
        for qname, qtrajs in (
            ("real_train22", real_splits["train"]),
            ("real_holdout4", real_splits["holdout_4"]),
            ("real_challenge10", real_splits["challenge_10"]),
        ):
            zs, zf = extract_slow_fast_latents(qtrajs, ckpt, max_samples=3500)
            lat[qname] = {"z_slow": zs, "z_fast": zf}
        knn_audit[mname] = {}
        for rname in ref_trajs_map:
            knn_audit[mname][rname] = {}
            for qname in ("real_train22", "real_holdout4", "real_challenge10"):
                knn_audit[mname][rname][qname] = {
                    "z_slow": knn_overlap_distance(lat[rname]["z_slow"], lat[qname]["z_slow"]),
                    "z_fast": knn_overlap_distance(lat[rname]["z_fast"], lat[qname]["z_fast"]),
                }
                zs_r = knn_audit[mname][rname][qname]["z_slow"]
                zf_r = knn_audit[mname][rname][qname]["z_fast"]
                print(
                    f"  [kNN {mname} | {rname:20s} <- {qname:16s}] "
                    f"z_slow ratio={zs_r['nn_ratio_p50']:5.2f}x (in_p95={zs_r['qry_inside_ref_p95_frac']*100:5.1f}%) | "
                    f"z_fast ratio={zf_r['nn_ratio_p50']:5.2f}x (in_p95={zf_r['qry_inside_ref_p95_frac']*100:5.1f}%)",
                    flush=True,
                )

    return {
        "gpu_gait_symmetry": {k: v["summary"] for k, v in gpu_gait.items()},
        "gpu_old6_retention": gpu_old6,
        "wm0_open_loop": wm0_open_loop,
        "wm_step0_domain_shock": step0_shock,
        "real_to_sim_knn_alignment": knn_audit,
    }


def main() -> None:
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    # Phase A: Parallel 20-seed CPU Real-Style + 1.25x Stress + Ideal eval across 14 workers (7 chunks x 2 models)
    phase_a_cache = AUDIT_DIR / "task4_phase_a_cpu_cache.json"
    if phase_a_cache.exists():
        print(f"=== Phase A: Loaded cached 20-seed CPU audit from {phase_a_cache} ===", flush=True)
        cpu_summary = json.loads(phase_a_cache.read_text(encoding="utf-8"))
    else:
        print("=== Phase A: Parallel 20-Seed CPU Real-Style & 1.25x Stress Audit (D_group vs E_group) ===", flush=True)
        chunks = [list(EVAL_SEEDS_20[i : i + 3]) for i in range(0, 20, 3)]
        work = []
        for mname, ckpt in (("D_group_10500", DGROUP_10500_CKPT), ("E_group_10500", EGROUP_10500_CKPT)):
            for ch in chunks:
                work.append((mname, str(ckpt), ch))

        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(14, len(work))) as pool:
            raw_cpu = pool.map(_cpu_eval_worker, work)

        cpu_summary = {}
        for mname in ("D_group_10500", "E_group_10500"):
            eps = [e for r in raw_cpu if r["model_name"] == mname for e in r["episodes"]]
            grows = [g for r in raw_cpu if r["model_name"] == mname for g in r["gait_rows"]]
            ieps = [e for r in raw_cpu if r["model_name"] == mname for e in r["ideal_episodes"]]
            cpu_summary[mname] = _summarize_cpu_model(eps, grows, ieps)
        phase_a_cache.write_text(json.dumps(cpu_summary, indent=2), encoding="utf-8")

    for mname in ("D_group_10500", "E_group_10500"):
        s = cpu_summary[mname]
        print(
            f"  [CPU 20-seed {mname}] RS Old-6={s['rs_old6_60s']['fall_pct']:.1f}% (vx={s['rs_old6_60s']['vx_rmse_alive']:.4f}) | "
            f"RS Old-3={s['rs_old3_60s']['fall_pct']:.1f}% | Unl120={s['rs_unl_long120_mixed']['fall_pct']:.1f}% | "
            f"1.25x Stress={s['rs_stress_125x_60s']['fall_pct']:.1f}% (surv={s['rs_stress_125x_60s']['surv_s_mean']:.1f}s) | "
            f"RS lat_asym={s['rs_symmetry']['lat_asym_pct_mean']:.2f}% | "
            f"RS bwd04 |yaw|={s['rs_gait_steady30']['rs_steady30_bwd04']['abs_yaw_deg_s']:.2f}d/s",
            flush=True,
        )

    # Phase B: GPU Gait, GPU Old-6, WM0 Open-Loop, Step-0 Shock, Real kNN Alignment
    gpu_audit = run_gpu_wm0_domain_shock_and_real_audit(device="cuda:0")

    # Step 2 Target Gate Checks for E_group_10500
    ec = cpu_summary["E_group_10500"]
    eg = gpu_audit["gpu_gait_symmetry"]["E_group_10500"]
    ew = gpu_audit["wm0_open_loop"]["E_group_10500"]
    gates = {
        "gpu_fw_lt12cm_eq_0pct": bool(eg["foot_width_below_12cm_pct"] == 0.0),
        "gpu_fw_mean_in_0185_0205": bool(0.185 <= eg["foot_width_mean_m"] <= 0.205),
        "rs_fw_lt12cm_eq_0pct": bool(all(ec["rs_gait_steady30"][k]["foot_width_below_12cm_pct"] == 0.0 for k in ("rs_steady30_fwd05", "rs_steady30_fwd08", "rs_steady30_bwd04"))),
        "gpu_yaw_all_le_0p8": bool(max(abs(eg["fwd05_yaw_drift_deg_s"]), abs(eg["fwd08_yaw_drift_deg_s"]), abs(eg["bwd04_yaw_drift_deg_s"])) <= 0.8),
        "rs_yaw_all_le_0p8": bool(max(ec["rs_gait_steady30"][k]["abs_yaw_deg_s"] for k in ("rs_steady30_fwd05", "rs_steady30_fwd08", "rs_steady30_bwd04")) <= 0.8),
        "rs_lat_asym_le_3pct": bool(ec["rs_symmetry"]["lat_asym_pct_mean"] <= 3.0),
        "rs_old6_60s_fall_eq_0pct": bool(ec["rs_old6_60s"]["fall_pct"] == 0.0),
        "rs_old3_60s_fall_eq_0pct": bool(ec["rs_old3_60s"]["fall_pct"] == 0.0),
        "wm0_e_rso6_h24_le_0p020": bool(ew["e_rso6_val"]["h24"]["vxy"] <= 0.020),
    }

    report = {
        "n_eval_seeds": len(EVAL_SEEDS_20),
        "wall_s": round(time.perf_counter() - t0, 2),
        "cpu_realstyle_and_stress": cpu_summary,
        **gpu_audit,
        "e_group_target_checks": gates,
    }
    out_p = AUDIT_DIR / "task4_e_vs_d_full_audit.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Export compact CSV comparison table
    csv_rows = []
    for mname in ("D_group_10500", "E_group_10500"):
        c = cpu_summary[mname]
        g = gpu_audit["gpu_gait_symmetry"][mname]
        go6 = gpu_audit["gpu_old6_retention"][mname]
        w = gpu_audit["wm0_open_loop"][mname]
        own_ref = "own_ideal_dg_rts" if mname == "D_group_10500" else "own_e_realstyle_rts"
        kn = gpu_audit["real_to_sim_knn_alignment"][mname][own_ref]
        sh_k = "D_group_on_D_RS_Old6" if mname == "D_group_10500" else "E_group_on_E_RS_Old6"
        sh = gpu_audit["wm_step0_domain_shock"][sh_k]
        csv_rows.append({
            "model": mname,
            "gpu_fw_mean_m": g["foot_width_mean_m"],
            "gpu_fw_lt12cm_pct": g["foot_width_below_12cm_pct"],
            "gpu_lat_asym_pct": g["lateral_vy_asym_pct"],
            "gpu_fwd05_yaw": g["fwd05_yaw_drift_deg_s"],
            "gpu_fwd08_yaw": g["fwd08_yaw_drift_deg_s"],
            "gpu_bwd04_yaw": g["bwd04_yaw_drift_deg_s"],
            "gpu_old6_fall_pct": go6["old6_mean_fall_pct"],
            "gpu_old6_vx_rmse": go6["old6_mean_vx_rmse"],
            "rs_lat_asym_pct": c["rs_symmetry"]["lat_asym_pct_mean"],
            "rs_fwd05_abs_yaw": c["rs_gait_steady30"]["rs_steady30_fwd05"]["abs_yaw_deg_s"],
            "rs_fwd08_abs_yaw": c["rs_gait_steady30"]["rs_steady30_fwd08"]["abs_yaw_deg_s"],
            "rs_bwd04_abs_yaw": c["rs_gait_steady30"]["rs_steady30_bwd04"]["abs_yaw_deg_s"],
            "rs_bwd04_fw_mean_m": c["rs_gait_steady30"]["rs_steady30_bwd04"]["foot_width_mean_m"],
            "rs_bwd04_fw_lt12cm_pct": c["rs_gait_steady30"]["rs_steady30_bwd04"]["foot_width_below_12cm_pct"],
            "rs_unl_rep30_bwd_fall": c["rs_unl_rep30_bwd"]["fall_pct"],
            "rs_unl_long120_fall": c["rs_unl_long120_mixed"]["fall_pct"],
            "rs_old6_60s_fall": c["rs_old6_60s"]["fall_pct"],
            "rs_old6_60s_vx": c["rs_old6_60s"]["vx_rmse_alive"],
            "rs_old3_60s_fall": c["rs_old3_60s"]["fall_pct"],
            "rs_old3_60s_vx": c["rs_old3_60s"]["vx_rmse_alive"],
            "stress_125x_60s_fall": c["rs_stress_125x_60s"]["fall_pct"],
            "stress_125x_60s_surv_s": c["rs_stress_125x_60s"]["surv_s_mean"],
            "wm0_ideal_h24_vxy": w["ideal_old6_val"]["h24"]["vxy"],
            "wm0_d_rso6_h24_vxy": w["d_rso6_val"]["h24"]["vxy"],
            "wm0_e_rso6_h24_vxy": w["e_rso6_val"]["h24"]["vxy"],
            "wm0_real4_h1_vxy": w["real_holdout4"]["h1"]["vxy"],
            "wm0_real4_h8_vxy": w["real_holdout4"]["h8"]["vxy"],
            "wm0_real4_h24_vxy": w["real_holdout4"]["h24"]["vxy"],
            "wm0_real10_h1_vxy": w["real_challenge10"]["h1"]["vxy"],
            "wm0_real10_h8_vxy": w["real_challenge10"]["h8"]["vxy"],
            "wm0_real10_h24_vxy": w["real_challenge10"]["h24"]["vxy"],
            "wm_step0_loss_state": sh["step0_loss_state"],
            "wm_step0_grad_norm": sh["step0_grad_norm_pred"],
            "knn_real22_zslow_ratio": kn["real_train22"]["z_slow"]["nn_ratio_p50"],
            "knn_real22_zfast_ratio": kn["real_train22"]["z_fast"]["nn_ratio_p50"],
            "knn_real4_zslow_ratio": kn["real_holdout4"]["z_slow"]["nn_ratio_p50"],
            "knn_real4_zfast_ratio": kn["real_holdout4"]["z_fast"]["nn_ratio_p50"],
            "knn_real10_zslow_ratio": kn["real_challenge10"]["z_slow"]["nn_ratio_p50"],
            "knn_real10_zfast_ratio": kn["real_challenge10"]["z_fast"]["nn_ratio_p50"],
        })
    csv_p = TABLE_DIR / "step2_e_vs_d_summary.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(csv_rows)

    print(f"\n[DONE in {report['wall_s']}s] Saved {out_p} & {csv_p}", flush=True)
    print(f"  E_group target checks: {json.dumps(gates, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
