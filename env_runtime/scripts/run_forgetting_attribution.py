#!/usr/bin/env python3
"""Independent Continual Learning Forgetting Attribution Study.

Strictly isolated under `/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/`.
Zero edits to reward, loss, official training, or onboard deployment code; zero overwrites
of historical artifacts; zero auto-deploy.

Phases:
  phase0_data    : Audit existing Old/New data pools, collect Ideal-SIM-GT Scale B dataset,
                   collect Hard Lateral/Yaw Switch validation bank (Ideal + Real-Style),
                   and cache SIM_GT-only JVP bank.
  exp1_ppo_ratio : Freeze existing Joint-RTS & Joint-Comp-JVP Post-WM checkpoints, ablate
                   PPO start-state replay ratio Old/New = 50/50(reused), 70/30, 80/20, 90/10.
  exp2_wm_ratio  : Retrain WM100 from D_group_10500 at Old/New = 70/30, 80/20, 90/10 (both
                   Joint-RTS and Joint-Comp-JVP), audit Post-WM H1/H8/H24 prediction errors
                   on Old-6 per-preset & Hard Lateral/Yaw Switch bank BEFORE Actor update,
                   then update Actor via unified PPO-WM (plus matched WM+PPO controls).
  exp3_sim_cont  : Controlled normal-simulation continuation comparison on rear_pendulum_2p5kg:
                   Ideal-SIM-GT (pure SIM_GT & GT+RTS old pool) vs Real-Style-SIM-GT vs
                   Real-Style-SIM-RTS (reused), matched WM100 + PPO budget.
  exp3_orig_dr   : Upstream Q1SuperMimicRunner(resume_from=D_group_10500) online expanded
                   rigid-body DR reference baseline (unmodified runner).
  eval_screen    : Parallel 15-CPU dual-simulation evaluation (Real-Style 5 paired seeds +
                   Ideal-SIM exact matched command transitions) + GPU Ideal Old-6 cross-check.
  multiseed      : Complete 3 training seeds (142, 1142, 2142) for top-value configurations
                   and evaluate them under the exact same dual-simulation protocol.
  aggregate      : Export full structured JSON and CSV tables.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.diagnostics import eval_wm_horizons
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.realstyle_sim import (
    IDEAL_SIM_CFG,
    REALSTYLE_EVAL_REGIMES,
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    collect_realstyle_paired_dataset,
    load_real_command_sequences,
)
from q1_supermimic.continual.trainer import ContinualWMCfg, save_continual_checkpoint
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.complementary_imu import COMP_RTS_IMU_FC1P5_LP15_CFG
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG

# Reuse verified helpers without touching them
from run_final_mechanism_validation import (
    DGROUP_10500_CKPT,
    DG_SIM_GT_TRAIN,
    DG_SIM_GT_VAL,
    DG_SIM_RTS_TRAIN,
    DG_SIM_RTS_VAL,
    _eval_old6,
    precompute_sim_gt_jvp_bank,
    train_continual_wm_3pool_optional_jvp,
)
from run_ppo_wm_predeploy_acceptance import (
    OLD6_CONDITIONS,
    STAGE1_SEEDS,
    build_acceptance_mjmodel,
    load_lightweight_policy,
    make_acceptance_schedule,
    paired_episode_seed,
    run_batched_episodes,
)

# ---------------------------------------------------------------------------
# Independent Study Directory & Reused Read-Only Paths
# ---------------------------------------------------------------------------
STUDY_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study")
DS_DIR = STUDY_ROOT / "datasets"
CKPT_DIR = STUDY_ROOT / "checkpoints"
AUDIT_DIR = STUDY_ROOT / "audit"
EVAL_DIR = STUDY_ROOT / "eval_results"
TABLE_DIR = STUDY_ROOT / "tables"

SCALE_B_DS = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot/datasets/rear_pendulum_2p5kg_scale_b")
SCALE_B_POSTWM = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot/experiments/rear_pendulum_2p5kg_scale_b/checkpoints")
PREV_PPO_CKPTS = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b/checkpoints")

CONDITION = "rear_pendulum_2p5kg"
PPO_SAVE_ITERS = (30, 60, 120)
HARD_OLD3 = ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def _make_ppo_cfg(new_frac: float, seed: int, *, pure_sim_gt_old: bool = False) -> PPOWMCfg:
    old_frac = round(1.0 - float(new_frac), 6)
    sim_rts_frac = 0.0 if pure_sim_gt_old else round(0.5 * old_frac, 6)
    return PPOWMCfg(
        num_envs=4096,
        horizon=24,
        num_iterations=120,
        critic_warmup_iters=2,
        critic_warmup_epochs=8,
        num_learning_epochs=4,
        num_mini_batches=4,
        init_std=0.08,
        std_min=0.03,
        std_max=0.25,
        actor_lr=5e-5,
        critic_lr=3e-4,
        lr_min=1e-5,
        lr_max=2e-4,
        desired_kl=0.008,
        entropy_coef=0.0,
        anchor_weight=2.0,
        anchor_sim_rts_fraction=(0.0 if pure_sim_gt_old else 0.50),
        new_start_fraction=float(new_frac),
        sim_rts_start_fraction=float(sim_rts_frac),
        use_torch_compile=True,
        seed=int(seed),
    )


def _make_wm_cfg(new_frac: float, seed: int = 42, *, pure_sim_gt_old: bool = False) -> ContinualWMCfg:
    old_frac = round(1.0 - float(new_frac), 6)
    sim_rts_frac = 0.0 if pure_sim_gt_old else round(0.5 * old_frac, 6)
    return ContinualWMCfg(
        wm_steps=100,
        wm_batch=256,
        wm_lr=1e-4,
        wm_horizon=8,
        new_fraction=float(new_frac),
        sim_rts_fraction=float(sim_rts_frac),
        seed=int(seed),
    )


# ---------------------------------------------------------------------------
# Phase 0: Data Distribution Audit + Ideal-SIM-GT Collection + Hard Switch Bank
# ---------------------------------------------------------------------------
def _audit_single_pool_dict(name: str, d: dict[str, Any], *, is_old6: bool = False) -> dict[str, Any]:
    cmd = d["command"].numpy()
    val = d["valid"].numpy().astype(bool) if "valid" in d else np.ones(cmd.shape[:2], dtype=bool)
    B, T = cmd.shape[:2]
    c = cmd[val]
    vx, vy, wz = c[:, 0], c[:, 1], c[:, 2]

    stand = (np.abs(vx) < 0.05) & (np.abs(vy) < 0.05) & (np.abs(wz) < 0.05)
    fwd = vx >= 0.05
    bwd = vx <= -0.05
    lat_l = vy >= 0.05
    lat_r = vy <= -0.05
    yaw_p = wz >= 0.05
    yaw_m = wz <= -0.05

    n_ss = n_vx_rev = n_vy_rev = n_wz_rev = 0
    for b in range(B):
        cb = cmd[b][val[b]]
        if len(cb) < 2:
            continue
        dc = np.linalg.norm(np.diff(cb, axis=0), axis=-1)
        for idx in np.flatnonzero(dc > 0.10):
            c0, c1 = cb[idx], cb[idx + 1]
            if (np.linalg.norm(c0) < 0.05) != (np.linalg.norm(c1) < 0.05):
                n_ss += 1
            if c0[0] * c1[0] < -0.05:
                n_vx_rev += 1
            if c0[1] * c1[1] < -0.02:
                n_vy_rev += 1
            if c0[2] * c1[2] < -0.05:
                n_wz_rev += 1

    per_preset = {}
    if is_old6 and B % len(OLD_DR_PRESETS) == 0:
        epp = B // len(OLD_DR_PRESETS)
        for pi, pname in enumerate(OLD_DR_PRESETS):
            sl = slice(pi * epp, (pi + 1) * epp)
            vp = val[sl]
            cp = cmd[sl][vp]
            per_preset[pname] = {
                "episodes": epp,
                "valid_frames": int(vp.sum()),
                "pool_frac_pct": round(100.0 * float(vp.sum()) / max(float(val.sum()), 1.0), 2),
                "lat_l_pct": round(100.0 * float((cp[:, 1] >= 0.05).mean()), 2),
                "lat_r_pct": round(100.0 * float((cp[:, 1] <= -0.05).mean()), 2),
                "yaw_p_pct": round(100.0 * float((cp[:, 2] >= 0.05).mean()), 2),
                "yaw_m_pct": round(100.0 * float((cp[:, 2] <= -0.05).mean()), 2),
            }

    return {
        "name": name,
        "episodes": int(B),
        "max_T": int(T),
        "valid_frames": int(val.sum()),
        "valid_pct": round(100.0 * float(val.mean()), 2),
        "mode_pct": {
            "stand": round(100.0 * float(stand.mean()), 2),
            "fwd": round(100.0 * float(fwd.mean()), 2),
            "bwd": round(100.0 * float(bwd.mean()), 2),
            "lat_l": round(100.0 * float(lat_l.mean()), 2),
            "lat_r": round(100.0 * float(lat_r.mean()), 2),
            "yaw_p": round(100.0 * float(yaw_p.mean()), 2),
            "yaw_m": round(100.0 * float(yaw_m.mean()), 2),
        },
        "transitions": {
            "start_stop": int(n_ss),
            "vx_reversal": int(n_vx_rev),
            "vy_reversal": int(n_vy_rev),
            "wz_reversal": int(n_wz_rev),
        },
        "cmd_stats": {
            "vx_mean": round(float(vx.mean()), 4),
            "vy_mean": round(float(vy.mean()), 4),
            "wz_mean": round(float(wz.mean()), 4),
            "vx_range": [round(float(vx.min()), 2), round(float(vx.max()), 2)],
            "vy_range": [round(float(vy.min()), 2), round(float(vy.max()), 2)],
            "wz_range": [round(float(wz.min()), 2), round(float(wz.max()), 2)],
        },
        "per_preset": per_preset,
    }


def _collect_hard_switch_val_bank(device: str = "cpu") -> Path:
    """Collect hard lat_L->lat_R & yaw+/yaw- transition rollouts on old6_torso/frichigh/arm (Ideal & Real-Style)."""
    out_p = DS_DIR / "hard_lat_yaw_switch_val_bank.pt"
    if out_p.exists():
        print(f"  [Cache Hit] {out_p}", flush=True)
        return out_p

    print("  [Collecting Hard Lat/Yaw Switch Validation Bank (Ideal & Real-Style)] ...", flush=True)
    policy = load_lightweight_policy(DGROUP_10500_CKPT, device="cpu")
    cmds_full, _ = make_acceptance_schedule("omni60", "omni60_switch")
    # Slice t=18s..47s -> 29s = 1450 steps covering stop->bwd->lat_L->lat_R->yaw+->yaw- transitions!
    # Run from t=0..46s (2300 steps) so context & dynamics settle cleanly, keep window [850:2300] (1450 steps)
    eval_steps = 2300
    keep_lo, keep_hi = 850, 2300
    L_keep = keep_hi - keep_lo

    bank: dict[str, dict[str, Any]] = {}
    for mode_name, sim_cfg in (("ideal", IDEAL_SIM_CFG), ("realstyle", RealStyleSimCfg(enabled=True))):
        all_s57, all_enc, all_act72, all_a, all_pa, all_cmd = [], [], [], [], [], []
        all_term, all_trunc, all_val, all_starts = [], [], [], []
        cond_tags: list[str] = []

        for cond in HARD_OLD3:
            model = build_acceptance_mjmodel(cond, cfg=sim_cfg, include_visuals=False)
            for ev_seed in (9001, 9101):
                st = RealStyleQ1Stepper(model, cfg=sim_cfg, seed=paired_episode_seed(cond, "omni60_switch", ev_seed))
                st.reset()
                o0, e0, _, _ = st.get_onboard_obs(allow_stale=False)
                h_len = policy.history_length
                enc_len = int(policy.slow_enc.history_length)
                fast_len = int(policy.fast_enc.history_length)
                ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
                hist_np = np.repeat(o0[None, None, :], h_len, axis=1).astype(np.float32)
                enc_np = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
                mask_np = np.zeros((1, enc_len), dtype=bool)
                mask_np[0, -1] = True
                from q1_supermimic.algo.history_encoder import CausalContextSmoother

                smoother = CausalContextSmoother(
                    1,
                    policy.slow_enc.output_dim,
                    enabled=policy.slow_enc.cfg.context_smoothing_enabled,
                    beta=policy.slow_enc.cfg.context_smoothing_beta,
                    num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
                    device="cpu",
                )
                z_slow = torch.zeros((1, policy.slow_enc.output_dim), dtype=torch.float32)
                idx0 = torch.tensor([0], dtype=torch.long)

                s57_ep = np.zeros((eval_steps, 57), dtype=np.float32)
                enc_ep = np.zeros((eval_steps, 97), dtype=np.float32)
                act72_ep = np.zeros((eval_steps, 72), dtype=np.float32)
                a_ep = np.zeros((eval_steps, 22), dtype=np.float32)
                pa_ep = np.zeros((eval_steps, 22), dtype=np.float32)
                cmd_ep = cmds_full[:eval_steps].copy()
                term_ep = np.zeros(eval_steps, dtype=bool)
                trunc_ep = np.zeros(eval_steps, dtype=bool)
                val_ep = np.zeros(eval_steps, dtype=bool)
                prev_a = np.zeros(22, dtype=np.float32)

                with torch.inference_mode():
                    for t in range(eval_steps):
                        o72, e97, _, _ = st.get_onboard_obs(allow_stale=(t > 0))
                        if t > 0:
                            hist_np[0, :-1] = hist_np[0, 1:]
                            hist_np[0, -1] = o72
                            enc_np[0, :-1] = enc_np[0, 1:]
                            enc_np[0, -1] = e97
                            mask_np[0, :-1] = mask_np[0, 1:]
                            mask_np[0, -1] = True
                        if t == 0 or (t % ctx_int == 0):
                            z_slow = smoother.push_and_compute(
                                idx0, policy.slow_enc(torch.from_numpy(enc_np), torch.from_numpy(mask_np)).float()
                            )
                        z_fast = policy.fast_enc(
                            torch.from_numpy(enc_np[:, -fast_len:]), torch.from_numpy(mask_np[:, -fast_len:])
                        ).float()
                        obs_d = {
                            "history": torch.from_numpy(hist_np),
                            "command": torch.from_numpy(cmd_ep[t : t + 1].copy()),
                        }
                        if policy.actor_uses_ctx:
                            obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                        a_t = np.clip(policy.actor(obs_d).float()[0].numpy(), -policy.action_bound, policy.action_bound)

                        # PRE-step convention: state_57[t], enc97[t], action[t] -> next state[t+1]
                        s57_ep[t] = st.get_true_state57()
                        enc_ep[t] = e97
                        act72_ep[t] = o72
                        a_ep[t] = a_t
                        pa_ep[t] = prev_a
                        val_ep[t] = True

                        res = st.step_50hz(a_t, action_scale=policy.action_scale, action_bound=policy.action_bound)
                        prev_a = a_t.copy()
                        if res["terminated"]:
                            term_ep[t] = True
                            break
                        if t == eval_steps - 1:
                            trunc_ep[t] = True

                starts_ep = np.zeros(L_keep, dtype=bool)
                starts_ep[0] = True
                all_s57.append(s57_ep[keep_lo:keep_hi])
                all_enc.append(enc_ep[keep_lo:keep_hi])
                all_act72.append(act72_ep[keep_lo:keep_hi])
                all_a.append(a_ep[keep_lo:keep_hi])
                all_pa.append(pa_ep[keep_lo:keep_hi])
                all_cmd.append(cmd_ep[keep_lo:keep_hi])
                all_term.append(term_ep[keep_lo:keep_hi])
                all_trunc.append(trunc_ep[keep_lo:keep_hi])
                all_val.append(val_ep[keep_lo:keep_hi])
                all_starts.append(starts_ep)
                cond_tags.append(f"{cond}_s{ev_seed}")

        bank[mode_name] = {
            "step_convention": STEP_CONVENTION_PRE,
            "provenance": PROVENANCE_SIM_GT,
            "state_57": torch.from_numpy(np.stack(all_s57, axis=0)),
            "enc97": torch.from_numpy(np.stack(all_enc, axis=0)),
            "actor72": torch.from_numpy(np.stack(all_act72, axis=0)),
            "action": torch.from_numpy(np.stack(all_a, axis=0)),
            "prev_action": torch.from_numpy(np.stack(all_pa, axis=0)),
            "command": torch.from_numpy(np.stack(all_cmd, axis=0)),
            "starts": torch.from_numpy(np.stack(all_starts, axis=0)),
            "terminated": torch.from_numpy(np.stack(all_term, axis=0)),
            "truncated": torch.from_numpy(np.stack(all_trunc, axis=0)),
            "valid": torch.from_numpy(np.stack(all_val, axis=0)),
            "conf": torch.ones((len(all_s57), L_keep), dtype=torch.float32),
            "cond_tags": cond_tags,
        }

    DS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(bank, out_p)
    print(f"  [Saved] {out_p} (6 episodes x {L_keep} steps for Ideal & Real-Style)", flush=True)
    return out_p


def run_phase0_data(device: str = "cuda:0") -> None:
    print("=== Phase 0: Data Distribution Audit, Ideal-SIM-GT Collection & Hard Switch Bank ===", flush=True)
    DS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Collect Ideal-SIM-GT Scale B dataset (exact same condition, policy, command sequences, seeds as RealStyle Scale B!)
    ideal_tr_p = DS_DIR / "rear_pendulum_2p5kg_scale_b_ideal_train_sim_gt.pt"
    ideal_ho_p = DS_DIR / "rear_pendulum_2p5kg_scale_b_ideal_holdout4_sim_gt.pt"
    if not (ideal_tr_p.exists() and ideal_ho_p.exists()):
        print("  [Collecting Ideal-SIM-GT Scale B (22 train + 4 holdout, IDEAL_SIM_CFG)] ...", flush=True)
        bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
        train_seqs = load_real_command_sequences("scale_b", condition=CONDITION)
        ho_seqs = load_real_command_sequences("holdout4", condition=CONDITION)
        tr_out = collect_realstyle_paired_dataset(
            bundle, CONDITION, train_seqs, cfg=IDEAL_SIM_CFG,
            seed=2026, device=device, rts_device="cpu",
        )
        ho_out = collect_realstyle_paired_dataset(
            bundle, CONDITION, ho_seqs, cfg=IDEAL_SIM_CFG,
            seed=2026 + 5000, device=device, rts_device="cpu",
        )
        torch.save(tr_out["pools"]["sim_gt"], ideal_tr_p)
        torch.save(ho_out["pools"]["sim_gt"], ideal_ho_p)
        print(f"  [Saved Ideal-SIM-GT] train valid={int(tr_out['pools']['sim_gt']['valid'].sum())}, holdout valid={int(ho_out['pools']['sim_gt']['valid'].sum())}", flush=True)
    else:
        print(f"  [Cache Hit] {ideal_tr_p}", flush=True)

    # 2. Collect Hard Lat/Yaw Switch Validation Bank
    _collect_hard_switch_val_bank(device="cpu")

    # 3. Precompute & cache SIM_GT-only JVP bank for Experiment 2 Joint-Comp-JVP WM retraining
    jvp_p = DS_DIR / "jvp_bank_sim_gt.pt"
    if not jvp_p.exists():
        print("  [Precomputing SIM_GT-only JVP bank for Exp2 Joint-Comp-JVP] ...", flush=True)
        ref_b = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
        tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_b.env_cfg.reward), device=device)
        rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
        sim_gt_tr = build_pool_from_dict(
            torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
        )
        jvp_bank = precompute_sim_gt_jvp_bank(sim_gt_tr, ref_b.env_cfg, rep, n_samples=256, eps=0.01, device=device)
        torch.save({k: v.cpu() for k, v in jvp_bank.items()}, jvp_p)
        tmp_env.close()
        print(f"  [Saved JVP Bank] {jvp_p}", flush=True)
    else:
        print(f"  [Cache Hit] {jvp_p}", flush=True)

    # 4. Run full data distribution & per-preset/per-mode coverage audit across ALL pools
    pools_to_audit = [
        ("DG_SIM_GT_TRAIN", DG_SIM_GT_TRAIN, True),
        ("DG_SIM_RTS_TRAIN", DG_SIM_RTS_TRAIN, True),
        ("DG_SIM_GT_VAL", DG_SIM_GT_VAL, True),
        ("ScaleB_RealStyle_SIM_GT", SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_gt.pt", False),
        ("ScaleB_RealStyle_SIM_RTS", SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_rts.pt", False),
        ("ScaleB_RealStyle_SIM_Comp", SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_comp.pt", False),
        ("ScaleB_Ideal_SIM_GT", ideal_tr_p, False),
    ]
    audit_res: dict[str, Any] = {"pools": {}, "effective_sampling_weights": {}}
    for name, path, is_old6 in pools_to_audit:
        d = torch.load(path, map_location="cpu", weights_only=False)
        audit_res["pools"][name] = _audit_single_pool_dict(name, d, is_old6=is_old6)
        a = audit_res["pools"][name]
        print(
            f"  [Audit {name:26s}] eps={a['episodes']:3d} valid={a['valid_frames']:6d} | "
            f"stand={a['mode_pct']['stand']:4.1f}% fwd={a['mode_pct']['fwd']:4.1f}% bwd={a['mode_pct']['bwd']:4.1f}% "
            f"latL/R={a['mode_pct']['lat_l']:4.1f}/{a['mode_pct']['lat_r']:4.1f}% yaw+/-={a['mode_pct']['yaw_p']:4.1f}/{a['mode_pct']['yaw_m']:4.1f}% | "
            f"rev(vx/vy/wz)={a['transitions']['vx_reversal']}/{a['transitions']['vy_reversal']}/{a['transitions']['wz_reversal']}",
            flush=True,
        )

    # Effective per-condition weight table under Old/New = 50/50, 70/30, 80/20, 90/10
    for old_pct, new_pct in ((50, 50), (70, 30), (80, 20), (90, 10)):
        audit_res["effective_sampling_weights"][f"{old_pct}_{new_pct}"] = {
            "old_total_pct": old_pct,
            "old_sim_gt_pct": old_pct / 2.0,
            "old_sim_rts_pct": old_pct / 2.0,
            "per_old6_preset_pct": round(old_pct / 6.0, 2),
            "new_target_pct": new_pct,
            "new_to_single_old_preset_ratio": round(new_pct / (old_pct / 6.0), 2),
        }

    (AUDIT_DIR / "data_distribution_audit.json").write_text(json.dumps(audit_res, indent=2), encoding="utf-8")
    print(f"=== Phase 0 Complete: {AUDIT_DIR / 'data_distribution_audit.json'} ===", flush=True)


# ---------------------------------------------------------------------------
# Post-WM Independent Prediction Forgetting Diagnostic (Old-6 Per-Preset + Hard Switch + Target)
# ---------------------------------------------------------------------------
def _slice_pool_episodes(d: dict[str, Any], lo: int, hi: int, prov: str, device: str) -> ExperiencePool:
    sub = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[0] == d["state_57"].shape[0]:
            sub[k] = v[lo:hi]
        else:
            sub[k] = v
    return build_pool_from_dict(sub, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device)


@torch.no_grad()
def eval_post_wm_forgetting(
    wm_label: str,
    ckpt_path: Path,
    *,
    rep,
    sim_gt_val_dict: dict[str, Any],
    sim_rts_val_dict: dict[str, Any],
    hard_bank_dict: dict[str, Any],
    target_ho_gt: ExperiencePool,
    ideal_ho_gt: ExperiencePool,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Independently evaluate Post-WM H1/H8/H24 prediction accuracy BEFORE any Actor update."""
    bundle = load_checkpoint_bundle(ckpt_path, device=device)

    # 1. Per-preset Old-6 SIM_GT & SIM_RTS validation (exact 8 episodes per preset in DG_SIM_GT_VAL)
    epp = sim_gt_val_dict["state_57"].shape[0] // len(OLD_DR_PRESETS)
    old6_gt_per_preset: dict[str, Any] = {}
    for pi, pname in enumerate(OLD_DR_PRESETS):
        p_pool = _slice_pool_episodes(sim_gt_val_dict, pi * epp, (pi + 1) * epp, PROVENANCE_SIM_GT, device)
        old6_gt_per_preset[pname] = eval_wm_horizons(bundle, rep, p_pool, max_windows=256, seed=710 + pi)

    old6_gt_all = eval_wm_horizons(
        bundle, rep,
        build_pool_from_dict(sim_gt_val_dict, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device),
        max_windows=512, seed=701,
    )
    old6_rts_all = eval_wm_horizons(
        bundle, rep,
        build_pool_from_dict(sim_rts_val_dict, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
        max_windows=512, seed=704,
    )

    # 2. Hard Lateral/Yaw Switch Bank (Ideal-SIM & Real-Style)
    hard_ideal_pool = build_pool_from_dict(hard_bank_dict["ideal"], label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    hard_rs_pool = build_pool_from_dict(hard_bank_dict["realstyle"], label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    hard_switch_ideal = eval_wm_horizons(bundle, rep, hard_ideal_pool, max_windows=512, seed=751)
    hard_switch_rs = eval_wm_horizons(bundle, rep, hard_rs_pool, max_windows=512, seed=752)

    # 3. Target 2.5 kg Holdout GT (Real-Style & Ideal)
    tgt_rs_gt = eval_wm_horizons(bundle, rep, target_ho_gt, max_windows=512, seed=801)
    tgt_ideal_gt = eval_wm_horizons(bundle, rep, ideal_ho_gt, max_windows=512, seed=802)

    res = {
        "wm_label": wm_label,
        "ckpt_path": str(ckpt_path),
        "old6_gt_all": old6_gt_all,
        "old6_rts_all": old6_rts_all,
        "old6_gt_per_preset": old6_gt_per_preset,
        "hard_switch_ideal": hard_switch_ideal,
        "hard_switch_realstyle": hard_switch_rs,
        "target_holdout_realstyle_gt": tgt_rs_gt,
        "target_holdout_ideal_gt": tgt_ideal_gt,
    }
    print(
        f"  [Post-WM {wm_label:28s}] "
        f"Old6 H1/8/24 vxy={old6_gt_all['h1']['vxy']:.4f}/{old6_gt_all['h8']['vxy']:.4f}/{old6_gt_all['h24']['vxy']:.4f} | "
        f"HardSw(RS) H1/8/24={hard_switch_rs['h1']['vxy']:.4f}/{hard_switch_rs['h8']['vxy']:.4f}/{hard_switch_rs['h24']['vxy']:.4f} | "
        f"Tgt(RS) H1/8/24={tgt_rs_gt['h1']['vxy']:.4f}/{tgt_rs_gt['h8']['vxy']:.4f}/{tgt_rs_gt['h24']['vxy']:.4f}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# Shared GPU Training Helper
# ---------------------------------------------------------------------------
def _train_single_ppo_arm(
    arm_name: str,
    post_wm_ckpt: Path,
    new_pool: ExperiencePool,
    new_frac: float,
    seed: int,
    out_subdir: Path,
    *,
    ref_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    sim_gt_train: ExperiencePool,
    sim_rts_train: ExperiencePool | None,
    pure_sim_gt_old: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    arm_dir = out_subdir / arm_name
    meta_p = arm_dir / "train_meta.json"
    if meta_p.exists() and (arm_dir / "ckpt_iter120.pt").exists():
        print(f"  [Skip Train] {arm_name} already completed.", flush=True)
        return json.loads(meta_p.read_text(encoding="utf-8"))

    pl0 = torch.load(post_wm_ckpt, map_location="cpu", weights_only=False)
    b_arm = load_checkpoint_bundle(post_wm_ckpt, device=device)
    stages: dict[str, Any] = {}

    def _cb(it: int, cur_b, cur_c, meta: dict[str, Any]):
        p = save_continual_checkpoint(
            pl0, cur_b, cur_c, arm_dir / f"ckpt_iter{it:03d}.pt",
            counters_update={"arm": arm_name, "ppo_iter": it, "seed": seed, "new_frac": new_frac},
        )
        stages[f"iter{it}"] = {"ckpt_path": str(p), "sha256": _sha256(p), "train_meta": meta}
        return {"saved": str(p)}

    print(
        f"  >>> PPO-WM [{arm_name}] post_wm={post_wm_ckpt.parent.name}/{post_wm_ckpt.name} "
        f"Old/New={int(round((1-new_frac)*100))}/{int(round(new_frac*100))} pure_gt_old={pure_sim_gt_old} seed={seed}",
        flush=True,
    )
    res = train_ppo_wm(
        b_arm, ref_bundle, rep, tmp_env, pl0, sim_gt_train, new_pool,
        _make_ppo_cfg(new_frac, seed, pure_sim_gt_old=pure_sim_gt_old),
        sim_rts_pool=(None if pure_sim_gt_old else sim_rts_train),
        save_iters=PPO_SAVE_ITERS,
        save_callback=_cb,
    )
    out = {
        "arm_name": arm_name,
        "post_wm_ckpt": str(post_wm_ckpt),
        "new_frac": new_frac,
        "pure_sim_gt_old": pure_sim_gt_old,
        "seed": seed,
        "train_wall_s": res["train_wall_s"],
        "compile_warmup_s": res["compile_warmup_s"],
        "imagined_transitions": res["imagined_transitions"],
        "train_throughput_tps": res["train_throughput_tps"],
        "peak_vram_mb": res["peak_vram_mb"],
        "stages": stages,
    }
    arm_dir.mkdir(parents=True, exist_ok=True)
    meta_p.write_text(json.dumps(out, indent=2, default=_json_default), encoding="utf-8")
    print(f"  <<< Done [{arm_name}] wall={res['train_wall_s']:.1f}s tps={res['train_throughput_tps']:.0f} VRAM={res['peak_vram_mb']:.0f}MB", flush=True)
    return out


def _train_single_wm_ckpt(
    wm_name: str,
    new_pool: ExperiencePool,
    new_frac: float,
    lam_jvp: float,
    out_path: Path,
    *,
    base_payload: dict[str, Any],
    rep,
    sim_gt_train: ExperiencePool,
    sim_rts_train: ExperiencePool | None,
    jvp_bank: dict[str, torch.Tensor] | None,
    pure_sim_gt_old: bool = False,
    wm_seed: int = 42,
    device: str = "cuda:0",
) -> Path:
    if out_path.exists():
        print(f"  [Skip WM] {wm_name} already exists at {out_path}", flush=True)
        return out_path
    bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    wm_cfg = _make_wm_cfg(new_frac, seed=wm_seed, pure_sim_gt_old=pure_sim_gt_old)
    print(
        f"  >>> WM100 [{wm_name}] Old/New={int(round((1-new_frac)*100))}/{int(round(new_frac*100))} "
        f"lam_jvp={lam_jvp} pure_gt_old={pure_sim_gt_old} seed={wm_seed}",
        flush=True,
    )
    wm_res = train_continual_wm_3pool_optional_jvp(
        bundle,
        rep,
        base_payload["config"]["wm"],
        sim_gt_train,
        (None if pure_sim_gt_old else sim_rts_train),
        new_pool,
        wm_cfg,
        jvp_bank=(jvp_bank if lam_jvp > 0.0 else None),
        lam_jvp=lam_jvp,
        jvp_batch=32,
        jvp_eps=0.01,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_continual_checkpoint(
        base_payload,
        bundle,
        None,
        out_path,
        counters_update={"wm_name": wm_name, "wm_new_frac": new_frac, "lam_jvp": lam_jvp, "wm_seed": wm_seed},
    )
    (out_path.parent / f"{wm_name}_wm_log.json").write_text(
        json.dumps(wm_res, indent=2, default=_json_default), encoding="utf-8"
    )
    print(f"  <<< Done WM100 [{wm_name}] in {wm_res['wm_time_s']}s", flush=True)
    return out_path


def _load_shared_train_ctx(device: str = "cuda:0") -> dict[str, Any]:
    base_payload = torch.load(DGROUP_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
    sim_gt_train = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_rts_train = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    pools = {
        "rs_rts": build_pool_from_dict(
            torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_rts.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "rs_comp": build_pool_from_dict(
            torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_comp.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "rs_gt": build_pool_from_dict(
            torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_gt.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "ideal_gt": build_pool_from_dict(
            torch.load(DS_DIR / "rear_pendulum_2p5kg_scale_b_ideal_train_sim_gt.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
    }
    jvp_bank = None
    jvp_p = DS_DIR / "jvp_bank_sim_gt.pt"
    if jvp_p.exists():
        jvp_bank = {k: v.to(device) for k, v in torch.load(jvp_p, map_location="cpu", weights_only=False).items()}
    return {
        "base_payload": base_payload,
        "ref_bundle": ref_bundle,
        "tmp_env": tmp_env,
        "rep": rep,
        "sim_gt_train": sim_gt_train,
        "sim_rts_train": sim_rts_train,
        "pools": pools,
        "jvp_bank": jvp_bank,
    }


# ---------------------------------------------------------------------------
# Phase 1: Experiment 1 — PPO Replay Ratio Ablation (Frozen Post-WM)
# ---------------------------------------------------------------------------
def run_exp1_ppo_ratio(seeds: list[int], device: str = "cuda:0") -> None:
    print(f"=== Experiment 1: PPO Replay Ratio Ablation (Frozen Post-WM, seeds={seeds}) ===", flush=True)
    ctx = _load_shared_train_ctx(device)
    out_dir = CKPT_DIR / "exp1_ppo_ratio"
    rts_wm = SCALE_B_POSTWM / "REALSTYLE-Joint-RTS" / "ckpt_step000.pt"
    jvp_wm = SCALE_B_POSTWM / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt"

    for seed in seeds:
        for ratio_tag, nf in (("70_30", 0.30), ("80_20", 0.20), ("90_10", 0.10)):
            _train_single_ppo_arm(
                f"E1_RTS_PPO{ratio_tag}_s{seed}", rts_wm, ctx["pools"]["rs_rts"], nf, seed, out_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
            )
            _train_single_ppo_arm(
                f"E1_CompJVP_PPO{ratio_tag}_s{seed}", jvp_wm, ctx["pools"]["rs_comp"], nf, seed, out_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
            )
    ctx["tmp_env"].close()


# ---------------------------------------------------------------------------
# Phase 2: Experiment 2 — WM Replay Ratio Ablation + Post-WM Forgetting Audit
# ---------------------------------------------------------------------------
def run_exp2_wm_ratio(seeds: list[int], device: str = "cuda:0") -> None:
    print(f"=== Experiment 2: WM Replay Ratio Ablation + Post-WM Audit (seeds={seeds}) ===", flush=True)
    ctx = _load_shared_train_ctx(device)
    wm_dir = CKPT_DIR / "exp2_wm_ratio" / "post_wm"
    ppo_dir = CKPT_DIR / "exp2_wm_ratio" / "ppo"

    # 1. Retrain WM100 at 70/30, 80/20, 90/10 for Joint-RTS & Joint-Comp-JVP
    wm_ckpts: dict[str, Path] = {
        "WM0_Base": DGROUP_10500_CKPT,
        "WM_RTS_50_50": SCALE_B_POSTWM / "REALSTYLE-Joint-RTS" / "ckpt_step000.pt",
        "WM_CompJVP_50_50": SCALE_B_POSTWM / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt",
    }
    for ratio_tag, nf in (("70_30", 0.30), ("80_20", 0.20), ("90_10", 0.10)):
        wm_ckpts[f"WM_RTS_{ratio_tag}"] = _train_single_wm_ckpt(
            f"WM_RTS_{ratio_tag}", ctx["pools"]["rs_rts"], nf, 0.0, wm_dir / f"WM_RTS_{ratio_tag}.pt",
            base_payload=ctx["base_payload"], rep=ctx["rep"],
            sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], jvp_bank=None, device=device,
        )
        wm_ckpts[f"WM_CompJVP_{ratio_tag}"] = _train_single_wm_ckpt(
            f"WM_CompJVP_{ratio_tag}", ctx["pools"]["rs_comp"], nf, 0.05, wm_dir / f"WM_CompJVP_{ratio_tag}.pt",
            base_payload=ctx["base_payload"], rep=ctx["rep"],
            sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], jvp_bank=ctx["jvp_bank"], device=device,
        )

    # 2. Independent Post-WM Prediction Forgetting Audit BEFORE any Actor update!
    sim_gt_val_d = torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False)
    sim_rts_val_d = torch.load(DG_SIM_RTS_VAL, map_location="cpu", weights_only=False)
    hard_bank_d = torch.load(DS_DIR / "hard_lat_yaw_switch_val_bank.pt", map_location="cpu", weights_only=False)
    tgt_ho_gt = build_pool_from_dict(
        torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_holdout4_sim_gt.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    ideal_ho_gt = build_pool_from_dict(
        torch.load(DS_DIR / "rear_pendulum_2p5kg_scale_b_ideal_holdout4_sim_gt.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )

    audit_p = AUDIT_DIR / "post_wm_old6_and_hard_switch_eval.json"
    wm_audit: dict[str, Any] = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
    for wlbl, wp in wm_ckpts.items():
        if wlbl in wm_audit:
            continue
        wm_audit[wlbl] = eval_post_wm_forgetting(
            wlbl, wp, rep=ctx["rep"],
            sim_gt_val_dict=sim_gt_val_d, sim_rts_val_dict=sim_rts_val_d,
            hard_bank_dict=hard_bank_d, target_ho_gt=tgt_ho_gt, ideal_ho_gt=ideal_ho_gt, device=device,
        )
        audit_p.write_text(json.dumps(wm_audit, indent=2, default=_json_default), encoding="utf-8")

    # 3. Unified PPO Actor update (50/50 PPO isolates pure WM-ratio effect; plus matched WM+PPO controls!)
    for seed in seeds:
        for ratio_tag, nf in (("70_30", 0.30), ("80_20", 0.20), ("90_10", 0.10)):
            # Pure WM-ratio effect (unified PPO=50/50)
            _train_single_ppo_arm(
                f"E2_WM_RTS{ratio_tag}_PPO50_50_s{seed}", wm_ckpts[f"WM_RTS_{ratio_tag}"], ctx["pools"]["rs_rts"], 0.50, seed, ppo_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
            )
            _train_single_ppo_arm(
                f"E2_WM_CompJVP{ratio_tag}_PPO50_50_s{seed}", wm_ckpts[f"WM_CompJVP_{ratio_tag}"], ctx["pools"]["rs_comp"], 0.50, seed, ppo_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
            )
        # Joint matched WM + PPO high-old-ratio controls (80/20 & 90/10)
        for ratio_tag, nf in (("80_20", 0.20), ("90_10", 0.10)):
            _train_single_ppo_arm(
                f"E2_BOTH_RTS{ratio_tag}_s{seed}", wm_ckpts[f"WM_RTS_{ratio_tag}"], ctx["pools"]["rs_rts"], nf, seed, ppo_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
            )
        _train_single_ppo_arm(
            f"E2_BOTH_CompJVP80_20_s{seed}", wm_ckpts["WM_CompJVP_80_20"], ctx["pools"]["rs_comp"], 0.20, seed, ppo_dir,
            ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
            sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
        )
        _train_single_ppo_arm(
            f"E2_BOTH_CompJVP90_10_s{seed}", wm_ckpts["WM_CompJVP_90_10"], ctx["pools"]["rs_comp"], 0.10, seed, ppo_dir,
            ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
            sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
        )

    ctx["tmp_env"].close()


# ---------------------------------------------------------------------------
# Phase 3A: Experiment 3 — Normal Simulation Continuation Comparison
# ---------------------------------------------------------------------------
def run_exp3_sim_cont(seeds: list[int], device: str = "cuda:0") -> None:
    print(f"=== Experiment 3: Normal Simulation Continuation Comparison (seeds={seeds}) ===", flush=True)
    ctx = _load_shared_train_ctx(device)
    wm_dir = CKPT_DIR / "exp3_sim_cont" / "post_wm"
    ppo_dir = CKPT_DIR / "exp3_sim_cont" / "ppo"

    # Train WM100 for Ideal-SIM-GT (50/50, 80/20, and pure-GT 50/50) and Real-Style-SIM-GT (50/50, 80/20)
    exp3_wms = [
        ("WM_IdealGT_50_50", "ideal_gt", 0.50, False),
        ("WM_IdealGT_80_20", "ideal_gt", 0.20, False),
        ("WM_IdealGT_PureOldGT_50_50", "ideal_gt", 0.50, True),
        ("WM_RealStyleGT_50_50", "rs_gt", 0.50, False),
        ("WM_RealStyleGT_80_20", "rs_gt", 0.20, False),
    ]
    wm_ckpts: dict[str, Path] = {}
    for wlbl, pk, nf, pure_gt in exp3_wms:
        wm_ckpts[wlbl] = _train_single_wm_ckpt(
            wlbl, ctx["pools"][pk], nf, 0.0, wm_dir / f"{wlbl}.pt",
            base_payload=ctx["base_payload"], rep=ctx["rep"],
            sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"],
            jvp_bank=None, pure_sim_gt_old=pure_gt, device=device,
        )

    # Audit all Exp3 Post-WM checkpoints on the exact same Old-6 + Hard Switch + Target H1/H8/H24 benchmark!
    sim_gt_val_d = torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False)
    sim_rts_val_d = torch.load(DG_SIM_RTS_VAL, map_location="cpu", weights_only=False)
    hard_bank_d = torch.load(DS_DIR / "hard_lat_yaw_switch_val_bank.pt", map_location="cpu", weights_only=False)
    tgt_ho_gt = build_pool_from_dict(
        torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_holdout4_sim_gt.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    ideal_ho_gt = build_pool_from_dict(
        torch.load(DS_DIR / "rear_pendulum_2p5kg_scale_b_ideal_holdout4_sim_gt.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    audit_p = AUDIT_DIR / "post_wm_old6_and_hard_switch_eval.json"
    wm_audit: dict[str, Any] = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}
    for wlbl, wp in wm_ckpts.items():
        if wlbl in wm_audit:
            continue
        wm_audit[wlbl] = eval_post_wm_forgetting(
            wlbl, wp, rep=ctx["rep"],
            sim_gt_val_dict=sim_gt_val_d, sim_rts_val_dict=sim_rts_val_d,
            hard_bank_dict=hard_bank_d, target_ho_gt=tgt_ho_gt, ideal_ho_gt=ideal_ho_gt, device=device,
        )
        audit_p.write_text(json.dumps(wm_audit, indent=2, default=_json_default), encoding="utf-8")

    # PPO-WM Actor update (matched ratio for each Exp3 arm)
    for seed in seeds:
        for wlbl, pk, nf, pure_gt in exp3_wms:
            arm_tag = wlbl.replace("WM_", "E3_")
            _train_single_ppo_arm(
                f"{arm_tag}_s{seed}", wm_ckpts[wlbl], ctx["pools"][pk], nf, seed, ppo_dir,
                ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"],
                pure_sim_gt_old=pure_gt, device=device,
            )

    ctx["tmp_env"].close()


# ---------------------------------------------------------------------------
# Phase 3B: Upstream SuperMimic Online Expanded-Rigid-DR Resume Reference Baseline
# ---------------------------------------------------------------------------
def run_exp3_orig_dr(device: str = "cuda:0") -> None:
    """Resume unmodified Q1SuperMimicRunner from D_group_10500 with expanded rigid-body DR covering rear 2.5 kg envelope."""
    print("=== Experiment 3B: Upstream SuperMimic Online Expanded-DR Resume Baseline ===", flush=True)
    run_dir = CKPT_DIR / "exp3_orig_dr" / "d_group_expdr_resume"
    final_ckpt = run_dir / "checkpoints" / "checkpoint_it10650.pt"
    if final_ckpt.exists():
        print(f"  [Skip Orig-DR] Already completed at {final_ckpt}", flush=True)
        return

    from q1_supermimic.algo.history_encoder import FastEncoderCfg, HistoryEncoderCfg
    from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg, Q1WorldModelLearnerCfg
    from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg, SimRTSCfg
    from q1_supermimic.amp.amp_dataset import DEFAULT_Q1_AMP_PATHS
    from q1_supermimic.amp.amp_module import AMPConfig
    from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, Q1TaskRewardCfg

    # Exact D_group_10500 config EXCEPT expanded torso rigid-body DR covering rear 2.5 kg (-0.10, 0, -0.02)
    rew_cfg = Q1TaskRewardCfg(enable_foot_width_reward=True, foot_width_d0=Q1_ZERO_JOINT_FOOT_WIDTH_M, w_foot_width=-8.0)
    dr_cfg = Q1DRCfg(
        enabled=True,
        randomize_on_reset=False,
        torso_payload_mass_range=(0.0, 3.0),
        torso_payload_pos_x_range=(-0.12, 0.06),
        torso_payload_pos_z_range=(-0.04, 0.18),
    )
    env_cfg = Q1VelocityEnvCfg(num_envs=4096, reward=rew_cfg, dr=dr_cfg)
    cfg = Q1TrainCfg(
        run_name="d_group_expdr_resume",
        output_root=str(CKPT_DIR / "exp3_orig_dr"),
        device=device,
        seed=142,
        env=env_cfg,
        buffer_size=256,
        history_length=4,
        use_phase_clock_obs=False,
        align_slow_anchor=True,
        actor_uses_context=True,
        encoder=HistoryEncoderCfg(
            enabled=True, history_length=64, latent_dim=16, context_update_interval_steps=24,
            policy_anchor_sample_prob=0.85, context_smoothing_enabled=False, torque_noise_std=0.25, imu_acc_noise_std=0.15,
        ),
        fast_encoder=FastEncoderCfg(
            enabled=True, history_length=16, latent_dim=8, channels=48, kernel_size=3,
            dilations=(1, 2, 4), latent_norm="layernorm", latent_bound=4.0, torque_noise_std=0.25, imu_acc_noise_std=0.15,
        ),
        wm=Q1WorldModelLearnerCfg(
            lr=3e-4, num_batches=6, batch_size=2048, horizon=8, supervise_base_vel=True,
            nominal_error_lin_vel=0.25, nominal_error_ang_vel=0.50, consistency_loss_weight=0.01,
            consistency_delta_min=64, consistency_delta_max=128, consistency_cross_cmd_boost=2.0, fast_pred_loss_weight=0.005,
        ),
        policy=Q1PolicyLearnerCfg(
            lr=2e-4, critic_lr=3e-4, num_batches=1, batch_size=2048, horizon=24, gamma=0.99, lam=0.95,
            survival_masking=True, beta2=0.95, grad_clip_norm=1.0, grad_clip_value=0.1, critic_epochs=5,
            critic_minibatches=4, use_cuda_graph=True, enable_mirror_loss=True, mirror_loss_weight=0.5,
        ),
        amp=AMPConfig(
            enabled=True, expert_paths=DEFAULT_Q1_AMP_PATHS, mirror_augment=True,
            reward_scale=5.0, command_gating=True, gate_min_vx=0.15, gate_max_abs_vy=0.20, gate_max_abs_wz=0.50,
        ),
        sim_rts=SimRTSCfg(
            enabled=True, mix_ratio=0.50, warmup_iters=0, ramp_iters=0, rts_method="RTS_adapt_s15",
            warmup_collect_steps=48, chunk_steps=64, pad_left_steps=16, pad_right_steps=16, micro_batch_envs=1024, dtype="float64",
        ),
        replay_ratio=24.0,
        max_iterations=10650,
        warmup_collect_steps=16,
        wm_pretrain_iters=0,
        expl_noise_start=0.12,
        expl_noise_end=0.02,
        expl_noise_decay_iters=2000,
        log_interval=25,
        eval_interval=100000,
        save_interval=50,
        save_replay=False,
        use_cuda_graph=True,
        use_torch_compile=True,
        use_collection_cuda_graph=True,
        resume_from=str(DGROUP_10500_CKPT),
    )
    t0 = time.perf_counter()
    runner = Q1SuperMimicRunner(cfg)
    runner.run()
    runner.env.close()
    print(f"=== Upstream Expanded-DR Resume Done in {time.perf_counter() - t0:.1f}s ===", flush=True)


# ---------------------------------------------------------------------------
# Phase 4: Unified Dual-Simulation Evaluation (Real-Style + Ideal-SIM Matched Transitions)
# ---------------------------------------------------------------------------
def build_attribution_eval_tasks() -> list[tuple[str, str, str, str]]:
    """Return `(sim_mode, condition, suite, regime)` tuples covering Real-Style & Ideal-SIM."""
    tasks: list[tuple[str, str, str, str]] = []
    # --- A. Real-Style 200 Hz (5 paired eval seeds) ---
    # 1. Old-6 omni6 (6s x 6 presets = 66 tasks -> wait: to keep screening super crisp across 45+ ckpts,
    #    include ALL 6 old6 presets on omni60_switch + core old6 omni6 regimes + hardest old3!)
    #    Actually let's check robot-s per ckpt:
    #      - 6 old6 presets x omni60_switch (60s) = 360s
    #      - unloaded: steady30_bwd04 (30s) + rep30_ss_bwd (30s) + omni60_switch (60s) = 120s
    #      - target 2.5kg: 11 omni6 (66s) + steady30_bwd04 (30s) + rep30_ss_bwd (30s) + rep30_ss_fwd (30s) = 156s
    #      Total Real-Style = 636s x 5 seeds = 3,180 robot-s (~150s / core; across 15 cores = ~10s per ckpt!)
    #    PLUS Ideal-SIM (exact same command transitions, 1 deterministic seed or 1 clean rollout):
    #      - 6 old6 presets x omni60_switch (60s) = 360s
    #      - target 2.5kg: steady30_bwd04 + rep30_ss_bwd + rep30_ss_fwd = 90s
    #      - unloaded: steady30_bwd04 + rep30_ss_bwd = 60s
    #      Total Ideal-SIM = 510s x 1 seed = 510 robot-s (~25s / core!)
    #    Grand total per ckpt = 3,690 robot-s -> ~3 min on 1 core -> 45 ckpts on 15 cores = ONLY ~9 MINUTES!
    for cond in OLD6_CONDITIONS:
        tasks.append(("realstyle", cond, "omni60", "omni60_switch"))
        tasks.append(("realstyle", cond, "omni6", "lat_l"))
        tasks.append(("realstyle", cond, "omni6", "lat_r"))
        tasks.append(("realstyle", cond, "omni6", "bwd_04"))
        tasks.append(("realstyle", cond, "omni6", "yaw_p"))
    for reg in ("steady30_bwd04",):
        tasks.append(("realstyle", "unloaded", "steady30", reg))
    tasks.append(("realstyle", "unloaded", "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("realstyle", "unloaded", "omni60", "omni60_switch"))
    for reg in REALSTYLE_EVAL_REGIMES:
        tasks.append(("realstyle", CONDITION, "omni6", reg))
    tasks.append(("realstyle", CONDITION, "steady30", "steady30_bwd04"))
    tasks.append(("realstyle", CONDITION, "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("realstyle", CONDITION, "rep30_ss", "rep30_ss_fwd"))

    # --- B. Ideal-SIM 200 Hz (exact matched command transition schedules!) ---
    for cond in OLD6_CONDITIONS:
        tasks.append(("ideal", cond, "omni60", "omni60_switch"))
    tasks.append(("ideal", "unloaded", "steady30", "steady30_bwd04"))
    tasks.append(("ideal", "unloaded", "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("ideal", CONDITION, "steady30", "steady30_bwd04"))
    tasks.append(("ideal", CONDITION, "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("ideal", CONDITION, "rep30_ss", "rep30_ss_fwd"))
    return tasks


def discover_all_eval_checkpoints() -> list[dict[str, Any]]:
    """Collect every unique checkpoint across Baseline, reused 50/50, Exp1, Exp2, Exp3, Exp3-OrigDR."""
    entries: list[dict[str, Any]] = []

    def _add(ckpt_id: str, exp: str, group: str, wm_type: str, wm_ratio: str, ppo_ratio: str, stage: str, train_seed: int, path: Path) -> None:
        if path.exists():
            entries.append({
                "ckpt_id": ckpt_id,
                "exp": exp,
                "group": group,
                "wm_type": wm_type,
                "wm_ratio": wm_ratio,
                "ppo_ratio": ppo_ratio,
                "stage": stage,
                "train_seed": train_seed,
                "path": str(path),
            })

    # Baseline
    _add("Base_Dgroup10500", "Baseline", "D_group_10500", "WM0", "100_0", "none", "base", 0, DGROUP_10500_CKPT)
    # WM0-PPO reference (it60, it120)
    for it in (60, 120):
        _add(f"Ref_WM0_PPO50_50_it{it}_s142", "Ref_WM0", f"WM0_PPO50_50@it{it}", "WM0", "100_0", "50_50", f"it{it}", 142, PREV_PPO_CKPTS / "WM0-PPO" / f"ckpt_iter{it:03d}.pt")

    # Reused 50/50 3-seed anchors (Joint-RTS & Joint-Comp-JVP @ it30/60/120)
    for wlbl, base_dir in (("RTS", "Joint-RTS-PPO"), ("CompJVP", "Joint-Comp-JVP-PPO")):
        for s, suffix in ((142, ""), (1142, "-s1142"), (2142, "-s2142")):
            for it in PPO_SAVE_ITERS:
                _add(
                    f"Base50_50_{wlbl}_it{it}_s{s}",
                    "Reused_50_50",
                    f"{wlbl}_WM50_50_PPO50_50@it{it}",
                    wlbl, "50_50", "50_50", f"it{it}", s,
                    PREV_PPO_CKPTS / f"{base_dir}{suffix}" / f"ckpt_iter{it:03d}.pt",
                )

    # Experiment 1 checkpoints
    e1_dir = CKPT_DIR / "exp1_ppo_ratio"
    if e1_dir.exists():
        for arm_d in sorted(e1_dir.iterdir()):
            if not arm_d.is_dir():
                continue
            name = arm_d.name  # e.g. E1_RTS_PPO70_30_s142
            parts = name.split("_")
            wlbl = parts[1]
            ratio = f"{parts[2].replace('PPO', '')}_{parts[3]}"
            seed = int(parts[4].replace("s", ""))
            for it in PPO_SAVE_ITERS:
                _add(f"{name}_it{it}", "Exp1_PPO_Ratio", f"E1_{wlbl}_WM50_50_PPO{ratio}@it{it}", wlbl, "50_50", ratio, f"it{it}", seed, arm_d / f"ckpt_iter{it:03d}.pt")

    # Experiment 2 checkpoints
    e2_dir = CKPT_DIR / "exp2_wm_ratio" / "ppo"
    if e2_dir.exists():
        for arm_d in sorted(e2_dir.iterdir()):
            if not arm_d.is_dir():
                continue
            name = arm_d.name
            seed = int(name.split("_s")[-1])
            stem = name.rsplit("_s", 1)[0]
            if stem.startswith("E2_WM_"):
                # E2_WM_RTS70_30_PPO50_50 or E2_WM_CompJVP80_20_PPO50_50
                body = stem[len("E2_WM_") :].split("_PPO")[0]
                wlbl = "CompJVP" if body.startswith("CompJVP") else "RTS"
                wm_r = body[len(wlbl) :]
                ppo_r = "50_50"
                grp_base = f"E2_{wlbl}_WM{wm_r}_PPO50_50"
            else:
                # E2_BOTH_RTS80_20 or E2_BOTH_CompJVP80_20
                body = stem[len("E2_BOTH_") :]
                wlbl = "CompJVP" if body.startswith("CompJVP") else "RTS"
                wm_r = body[len(wlbl) :]
                ppo_r = wm_r
                grp_base = f"E2_BOTH_{wlbl}_{wm_r}"
            for it in PPO_SAVE_ITERS:
                _add(f"{name}_it{it}", "Exp2_WM_Ratio", f"{grp_base}@it{it}", wlbl, wm_r, ppo_r, f"it{it}", seed, arm_d / f"ckpt_iter{it:03d}.pt")

    # Experiment 3 checkpoints
    e3_dir = CKPT_DIR / "exp3_sim_cont" / "ppo"
    if e3_dir.exists():
        for arm_d in sorted(e3_dir.iterdir()):
            if not arm_d.is_dir():
                continue
            name = arm_d.name
            seed = int(name.split("_s")[-1])
            stem = name.rsplit("_s", 1)[0]
            ratio = "80_20" if "80_20" in stem else "50_50"
            wlbl = stem.replace("E3_", "").replace("_50_50", "").replace("_80_20", "")
            for it in PPO_SAVE_ITERS:
                _add(f"{name}_it{it}", "Exp3_SimCont", f"{stem}@it{it}", wlbl, ratio, ratio, f"it{it}", seed, arm_d / f"ckpt_iter{it:03d}.pt")

    # Experiment 3B: Upstream Expanded-DR Resume checkpoints
    e3dr = CKPT_DIR / "exp3_orig_dr" / "d_group_expdr_resume" / "checkpoints"
    if e3dr.exists():
        for it in (10550, 10600, 10650):
            _add(f"E3_OrigDR_Resume_it{it}_s142", "Exp3_OrigDR", f"E3_OrigDR_Resume@it{it}", "OrigDR", "online_dr", "online_bptt", f"it{it}", 142, e3dr / f"checkpoint_it{it:05d}.pt")

    return entries


def _eval_ckpt_worker(args: tuple[dict[str, Any], list[tuple[str, str, str, str]]]) -> dict[str, Any]:
    meta, tasks = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ckpt_id = meta["ckpt_id"]
    out_p = EVAL_DIR / f"eval_{ckpt_id}.json"
    if out_p.exists():
        return {"ckpt_id": ckpt_id, "skipped": True}

    t0 = time.perf_counter()
    policy = load_lightweight_policy(Path(meta["path"]), device="cpu")
    rs_cfg = RealStyleSimCfg(enabled=True)
    id_cfg = IDEAL_SIM_CFG

    # Cache models per (sim_mode, condition)
    models: dict[tuple[str, str], mujoco.MjModel] = {}
    for sm, cond, _, _ in tasks:
        if (sm, cond) not in models:
            models[(sm, cond)] = build_acceptance_mjmodel(cond, cfg=(rs_cfg if sm == "realstyle" else id_cfg), include_visuals=False)

    episodes: list[dict[str, Any]] = []
    for sm, cond, suite, reg in tasks:
        seeds = list(STAGE1_SEEDS) if sm == "realstyle" else [STAGE1_SEEDS[0]]
        cfg = rs_cfg if sm == "realstyle" else id_cfg
        eps, _ = run_batched_episodes(policy, models[(sm, cond)], cfg, cond, suite, reg, seeds)
        for e in eps:
            e["sim_mode"] = sm
            e["ckpt_id"] = ckpt_id
            e["exp"] = meta["exp"]
            e["group"] = meta["group"]
            e["wm_type"] = meta["wm_type"]
            e["wm_ratio"] = meta["wm_ratio"]
            e["ppo_ratio"] = meta["ppo_ratio"]
            e["stage"] = meta["stage"]
            e["train_seed"] = meta["train_seed"]
            episodes.append(e)

    payload = {"meta": meta, "wall_s": round(time.perf_counter() - t0, 2), "n_episodes": len(episodes), "episodes": episodes}
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload), encoding="utf-8")
    return {"ckpt_id": ckpt_id, "wall_s": payload["wall_s"], "n_episodes": len(episodes)}


def run_eval_all(
    workers: int = 15,
    only_iters: tuple[int, ...] | None = None,
    gpu_ideal_old6: bool = True,
    gpu_only: bool = False,
    gpu_key_only: bool = False,
) -> None:
    entries = discover_all_eval_checkpoints()
    if only_iters is not None:
        allow = {f"it{i}" for i in only_iters} | {"base", "it10550", "it10600", "it10650"}
        entries = [e for e in entries if e["stage"] in allow]
    tasks = build_attribution_eval_tasks()
    todo = [] if gpu_only else [e for e in entries if not (EVAL_DIR / f"eval_{e['ckpt_id']}.json").exists()]
    print(f"=== Dual-Sim Eval: total={len(entries)} ckpts, todo={len(todo)}, tasks/ckpt={len(tasks)}, workers={workers}, gpu_only={gpu_only} ===", flush=True)

    t0 = time.perf_counter()
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(workers, len(todo))) as pool:
            for idx, r in enumerate(pool.imap_unordered(_eval_ckpt_worker, [(m, tasks) for m in todo]), 1):
                if idx % 5 == 0 or idx == len(todo):
                    print(f"  [Eval Progress] {idx}/{len(todo)} done ({time.perf_counter()-t0:.1f}s) | last={r['ckpt_id']} ({r.get('wall_s', 0):.1f}s)", flush=True)

    # Also run GPU native Q1VelocityEnv Old-6 cross-check on any missing checkpoints
    if gpu_ideal_old6:
        gpu_p = EVAL_DIR / "gpu_ideal_old6_crosscheck.json"
        gpu_res: dict[str, Any] = json.loads(gpu_p.read_text(encoding="utf-8")) if gpu_p.exists() else {}
        gpu_todo = [e for e in entries if e["ckpt_id"] not in gpu_res]
        if gpu_key_only:
            key_groups = {
                "D_group_10500", "WM0_PPO50_50@it60", "WM0_PPO50_50@it120",
                "RTS_WM50_50_PPO50_50@it60", "CompJVP_WM50_50_PPO50_50@it120",
                "E1_RTS_WM50_50_PPO70_30@it120", "E1_CompJVP_WM50_50_PPO90_10@it120",
                "E2_RTS_WM90_10_PPO50_50@it60", "E2_CompJVP_WM90_10_PPO50_50@it120",
                "E2_BOTH_RTS_80_20@it120", "E2_BOTH_RTS_90_10@it120",
                "E2_BOTH_CompJVP_80_20@it120", "E2_BOTH_CompJVP_90_10@it120",
                "E3_IdealGT_PureOldGT_50_50@it60", "E3_IdealGT_PureOldGT_50_50@it120",
                "E3_IdealGT_50_50@it60", "E3_IdealGT_50_50@it120",
                "E3_RealStyleGT_50_50@it60", "E3_RealStyleGT_80_20@it60",
                "E3_OrigDR_Resume@it10550", "E3_OrigDR_Resume@it10600", "E3_OrigDR_Resume@it10650",
            }
            gpu_todo = [e for e in gpu_todo if e["group"] in key_groups and int(e["train_seed"]) in (0, 142)]
        if gpu_todo:
            print(f"  [GPU Native Q1VelocityEnv Old-6] evaluating {len(gpu_todo)} checkpoints...", flush=True)
            device = "cuda:0"
            b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
            env_cache = {p: build_shift_eval_env(b_ev.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
            for idx, m in enumerate(gpu_todo, 1):
                pl = torch.load(Path(m["path"]), map_location=device, weights_only=False)
                b_ev.actor.load_state_dict(pl["actor"])
                b_ev.dynamics.load_state_dict(pl["dynamics"])
                b_ev.latent_dynamics.load_state_dict(pl["latent_dynamics"])
                b_ev.history_encoder.load_state_dict(pl["history_encoder"])
                b_ev.fast_encoder.load_state_dict(pl["fast_encoder"])
                b_ev.actor.eval(); b_ev.dynamics.eval(); b_ev.latent_dynamics.eval()
                b_ev.history_encoder.eval(); b_ev.fast_encoder.eval()
                gpu_res[m["ckpt_id"]] = _eval_old6(b_ev, env_cache, device)
                if idx % 10 == 0 or idx == len(gpu_todo):
                    gpu_p.write_text(json.dumps(gpu_res, indent=2), encoding="utf-8")
                    print(f"    [GPU Old-6] {idx}/{len(gpu_todo)} done", flush=True)
            for item in env_cache.values():
                item[0].close()
            gpu_p.write_text(json.dumps(gpu_res, indent=2), encoding="utf-8")
    print(f"=== Dual-Sim Eval Done in {time.perf_counter()-t0:.1f}s ===", flush=True)


# ---------------------------------------------------------------------------
# Phase 5: Targeted Multi-Seed Completion (seeds 1142, 2142 for top configs)
# ---------------------------------------------------------------------------
def run_multiseed(targets: list[str], device: str = "cuda:0") -> None:
    print(f"=== Phase 5: Multi-Seed Completion (seeds=1142, 2142) for {targets} ===", flush=True)
    ctx = _load_shared_train_ctx(device)
    rts_wm_50 = SCALE_B_POSTWM / "REALSTYLE-Joint-RTS" / "ckpt_step000.pt"
    jvp_wm_50 = SCALE_B_POSTWM / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt"
    e2_wm_dir = CKPT_DIR / "exp2_wm_ratio" / "post_wm"
    e3_wm_dir = CKPT_DIR / "exp3_sim_cont" / "post_wm"

    for t in targets:
        for seed in (1142, 2142):
            if t.startswith("E1_RTS_PPO"):
                ratio = t[len("E1_RTS_PPO") :]
                nf = float(ratio.split("_")[1]) / 100.0
                _train_single_ppo_arm(
                    f"{t}_s{seed}", rts_wm_50, ctx["pools"]["rs_rts"], nf, seed, CKPT_DIR / "exp1_ppo_ratio",
                    ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                    sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
                )
            elif t.startswith("E1_CompJVP_PPO"):
                ratio = t[len("E1_CompJVP_PPO") :]
                nf = float(ratio.split("_")[1]) / 100.0
                _train_single_ppo_arm(
                    f"{t}_s{seed}", jvp_wm_50, ctx["pools"]["rs_comp"], nf, seed, CKPT_DIR / "exp1_ppo_ratio",
                    ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                    sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
                )
            elif t.startswith("E2_WM_"):
                body = t[len("E2_WM_") :].split("_PPO")[0]
                wlbl = "CompJVP" if body.startswith("CompJVP") else "RTS"
                wm_r = body[len(wlbl) :]
                pk = "rs_comp" if wlbl == "CompJVP" else "rs_rts"
                _train_single_ppo_arm(
                    f"{t}_s{seed}", e2_wm_dir / f"WM_{wlbl}_{wm_r}.pt", ctx["pools"][pk], 0.50, seed, CKPT_DIR / "exp2_wm_ratio" / "ppo",
                    ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                    sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
                )
            elif t.startswith("E2_BOTH_"):
                body = t[len("E2_BOTH_") :]
                wlbl = "CompJVP" if body.startswith("CompJVP") else "RTS"
                wm_r = body[len(wlbl) :]
                nf = float(wm_r.split("_")[1]) / 100.0
                pk = "rs_comp" if wlbl == "CompJVP" else "rs_rts"
                _train_single_ppo_arm(
                    f"{t}_s{seed}", e2_wm_dir / f"WM_{wlbl}_{wm_r}.pt", ctx["pools"][pk], nf, seed, CKPT_DIR / "exp2_wm_ratio" / "ppo",
                    ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                    sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"], device=device,
                )
            elif t.startswith("E3_"):
                wlbl = "WM_" + t[len("E3_") :]
                pure_gt = "PureOldGT" in t
                nf = 0.20 if "80_20" in t else 0.50
                pk = "ideal_gt" if "IdealGT" in t else "rs_gt"
                _train_single_ppo_arm(
                    f"{t}_s{seed}", e3_wm_dir / f"{wlbl}.pt", ctx["pools"][pk], nf, seed, CKPT_DIR / "exp3_sim_cont" / "ppo",
                    ref_bundle=ctx["ref_bundle"], rep=ctx["rep"], tmp_env=ctx["tmp_env"],
                    sim_gt_train=ctx["sim_gt_train"], sim_rts_train=ctx["sim_rts_train"],
                    pure_sim_gt_old=pure_gt, device=device,
                )
            else:
                raise ValueError(f"Unknown multiseed target={t!r}")
    ctx["tmp_env"].close()


# ---------------------------------------------------------------------------
# Phase 6: Aggregation & Structured JSON/CSV Export
# ---------------------------------------------------------------------------
def aggregate_attribution() -> dict[str, Any]:
    print("=== Aggregating Forgetting Attribution Results ===", flush=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    all_eps: list[dict[str, Any]] = []
    for p in sorted(EVAL_DIR.glob("eval_*.json")):
        all_eps.extend(json.loads(p.read_text(encoding="utf-8"))["episodes"])

    for e in all_eps:
        e["fell_pct"] = 100.0 if e["fell"] else 0.0

    # 1. Episode-level CSV
    if all_eps:
        fields = [
            "exp", "group", "ckpt_id", "wm_type", "wm_ratio", "ppo_ratio", "stage", "train_seed",
            "sim_mode", "condition", "suite", "regime", "eval_seed",
            "total_s", "surv_s", "fell", "term_reason",
            "vx_rmse_alive", "vx_rmse_pen", "vy_rmse_alive", "wz_rmse_alive", "tail_vx_rmse",
            "bwd_overshoot", "p99_abs_pitch_deg", "max_abs_pitch_deg", "min_z_m",
            "foot_width_mean_m", "foot_width_below_d0_pct", "bwd_yaw_deg_s",
            "action_rate_l2_mean", "peak_torque_nm", "torque_sat_rate_pct",
        ]
        with (TABLE_DIR / "episode_level.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for e in all_eps:
                w.writerow({k: e.get(k) for k in fields})

    # 2. Post-WM forgetting CSV
    wm_audit_p = AUDIT_DIR / "post_wm_old6_and_hard_switch_eval.json"
    wm_audit = json.loads(wm_audit_p.read_text(encoding="utf-8")) if wm_audit_p.exists() else {}
    if wm_audit:
        wm_rows = []
        for wlbl, d in wm_audit.items():
            row = {
                "wm_label": wlbl,
                "old6_gt_h1_vxy": round(d["old6_gt_all"]["h1"]["vxy"], 5),
                "old6_gt_h8_vxy": round(d["old6_gt_all"]["h8"]["vxy"], 5),
                "old6_gt_h24_vxy": round(d["old6_gt_all"]["h24"]["vxy"], 5),
                "old6_gt_h24_ang_vel": round(d["old6_gt_all"]["h24"]["ang_vel"], 5),
                "old6_rts_h24_vxy": round(d["old6_rts_all"]["h24"]["vxy"], 5),
                "hard_ideal_h1_vxy": round(d["hard_switch_ideal"]["h1"]["vxy"], 5),
                "hard_ideal_h8_vxy": round(d["hard_switch_ideal"]["h8"]["vxy"], 5),
                "hard_ideal_h24_vxy": round(d["hard_switch_ideal"]["h24"]["vxy"], 5),
                "hard_rs_h1_vxy": round(d["hard_switch_realstyle"]["h1"]["vxy"], 5),
                "hard_rs_h8_vxy": round(d["hard_switch_realstyle"]["h8"]["vxy"], 5),
                "hard_rs_h24_vxy": round(d["hard_switch_realstyle"]["h24"]["vxy"], 5),
                "tgt_rs_h1_vxy": round(d["target_holdout_realstyle_gt"]["h1"]["vxy"], 5),
                "tgt_rs_h8_vxy": round(d["target_holdout_realstyle_gt"]["h8"]["vxy"], 5),
                "tgt_rs_h24_vxy": round(d["target_holdout_realstyle_gt"]["h24"]["vxy"], 5),
                "tgt_ideal_h24_vxy": round(d["target_holdout_ideal_gt"]["h24"]["vxy"], 5),
            }
            for pn in OLD_DR_PRESETS:
                row[f"old6_{pn}_h24_vxy"] = round(d["old6_gt_per_preset"][pn]["h24"]["vxy"], 5)
            wm_rows.append(row)
        with (TABLE_DIR / "post_wm_forgetting.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(wm_rows[0].keys()))
            w.writeheader()
            w.writerows(wm_rows)

    # 3. Group summary across key attribution domains (separating train-seed vs eval-seed std!)
    gpu_p = EVAL_DIR / "gpu_ideal_old6_crosscheck.json"
    gpu_old6 = json.loads(gpu_p.read_text(encoding="utf-8")) if gpu_p.exists() else {}

    by_group_ts: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    group_meta: dict[str, dict[str, Any]] = {}
    for e in all_eps:
        g = e["group"]
        by_group_ts[g][int(e["train_seed"])].append(e)
        if g not in group_meta:
            group_meta[g] = {k: e[k] for k in ("exp", "wm_type", "wm_ratio", "ppo_ratio", "stage")}

    def _agg_slice(sub_ts: dict[int, list[dict[str, Any]]], key: str) -> dict[str, Any]:
        s_means = {}
        ev_vars = []
        for ts, eps in sorted(sub_ts.items()):
            by_es = defaultdict(list)
            for e in eps:
                v = e.get(key)
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    by_es[int(e["eval_seed"])].append(float(v))
            vals = [float(np.mean(vs)) for _, vs in sorted(by_es.items()) if vs]
            if vals:
                s_means[ts] = float(np.mean(vals))
                if len(vals) > 1:
                    ev_vars.append(float(np.var(vals, ddof=1)))
        if not s_means:
            return {"mean": None, "std_train": None, "std_eval": None, "per_seed": {}}
        arr = list(s_means.values())
        return {
            "mean": round(float(np.mean(arr)), 5),
            "std_train": round(float(np.std(arr, ddof=0)), 5) if len(arr) > 1 else 0.0,
            "std_eval": round(float(math.sqrt(np.mean(ev_vars))), 5) if ev_vars else 0.0,
            "per_seed": {str(k): round(v, 5) for k, v in s_means.items()},
        }

    domain_preds = {
        "rs_old6_omni60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni60",
        "rs_old3_stress60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] in HARD_OLD3 and e["suite"] == "omni60",
        "rs_old6_torso60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_torso_payload" and e["suite"] == "omni60",
        "rs_old6_frichigh60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_friction_high" and e["suite"] == "omni60",
        "rs_old6_arm60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_arm_payload" and e["suite"] == "omni60",
        "rs_old6_short": lambda e: e["sim_mode"] == "realstyle" and e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni6",
        "rs_unl_bwd30": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04",
        "rs_unl_rep30_bwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["regime"] == "rep30_ss_bwd",
        "rs_unl_omni60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["suite"] == "omni60",
        "rs_tgt_omni6": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["suite"] == "omni6",
        "rs_tgt_bwd30": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "steady30_bwd04",
        "rs_tgt_rep30_bwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "rep30_ss_bwd",
        "rs_tgt_rep30_fwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "rep30_ss_fwd",
        "rs_tgt_key3": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] in ("steady30_bwd04", "rep30_ss_bwd", "rep30_ss_fwd"),
        "ideal_old6_omni60": lambda e: e["sim_mode"] == "ideal" and e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni60",
        "ideal_old3_stress60": lambda e: e["sim_mode"] == "ideal" and e["condition"] in HARD_OLD3 and e["suite"] == "omni60",
        "ideal_tgt_key3": lambda e: e["sim_mode"] == "ideal" and e["condition"] == CONDITION and e["regime"] in ("steady30_bwd04", "rep30_ss_bwd", "rep30_ss_fwd"),
        "ideal_unl_bwd30": lambda e: e["sim_mode"] == "ideal" and e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04",
        **{f"rs_cond_{c}": (lambda e, cc=c: e["sim_mode"] == "realstyle" and e["condition"] == cc) for c in OLD6_CONDITIONS + ("unloaded", CONDITION)},
    }

    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for g in sorted(by_group_ts.keys()):
        gm = group_meta[g]
        g_entry: dict[str, Any] = {**gm, "n_train_seeds": len(by_group_ts[g]), "domains": {}}
        row: dict[str, Any] = {"group": g, **gm, "n_train_seeds": len(by_group_ts[g])}
        for dn, pred in domain_preds.items():
            sub_ts = {ts: [e for e in eps if pred(e)] for ts, eps in by_group_ts[g].items()}
            d_obj = {
                mk: _agg_slice(sub_ts, mk)
                for mk in ("fell_pct", "surv_s", "vx_rmse_alive", "vx_rmse_pen", "p99_abs_pitch_deg", "bwd_yaw_deg_s", "action_rate_l2_mean")
            }
            g_entry["domains"][dn] = d_obj
            if dn in ("rs_old6_omni60", "rs_old3_stress60", "rs_old6_torso60", "rs_old6_frichigh60", "rs_old6_arm60", "rs_unl_bwd30", "rs_unl_rep30_bwd", "rs_tgt_omni6", "rs_tgt_bwd30", "rs_tgt_rep30_bwd", "rs_tgt_rep30_fwd", "rs_tgt_key3", "ideal_old6_omni60", "ideal_old3_stress60", "ideal_tgt_key3"):
                row[f"{dn}_fall"] = d_obj["fell_pct"]["mean"]
                row[f"{dn}_vx_p"] = d_obj["vx_rmse_pen"]["mean"]
                if dn in ("rs_old3_stress60", "rs_tgt_bwd30", "rs_tgt_key3"):
                    row[f"{dn}_fall_tr"] = d_obj["fell_pct"]["std_train"]
                    row[f"{dn}_vx_p_tr"] = d_obj["vx_rmse_pen"]["std_train"]
                if dn == "rs_unl_bwd30":
                    row["rs_unl_bwd30_yaw"] = d_obj["bwd_yaw_deg_s"]["mean"]

        # Attach GPU Ideal Old-6 mean
        g_ckpts = sorted({e["ckpt_id"] for eps in by_group_ts[g].values() for e in eps})
        g_gpu = [gpu_old6[c] for c in g_ckpts if c in gpu_old6]
        if g_gpu:
            g_entry["gpu_ideal_old6_vx"] = round(float(np.mean([x["old6_mean_vx_rmse"] for x in g_gpu])), 5)
            g_entry["gpu_ideal_old6_fall"] = round(float(np.mean([x["old6_mean_fall_pct"] for x in g_gpu])), 3)
            row["gpu_ideal_old6_vx"] = g_entry["gpu_ideal_old6_vx"]
            row["gpu_ideal_old6_fall"] = g_entry["gpu_ideal_old6_fall"]

        summary[g] = g_entry
        csv_rows.append(row)

    if csv_rows:
        all_keys = list(dict.fromkeys(k for r in csv_rows for k in r.keys()))
        with (TABLE_DIR / "attribution_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(csv_rows)

    # 4. Per-condition Delta vs D_group_10500 CSV
    delta_rows: list[dict[str, Any]] = []
    if "D_group_10500" in summary:
        bd = summary["D_group_10500"]["domains"]
        for g, gd in summary.items():
            if g == "D_group_10500":
                continue
            for cond in OLD6_CONDITIONS + ("unloaded", CONDITION):
                dk = f"rs_cond_{cond}"
                b, x = bd[dk], gd["domains"][dk]
                if b["fell_pct"]["mean"] is None or x["fell_pct"]["mean"] is None:
                    continue
                delta_rows.append({
                    "group": g,
                    "exp": gd["exp"],
                    "condition": cond,
                    "delta_fall_pct": round(x["fell_pct"]["mean"] - b["fell_pct"]["mean"], 2),
                    "delta_vx_pen": round(x["vx_rmse_pen"]["mean"] - b["vx_rmse_pen"]["mean"], 5),
                    "rel_vx_pen_pct": round(100.0 * (x["vx_rmse_pen"]["mean"] - b["vx_rmse_pen"]["mean"]) / max(b["vx_rmse_pen"]["mean"], 1e-6), 2),
                    "delta_p99_pitch": round(x["p99_abs_pitch_deg"]["mean"] - b["p99_abs_pitch_deg"]["mean"], 2),
                })
        if delta_rows:
            with (TABLE_DIR / "per_condition_delta.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys()))
                w.writeheader()
                w.writerows(delta_rows)

    data_audit_p = AUDIT_DIR / "data_distribution_audit.json"
    master = {
        "data_distribution_audit": json.loads(data_audit_p.read_text(encoding="utf-8")) if data_audit_p.exists() else {},
        "post_wm_forgetting_audit": wm_audit,
        "group_summary": summary,
        "per_condition_delta": delta_rows,
        "n_episodes_total": len(all_eps),
    }
    (TABLE_DIR / "attribution_results.json").write_text(json.dumps(master, indent=2, default=_json_default), encoding="utf-8")
    print(f"=== Aggregation Done: {len(all_eps)} episodes, {len(summary)} groups -> {TABLE_DIR / 'attribution_results.json'} ===", flush=True)
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="Continual Learning Forgetting Attribution Study")
    ap.add_argument(
        "--phase",
        choices=("phase0_data", "exp1_ppo_ratio", "exp2_wm_ratio", "exp3_sim_cont", "exp3_orig_dr", "eval_screen", "multiseed", "aggregate"),
        required=True,
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[142])
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--only-iters", nargs="*", type=int, default=None)
    ap.add_argument("--no-gpu-old6", action="store_true")
    ap.add_argument("--gpu-old6-only", action="store_true")
    ap.add_argument("--gpu-old6-key-only", action="store_true")
    ap.add_argument("--ms-targets", nargs="+", default=[])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    STUDY_ROOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "phase0_data":
        run_phase0_data(args.device)
    elif args.phase == "exp1_ppo_ratio":
        run_exp1_ppo_ratio(args.seeds, args.device)
    elif args.phase == "exp2_wm_ratio":
        run_exp2_wm_ratio(args.seeds, args.device)
    elif args.phase == "exp3_sim_cont":
        run_exp3_sim_cont(args.seeds, args.device)
    elif args.phase == "exp3_orig_dr":
        run_exp3_orig_dr(args.device)
    elif args.phase == "eval_screen":
        run_eval_all(args.workers, tuple(args.only_iters) if args.only_iters else None, not args.no_gpu_old6, args.gpu_old6_only, args.gpu_old6_key_only)
    elif args.phase == "multiseed":
        run_multiseed(args.ms_targets, args.device)
    elif args.phase == "aggregate":
        aggregate_attribution()


if __name__ == "__main__":
    main()
