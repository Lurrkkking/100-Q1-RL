#!/usr/bin/env python3
"""Step 3 Task 2: Round 0 Baseline, Round 1 Safe Collection, Encoder LR Guard, and 3-Seed Round 1 PPO-WM.

Strictly uses Step 2.5 locked base policy & same-source Old-6 pools:
  - Base: `/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt`
  - Old-6: `/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/datasets/e_group_sym_realstyle_sim_{gt,rts}_{train_72k,val_24k}_prestep.pt`
  - JVP Bank: `/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/datasets/e_group_sym_jvp_bank_realstyle_sim_gt.pt`

Sub-phases (selectable via `--phase`):
  all         : Run all phases sequentially
  r0_collect  : Round 0 20-seed baseline + Round 1 OU=0.06 & OU=0.00 collection + identifiability audit
  enc_guard   : WM100 Encoder LR scale sweep `(1.0,1.0) / (0.1,0.2) / (0.0,0.1)` + OU=0.00 vs 0.06 retGrad H24 + it0 gate
  r1_train    : 3-seed (142, 1142, 2142) Round 1 WM100 + PPO-WM (save it60, it120)
  r1_eval     : 20-seed evaluation of all 6 Round 1 checkpoints + strict Round 1 Gate aggregation
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.continual.diagnostics import eval_wm_horizons
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.real_ingest import sha256_short
from q1_supermimic.continual.realstyle_sim import (
    RealStyleSimCfg,
    eval_target_load_jacobian_retgrad_and_gap,
)
from q1_supermimic.continual.step3_wm import Step3WMCfg, train_continual_wm_step3
from q1_supermimic.continual.trainer import save_continual_checkpoint
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from step3_eval_and_collect import (
    EVAL_SEEDS_20,
    build_round1_command_schedules,
    collect_step3_quasi_real_pool,
    eval_checkpoint_step3,
)

# ---------------------------------------------------------------------------
# Fixed Base Assets (Step 2.5 Locked)
# ---------------------------------------------------------------------------
STEP2P5_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix")
E_SYM_LOCKED_CKPT = STEP2P5_ROOT / "E_group_sym_locked.pt"
OLD6_GT_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
OLD6_RTS_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
OLD6_GT_VAL = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
OLD6_RTS_VAL = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_rts_val_24k_prestep.pt"
OLD6_JVP_BANK = STEP2P5_ROOT / "datasets" / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"

STEP3_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe")
TASK1_JSON = STEP3_ROOT / "task1_vel_select" / "task1_vel_selection_and_ingest_audit.json"
T2_DIR = STEP3_ROOT / "task2_round1"
DS_DIR = T2_DIR / "datasets"
CKPT_DIR = T2_DIR / "checkpoints"
AUDIT_DIR = T2_DIR / "audit"
for _d in (DS_DIR, CKPT_DIR, AUDIT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS: tuple[int, ...] = (142, 1142, 2142)
PPO_SAVE_ITERS: tuple[int, ...] = (60, 120)
ENC_SCALE_CANDIDATES: tuple[tuple[str, float, float], ...] = (
    ("enc_1p0_1p0", 1.0, 1.0),
    ("enc_0p1_0p2", 0.1, 0.2),
    ("enc_0p0_0p1", 0.0, 0.1),
)


def load_locked_vel_method() -> str:
    d = json.loads(TASK1_JSON.read_text(encoding="utf-8"))
    return str(d["selection_decision"]["locked_vel_method"])


def _load_pool(path: Path, prov: str, device: str) -> Any:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return build_pool_from_dict(raw, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device)


def phase_r0_and_collect(vel_method: str) -> None:
    print(f"\n=== [Task 2.1 & 2.2] Round 0 Baseline & Round 1 Collection (vel={vel_method}) ===", flush=True)
    # 1. Round 0 full 20-seed baseline of E_group_sym_locked
    r0_json = AUDIT_DIR / "round0_esym_baseline_20s.json"
    if not r0_json.exists():
        r0 = eval_checkpoint_step3(E_SYM_LOCKED_CKPT, mode="full_r1", eval_seeds=EVAL_SEEDS_20, n_workers=14)
        r0["ckpt_sha256"] = sha256_short(E_SYM_LOCKED_CKPT)
        r0_json.write_text(json.dumps(r0, indent=2), encoding="utf-8")
        print(
            f"  [Round 0 E_sym] Old6={r0['rs_old6_60s']['fall_pct']:.1f}% Old3={r0['rs_old3_60s']['fall_pct']:.1f}% "
            f"| Target Key3={r0['target_key3']['fall_pct']:.1f}% "
            f"omni60(step/ramp)={r0['metrics']['tgt_omni60_step']['fall_pct']:.1f}%/{r0['metrics']['tgt_omni60_ramp2']['fall_pct']:.1f}% "
            f"long120_mix(step/ramp)={r0['metrics']['tgt_long120_mixed_step']['fall_pct']:.1f}%/{r0['metrics']['tgt_long120_mixed_ramp2']['fall_pct']:.1f}% "
            f"long120_bwd(step/ramp)={r0['metrics']['tgt_long120_bwd_step']['fall_pct']:.1f}%/{r0['metrics']['tgt_long120_bwd_ramp2']['fall_pct']:.1f}% "
            f"| RS lat_asym={r0['rs_symmetry']['lat_asym_pct_mean']:.2f}% Unl_bwd_yaw={r0['metrics']['unl_steady30_bwd04']['abs_yaw_deg_s']:.2f}",
            flush=True,
        )
    else:
        print(f"  [Round 0] Using cached {r0_json}", flush=True)

    # 2. Collect Round 1 OU=0.06 (primary) & OU=0.00 (no-exploration control) with identical schedules
    schedules = build_round1_command_schedules()
    p_ou006 = DS_DIR / f"r1_rear2p5kg_ou006_{vel_method}_mir2x.pt"
    p_ou000 = DS_DIR / f"r1_rear2p5kg_ou000_{vel_method}_mir2x.pt"
    p_val_tgt = DS_DIR / f"rear2p5kg_val_holdout_{vel_method}.pt"

    a_ou006 = collect_step3_quasi_real_pool(
        E_SYM_LOCKED_CKPT, "rear_pendulum_2p5kg", schedules, p_ou006,
        vel_method=vel_method, sim_cfg=RealStyleSimCfg(enabled=True),
        ou_sigma=0.06, ou_clip=0.12, mirror_augment=True, base_seed=31001, n_workers=6,
    )
    a_ou000 = collect_step3_quasi_real_pool(
        E_SYM_LOCKED_CKPT, "rear_pendulum_2p5kg", schedules, p_ou000,
        vel_method=vel_method, sim_cfg=RealStyleSimCfg(enabled=True),
        ou_sigma=0.00, ou_clip=0.12, mirror_augment=True, base_seed=31001, n_workers=6,
    )
    # Independent 3 x 30s target holdout val pool (disjoint seeds) for WM0 / Post-WM H24 diagnostics
    val_scheds = [(f"val_t{i+1}", c[:1500].copy()) for i, (_, c) in enumerate(schedules[:3])]
    a_val = collect_step3_quasi_real_pool(
        E_SYM_LOCKED_CKPT, "rear_pendulum_2p5kg", val_scheds, p_val_tgt,
        vel_method=vel_method, sim_cfg=RealStyleSimCfg(enabled=True),
        ou_sigma=0.04, ou_clip=0.12, mirror_augment=False, base_seed=39001, n_workers=3,
    )

    comp = {
        "vel_method": vel_method,
        "ou006_mir2x": a_ou006,
        "ou000_mir2x": a_ou000,
        "target_val_holdout": a_val,
        "ou006_vs_ou000_summary": {
            "R2_s_h_to_a_legs12": [
                a_ou006["identifiability_loso_audit"]["collinearity_r2_legs12"],
                a_ou000["identifiability_loso_audit"]["collinearity_r2_legs12"],
            ],
            "loc_a_std_legs12": [
                a_ou006["identifiability_loso_audit"]["loc_a_std_legs12"],
                a_ou000["identifiability_loso_audit"]["loc_a_std_legs12"],
            ],
            "dvx_delta_r2": [
                a_ou006["identifiability_loso_audit"]["dvx_delta_r2"],
                a_ou000["identifiability_loso_audit"]["dvx_delta_r2"],
            ],
            "dv_shuf_drop": [
                a_ou006["identifiability_loso_audit"]["dv_shuf_drop"],
                a_ou000["identifiability_loso_audit"]["dv_shuf_drop"],
            ],
            "collection_falls": [a_ou006["collection_total_falls"], a_ou000["collection_total_falls"]],
        },
    }
    (AUDIT_DIR / "round1_collection_and_ou_audit.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")
    print(
        f"  [OU=0.06 vs 0.00] R2(s,h->a)={comp['ou006_vs_ou000_summary']['R2_s_h_to_a_legs12']} | "
        f"loc_a_std={comp['ou006_vs_ou000_summary']['loc_a_std_legs12']} | "
        f"dvx_dR2={comp['ou006_vs_ou000_summary']['dvx_delta_r2']} | "
        f"falls={comp['ou006_vs_ou000_summary']['collection_falls']} | "
        f"zero_cmd={a_ou006['zero_cmd_frac_pct']}%",
        flush=True,
    )


def phase_enc_guard(vel_method: str, device: str = "cuda:0") -> None:
    print(f"\n=== [Task 2.3] Encoder LR Scale Guard & OU=0.00 vs 0.06 retGrad H24 Pre-Check ===", flush=True)
    p_ou006 = DS_DIR / f"r1_rear2p5kg_ou006_{vel_method}_mir2x.pt"
    p_ou000 = DS_DIR / f"r1_rear2p5kg_ou000_{vel_method}_mir2x.pt"
    p_val_tgt = DS_DIR / f"rear2p5kg_val_holdout_{vel_method}.pt"

    old_gt = _load_pool(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _load_pool(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _load_pool(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    r1_ou006 = _load_pool(p_ou006, PROVENANCE_REAL_EST, device)
    r1_ou000 = _load_pool(p_ou000, PROVENANCE_REAL_EST, device)
    tgt_val = _load_pool(p_val_tgt, PROVENANCE_REAL_EST, device)
    jvp_bank = {k: v.to(device) for k, v in torch.load(OLD6_JVP_BANK, map_location="cpu", weights_only=False).items()}

    ref_bundle = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    payload_base = torch.load(E_SYM_LOCKED_CKPT, map_location="cpu", weights_only=False)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    # Pre-compute (and disk-cache) target physical retGrad H24 probe bank ONCE
    probe_cache_p = DS_DIR / "rear2p5kg_retgrad_probes_n8.pt"
    if probe_cache_p.exists():
        cached_probes = torch.load(probe_cache_p, map_location="cpu", weights_only=False)
        wm0_retgrad, cached_probes = eval_target_load_jacobian_retgrad_and_gap(
            ref_bundle, rep, tmp_env, "rear_pendulum_2p5kg", RealStyleSimCfg(enabled=True),
            cached_probes=cached_probes, device=device,
        )
    else:
        print("  [Precheck] Building cached target physical retGrad H24 probe bank (rear_pendulum_2p5kg, n=8)...", flush=True)
        wm0_retgrad, cached_probes = eval_target_load_jacobian_retgrad_and_gap(
            ref_bundle, rep, tmp_env, "rear_pendulum_2p5kg", RealStyleSimCfg(enabled=True),
            n_probes=8, device=device,
        )
        torch.save(cached_probes, probe_cache_p)
    wm0_tgt_h = eval_wm_horizons(ref_bundle, rep, tgt_val, horizons=(1, 8, 24), max_windows=256)
    wm0_old_h = eval_wm_horizons(ref_bundle, rep, old_gt_val, horizons=(1, 8, 24), max_windows=256)
    print(
        f"  [WM0 Baseline] old_H24={wm0_old_h['h24']['vxy']:.4f} | tgt_H24={wm0_tgt_h['h24']['vxy']:.4f} | "
        f"retGrad H24 cos={wm0_retgrad['return_grads_vs_target_fd']['h24']['cos_mean']:.4f}",
        flush=True,
    )

    sweep_results: dict[str, Any] = {
        "wm0_baseline": {
            "old_h24_vxy": wm0_old_h["h24"]["vxy"],
            "tgt_h24_vxy": wm0_tgt_h["h24"]["vxy"],
            "retgrad_h24_cos": wm0_retgrad["return_grads_vs_target_fd"]["h24"]["cos_mean"],
            "retgrad_h8_cos": wm0_retgrad["return_grads_vs_target_fd"]["h8"]["cos_mean"],
            "J_dvx_cos": wm0_retgrad["J_dvx_vs_target_fd"]["cos_mean"],
        },
        "candidates": {},
    }

    # Test 3 encoder LR scale tuples on OU=0.06
    for tag, f_sc, s_sc in ENC_SCALE_CANDIDATES:
        b = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
        wm_cfg = Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=142,
        )
        wm_info = train_continual_wm_step3(
            b, rep, payload_base["config"]["wm"],
            [(old_gt, 0.425), (old_rts, 0.425), (r1_ou006, 0.15)],
            wm_cfg, jvp_bank=jvp_bank, ref_bundle_for_drift=ref_bundle, drift_eval_pool=old_gt_val,
        )
        ckpt_it0 = CKPT_DIR / f"precheck_it0_{tag}_s142.pt"
        save_continual_checkpoint(payload_base, b, None, ckpt_it0, counters_update={"tag": tag})

        old_h = eval_wm_horizons(b, rep, old_gt_val, horizons=(1, 8, 24), max_windows=256)
        tgt_h = eval_wm_horizons(b, rep, tgt_val, horizons=(1, 8, 24), max_windows=256)
        rg, _ = eval_target_load_jacobian_retgrad_and_gap(
            b, rep, tmp_env, "rear_pendulum_2p5kg", RealStyleSimCfg(enabled=True),
            cached_probes=cached_probes, device=device,
        )
        it0_ev = eval_checkpoint_step3(ckpt_it0, mode="it0_old3", eval_seeds=EVAL_SEEDS_20, n_workers=14)
        a0_mse = wm_info["drift_it0"]["actor0_old_mse"]
        old3_fall = it0_ev["rs_old3_60s"]["fall_pct"]
        it0_gate_pass = bool(a0_mse < 2.5e-4 and old3_fall <= 2.0)

        rec = {
            "fast_enc_lr_scale": f_sc,
            "slow_enc_lr_scale": s_sc,
            "wm_info": wm_info,
            "old_h24_vxy": old_h["h24"]["vxy"],
            "tgt_h24_vxy": tgt_h["h24"]["vxy"],
            "retgrad_h24_cos": rg["return_grads_vs_target_fd"]["h24"]["cos_mean"],
            "retgrad_h8_cos": rg["return_grads_vs_target_fd"]["h8"]["cos_mean"],
            "J_dvx_cos": rg["J_dvx_vs_target_fd"]["cos_mean"],
            "it0_rs_old3_60s_fall_pct": old3_fall,
            "it0_gate_pass": it0_gate_pass,
            "ckpt_it0": str(ckpt_it0),
        }
        sweep_results["candidates"][tag] = rec
        print(
            f"  [{tag:12s}] dz_f={wm_info['drift_it0']['dz_fast_l2']:.4f} dz_s={wm_info['drift_it0']['dz_slow_l2']:.4f} "
            f"Actor0_MSE={a0_mse:.2e} | it0_Old3_fall={old3_fall:.1f}% | "
            f"old_H24={old_h['h24']['vxy']:.4f} tgt_H24={tgt_h['h24']['vxy']:.4f} "
            f"retGrad_H24={rec['retgrad_h24_cos']:.4f} | GATE={'PASS' if it0_gate_pass else 'FAIL'}",
            flush=True,
        )

    # Select best passing candidate by highest target retGrad H24 cosine
    passing = [(k, v) for k, v in sweep_results["candidates"].items() if v["it0_gate_pass"]]
    if passing:
        best_tag, best_v = max(passing, key=lambda kv: kv[1]["retgrad_h24_cos"])
    else:
        # Fallback to lowest Actor0_old_MSE if none pass (recorded explicitly!)
        best_tag, best_v = min(
            sweep_results["candidates"].items(), key=lambda kv: kv[1]["wm_info"]["drift_it0"]["actor0_old_mse"]
        )
    locked_f_sc = best_v["fast_enc_lr_scale"]
    locked_s_sc = best_v["slow_enc_lr_scale"]

    # Also compare OU=0.00 (no-exploration control) under the exact locked encoder scale for Task 2.2!
    b_ou0 = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    wm_cfg_ou0 = Step3WMCfg(
        wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
        fast_enc_lr_scale=locked_f_sc, slow_enc_lr_scale=locked_s_sc,
        real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
        lam_jvp=0.05, seed=142,
    )
    wm_info_ou0 = train_continual_wm_step3(
        b_ou0, rep, payload_base["config"]["wm"],
        [(old_gt, 0.425), (old_rts, 0.425), (r1_ou000, 0.15)],
        wm_cfg_ou0, jvp_bank=jvp_bank, ref_bundle_for_drift=ref_bundle, drift_eval_pool=old_gt_val,
    )
    tgt_h_ou0 = eval_wm_horizons(b_ou0, rep, tgt_val, horizons=(1, 8, 24), max_windows=256)
    rg_ou0, _ = eval_target_load_jacobian_retgrad_and_gap(
        b_ou0, rep, tmp_env, "rear_pendulum_2p5kg", RealStyleSimCfg(enabled=True),
        cached_probes=cached_probes, device=device,
    )
    sweep_results["ou000_control_at_locked_scale"] = {
        "fast_enc_lr_scale": locked_f_sc,
        "slow_enc_lr_scale": locked_s_sc,
        "tgt_h24_vxy": tgt_h_ou0["h24"]["vxy"],
        "retgrad_h24_cos": rg_ou0["return_grads_vs_target_fd"]["h24"]["cos_mean"],
        "retgrad_h8_cos": rg_ou0["return_grads_vs_target_fd"]["h8"]["cos_mean"],
        "J_dvx_cos": rg_ou0["J_dvx_vs_target_fd"]["cos_mean"],
        "drift_it0": wm_info_ou0["drift_it0"],
    }
    sweep_results["locked_wm_enc_config"] = {
        "selected_tag": best_tag,
        "any_gate_pass": len(passing) > 0,
        "fast_enc_lr_scale": locked_f_sc,
        "slow_enc_lr_scale": locked_s_sc,
    }
    print(
        f"\n>>> LOCKED WM ENCODER SCALE: {best_tag} (fast={locked_f_sc}, slow={locked_s_sc}) | "
        f"OU=0.06 retGrad_H24={best_v['retgrad_h24_cos']:.4f} vs OU=0.00 retGrad_H24={rg_ou0['return_grads_vs_target_fd']['h24']['cos_mean']:.4f} <<<",
        flush=True,
    )
    (AUDIT_DIR / "task2_encoder_guard_and_ou_retgrad.json").write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
    tmp_env.close()


def phase_r1_train(vel_method: str, device: str = "cuda:0") -> None:
    guard = json.loads((AUDIT_DIR / "task2_encoder_guard_and_ou_retgrad.json").read_text(encoding="utf-8"))
    f_sc = float(guard["locked_wm_enc_config"]["fast_enc_lr_scale"])
    s_sc = float(guard["locked_wm_enc_config"]["slow_enc_lr_scale"])
    print(f"\n=== [Task 2.4] Round 1 Training (3 seeds, fast_sc={f_sc}, slow_sc={s_sc}, vel={vel_method}) ===", flush=True)

    p_ou006 = DS_DIR / f"r1_rear2p5kg_ou006_{vel_method}_mir2x.pt"
    old_gt = _load_pool(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _load_pool(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _load_pool(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    r1_new = _load_pool(p_ou006, PROVENANCE_REAL_EST, device)
    jvp_bank = {k: v.to(device) for k, v in torch.load(OLD6_JVP_BANK, map_location="cpu", weights_only=False).items()}

    ref_bundle = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    payload_base = torch.load(E_SYM_LOCKED_CKPT, map_location="cpu", weights_only=False)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    train_summary: dict[str, Any] = {
        "vel_method": vel_method,
        "fast_enc_lr_scale": f_sc,
        "slow_enc_lr_scale": s_sc,
        "seeds": {},
    }

    for seed in TRAIN_SEEDS:
        print(f"\n--- Round 1 Seed {seed} ---", flush=True)
        b = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
        wm_cfg = Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=int(seed),
        )
        wm_info = train_continual_wm_step3(
            b, rep, payload_base["config"]["wm"],
            [(old_gt, 0.425), (old_rts, 0.425), (r1_new, 0.15)],
            wm_cfg, jvp_bank=jvp_bank, ref_bundle_for_drift=ref_bundle, drift_eval_pool=old_gt_val,
        )
        wm_ckpt = CKPT_DIR / f"r1_postwm_s{seed}.pt"
        save_continual_checkpoint(payload_base, b, None, wm_ckpt, counters_update={"round": 1, "seed": seed})

        ppo_cfg = PPOWMCfg(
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
            actor_lr=3e-5,
            critic_lr=3e-4,
            lr_min=1e-6,
            min_actor_lr=1e-6,
            lr_max=2e-4,
            max_actor_lr=1e-4,
            desired_kl=0.008,
            kl_mode="max_sub",
            entropy_coef=0.0,
            anchor_weight=2.0,
            anchor_batch=512,
            anchor_sim_rts_fraction=0.50,
            new_start_fraction=0.15,
            sim_rts_start_fraction=0.425,
            new_cmd_switch_prob=0.0,
            log_all_iters=True,
            use_torch_compile=True,
            seed=int(seed),
        )

        saved_paths: dict[str, str] = {}

        def _cb(it: int, cur_b, cur_critic, stats: dict[str, Any], _s=seed) -> str:
            p = CKPT_DIR / f"r1_ppo_it{it:03d}_s{_s}.pt"
            save_continual_checkpoint(payload_base, cur_b, cur_critic, p, counters_update={"round": 1, "seed": _s, "iter": it})
            saved_paths[f"it{it}"] = str(p)
            print(f"  [R1 s{_s} it{it}] saved {p.name} (wall={stats['train_wall_s']:.1f}s)", flush=True)
            return str(p)

        ppo_res = train_ppo_wm(
            b, ref_bundle, rep, tmp_env, payload_base,
            old_gt, r1_new, ppo_cfg, sim_rts_pool=old_rts,
            save_iters=PPO_SAVE_ITERS, save_callback=_cb,
        )
        logs = ppo_res["ppo_log"]
        kl_new_vals = [x["kl_new"] for x in logs]
        kl_old_vals = [x["kl_old"] for x in logs]
        lr_vals = [x["actor_lr"] for x in logs]
        print(
            f"  [R1 s{seed} Done] wall={ppo_res['train_wall_s']:.1f}s | "
            f"kl_old(mean/max)={np.mean(kl_old_vals):.4f}/{np.max(kl_old_vals):.4f} | "
            f"kl_new(mean/max)={np.mean(kl_new_vals):.4f}/{np.max(kl_new_vals):.4f} | "
            f"actor_lr(min/end)={np.min(lr_vals):.2e}/{lr_vals[-1]:.2e}",
            flush=True,
        )
        train_summary["seeds"][str(seed)] = {
            "wm_ckpt": str(wm_ckpt),
            "wm_info": wm_info,
            "ppo_ckpts": saved_paths,
            "train_wall_s": ppo_res["train_wall_s"],
            "peak_vram_mb": ppo_res["peak_vram_mb"],
            "kl_summary": {
                "kl_old_mean": round(float(np.mean(kl_old_vals)), 5),
                "kl_old_max": round(float(np.max(kl_old_vals)), 5),
                "kl_new_mean": round(float(np.mean(kl_new_vals)), 5),
                "kl_new_max": round(float(np.max(kl_new_vals)), 5),
                "actor_lr_min": float(np.min(lr_vals)),
                "actor_lr_end": float(lr_vals[-1]),
            },
            "ppo_logs_sparse": [x for x in logs if x["iter"] in (1, 10, 20, 40, 60, 80, 100, 120)],
        }

    (AUDIT_DIR / "round1_train_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    tmp_env.close()


def phase_r1_eval() -> None:
    print("\n=== [Task 2.4] Round 1 20-Seed Evaluation & Gate Judgment ===", flush=True)
    eval_all: dict[str, Any] = {"per_iter": {}}
    for it in PPO_SAVE_ITERS:
        per_seed: dict[str, Any] = {}
        for seed in TRAIN_SEEDS:
            ckpt = CKPT_DIR / f"r1_ppo_it{it:03d}_s{seed}.pt"
            cache_p = AUDIT_DIR / f"eval20_r1_it{it:03d}_s{seed}.json"
            if cache_p.exists():
                ev = json.loads(cache_p.read_text(encoding="utf-8"))
            else:
                ev = eval_checkpoint_step3(ckpt, mode="full_r1", eval_seeds=EVAL_SEEDS_20, n_workers=14)
                ev["ckpt_sha256"] = sha256_short(ckpt)
                cache_p.write_text(json.dumps(ev, indent=2), encoding="utf-8")
            per_seed[str(seed)] = ev
            print(
                f"  [R1 it{it:03d} s{seed}] Old6={ev['rs_old6_60s']['fall_pct']:.1f}% "
                f"Old3={ev['rs_old3_60s']['fall_pct']:.1f}% | Key3={ev['target_key3']['fall_pct']:.1f}% "
                f"omni60(step/ramp)={ev['metrics']['tgt_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_omni60_ramp2']['fall_pct']:.1f}% "
                f"long120_mix(step/ramp)={ev['metrics']['tgt_long120_mixed_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_long120_mixed_ramp2']['fall_pct']:.1f}% "
                f"| Unl120={ev['metrics']['unl_long120_mixed']['fall_pct']:.1f}% "
                f"lat_asym={ev['rs_symmetry']['lat_asym_pct_mean']:.2f}% bwd_yaw={ev['metrics']['unl_steady30_bwd04']['abs_yaw_deg_s']:.2f}",
                flush=True,
            )

        def _ms(vals: list[float]) -> dict[str, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), 3),
                "std_train": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
                "per_seed": [round(float(x), 3) for x in vals],
            }

        s_list = [per_seed[str(s)] for s in TRAIN_SEEDS]
        agg = {
            "rs_old6_60s_fall_pct": _ms([e["rs_old6_60s"]["fall_pct"] for e in s_list]),
            "rs_old3_60s_fall_pct": _ms([e["rs_old3_60s"]["fall_pct"] for e in s_list]),
            "target_key3_fall_pct": _ms([e["target_key3"]["fall_pct"] for e in s_list]),
            "tgt_steady30_bwd04_fall_pct": _ms([e["metrics"]["tgt_steady30_bwd04"]["fall_pct"] for e in s_list]),
            "tgt_rep30_ss_bwd_fall_pct": _ms([e["metrics"]["tgt_rep30_ss_bwd"]["fall_pct"] for e in s_list]),
            "tgt_rep30_ss_fwd_fall_pct": _ms([e["metrics"]["tgt_rep30_ss_fwd"]["fall_pct"] for e in s_list]),
            "tgt_omni60_step_fall_pct": _ms([e["metrics"]["tgt_omni60_step"]["fall_pct"] for e in s_list]),
            "tgt_omni60_ramp2_fall_pct": _ms([e["metrics"]["tgt_omni60_ramp2"]["fall_pct"] for e in s_list]),
            "tgt_long120_mixed_step_fall_pct": _ms([e["metrics"]["tgt_long120_mixed_step"]["fall_pct"] for e in s_list]),
            "tgt_long120_mixed_ramp2_fall_pct": _ms([e["metrics"]["tgt_long120_mixed_ramp2"]["fall_pct"] for e in s_list]),
            "tgt_long120_bwd_step_fall_pct": _ms([e["metrics"]["tgt_long120_bwd_step"]["fall_pct"] for e in s_list]),
            "tgt_long120_bwd_ramp2_fall_pct": _ms([e["metrics"]["tgt_long120_bwd_ramp2"]["fall_pct"] for e in s_list]),
            "unl_long120_fall_pct": _ms([e["metrics"]["unl_long120_mixed"]["fall_pct"] for e in s_list]),
            "rs_lat_asym_pct": _ms([e["rs_symmetry"]["lat_asym_pct_mean"] for e in s_list]),
            "unl_bwd30_abs_yaw_deg_s": _ms([e["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"] for e in s_list]),
        }
        gates = {
            "old6_le_2pct_std_le_3pct": bool(agg["rs_old6_60s_fall_pct"]["mean"] <= 2.0 and agg["rs_old6_60s_fall_pct"]["std_train"] <= 3.0),
            "old3_le_2pct_std_le_3pct": bool(agg["rs_old3_60s_fall_pct"]["mean"] <= 2.0 and agg["rs_old3_60s_fall_pct"]["std_train"] <= 3.0),
            "target_key3_le_5pct": bool(agg["target_key3_fall_pct"]["mean"] <= 5.0),
            "unl_long120_0pct": bool(agg["unl_long120_fall_pct"]["mean"] == 0.0),
            "rs_lat_asym_le_3pct": bool(agg["rs_lat_asym_pct"]["mean"] <= 3.0),
            "unl_bwd_yaw_le_0p8": bool(agg["unl_bwd30_abs_yaw_deg_s"]["mean"] <= 0.8),
        }
        gates["all_round1_gates_pass"] = all(gates.values())
        eval_all["per_iter"][f"it{it}"] = {"aggregate": agg, "gates": gates, "per_seed_files": {str(s): str(AUDIT_DIR / f"eval20_r1_it{it:03d}_s{s}.json") for s in TRAIN_SEEDS}}
        print(
            f"\n>>> [R1 it{it} AGG] Old6={agg['rs_old6_60s_fall_pct']['mean']:.2f}±{agg['rs_old6_60s_fall_pct']['std_train']:.2f}% | "
            f"Old3={agg['rs_old3_60s_fall_pct']['mean']:.2f}±{agg['rs_old3_60s_fall_pct']['std_train']:.2f}% | "
            f"Key3={agg['target_key3_fall_pct']['mean']:.2f}±{agg['target_key3_fall_pct']['std_train']:.2f}% | "
            f"Unl120={agg['unl_long120_fall_pct']['mean']:.2f}% | lat_asym={agg['rs_lat_asym_pct']['mean']:.2f}% | "
            f"bwd_yaw={agg['unl_bwd30_abs_yaw_deg_s']['mean']:.2f} | ALL_PASS={gates['all_round1_gates_pass']} <<<",
            flush=True,
        )

    # Pick best Round 1 checkpoint for Round 2 deployment (prefer passing iter, lowest Key3 + omni60_ramp2 + Old3)
    best_it = max(
        PPO_SAVE_ITERS,
        key=lambda it: (
            int(eval_all["per_iter"][f"it{it}"]["gates"]["all_round1_gates_pass"]),
            -eval_all["per_iter"][f"it{it}"]["aggregate"]["target_key3_fall_pct"]["mean"]
            - 0.5 * eval_all["per_iter"][f"it{it}"]["aggregate"]["tgt_omni60_ramp2_fall_pct"]["mean"]
            - 2.0 * eval_all["per_iter"][f"it{it}"]["aggregate"]["rs_old3_60s_fall_pct"]["mean"],
        ),
    )
    # Pick best seed within best_it for Round 2 on-policy data collection
    s_scores = []
    for s in TRAIN_SEEDS:
        ev = json.loads((AUDIT_DIR / f"eval20_r1_it{best_it:03d}_s{s}.json").read_text(encoding="utf-8"))
        sc = ev["target_key3"]["fall_pct"] + 0.5 * ev["metrics"]["tgt_omni60_ramp2"]["fall_pct"] + 2.0 * ev["rs_old3_60s"]["fall_pct"]
        s_scores.append((sc, s))
    best_seed = min(s_scores)[1]
    eval_all["selected_r1_for_r2"] = {
        "iter": int(best_it),
        "seed": int(best_seed),
        "ckpt": str(CKPT_DIR / f"r1_ppo_it{best_it:03d}_s{best_seed}.pt"),
        "all_round1_gates_pass": eval_all["per_iter"][f"it{best_it}"]["gates"]["all_round1_gates_pass"],
    }
    (AUDIT_DIR / "round1_eval20_summary.json").write_text(json.dumps(eval_all, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "r0_collect", "enc_guard", "r1_train", "r1_eval"])
    args = ap.parse_args()
    vel_method = load_locked_vel_method()
    if args.phase in ("all", "r0_collect"):
        phase_r0_and_collect(vel_method)
    if args.phase in ("all", "enc_guard"):
        phase_enc_guard(vel_method)
    if args.phase in ("all", "r1_train"):
        phase_r1_train(vel_method)
    if args.phase in ("all", "r1_eval"):
        phase_r1_eval()


if __name__ == "__main__":
    main()
