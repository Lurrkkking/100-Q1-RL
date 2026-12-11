#!/usr/bin/env python3
"""Step 3 Task 3: Round 2 High-Dynamic Extension, OOD Hardware Mismatch (Ext A), & Sequential Multi-Payload (Ext B).

Phases (`--phase`):
  r2_collect_train_eval : Round 2 5x42s collection + 3-seed from E_sym + warm-start comparison + 20-seed dual-protocol eval
  ext_a_ood             : OOD_Hardware_Rear2p5kg (15ms delay, 16ms lag, knee kp 0.62/0.70, fric 2.4Nm, 17Hz ring)
  ext_b_multiload       : Sequential Front-Pendulum-Coll 2.5kg starting from Round 2 with dual anchors (Old-6->E_sym, Rear->R2)
  all                   : Run all three sequentially
"""
from __future__ import annotations

import argparse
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

from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.real_ingest import sha256_short
from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg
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
    build_front_coll_4min_schedules,
    build_nominal_anchor_1p5min_schedules,
    build_round1_command_schedules,
    build_round2_high_dynamic_schedules,
    collect_step3_quasi_real_pool,
    eval_checkpoint_step3,
    make_ood_hardware_cfg,
    merge_pool_dicts_disjoint,
)

STEP2P5_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix")
E_SYM_LOCKED_CKPT = STEP2P5_ROOT / "E_group_sym_locked.pt"
OLD6_GT_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
OLD6_RTS_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
OLD6_GT_VAL = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
OLD6_JVP_BANK = STEP2P5_ROOT / "datasets" / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"

STEP3_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe")
TASK1_JSON = STEP3_ROOT / "task1_vel_select" / "task1_vel_selection_and_ingest_audit.json"
T2_DIR = STEP3_ROOT / "task2_round1"
T3_DIR = STEP3_ROOT / "task3_r2_ood_multiload"
DS_DIR = T3_DIR / "datasets"
CKPT_DIR = T3_DIR / "checkpoints"
AUDIT_DIR = T3_DIR / "audit"
for _d in (DS_DIR, CKPT_DIR, AUDIT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TRAIN_SEEDS: tuple[int, ...] = (142, 1142, 2142)
PPO_SAVE_ITERS: tuple[int, ...] = (60, 120)


def _load_locked_configs() -> tuple[str, float, float, Path]:
    t1 = json.loads(TASK1_JSON.read_text(encoding="utf-8"))
    vel_method = str(t1["selection_decision"]["locked_vel_method"])
    guard = json.loads((T2_DIR / "audit" / "task2_encoder_guard_and_ou_retgrad.json").read_text(encoding="utf-8"))
    f_sc = float(guard["locked_wm_enc_config"]["fast_enc_lr_scale"])
    s_sc = float(guard["locked_wm_enc_config"]["slow_enc_lr_scale"])
    r1_ev = json.loads((T2_DIR / "audit" / "round1_eval20_summary.json").read_text(encoding="utf-8"))
    r1_best = Path(r1_ev["selected_r1_for_r2"]["ckpt"])
    return vel_method, f_sc, s_sc, r1_best


def _load_pool(path: Path, prov: str, device: str) -> Any:
    raw = torch.load(path, map_location="cpu", weights_only=False)
    return build_pool_from_dict(raw, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device)


def _make_ppo_cfg(
    *,
    new_frac: float,
    sim_rts_frac: float,
    seed: int,
    actor_lr: float = 3e-5,
) -> PPOWMCfg:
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
        actor_lr=actor_lr,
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
        new_start_fraction=new_frac,
        sim_rts_start_fraction=sim_rts_frac,
        new_cmd_switch_prob=0.0,
        log_all_iters=True,
        use_torch_compile=True,
        seed=int(seed),
    )


def phase_round2(vel_method: str, f_sc: float, s_sc: float, r1_best_ckpt: Path, device: str = "cuda:0") -> Path:
    print(f"\n=== [Task 3.1] Round 2 High-Dynamic Extension (deploy={r1_best_ckpt.name}, vel={vel_method}) ===", flush=True)
    p_r1 = T2_DIR / "datasets" / f"r1_rear2p5kg_ou006_{vel_method}_mir2x.pt"
    p_r2_raw = DS_DIR / f"r2_rear2p5kg_highdyn_ou005_{vel_method}_mir2x.pt"
    p_r1r2_merged = DS_DIR / f"r1_plus_r2_rear2p5kg_{vel_method}_mir2x.pt"

    r2_col_audit = collect_step3_quasi_real_pool(
        r1_best_ckpt, "rear_pendulum_2p5kg", build_round2_high_dynamic_schedules(), p_r2_raw,
        vel_method=vel_method, sim_cfg=RealStyleSimCfg(enabled=True),
        ou_sigma=0.05, ou_clip=0.12, mirror_augment=True, base_seed=42001, n_workers=5,
    )
    merge_audit = merge_pool_dicts_disjoint([p_r1, p_r2_raw], p_r1r2_merged)
    print(
        f"  [R2 Collect] falls={r2_col_audit['collection_total_falls']} | "
        f"R2 valid={r2_col_audit['seam_and_contract_audit']['valid_frames']} | "
        f"R1+R2 merged valid={merge_audit['seam_and_contract_audit']['valid_frames']} "
        f"zero_leak={merge_audit['seam_and_contract_audit']['zero_leak_pass']}",
        flush=True,
    )

    old_gt = _load_pool(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _load_pool(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _load_pool(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    r1r2_pool = _load_pool(p_r1r2_merged, PROVENANCE_REAL_EST, device)
    jvp_bank = {k: v.to(device) for k, v in torch.load(OLD6_JVP_BANK, map_location="cpu", weights_only=False).items()}

    ref_esym = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    payload_esym = torch.load(E_SYM_LOCKED_CKPT, map_location="cpu", weights_only=False)
    payload_r1 = torch.load(r1_best_ckpt, map_location="cpu", weights_only=False)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_esym.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    train_log: dict[str, Any] = {
        "r1_deploy_ckpt": str(r1_best_ckpt),
        "r2_collect_audit": r2_col_audit,
        "r1r2_merge_audit": merge_audit,
        "from_esym_seeds": {},
        "from_r1_warmstart_s142": {},
    }

    # 1. Primary Round 2: 3 seeds starting from E_group_sym_locked.pt
    for seed in TRAIN_SEEDS:
        print(f"\n--- Round 2 (from E_sym) Seed {seed} ---", flush=True)
        b = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
        wm_cfg = Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=int(seed) + 200,
        )
        wm_info = train_continual_wm_step3(
            b, rep, payload_esym["config"]["wm"],
            [(old_gt, 0.425), (old_rts, 0.425), (r1r2_pool, 0.15)],
            wm_cfg, jvp_bank=jvp_bank, ref_bundle_for_drift=ref_esym, drift_eval_pool=old_gt_val,
        )
        saved: dict[str, str] = {}

        def _cb(it: int, cur_b, cur_critic, stats: dict[str, Any], _s=seed) -> str:
            p = CKPT_DIR / f"r2_from_esym_it{it:03d}_s{_s}.pt"
            save_continual_checkpoint(payload_esym, cur_b, cur_critic, p, counters_update={"round": 2, "init": "esym", "seed": _s, "iter": it})
            saved[f"it{it}"] = str(p)
            return str(p)

        ppo_res = train_ppo_wm(
            b, ref_esym, rep, tmp_env, payload_esym,
            old_gt, r1r2_pool, _make_ppo_cfg(new_frac=0.15, sim_rts_frac=0.425, seed=seed + 200),
            sim_rts_pool=old_rts, save_iters=PPO_SAVE_ITERS, save_callback=_cb,
        )
        train_log["from_esym_seeds"][str(seed)] = {
            "wm_info": wm_info, "ckpts": saved, "train_wall_s": ppo_res["train_wall_s"],
        }

    # 2. Warm-start comparison: starting from Round 1 passing checkpoint (seed=142)
    print(f"\n--- Round 2 Warm-Start Comparison (from {r1_best_ckpt.name}) Seed 142 ---", flush=True)
    b_ws = load_checkpoint_bundle(r1_best_ckpt, device=device)
    wm_info_ws = train_continual_wm_step3(
        b_ws, rep, payload_r1["config"]["wm"],
        [(old_gt, 0.425), (old_rts, 0.425), (r1r2_pool, 0.15)],
        Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=342,
        ),
        jvp_bank=jvp_bank, ref_bundle_for_drift=ref_esym, drift_eval_pool=old_gt_val,
    )
    saved_ws: dict[str, str] = {}

    def _cb_ws(it: int, cur_b, cur_critic, stats: dict[str, Any]) -> str:
        p = CKPT_DIR / f"r2_warmstart_from_r1_it{it:03d}_s142.pt"
        save_continual_checkpoint(payload_r1, cur_b, cur_critic, p, counters_update={"round": 2, "init": "r1_warmstart", "seed": 142, "iter": it})
        saved_ws[f"it{it}"] = str(p)
        return str(p)

    ppo_ws = train_ppo_wm(
        b_ws, ref_esym, rep, tmp_env, payload_r1,
        old_gt, r1r2_pool, _make_ppo_cfg(new_frac=0.15, sim_rts_frac=0.425, seed=342),
        sim_rts_pool=old_rts, save_iters=PPO_SAVE_ITERS, save_callback=_cb_ws,
    )
    train_log["from_r1_warmstart_s142"] = {
        "wm_info": wm_info_ws, "ckpts": saved_ws, "train_wall_s": ppo_ws["train_wall_s"],
    }
    tmp_env.close()

    # 3. 20-seed Dual-Protocol Evaluation (instant step AND 2.0 m/s^2 ramp)
    print("\n=== [Task 3.1] Round 2 20-Seed Dual-Protocol Evaluation ===", flush=True)
    eval_r2: dict[str, Any] = {"from_esym": {}, "warmstart_s142": {}}

    for it in PPO_SAVE_ITERS:
        s_evs = []
        for seed in TRAIN_SEEDS:
            ckpt = CKPT_DIR / f"r2_from_esym_it{it:03d}_s{seed}.pt"
            ev = eval_checkpoint_step3(ckpt, mode="full_r1", eval_seeds=EVAL_SEEDS_20, n_workers=14)
            ev["ckpt_sha256"] = sha256_short(ckpt)
            (AUDIT_DIR / f"eval20_r2_esym_it{it:03d}_s{seed}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
            s_evs.append((seed, ev))
            print(
                f"  [R2-Esym it{it:03d} s{seed}] Old3={ev['rs_old3_60s']['fall_pct']:.1f}% | Key3={ev['target_key3']['fall_pct']:.1f}% | "
                f"omni60(step/ramp)={ev['metrics']['tgt_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_omni60_ramp2']['fall_pct']:.1f}% | "
                f"long120_mix(step/ramp)={ev['metrics']['tgt_long120_mixed_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_long120_mixed_ramp2']['fall_pct']:.1f}% | "
                f"long120_bwd(step/ramp)={ev['metrics']['tgt_long120_bwd_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_long120_bwd_ramp2']['fall_pct']:.1f}%",
                flush=True,
            )

        def _ms(vals: list[float]) -> dict[str, Any]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), 3),
                "std_train": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
                "per_seed": [round(float(x), 3) for x in vals],
            }

        evs_only = [e for _, e in s_evs]
        agg = {
            "rs_old6_60s_fall_pct": _ms([e["rs_old6_60s"]["fall_pct"] for e in evs_only]),
            "rs_old3_60s_fall_pct": _ms([e["rs_old3_60s"]["fall_pct"] for e in evs_only]),
            "target_key3_fall_pct": _ms([e["target_key3"]["fall_pct"] for e in evs_only]),
            "tgt_omni60_step_fall_pct": _ms([e["metrics"]["tgt_omni60_step"]["fall_pct"] for e in evs_only]),
            "tgt_omni60_step_surv_s": _ms([e["metrics"]["tgt_omni60_step"]["surv_s_mean"] for e in evs_only]),
            "tgt_omni60_ramp2_fall_pct": _ms([e["metrics"]["tgt_omni60_ramp2"]["fall_pct"] for e in evs_only]),
            "tgt_omni60_ramp2_surv_s": _ms([e["metrics"]["tgt_omni60_ramp2"]["surv_s_mean"] for e in evs_only]),
            "tgt_long120_mixed_step_fall_pct": _ms([e["metrics"]["tgt_long120_mixed_step"]["fall_pct"] for e in evs_only]),
            "tgt_long120_mixed_step_surv_s": _ms([e["metrics"]["tgt_long120_mixed_step"]["surv_s_mean"] for e in evs_only]),
            "tgt_long120_mixed_ramp2_fall_pct": _ms([e["metrics"]["tgt_long120_mixed_ramp2"]["fall_pct"] for e in evs_only]),
            "tgt_long120_mixed_ramp2_surv_s": _ms([e["metrics"]["tgt_long120_mixed_ramp2"]["surv_s_mean"] for e in evs_only]),
            "tgt_long120_bwd_step_fall_pct": _ms([e["metrics"]["tgt_long120_bwd_step"]["fall_pct"] for e in evs_only]),
            "tgt_long120_bwd_step_surv_s": _ms([e["metrics"]["tgt_long120_bwd_step"]["surv_s_mean"] for e in evs_only]),
            "tgt_long120_bwd_ramp2_fall_pct": _ms([e["metrics"]["tgt_long120_bwd_ramp2"]["fall_pct"] for e in evs_only]),
            "tgt_long120_bwd_ramp2_surv_s": _ms([e["metrics"]["tgt_long120_bwd_ramp2"]["surv_s_mean"] for e in evs_only]),
            "unl_long120_fall_pct": _ms([e["metrics"]["unl_long120_mixed"]["fall_pct"] for e in evs_only]),
            "rs_lat_asym_pct": _ms([e["rs_symmetry"]["lat_asym_pct_mean"] for e in evs_only]),
            "unl_bwd30_abs_yaw_deg_s": _ms([e["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"] for e in evs_only]),
        }
        eval_r2["from_esym"][f"it{it}"] = agg

        # Warm-start eval
        ckpt_ws = CKPT_DIR / f"r2_warmstart_from_r1_it{it:03d}_s142.pt"
        ev_ws = eval_checkpoint_step3(ckpt_ws, mode="full_r1", eval_seeds=EVAL_SEEDS_20, n_workers=14)
        ev_ws["ckpt_sha256"] = sha256_short(ckpt_ws)
        (AUDIT_DIR / f"eval20_r2_warmstart_it{it:03d}_s142.json").write_text(json.dumps(ev_ws, indent=2), encoding="utf-8")
        eval_r2["warmstart_s142"][f"it{it}"] = ev_ws
        print(
            f"  [R2-WarmStart it{it:03d} s142] Old3={ev_ws['rs_old3_60s']['fall_pct']:.1f}% | Key3={ev_ws['target_key3']['fall_pct']:.1f}% | "
            f"omni60(step/ramp)={ev_ws['metrics']['tgt_omni60_step']['fall_pct']:.1f}%/{ev_ws['metrics']['tgt_omni60_ramp2']['fall_pct']:.1f}% | "
            f"long120_mix(step/ramp)={ev_ws['metrics']['tgt_long120_mixed_step']['fall_pct']:.1f}%/{ev_ws['metrics']['tgt_long120_mixed_ramp2']['fall_pct']:.1f}%",
            flush=True,
        )

    # Select best Round 2 checkpoint (passing Old3<=2.0%, lowest Target omni60_step + omni60_ramp2 + long120_ramp2)
    best_candidates = []
    for it in PPO_SAVE_ITERS:
        for seed in TRAIN_SEEDS:
            ev = json.loads((AUDIT_DIR / f"eval20_r2_esym_it{it:03d}_s{seed}.json").read_text(encoding="utf-8"))
            ok = int(ev["rs_old3_60s"]["fall_pct"] <= 2.0 and ev["target_key3"]["fall_pct"] <= 5.0)
            sc = (
                ev["target_key3"]["fall_pct"]
                + ev["metrics"]["tgt_omni60_ramp2"]["fall_pct"]
                + 0.5 * ev["metrics"]["tgt_omni60_step"]["fall_pct"]
                + 0.5 * ev["metrics"]["tgt_long120_mixed_ramp2"]["fall_pct"]
                + 2.0 * ev["rs_old3_60s"]["fall_pct"]
            )
            best_candidates.append((ok, -sc, it, seed, CKPT_DIR / f"r2_from_esym_it{it:03d}_s{seed}.pt"))
    best_candidates.sort(reverse=True)
    _, _, b_it, b_seed, r2_best_ckpt = best_candidates[0]

    eval_r2["train_log"] = train_log
    eval_r2["selected_r2_best"] = {
        "iter": int(b_it),
        "seed": int(b_seed),
        "ckpt": str(r2_best_ckpt),
        "ckpt_sha256": sha256_short(r2_best_ckpt),
    }
    (AUDIT_DIR / "round2_eval20_summary.json").write_text(json.dumps(eval_r2, indent=2), encoding="utf-8")
    print(f"\n>>> SELECTED ROUND 2 BEST CHECKPOINT: {r2_best_ckpt.name} <<<", flush=True)
    return r2_best_ckpt


def phase_ext_a_ood_hardware(vel_method: str, f_sc: float, s_sc: float, device: str = "cuda:0") -> None:
    print(f"\n=== [Task 3.2 Ext A] Out-of-Envelope OOD Hardware Mismatch (OOD_Hardware_Rear2p5kg) ===", flush=True)
    ood_cfg = make_ood_hardware_cfg()

    # 1. Zero-shot baseline of E_group_sym_locked on OOD Hardware
    ev_r0_ood = eval_checkpoint_step3(
        E_SYM_LOCKED_CKPT, mode="ood_ext_a", eval_seeds=EVAL_SEEDS_20, sim_cfg=ood_cfg, n_workers=14
    )
    print(
        f"  [Ext A Round 0 E_sym] OOD Rear Key3={ev_r0_ood['ood_target_key3']['fall_pct']:.1f}% "
        f"OOD omni60(step/ramp)={ev_r0_ood['metrics']['ood_tgt_omni60_step']['fall_pct']:.1f}%/{ev_r0_ood['metrics']['ood_tgt_omni60_ramp2']['fall_pct']:.1f}% | "
        f"OOD Unl omni60={ev_r0_ood['metrics']['ood_unl_omni60_step']['fall_pct']:.1f}% "
        f"long120={ev_r0_ood['metrics']['ood_unl_long120_mixed']['fall_pct']:.1f}% | "
        f"Std Old3={ev_r0_ood['rs_old3_60s']['fall_pct']:.1f}%",
        flush=True,
    )

    # 2. Collect 1.5 min OOD Nominal Anchor + 4.5 min OOD Rear 2.5 kg (both 2x mirrored)
    p_ood_nom = DS_DIR / f"extA_ood_nominal_1p5min_{vel_method}_mir2x.pt"
    p_ood_rear = DS_DIR / f"extA_ood_rear2p5kg_4p5min_{vel_method}_mir2x.pt"
    a_nom = collect_step3_quasi_real_pool(
        E_SYM_LOCKED_CKPT, "unloaded", build_nominal_anchor_1p5min_schedules(), p_ood_nom,
        vel_method=vel_method, sim_cfg=ood_cfg, ou_sigma=0.06, ou_clip=0.12,
        mirror_augment=True, base_seed=51001, n_workers=3,
    )
    a_rear = collect_step3_quasi_real_pool(
        E_SYM_LOCKED_CKPT, "rear_pendulum_2p5kg", build_round1_command_schedules(), p_ood_rear,
        vel_method=vel_method, sim_cfg=ood_cfg, ou_sigma=0.06, ou_clip=0.12,
        mirror_augment=True, base_seed=52001, n_workers=6,
    )
    print(
        f"  [Ext A Collect] OOD Nom falls={a_nom['collection_total_falls']} valid={a_nom['seam_and_contract_audit']['valid_frames']} | "
        f"OOD Rear falls={a_rear['collection_total_falls']} valid={a_rear['seam_and_contract_audit']['valid_frames']}",
        flush=True,
    )

    # 3. Train WM100 + PPO-WM (75% Old-6 [37.5% GT + 37.5% RTS] + 10% OOD Nom [Anchor=2.0] + 15% OOD Rear [no anchor])
    old_gt = _load_pool(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _load_pool(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _load_pool(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    ood_nom_pool = _load_pool(p_ood_nom, PROVENANCE_REAL_EST, device)
    ood_rear_pool = _load_pool(p_ood_rear, PROVENANCE_REAL_EST, device)
    jvp_bank = {k: v.to(device) for k, v in torch.load(OLD6_JVP_BANK, map_location="cpu", weights_only=False).items()}

    ref_esym = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    payload_esym = torch.load(E_SYM_LOCKED_CKPT, map_location="cpu", weights_only=False)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_esym.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    b = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    wm_info = train_continual_wm_step3(
        b, rep, payload_esym["config"]["wm"],
        [(old_gt, 0.375), (old_rts, 0.375), (ood_nom_pool, 0.10), (ood_rear_pool, 0.15)],
        Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=142,
        ),
        jvp_bank=jvp_bank, ref_bundle_for_drift=ref_esym, drift_eval_pool=old_gt_val,
    )
    saved: dict[str, str] = {}

    def _cb(it: int, cur_b, cur_critic, stats: dict[str, Any]) -> str:
        p = CKPT_DIR / f"extA_ood_it{it:03d}_s142.pt"
        save_continual_checkpoint(payload_esym, cur_b, cur_critic, p, counters_update={"ext": "A_ood", "seed": 142, "iter": it})
        saved[f"it{it}"] = str(p)
        return str(p)

    ppo_res = train_ppo_wm(
        b, ref_esym, rep, tmp_env, payload_esym,
        old_gt, ood_rear_pool, _make_ppo_cfg(new_frac=0.15, sim_rts_frac=0.375, seed=142),
        sim_rts_pool=old_rts,
        extra_anchored_pools=[(ood_nom_pool, 0.10, ref_esym)],
        save_iters=PPO_SAVE_ITERS, save_callback=_cb,
    )
    tmp_env.close()

    evals_after: dict[str, Any] = {}
    for it in PPO_SAVE_ITERS:
        ckpt = Path(saved[f"it{it}"])
        ev = eval_checkpoint_step3(ckpt, mode="ood_ext_a", eval_seeds=EVAL_SEEDS_20, sim_cfg=ood_cfg, n_workers=14)
        ev["ckpt_sha256"] = sha256_short(ckpt)
        evals_after[f"it{it}"] = ev
        print(
            f"  [Ext A After it{it:03d}] OOD Rear Key3={ev['ood_target_key3']['fall_pct']:.1f}% "
            f"OOD omni60(step/ramp)={ev['metrics']['ood_tgt_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['ood_tgt_omni60_ramp2']['fall_pct']:.1f}% | "
            f"OOD Unl omni60={ev['metrics']['ood_unl_omni60_step']['fall_pct']:.1f}% "
            f"long120={ev['metrics']['ood_unl_long120_mixed']['fall_pct']:.1f}% | "
            f"Std Old6={ev['rs_old6_60s']['fall_pct']:.1f}% Old3={ev['rs_old3_60s']['fall_pct']:.1f}%",
            flush=True,
        )

    out = {
        "ood_hardware_cfg": ood_cfg.to_dict(),
        "collect_ood_nominal": a_nom,
        "collect_ood_rear": a_rear,
        "wm_info": wm_info,
        "train_wall_s": ppo_res["train_wall_s"],
        "eval_before_r0": ev_r0_ood,
        "eval_after": evals_after,
    }
    (AUDIT_DIR / "extA_ood_hardware_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def phase_ext_b_multiload(
    vel_method: str, f_sc: float, s_sc: float, r2_best_ckpt: Path, device: str = "cuda:0"
) -> None:
    print(f"\n=== [Task 3.3 Ext B] Sequential Multi-Payload (R2 -> +Front-Coll 2.5kg) ===", flush=True)
    # 1. Benchmark R2 best zero-shot on Old-6 + Rear 2.5kg + Front-Coll 2.5kg
    ev_before = eval_checkpoint_step3(r2_best_ckpt, mode="multi_load_ext_b", eval_seeds=EVAL_SEEDS_20, n_workers=14)
    print(
        f"  [Ext B Before (R2)] Old6={ev_before['rs_old6_60s']['fall_pct']:.1f}% Old3={ev_before['rs_old3_60s']['fall_pct']:.1f}% | "
        f"Rear Key3={ev_before['rear_key3']['fall_pct']:.1f}% omni60(s/r)={ev_before['metrics']['rear_omni60_step']['fall_pct']:.1f}%/{ev_before['metrics']['rear_omni60_ramp2']['fall_pct']:.1f}% | "
        f"FrontColl Key3={ev_before['front_key3']['fall_pct']:.1f}% omni60(s/r)={ev_before['metrics']['front_omni60_step']['fall_pct']:.1f}%/{ev_before['metrics']['front_omni60_ramp2']['fall_pct']:.1f}%",
        flush=True,
    )

    # 2. Collect 4.0 min on front_pendulum_coll_2p5kg using R2 passing checkpoint
    p_front = DS_DIR / f"extB_front_coll_2p5kg_4min_{vel_method}_mir2x.pt"
    p_r1r2 = DS_DIR / f"r1_plus_r2_rear2p5kg_{vel_method}_mir2x.pt"
    a_front = collect_step3_quasi_real_pool(
        r2_best_ckpt, "front_pendulum_coll_2p5kg", build_front_coll_4min_schedules(), p_front,
        vel_method=vel_method, sim_cfg=RealStyleSimCfg(enabled=True),
        ou_sigma=0.06, ou_clip=0.12, mirror_augment=True, base_seed=61001, n_workers=6,
    )
    print(
        f"  [Ext B Collect] FrontColl falls={a_front['collection_total_falls']} valid={a_front['seam_and_contract_audit']['valid_frames']}",
        flush=True,
    )

    # 3. Bucket-balanced 6 old + 2 new: 75% Old-6 (anchor->E_sym) + 12.5% Rear (anchor->R2) + 12.5% FrontColl (no anchor)
    old_gt = _load_pool(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _load_pool(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _load_pool(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    rear_pool = _load_pool(p_r1r2, PROVENANCE_REAL_EST, device)
    front_pool = _load_pool(p_front, PROVENANCE_REAL_EST, device)
    jvp_bank = {k: v.to(device) for k, v in torch.load(OLD6_JVP_BANK, map_location="cpu", weights_only=False).items()}

    ref_esym = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
    ref_r2 = load_checkpoint_bundle(r2_best_ckpt, device=device)
    payload_r2 = torch.load(r2_best_ckpt, map_location="cpu", weights_only=False)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_esym.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    b = load_checkpoint_bundle(r2_best_ckpt, device=device)
    wm_info = train_continual_wm_step3(
        b, rep, payload_r2["config"]["wm"],
        [(old_gt, 0.375), (old_rts, 0.375), (rear_pool, 0.125), (front_pool, 0.125)],
        Step3WMCfg(
            wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
            fast_enc_lr_scale=f_sc, slow_enc_lr_scale=s_sc,
            real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
            lam_jvp=0.05, seed=142,
        ),
        jvp_bank=jvp_bank, ref_bundle_for_drift=ref_esym, drift_eval_pool=old_gt_val,
    )
    saved: dict[str, str] = {}

    def _cb(it: int, cur_b, cur_critic, stats: dict[str, Any]) -> str:
        p = CKPT_DIR / f"extB_seq_multiload_it{it:03d}_s142.pt"
        save_continual_checkpoint(payload_r2, cur_b, cur_critic, p, counters_update={"ext": "B_multiload", "seed": 142, "iter": it})
        saved[f"it{it}"] = str(p)
        return str(p)

    ppo_res = train_ppo_wm(
        b, ref_esym, rep, tmp_env, payload_r2,
        old_gt, front_pool, _make_ppo_cfg(new_frac=0.125, sim_rts_frac=0.375, seed=142),
        sim_rts_pool=old_rts,
        extra_anchored_pools=[(rear_pool, 0.125, ref_r2)],
        save_iters=PPO_SAVE_ITERS, save_callback=_cb,
    )
    tmp_env.close()

    evals_after: dict[str, Any] = {}
    for it in PPO_SAVE_ITERS:
        ckpt = Path(saved[f"it{it}"])
        ev = eval_checkpoint_step3(ckpt, mode="multi_load_ext_b", eval_seeds=EVAL_SEEDS_20, n_workers=14)
        ev["ckpt_sha256"] = sha256_short(ckpt)
        evals_after[f"it{it}"] = ev
        print(
            f"  [Ext B After it{it:03d}] Old6={ev['rs_old6_60s']['fall_pct']:.1f}% Old3={ev['rs_old3_60s']['fall_pct']:.1f}% | "
            f"Rear Key3={ev['rear_key3']['fall_pct']:.1f}% omni60(s/r)={ev['metrics']['rear_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['rear_omni60_ramp2']['fall_pct']:.1f}% | "
            f"FrontColl Key3={ev['front_key3']['fall_pct']:.1f}% omni60(s/r)={ev['metrics']['front_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['front_omni60_ramp2']['fall_pct']:.1f}% | "
            f"Unl120={ev['metrics']['unl_long120_mixed']['fall_pct']:.1f}% lat_asym={ev['rs_symmetry']['lat_asym_pct_mean']:.2f}%",
            flush=True,
        )

    # Pick best Ext B checkpoint for vid3
    best_it_b = min(
        PPO_SAVE_ITERS,
        key=lambda it: (
            evals_after[f"it{it}"]["rs_old3_60s"]["fall_pct"] * 2.0
            + evals_after[f"it{it}"]["rear_key3"]["fall_pct"]
            + evals_after[f"it{it}"]["front_key3"]["fall_pct"]
            + 0.5 * evals_after[f"it{it}"]["metrics"]["front_omni60_ramp2"]["fall_pct"]
        ),
    )
    out = {
        "r2_start_ckpt": str(r2_best_ckpt),
        "collect_front_coll": a_front,
        "wm_info": wm_info,
        "train_wall_s": ppo_res["train_wall_s"],
        "eval_before_r2": ev_before,
        "eval_after": evals_after,
        "selected_extB_best": {
            "iter": int(best_it_b),
            "ckpt": saved[f"it{best_it_b}"],
            "ckpt_sha256": sha256_short(Path(saved[f"it{best_it_b}"])),
        },
    }
    (AUDIT_DIR / "extB_sequential_multiload_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "r2", "ext_a", "ext_b"])
    args = ap.parse_args()
    vel_method, f_sc, s_sc, r1_best = _load_locked_configs()

    r2_best: Path | None = None
    if args.phase in ("all", "r2"):
        r2_best = phase_round2(vel_method, f_sc, s_sc, r1_best)
    if args.phase in ("all", "ext_a"):
        phase_ext_a_ood_hardware(vel_method, f_sc, s_sc)
    if args.phase in ("all", "ext_b"):
        if r2_best is None:
            r2_j = json.loads((AUDIT_DIR / "round2_eval20_summary.json").read_text(encoding="utf-8"))
            r2_best = Path(r2_j["selected_r2_best"]["ckpt"])
        phase_ext_b_multiload(vel_method, f_sc, s_sc, r2_best)


if __name__ == "__main__":
    main()
