#!/usr/bin/env python3
"""Step 1: PPO-WM Mechanism Fix & Same-Domain Replay Validation Orchestrator.

Strictly isolated under `/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix/`.
Zero edits to `/root/autodl-tmp/supermimic_ws`, zero edits to task reward or onboard code,
zero overwrites of historical artifacts.

Phases:
  train          : Train all 6 ablation groups x 3 independent training seeds (142, 1142, 2142):
                   WM100 (85:15 = 42.5% GT + 42.5% RTS + 15% New, lam_jvp=0.05 on old SIM_GT)
                   + PPO-WM (85:15, B=4096, anchor=2.0 old-only, save it60 & it120).
  post_wm_audit  : Evaluate all Post-WM checkpoints on Ideal Old-6, RS Old-6, Hard Switch, Target Holdout.
  imagined_gap   : Evaluate closed-loop `imagined_vs_true_gap` (H=24 & H=48) on rear_pendulum_2p5kg
                   across all 37 checkpoints (critical diagnostic for Group 6 H=48 + CmdSw).
  eval10         : Parallel 14-CPU Real-Style 10-seed + Ideal-SIM CPU + GPU Old-6 & Gait-Symmetry
                   evaluation across all 37 checkpoints.
  eval20         : Expand to 20 paired Real-Style eval seeds on passing / main candidate groups + baseline.
  aggregate      : Separate std_train vs std_eval, run strict Step 1 Gate judgment, export CSV/JSON.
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
from dataclasses import dataclass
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
from q1_supermimic.continual.ppo_wm import (
    PPOWMCfg,
    eval_target_policy_imagined_vs_real_gap,
    train_ppo_wm,
)
from q1_supermimic.continual.realstyle_sim import IDEAL_SIM_CFG, RealStyleSimCfg
from q1_supermimic.continual.trainer import ContinualWMCfg, save_continual_checkpoint
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.eval_gait_symmetry import GAIT_SYMMETRY_REGIMES
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

from finish_phase4_and_rts_seeds import evaluate_gait_and_symmetry_cached
from run_final_mechanism_validation import (
    DGROUP_10500_CKPT,
    DG_SIM_GT_TRAIN,
    DG_SIM_GT_VAL,
    DG_SIM_RTS_TRAIN,
    DG_SIM_RTS_VAL,
    _eval_old6,
    train_continual_wm_3pool_optional_jvp,
)
from run_ppo_wm_predeploy_acceptance import (
    OLD6_CONDITIONS,
    _compute_sym_pairs,
    build_acceptance_mjmodel,
    load_lightweight_policy,
    run_batched_episodes,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
STEP1_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix")
DS_DIR = STEP1_ROOT / "datasets"
AUDIT_DIR = STEP1_ROOT / "audit"
CKPT_DIR = STEP1_ROOT / "checkpoints"
WM_DIR = CKPT_DIR / "post_wm"
PPO_DIR = CKPT_DIR / "ppo"
EVAL_DIR = STEP1_ROOT / "eval_results"
TABLE_DIR = STEP1_ROOT / "tables"

SCALE_B_DIR = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot/datasets/rear_pendulum_2p5kg_scale_b"
)
IDEAL_JVP_BANK_PATH = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/datasets/jvp_bank_sim_gt.pt"
)
HARD_SWITCH_BANK_PATH = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/datasets/hard_lat_yaw_switch_val_bank.pt"
)

RS_OLD6_GT_TRAIN = DS_DIR / "rs_old6_dgroup10500_sim_gt_train_72k_prestep.pt"
RS_OLD6_RTS_TRAIN = DS_DIR / "rs_old6_dgroup10500_sim_rts_train_72k_prestep.pt"
RS_OLD6_GT_VAL = DS_DIR / "rs_old6_dgroup10500_sim_gt_val_24k_prestep.pt"
RS_OLD6_RTS_VAL = DS_DIR / "rs_old6_dgroup10500_sim_rts_val_24k_prestep.pt"
RS_JVP_BANK_PATH = DS_DIR / "jvp_bank_realstyle_sim_gt.pt"
SCALE_B_RTS_MIR2X = DS_DIR / "rear_pendulum_2p5kg_scale_b_train_sim_rts_mir2x.pt"
SCALE_B_COMP_MIR2X = DS_DIR / "rear_pendulum_2p5kg_scale_b_train_sim_comp_mir2x.pt"

CONDITION = "rear_pendulum_2p5kg"
HARD_OLD3 = ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")
TRAIN_SEEDS: tuple[int, ...] = (142, 1142, 2142)
PPO_SAVE_ITERS: tuple[int, ...] = (60, 120)
EVAL_SEEDS_10: tuple[int, ...] = tuple(9001 + 100 * i for i in range(10))   # 9001..9901
EVAL_SEEDS_EXTRA10: tuple[int, ...] = tuple(10001 + 100 * i for i in range(10))  # 10001..10901 -> 20 total


@dataclass(frozen=True)
class GroupSpec:
    name: str
    old_domain: str         # "ideal" or "realstyle"
    new_pool_key: str       # "rts_unmir", "rts_mir2x", "comp_mir2x"
    wm_family: str          # Shared Post-WM family name (so G3/G4/G6 share exact per-seed Post-WM!)
    horizon: int
    kl_mode: str            # "global" or "max_sub"
    max_actor_lr: float | None
    new_cmd_switch_prob: float = 0.0
    cmd_switch_step_range: tuple[int, int] = (12, 20)


GROUPS: tuple[GroupSpec, ...] = (
    GroupSpec(
        name="S1_IdealOld_Unmir_GlobalKL",
        old_domain="ideal",
        new_pool_key="rts_unmir",
        wm_family="WM_IdealOld_UnmirRTS",
        horizon=24,
        kl_mode="global",
        max_actor_lr=None,
    ),
    GroupSpec(
        name="S1_SameDom_Unmir_GlobalKL",
        old_domain="realstyle",
        new_pool_key="rts_unmir",
        wm_family="WM_SameDom_UnmirRTS",
        horizon=24,
        kl_mode="global",
        max_actor_lr=None,
    ),
    GroupSpec(
        name="S1_SameDom_Mir_GlobalKL",
        old_domain="realstyle",
        new_pool_key="rts_mir2x",
        wm_family="WM_SameDom_MirRTS",
        horizon=24,
        kl_mode="global",
        max_actor_lr=None,
    ),
    GroupSpec(
        name="S1_Core_RTS_MaxSubKL",
        old_domain="realstyle",
        new_pool_key="rts_mir2x",
        wm_family="WM_SameDom_MirRTS",
        horizon=24,
        kl_mode="max_sub",
        max_actor_lr=1e-4,
    ),
    GroupSpec(
        name="S1_Core_CompJVP_MaxSubKL",
        old_domain="realstyle",
        new_pool_key="comp_mir2x",
        wm_family="WM_SameDom_MirComp",
        horizon=24,
        kl_mode="max_sub",
        max_actor_lr=1e-4,
    ),
    GroupSpec(
        name="S1_Abl_RTS_H48_CmdSw",
        old_domain="realstyle",
        new_pool_key="rts_mir2x",
        wm_family="WM_SameDom_MirRTS",
        horizon=48,
        kl_mode="max_sub",
        max_actor_lr=1e-4,
        new_cmd_switch_prob=0.30,
        cmd_switch_step_range=(12, 20),
    ),
)

GROUP_BY_NAME: dict[str, GroupSpec] = {g.name: g for g in GROUPS}


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _sha256_short(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _make_wm_cfg(wm_seed: int) -> ContinualWMCfg:
    return ContinualWMCfg(
        wm_steps=100,
        wm_batch=256,
        wm_lr=1e-4,
        wm_horizon=8,
        new_fraction=0.15,
        sim_rts_fraction=0.425,
        seed=int(wm_seed),
    )


def _make_ppo_cfg(spec: GroupSpec, seed: int) -> PPOWMCfg:
    return PPOWMCfg(
        num_envs=4096,
        horizon=int(spec.horizon),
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
        max_actor_lr=spec.max_actor_lr,
        desired_kl=0.008,
        kl_mode=spec.kl_mode,
        entropy_coef=0.0,
        anchor_weight=2.0,
        anchor_batch=512,
        anchor_sim_rts_fraction=0.50,
        new_start_fraction=0.15,
        sim_rts_start_fraction=0.425,
        new_cmd_switch_prob=spec.new_cmd_switch_prob,
        cmd_switch_step_range=spec.cmd_switch_step_range,
        log_all_iters=True,
        use_torch_compile=True,
        seed=int(seed),
    )


# ---------------------------------------------------------------------------
# Phase 1: Train 6 Groups x 3 Seeds (WM100 + PPO-WM)
# ---------------------------------------------------------------------------
def _load_train_ctx(device: str) -> dict[str, Any]:
    base_payload = torch.load(DGROUP_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    old_pools = {
        "ideal": (
            build_pool_from_dict(torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device),
            build_pool_from_dict(torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False), label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
        ),
        "realstyle": (
            build_pool_from_dict(torch.load(RS_OLD6_GT_TRAIN, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device),
            build_pool_from_dict(torch.load(RS_OLD6_RTS_TRAIN, map_location="cpu", weights_only=False), label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device),
        ),
    }
    new_pools = {
        "rts_unmir": build_pool_from_dict(
            torch.load(SCALE_B_DIR / "rear_pendulum_2p5kg_scale_b_train_sim_rts.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "rts_mir2x": build_pool_from_dict(
            torch.load(SCALE_B_RTS_MIR2X, map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "comp_mir2x": build_pool_from_dict(
            torch.load(SCALE_B_COMP_MIR2X, map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
    }
    jvp_banks = {
        "ideal": {k: v.to(device) for k, v in torch.load(IDEAL_JVP_BANK_PATH, map_location="cpu", weights_only=False).items()},
        "realstyle": {k: v.to(device) for k, v in torch.load(RS_JVP_BANK_PATH, map_location="cpu", weights_only=False).items()},
    }
    return {
        "base_payload": base_payload,
        "ref_bundle": ref_bundle,
        "tmp_env": tmp_env,
        "rep": rep,
        "old_pools": old_pools,
        "new_pools": new_pools,
        "jvp_banks": jvp_banks,
    }


def run_train(group_names: list[str] | None, seeds: list[int], device: str = "cuda:0") -> None:
    selected = [GROUP_BY_NAME[n] for n in group_names] if group_names else list(GROUPS)
    print(f"=== Step 1 Train: {len(selected)} groups x {len(seeds)} seeds ({seeds}) ===", flush=True)
    ctx = _load_train_ctx(device)
    WM_DIR.mkdir(parents=True, exist_ok=True)
    PPO_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train unique Post-WM checkpoints (per wm_family x seed; wm_seed = seed - 100)
    unique_wms: dict[tuple[str, int], tuple[str, str]] = {}
    for sp in selected:
        for s in seeds:
            unique_wms[(sp.wm_family, s)] = (sp.old_domain, sp.new_pool_key)

    for (wm_fam, s), (old_dom, new_k) in unique_wms.items():
        wm_name = f"{wm_fam}_s{s}"
        wm_path = WM_DIR / f"{wm_name}.pt"
        if wm_path.exists():
            print(f"  [Skip WM] {wm_name} already exists.", flush=True)
            continue
        wm_seed = int(s) - 100
        old_gt, old_rts = ctx["old_pools"][old_dom]
        new_p = ctx["new_pools"][new_k]
        jvp_b = ctx["jvp_banks"][old_dom]
        b_wm = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
        print(f"  >>> WM100 [{wm_name}] old={old_dom} new={new_k} 85:15 lam_jvp=0.05 wm_seed={wm_seed}", flush=True)
        wm_res = train_continual_wm_3pool_optional_jvp(
            b_wm,
            ctx["rep"],
            ctx["base_payload"]["config"]["wm"],
            old_gt,
            old_rts,
            new_p,
            _make_wm_cfg(wm_seed),
            jvp_bank=jvp_b,
            lam_jvp=0.05,
            jvp_batch=32,
            jvp_eps=0.01,
        )
        save_continual_checkpoint(
            ctx["base_payload"],
            b_wm,
            None,
            wm_path,
            counters_update={"wm_name": wm_name, "old_domain": old_dom, "new_pool": new_k, "lam_jvp": 0.05, "wm_seed": wm_seed},
        )
        (WM_DIR / f"{wm_name}_wm_log.json").write_text(json.dumps(wm_res, indent=2, default=_json_default), encoding="utf-8")
        print(f"  <<< Done WM100 [{wm_name}] in {wm_res['wm_time_s']}s", flush=True)

    # 2. Train PPO-WM for every selected group x seed
    for sp in selected:
        old_gt, old_rts = ctx["old_pools"][sp.old_domain]
        new_p = ctx["new_pools"][sp.new_pool_key]
        for s in seeds:
            arm_name = f"{sp.name}_s{s}"
            arm_dir = PPO_DIR / arm_name
            meta_p = arm_dir / "train_meta.json"
            if meta_p.exists() and (arm_dir / "ckpt_iter120.pt").exists():
                print(f"  [Skip PPO] {arm_name} already completed.", flush=True)
                continue

            wm_ckpt = WM_DIR / f"{sp.wm_family}_s{s}.pt"
            assert wm_ckpt.exists(), f"Missing Post-WM ckpt: {wm_ckpt}"
            pl0 = torch.load(wm_ckpt, map_location="cpu", weights_only=False)
            b_arm = load_checkpoint_bundle(wm_ckpt, device=device)
            stages: dict[str, Any] = {}

            def _cb(it: int, cur_b, cur_c, meta: dict[str, Any]):
                p = save_continual_checkpoint(
                    pl0, cur_b, cur_c, arm_dir / f"ckpt_iter{it:03d}.pt",
                    counters_update={
                        "group": sp.name, "arm": arm_name, "ppo_iter": it, "seed": s,
                        "old_domain": sp.old_domain, "new_pool": sp.new_pool_key,
                        "kl_mode": sp.kl_mode, "horizon": sp.horizon,
                    },
                )
                stages[f"iter{it}"] = {"ckpt_path": str(p), "sha256": _sha256_short(p), "train_meta": meta}
                return {"saved": str(p)}

            print(
                f"  >>> PPO-WM [{arm_name}] wm={wm_ckpt.name} H={sp.horizon} kl={sp.kl_mode} "
                f"max_lr={sp.max_actor_lr} cmd_sw={sp.new_cmd_switch_prob}",
                flush=True,
            )
            res = train_ppo_wm(
                b_arm,
                ctx["ref_bundle"],
                ctx["rep"],
                ctx["tmp_env"],
                pl0,
                old_gt,
                new_p,
                _make_ppo_cfg(sp, s),
                sim_rts_pool=old_rts,
                save_iters=PPO_SAVE_ITERS,
                save_callback=_cb,
            )
            out = {
                "group": sp.name,
                "arm_name": arm_name,
                "seed": s,
                "old_domain": sp.old_domain,
                "new_pool_key": sp.new_pool_key,
                "post_wm_ckpt": str(wm_ckpt),
                "horizon": sp.horizon,
                "kl_mode": sp.kl_mode,
                "max_actor_lr": sp.max_actor_lr,
                "new_cmd_switch_prob": sp.new_cmd_switch_prob,
                "train_wall_s": res["train_wall_s"],
                "compile_warmup_s": res["compile_warmup_s"],
                "imagined_transitions": res["imagined_transitions"],
                "train_throughput_tps": res["train_throughput_tps"],
                "peak_vram_mb": res["peak_vram_mb"],
                "adapter_totals": res["adapter_totals"],
                "ppo_log": res["ppo_log"],
                "stages": stages,
            }
            arm_dir.mkdir(parents=True, exist_ok=True)
            meta_p.write_text(json.dumps(out, indent=2, default=_json_default), encoding="utf-8")
            last = res["ppo_log"][-1]
            print(
                f"  <<< Done [{arm_name}] wall={res['train_wall_s']:.1f}s tps={res['train_throughput_tps']:.0f} "
                f"kl(old/new/all)={last['kl_old']:.4f}/{last['kl_new']:.4f}/{last['kl_all']:.4f} "
                f"actor_lr={last['actor_lr']:.2e} anc={last['anchor_mse']:.5f}",
                flush=True,
            )

    ctx["tmp_env"].close()


# ---------------------------------------------------------------------------
# Phase 2: Post-WM Open-Loop Prediction Audit & Closed-Loop Imagined-vs-True Gap
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_post_wm_audit(device: str = "cuda:0") -> None:
    print("=== Step 1 Post-WM Open-Loop Prediction Audit ===", flush=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = AUDIT_DIR / "post_wm_audit.json"
    res: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}

    ref_b = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_b.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    ideal_val = build_pool_from_dict(torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    rs_val = build_pool_from_dict(torch.load(RS_OLD6_GT_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    hard_d = torch.load(HARD_SWITCH_BANK_PATH, map_location="cpu", weights_only=False)
    hard_rs = build_pool_from_dict(hard_d["realstyle"], label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    tgt_ho = build_pool_from_dict(
        torch.load(SCALE_B_DIR / "rear_pendulum_2p5kg_scale_b_holdout4_sim_gt.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )

    ckpts: list[tuple[str, Path]] = [("WM0_Base_Dgroup10500", DGROUP_10500_CKPT)]
    for fam in ("WM_IdealOld_UnmirRTS", "WM_SameDom_UnmirRTS", "WM_SameDom_MirRTS", "WM_SameDom_MirComp"):
        for s in TRAIN_SEEDS:
            p = WM_DIR / f"{fam}_s{s}.pt"
            if p.exists():
                ckpts.append((f"{fam}_s{s}", p))

    for label, p in ckpts:
        if label in res:
            continue
        b = load_checkpoint_bundle(p, device=device)
        r = {
            "ckpt_path": str(p),
            "ideal_old6_val": eval_wm_horizons(b, rep, ideal_val, max_windows=512, seed=701),
            "rs_old6_val": eval_wm_horizons(b, rep, rs_val, max_windows=512, seed=702),
            "hard_switch_rs": eval_wm_horizons(b, rep, hard_rs, max_windows=512, seed=752),
            "target_holdout_rs": eval_wm_horizons(b, rep, tgt_ho, max_windows=512, seed=801),
        }
        res[label] = r
        out_p.write_text(json.dumps(res, indent=2, default=_json_default), encoding="utf-8")
        print(
            f"  [Post-WM {label:28s}] IdealOld6 H24={r['ideal_old6_val']['h24']['vxy']:.4f} | "
            f"RSOld6 H24={r['rs_old6_val']['h24']['vxy']:.4f} | "
            f"HardSwRS H24={r['hard_switch_rs']['h24']['vxy']:.4f} | "
            f"TgtRS H24={r['target_holdout_rs']['h24']['vxy']:.4f}",
            flush=True,
        )
    tmp_env.close()


def discover_checkpoints() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = [
        {
            "ckpt_id": "Base_Dgroup10500",
            "group": "D_group_10500",
            "stage": "base",
            "train_seed": 0,
            "path": str(DGROUP_10500_CKPT),
        }
    ]
    for sp in GROUPS:
        for s in TRAIN_SEEDS:
            for it in PPO_SAVE_ITERS:
                p = PPO_DIR / f"{sp.name}_s{s}" / f"ckpt_iter{it:03d}.pt"
                if p.exists() and (p.parent / "train_meta.json").exists():
                    entries.append(
                        {
                            "ckpt_id": f"{sp.name}_s{s}_it{it}",
                            "group": f"{sp.name}@it{it}",
                            "base_group": sp.name,
                            "stage": f"it{it}",
                            "train_seed": s,
                            "path": str(p),
                        }
                    )
    return entries


@torch.no_grad()
def run_imagined_gap_audit(device: str = "cuda:0") -> None:
    """Evaluate closed-loop `imagined_vs_true_gap` at H=24 & H=48 on rear_pendulum_2p5kg (all 37 ckpts)."""
    print("=== Step 1 Closed-Loop Imagined-vs-True Gap Audit (H=24 & H=48) ===", flush=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    out_p = AUDIT_DIR / "closed_loop_imagined_gap.json"
    res: dict[str, Any] = json.loads(out_p.read_text(encoding="utf-8")) if out_p.exists() else {}

    entries = discover_checkpoints()
    todo = [e for e in entries if e["ckpt_id"] not in res]
    if not todo:
        print(f"  [Cache Hit] All {len(entries)} checkpoints already audited in {out_p}", flush=True)
        return

    ref_b = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_b.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
    rs_cfg = RealStyleSimCfg(enabled=True)
    rs_model = build_acceptance_mjmodel(CONDITION, cfg=rs_cfg, include_visuals=False)

    b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    for idx, e in enumerate(todo, 1):
        pl = torch.load(Path(e["path"]), map_location=device, weights_only=False)
        b_ev.actor.load_state_dict(pl["actor"])
        b_ev.dynamics.load_state_dict(pl["dynamics"])
        b_ev.latent_dynamics.load_state_dict(pl["latent_dynamics"])
        b_ev.history_encoder.load_state_dict(pl["history_encoder"])
        b_ev.fast_encoder.load_state_dict(pl["fast_encoder"])
        for m in (b_ev.actor, b_ev.dynamics, b_ev.latent_dynamics, b_ev.history_encoder, b_ev.fast_encoder):
            m.eval()

        g24 = eval_target_policy_imagined_vs_real_gap(
            b_ev, rep, tmp_env, CONDITION, cfg=rs_cfg, horizon=24, seed=777, device=device, cached_model=rs_model
        )
        g48 = eval_target_policy_imagined_vs_real_gap(
            b_ev, rep, tmp_env, CONDITION, cfg=rs_cfg, horizon=48, seed=777, device=device, cached_model=rs_model
        )
        res[e["ckpt_id"]] = {"meta": e, "h24": g24, "h48": g48}
        if idx % 4 == 0 or idx == len(todo):
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            f"  [Gap {idx:2d}/{len(todo)}] {e['ckpt_id']:36s} | "
            f"H24 signed={g24['signed_per_step_gap_wm_minus_true']:+.4f} abs={g24['abs_per_step_gap']:.4f} | "
            f"H48 signed={g48['signed_per_step_gap_wm_minus_true']:+.4f} abs={g48['abs_per_step_gap']:.4f}",
            flush=True,
        )
    tmp_env.close()
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Phase 3: Task 5 Unified Long-Horizon Physical Closed-Loop Eval (10-seed & 20-seed)
# ---------------------------------------------------------------------------
def build_step1_eval_tasks(*, include_ideal_cpu: bool = True) -> list[tuple[str, str, str, str]]:
    """Return `(sim_mode, condition, suite, regime)` tuples matching EVERY requirement in Task 5."""
    tasks: list[tuple[str, str, str, str]] = []
    # 1. RS Old-6 60s (includes RS Old-3 60s)
    for cond in OLD6_CONDITIONS:
        tasks.append(("realstyle", cond, "omni60", "omni60_switch"))
    # 2. RS Unloaded: steady30_bwd04 (incl yaw), rep30_ss_bwd, long120_mixed + omni6 L/R lat/yaw symmetry
    tasks.append(("realstyle", "unloaded", "steady30", "steady30_bwd04"))
    tasks.append(("realstyle", "unloaded", "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("realstyle", "unloaded", "long120", "long120_mixed"))
    for reg in ("lat_l", "lat_r", "yaw_p", "yaw_m"):
        tasks.append(("realstyle", "unloaded", "omni6", reg))
    # 3. RS Target (rear_pendulum_2p5kg): Target Key-3 + omni60 + long120_mixed + lat symmetry
    tasks.append(("realstyle", CONDITION, "steady30", "steady30_bwd04"))
    tasks.append(("realstyle", CONDITION, "rep30_ss", "rep30_ss_bwd"))
    tasks.append(("realstyle", CONDITION, "rep30_ss", "rep30_ss_fwd"))
    tasks.append(("realstyle", CONDITION, "omni60", "omni60_switch"))
    tasks.append(("realstyle", CONDITION, "long120", "long120_mixed"))
    for reg in ("lat_l", "lat_r"):
        tasks.append(("realstyle", CONDITION, "omni6", reg))

    if include_ideal_cpu:
        # 4. CPU Ideal-SIM 200 Hz cross-check (exact matched command schedules, 1 seed)
        for cond in OLD6_CONDITIONS:
            tasks.append(("ideal", cond, "omni60", "omni60_switch"))
        tasks.append(("ideal", "unloaded", "steady30", "steady30_bwd04"))
        tasks.append(("ideal", CONDITION, "steady30", "steady30_bwd04"))
        tasks.append(("ideal", CONDITION, "rep30_ss", "rep30_ss_bwd"))
        tasks.append(("ideal", CONDITION, "rep30_ss", "rep30_ss_fwd"))
    return tasks


def _eval_ckpt_worker(args: tuple[dict[str, Any], list[tuple[str, str, str, str]], list[int], str]) -> dict[str, Any]:
    meta, tasks, rs_seeds, prefix = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ckpt_id = meta["ckpt_id"]
    out_p = EVAL_DIR / f"{prefix}_{ckpt_id}.json"
    if out_p.exists():
        return {"ckpt_id": ckpt_id, "skipped": True, "wall_s": 0.0}

    t0 = time.perf_counter()
    policy = load_lightweight_policy(Path(meta["path"]), device="cpu")
    rs_cfg = RealStyleSimCfg(enabled=True)
    id_cfg = IDEAL_SIM_CFG

    models: dict[tuple[str, str], mujoco.MjModel] = {}
    for sm, cond, _, _ in tasks:
        if (sm, cond) not in models:
            models[(sm, cond)] = build_acceptance_mjmodel(cond, cfg=(rs_cfg if sm == "realstyle" else id_cfg), include_visuals=False)

    # Batch 5 seeds at a time for optimal CPU L2/L3 cache reuse
    rs_chunks = [rs_seeds[k : k + 5] for k in range(0, len(rs_seeds), 5)]
    episodes: list[dict[str, Any]] = []
    for sm, cond, suite, reg in tasks:
        cfg = rs_cfg if sm == "realstyle" else id_cfg
        chunks = rs_chunks if sm == "realstyle" else [[EVAL_SEEDS_10[0]]]
        for ch in chunks:
            eps, _ = run_batched_episodes(policy, models[(sm, cond)], cfg, cond, suite, reg, ch)
            for e in eps:
                e["sim_mode"] = sm
                e["ckpt_id"] = ckpt_id
                e["group"] = meta["group"]
                e["stage"] = meta["stage"]
                e["train_seed"] = int(meta["train_seed"])
                episodes.append(e)

    payload = {
        "meta": meta,
        "prefix": prefix,
        "rs_seeds": list(rs_seeds),
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_episodes": len(episodes),
        "episodes": episodes,
    }
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload), encoding="utf-8")
    return {"ckpt_id": ckpt_id, "wall_s": payload["wall_s"], "n_episodes": len(episodes)}


def run_gpu_old6_and_gait(entries: list[dict[str, Any]], device: str = "cuda:0") -> None:
    gpu_p = EVAL_DIR / "gpu_ideal_old6_and_gait.json"
    res: dict[str, Any] = json.loads(gpu_p.read_text(encoding="utf-8")) if gpu_p.exists() else {}
    todo = [e for e in entries if e["ckpt_id"] not in res]
    if not todo:
        print(f"  [Cache Hit] GPU Ideal Old-6 + Gait Symmetry complete for all {len(entries)} ckpts.", flush=True)
        return

    print(f"  [GPU Ideal Old-6 + Gait Symmetry] evaluating {len(todo)} checkpoints...", flush=True)
    t0 = time.perf_counter()
    b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    env_cache = {p: build_shift_eval_env(b_ev.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    regime_names = list(GAIT_SYMMETRY_REGIMES.keys())
    gait_num_envs = len(regime_names) * 4
    gait_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=gait_num_envs,
            physics_dt=b_ev.env_cfg.physics_dt,
            decimation=b_ev.env_cfg.decimation,
            episode_length_s=300 * b_ev.env_cfg.step_dt + 2.0,
            use_ideal_pd=b_ev.env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=b_ev.env_cfg.action_scale,
            action_bound=b_ev.env_cfg.action_bound,
            init_pos_z=b_ev.env_cfg.init_pos_z,
            reward=b_ev.env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=None),
        ),
        device=device,
    )
    gait_cmds = torch.zeros((gait_num_envs, 3), device=device)
    for r_i, r_name in enumerate(regime_names):
        gait_cmds[r_i * 4 : (r_i + 1) * 4] = torch.tensor(GAIT_SYMMETRY_REGIMES[r_name], device=device)

    for idx, e in enumerate(todo, 1):
        pl = torch.load(Path(e["path"]), map_location=device, weights_only=False)
        b_ev.actor.load_state_dict(pl["actor"])
        b_ev.dynamics.load_state_dict(pl["dynamics"])
        b_ev.latent_dynamics.load_state_dict(pl["latent_dynamics"])
        b_ev.history_encoder.load_state_dict(pl["history_encoder"])
        b_ev.fast_encoder.load_state_dict(pl["fast_encoder"])
        for m in (b_ev.actor, b_ev.dynamics, b_ev.latent_dynamics, b_ev.history_encoder, b_ev.fast_encoder):
            m.eval()
        old6 = _eval_old6(b_ev, env_cache, device)
        gait = evaluate_gait_and_symmetry_cached(b_ev, gait_env, gait_cmds, device=device, envs_per_regime=4, eval_steps=300)
        res[e["ckpt_id"]] = {
            "group": e["group"],
            "train_seed": e["train_seed"],
            "old6_retention": old6,
            "gait_symmetry_unloaded": gait,
        }
        print(
            f"    [GPU {idx:2d}/{len(todo)}] {e['ckpt_id']:36s} | old6 fall={old6['old6_mean_fall_pct']:.1f}% "
            f"vx={old6['old6_mean_vx_rmse']:.4f} | lat_asym={gait['summary']['lateral_vy_asym_pct']:.2f}% "
            f"bwd_yaw={gait['summary']['bwd04_yaw_drift_deg_s']:+.2f}d/s",
            flush=True,
        )
        if idx % 6 == 0 or idx == len(todo):
            gpu_p.write_text(json.dumps(res, indent=2), encoding="utf-8")

    gait_env.close()
    for item in env_cache.values():
        item[0].close()
    gpu_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [GPU Ideal Old-6 + Gait Done in {time.perf_counter()-t0:.1f}s]", flush=True)


def run_eval10(workers: int = 14, device: str = "cuda:0", *, cpu_only: bool = False, gpu_only: bool = False) -> None:
    entries = discover_checkpoints()
    tasks = build_step1_eval_tasks(include_ideal_cpu=True)
    todo = [] if gpu_only else [e for e in entries if not (EVAL_DIR / f"eval10_{e['ckpt_id']}.json").exists()]
    print(f"=== Step 1 Eval-10: total={len(entries)} ckpts, todo={len(todo)}, tasks/ckpt={len(tasks)}, workers={workers}, cpu_only={cpu_only}, gpu_only={gpu_only} ===", flush=True)

    t0 = time.perf_counter()
    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(workers, len(todo))) as pool:
            work = [(m, tasks, list(EVAL_SEEDS_10), "eval10") for m in todo]
            for idx, r in enumerate(pool.imap_unordered(_eval_ckpt_worker, work), 1):
                print(
                    f"  [Eval10 {idx:2d}/{len(todo)}] {r['ckpt_id']:36s} ({r.get('wall_s', 0):.1f}s, tot={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    if not cpu_only:
        run_gpu_old6_and_gait(entries, device=device)


def run_eval20(target_groups: list[str] | None, workers: int = 14) -> None:
    """Expand finalists + baseline by +10 paired Real-Style seeds (9001..10901 = 20 paired seeds total)."""
    entries = discover_checkpoints()
    if target_groups:
        allow = set(target_groups) | {"D_group_10500"}
        selected = [e for e in entries if e["group"] in allow or e.get("base_group") in allow]
    else:
        # Auto-select baseline + any group passing (or close to passing) Step 1 gates + main candidates A & B
        master = aggregate_results(write_files=False)
        allow = {"D_group_10500"}
        for g, gd in master["group_summary"].items():
            if gd.get("gate_overall_pass"):
                allow.add(g)
        # Always include both main candidates' best stage (by Old-3 fall then Target Key-3 fall)
        for base_g in ("S1_Core_RTS_MaxSubKL", "S1_Core_CompJVP_MaxSubKL"):
            cands = [f"{base_g}@it60", f"{base_g}@it120"]
            cands = [c for c in cands if c in master["group_summary"]]
            if cands:
                best = min(
                    cands,
                    key=lambda c: (
                        master["group_summary"][c]["domains"]["rs_old3_stress60"]["fell_pct"]["mean"] or 999.0,
                        master["group_summary"][c]["domains"]["rs_tgt_key3"]["fell_pct"]["mean"] or 999.0,
                    ),
                )
                allow.add(best)
        selected = [e for e in entries if e["group"] in allow]

    tasks = build_step1_eval_tasks(include_ideal_cpu=False)
    todo = [e for e in selected if not (EVAL_DIR / f"eval20extra_{e['ckpt_id']}.json").exists()]
    print(f"=== Step 1 Eval-20 Expansion: selected={len(selected)} ckpts ({sorted({e['group'] for e in selected})}), todo={len(todo)} ===", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(todo))) as pool:
        work = [(m, tasks, list(EVAL_SEEDS_EXTRA10), "eval20extra") for m in todo]
        for idx, r in enumerate(pool.imap_unordered(_eval_ckpt_worker, work), 1):
            print(
                f"  [Eval20 {idx:2d}/{len(todo)}] {r['ckpt_id']:36s} ({r.get('wall_s', 0):.1f}s, tot={time.perf_counter()-t0:.1f}s)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Phase 4: Variance-Decomposed Aggregation & Strict Step 1 Gate Verdict
# ---------------------------------------------------------------------------
def _agg_slice(sub_ts: dict[int, list[dict[str, Any]]], key: str, *, abs_val: bool = False) -> dict[str, Any]:
    s_means: dict[int, float] = {}
    ev_vars: list[float] = []
    n_eval_seeds_per_train: list[int] = []
    for ts, eps in sorted(sub_ts.items()):
        by_es: dict[int, list[float]] = defaultdict(list)
        for e in eps:
            v = e.get(key)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                by_es[int(e["eval_seed"])].append(abs(float(v)) if abs_val else float(v))
        vals = [float(np.mean(vs)) for _, vs in sorted(by_es.items()) if vs]
        if vals:
            s_means[ts] = float(np.mean(vals))
            n_eval_seeds_per_train.append(len(vals))
            if len(vals) > 1:
                ev_vars.append(float(np.var(vals, ddof=1)))
    if not s_means:
        return {"mean": None, "std_train": None, "std_eval": None, "n_eval_seeds": 0, "per_seed": {}}
    arr = list(s_means.values())
    return {
        "mean": round(float(np.mean(arr)), 5),
        "std_train": round(float(np.std(arr, ddof=0)), 5) if len(arr) > 1 else 0.0,
        "std_eval": round(float(math.sqrt(np.mean(ev_vars))), 5) if ev_vars else 0.0,
        "n_eval_seeds": int(min(n_eval_seeds_per_train)),
        "per_seed": {str(k): round(v, 5) for k, v in s_means.items()},
    }


def _agg_sym_slice(sub_ts: dict[int, list[dict[str, Any]]], cond: str, suite: str, l_reg: str, r_reg: str) -> dict[str, Any]:
    s_means: dict[int, float] = {}
    ev_vars: list[float] = []
    for ts, eps in sorted(sub_ts.items()):
        vals = _compute_sym_pairs(eps, cond, suite, l_reg, r_reg)
        if vals:
            s_means[ts] = float(np.mean(vals))
            if len(vals) > 1:
                ev_vars.append(float(np.var(vals, ddof=1)))
    if not s_means:
        return {"mean": None, "std_train": None, "std_eval": None, "per_seed": {}}
    arr = list(s_means.values())
    return {
        "mean": round(float(np.mean(arr)), 4),
        "std_train": round(float(np.std(arr, ddof=0)), 4) if len(arr) > 1 else 0.0,
        "std_eval": round(float(math.sqrt(np.mean(ev_vars))), 4) if ev_vars else 0.0,
        "per_seed": {str(k): round(v, 4) for k, v in s_means.items()},
    }


def _summarize_episode_set(
    all_eps: list[dict[str, Any]],
    gpu_map: dict[str, Any],
    gap_map: dict[str, Any],
    ppo_meta_map: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for e in all_eps:
        e["fell_pct"] = 100.0 if e["fell"] else 0.0

    by_group_ts: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in all_eps:
        by_group_ts[e["group"]][int(e["train_seed"])].append(e)

    domain_preds = {
        "rs_old6_omni60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni60",
        "rs_old3_stress60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] in HARD_OLD3 and e["suite"] == "omni60",
        "rs_old6_torso60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_torso_payload" and e["suite"] == "omni60",
        "rs_old6_frichigh60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_friction_high" and e["suite"] == "omni60",
        "rs_old6_arm60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "old6_arm_payload" and e["suite"] == "omni60",
        "rs_unl_bwd30": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04",
        "rs_unl_rep30_bwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["regime"] == "rep30_ss_bwd",
        "rs_unl_long120": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == "unloaded" and e["regime"] == "long120_mixed",
        "rs_tgt_bwd30": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "steady30_bwd04",
        "rs_tgt_rep30_bwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "rep30_ss_bwd",
        "rs_tgt_rep30_fwd": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "rep30_ss_fwd",
        "rs_tgt_key3": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] in ("steady30_bwd04", "rep30_ss_bwd", "rep30_ss_fwd"),
        "rs_tgt_omni60": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["suite"] == "omni60",
        "rs_tgt_long120": lambda e: e["sim_mode"] == "realstyle" and e["condition"] == CONDITION and e["regime"] == "long120_mixed",
        "ideal_old6_omni60": lambda e: e["sim_mode"] == "ideal" and e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni60",
        "ideal_old3_stress60": lambda e: e["sim_mode"] == "ideal" and e["condition"] in HARD_OLD3 and e["suite"] == "omni60",
        "ideal_tgt_key3": lambda e: e["sim_mode"] == "ideal" and e["condition"] == CONDITION and e["regime"] in ("steady30_bwd04", "rep30_ss_bwd", "rep30_ss_fwd"),
        "ideal_unl_bwd30": lambda e: e["sim_mode"] == "ideal" and e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04",
    }

    order = ["D_group_10500"] + [f"{g.name}@it{it}" for g in GROUPS for it in PPO_SAVE_ITERS]
    ordered_groups = [g for g in order if g in by_group_ts] + [g for g in sorted(by_group_ts) if g not in order]

    summary: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    for g in ordered_groups:
        ts_map = by_group_ts[g]
        n_ts = len(ts_map)
        g_entry: dict[str, Any] = {"group": g, "n_train_seeds": n_ts, "domains": {}, "symmetry": {}}
        row: dict[str, Any] = {"group": g, "n_train_seeds": n_ts}

        for dn, pred in domain_preds.items():
            sub_ts = {ts: [e for e in eps if pred(e)] for ts, eps in ts_map.items()}
            d_obj = {
                mk: _agg_slice(sub_ts, mk)
                for mk in ("fell_pct", "surv_s", "vx_rmse_alive", "vx_rmse_pen", "p99_abs_pitch_deg", "bwd_yaw_deg_s", "foot_width_mean_m", "action_rate_l2_mean")
            }
            if dn in ("rs_unl_bwd30", "ideal_unl_bwd30", "rs_tgt_bwd30"):
                d_obj["abs_bwd_yaw_deg_s"] = _agg_slice(sub_ts, "bwd_yaw_deg_s", abs_val=True)
            g_entry["domains"][dn] = d_obj

            row[f"{dn}_fall"] = d_obj["fell_pct"]["mean"]
            if dn in ("rs_old6_omni60", "rs_old3_stress60", "rs_tgt_key3", "rs_tgt_bwd30", "rs_tgt_omni60", "rs_tgt_long120", "rs_unl_long120"):
                row[f"{dn}_fall_std_tr"] = d_obj["fell_pct"]["std_train"]
                row[f"{dn}_fall_std_ev"] = d_obj["fell_pct"]["std_eval"]
                row[f"{dn}_vx_pen"] = d_obj["vx_rmse_pen"]["mean"]
            if dn == "rs_unl_bwd30":
                row["rs_unl_bwd30_yaw_signed"] = d_obj["bwd_yaw_deg_s"]["mean"]
                row["rs_unl_bwd30_abs_yaw"] = d_obj["abs_bwd_yaw_deg_s"]["mean"]
                row["rs_unl_bwd30_abs_yaw_std_tr"] = d_obj["abs_bwd_yaw_deg_s"]["std_train"]
                row["rs_unl_bwd30_abs_yaw_std_ev"] = d_obj["abs_bwd_yaw_deg_s"]["std_eval"]
            if dn == "rs_old3_stress60":
                row["n_eval_seeds"] = d_obj["fell_pct"]["n_eval_seeds"]

        # Real-Style L/R Symmetry (unloaded lat/yaw, target lat)
        rs_only_ts = {ts: [e for e in eps if e["sim_mode"] == "realstyle"] for ts, eps in ts_map.items()}
        g_entry["symmetry"]["rs_unl_lat_asym_pct"] = _agg_sym_slice(rs_only_ts, "unloaded", "omni6", "lat_l", "lat_r")
        g_entry["symmetry"]["rs_unl_yaw_asym_pct"] = _agg_sym_slice(rs_only_ts, "unloaded", "omni6", "yaw_p", "yaw_m")
        g_entry["symmetry"]["rs_tgt_lat_asym_pct"] = _agg_sym_slice(rs_only_ts, CONDITION, "omni6", "lat_l", "lat_r")
        row["rs_unl_lat_asym_pct"] = g_entry["symmetry"]["rs_unl_lat_asym_pct"]["mean"]
        row["rs_unl_lat_asym_std_tr"] = g_entry["symmetry"]["rs_unl_lat_asym_pct"]["std_train"]
        row["rs_tgt_lat_asym_pct"] = g_entry["symmetry"]["rs_tgt_lat_asym_pct"]["mean"]

        # GPU Ideal Old-6 & Gait Symmetry cross-check
        g_ckpts = sorted({e["ckpt_id"] for eps in ts_map.values() for e in eps})
        g_gpu = [gpu_map[c] for c in g_ckpts if c in gpu_map]
        if g_gpu:
            o6_fall = [x["old6_retention"]["old6_mean_fall_pct"] for x in g_gpu]
            o6_vx = [x["old6_retention"]["old6_mean_vx_rmse"] for x in g_gpu]
            g_lat = [x["gait_symmetry_unloaded"]["summary"]["lateral_vy_asym_pct"] for x in g_gpu]
            g_yaw = [abs(x["gait_symmetry_unloaded"]["summary"]["bwd04_yaw_drift_deg_s"]) for x in g_gpu]
            g_entry["gpu_ideal"] = {
                "old6_fall_pct": round(float(np.mean(o6_fall)), 3),
                "old6_vx_rmse": round(float(np.mean(o6_vx)), 5),
                "gait_lat_asym_pct": round(float(np.mean(g_lat)), 3),
                "gait_lat_asym_std_tr": round(float(np.std(g_lat, ddof=0)), 3) if len(g_lat) > 1 else 0.0,
                "gait_abs_bwd_yaw_deg_s": round(float(np.mean(g_yaw)), 3),
                "per_ckpt_lat_asym": {c: round(gpu_map[c]["gait_symmetry_unloaded"]["summary"]["lateral_vy_asym_pct"], 3) for c in g_ckpts if c in gpu_map},
            }
            row["gpu_old6_fall"] = g_entry["gpu_ideal"]["old6_fall_pct"]
            row["gpu_old6_vx"] = g_entry["gpu_ideal"]["old6_vx_rmse"]
            row["gpu_lat_asym_pct"] = g_entry["gpu_ideal"]["gait_lat_asym_pct"]
            row["gpu_lat_asym_std_tr"] = g_entry["gpu_ideal"]["gait_lat_asym_std_tr"]
            row["gpu_abs_bwd_yaw"] = g_entry["gpu_ideal"]["gait_abs_bwd_yaw_deg_s"]

        # Closed-loop imagined_vs_true_gap
        g_gaps = [gap_map[c] for c in g_ckpts if c in gap_map]
        if g_gaps:
            g_entry["imagined_gap"] = {
                "h24_signed_mean": round(float(np.mean([x["h24"]["signed_per_step_gap_wm_minus_true"] for x in g_gaps])), 4),
                "h24_abs_mean": round(float(np.mean([x["h24"]["abs_per_step_gap"] for x in g_gaps])), 4),
                "h48_signed_mean": round(float(np.mean([x["h48"]["signed_per_step_gap_wm_minus_true"] for x in g_gaps])), 4),
                "h48_abs_mean": round(float(np.mean([x["h48"]["abs_per_step_gap"] for x in g_gaps])), 4),
            }
            row["gap_h24_signed"] = g_entry["imagined_gap"]["h24_signed_mean"]
            row["gap_h24_abs"] = g_entry["imagined_gap"]["h24_abs_mean"]
            row["gap_h48_signed"] = g_entry["imagined_gap"]["h48_signed_mean"]
            row["gap_h48_abs"] = g_entry["imagined_gap"]["h48_abs_mean"]

        # PPO KL / LR telemetry at this stage (if PPO group)
        if "@it" in g:
            base_g, stg = g.split("@")
            it_num = int(stg.replace("it", ""))
            kl_olds, kl_news, kl_alls, lrs, ancs = [], [], [], [], []
            for ts in sorted(ts_map.keys()):
                arm = f"{base_g}_s{ts}"
                if arm in ppo_meta_map:
                    logs = ppo_meta_map[arm].get("ppo_log", [])
                    match = [r for r in logs if int(r["iter"]) == it_num]
                    if match:
                        kl_olds.append(match[0]["kl_old"])
                        kl_news.append(match[0]["kl_new"])
                        kl_alls.append(match[0]["kl_all"])
                        lrs.append(match[0]["actor_lr"])
                        ancs.append(match[0]["anchor_mse"])
            if kl_olds:
                g_entry["ppo_telemetry"] = {
                    "kl_old_mean": round(float(np.mean(kl_olds)), 5),
                    "kl_new_mean": round(float(np.mean(kl_news)), 5),
                    "kl_all_mean": round(float(np.mean(kl_alls)), 5),
                    "actor_lr_mean": round(float(np.mean(lrs)), 7),
                    "actor_lr_max": round(float(np.max(lrs)), 7),
                    "anchor_mse_mean": round(float(np.mean(ancs)), 5),
                }
                row["ppo_kl_old"] = g_entry["ppo_telemetry"]["kl_old_mean"]
                row["ppo_kl_new"] = g_entry["ppo_telemetry"]["kl_new_mean"]
                row["ppo_kl_all"] = g_entry["ppo_telemetry"]["kl_all_mean"]
                row["ppo_actor_lr"] = g_entry["ppo_telemetry"]["actor_lr_mean"]

        # Strict Step 1 Gate Verdict
        old3_fall = g_entry["domains"]["rs_old3_stress60"]["fell_pct"]["mean"]
        old3_std = g_entry["domains"]["rs_old3_stress60"]["fell_pct"]["std_train"]
        tgt_k3_fall = g_entry["domains"]["rs_tgt_key3"]["fell_pct"]["mean"]
        unl_abs_yaw = g_entry["domains"]["rs_unl_bwd30"]["abs_bwd_yaw_deg_s"]["mean"]
        unl_signed_yaw = abs(g_entry["domains"]["rs_unl_bwd30"]["bwd_yaw_deg_s"]["mean"] or 999.0)
        gpu_lat = g_entry.get("gpu_ideal", {}).get("gait_lat_asym_pct")
        rs_lat = g_entry["symmetry"]["rs_unl_lat_asym_pct"]["mean"]

        g_old3_mean = (old3_fall is not None) and (old3_fall <= 3.0)
        g_old3_std = (old3_std is not None) and (old3_std <= 5.0)
        g_tgt_k3 = (tgt_k3_fall is not None) and (tgt_k3_fall <= 5.0)
        g_lat_gpu = (gpu_lat is not None) and (gpu_lat <= 3.0)
        g_lat_rs = (rs_lat is not None) and (rs_lat <= 3.0)
        g_yaw_abs = (unl_abs_yaw is not None) and (unl_abs_yaw <= 1.0)
        # Note: report both strict per-episode |yaw|<=1.0 AND mean-signed |mean(yaw)|<=1.0, use strict |yaw|<=1.0 for primary gate!
        overall_pass = bool(g_old3_mean and g_old3_std and g_tgt_k3 and g_lat_gpu and g_lat_rs and g_yaw_abs)
        g_entry["gates"] = {
            "old3_fall_le_3pct": g_old3_mean,
            "old3_std_train_le_5pct": g_old3_std,
            "tgt_key3_fall_le_5pct": g_tgt_k3,
            "lat_asym_gpu_le_3pct": g_lat_gpu,
            "lat_asym_rs_unl_le_3pct": g_lat_rs,
            "unl_bwd30_abs_yaw_le_1deg": g_yaw_abs,
            "unl_bwd30_signed_mean_abs_yaw_le_1deg": bool(unl_signed_yaw <= 1.0),
            "overall_pass": overall_pass,
        }
        g_entry["gate_overall_pass"] = overall_pass
        row["gate_pass"] = "PASS" if overall_pass else "FAIL"

        summary[g] = g_entry
        csv_rows.append(row)
    return summary, csv_rows


def aggregate_results(*, write_files: bool = True) -> dict[str, Any]:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    gpu_p = EVAL_DIR / "gpu_ideal_old6_and_gait.json"
    gpu_map = json.loads(gpu_p.read_text(encoding="utf-8")) if gpu_p.exists() else {}
    gap_p = AUDIT_DIR / "closed_loop_imagined_gap.json"
    gap_map = json.loads(gap_p.read_text(encoding="utf-8")) if gap_p.exists() else {}
    wm_p = AUDIT_DIR / "post_wm_audit.json"
    wm_map = json.loads(wm_p.read_text(encoding="utf-8")) if wm_p.exists() else {}

    ppo_meta_map: dict[str, Any] = {}
    if PPO_DIR.exists():
        for d in PPO_DIR.iterdir():
            mp_f = d / "train_meta.json"
            if mp_f.exists():
                ppo_meta_map[d.name] = json.loads(mp_f.read_text(encoding="utf-8"))

    # 1. Primary 10-seed evaluation set across ALL groups
    eps10: list[dict[str, Any]] = []
    for p in sorted(EVAL_DIR.glob("eval10_*.json")):
        eps10.extend(json.loads(p.read_text(encoding="utf-8"))["episodes"])
    summary10, rows10 = _summarize_episode_set(eps10, gpu_map, gap_map, ppo_meta_map)

    # 2. Expanded 20-seed evaluation set (merge eval10 + eval20extra for ckpts that have eval20extra)
    extra_ckpts = {p.stem[len("eval20extra_") :] for p in EVAL_DIR.glob("eval20extra_*.json")}
    eps20: list[dict[str, Any]] = []
    if extra_ckpts:
        for e in eps10:
            if e["ckpt_id"] in extra_ckpts:
                eps20.append(dict(e))
        for p in sorted(EVAL_DIR.glob("eval20extra_*.json")):
            eps20.extend(json.loads(p.read_text(encoding="utf-8"))["episodes"])
    summary20, rows20 = _summarize_episode_set(eps20, gpu_map, gap_map, ppo_meta_map) if eps20 else ({}, [])

    master = {
        "n_episodes_10seed": len(eps10),
        "n_episodes_20seed_finalists": len(eps20),
        "group_summary": summary10,
        "group_summary_20seed": summary20,
        "post_wm_audit": wm_map,
        "imagined_gap_audit": gap_map,
    }

    if write_files:
        # Write 10-seed summary CSV
        if rows10:
            keys = list(dict.fromkeys(k for r in rows10 for k in r.keys()))
            with (TABLE_DIR / "step1_summary_10seed.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows10)
        # Write 20-seed summary CSV
        if rows20:
            keys20 = list(dict.fromkeys(k for r in rows20 for k in r.keys()))
            with (TABLE_DIR / "step1_summary_20seed.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys20)
                w.writeheader()
                w.writerows(rows20)
        # Write full episode-level CSV (10-seed + 20-seed extra)
        all_ep_combined = list(eps10) + [
            e for p in sorted(EVAL_DIR.glob("eval20extra_*.json")) for e in json.loads(p.read_text(encoding="utf-8"))["episodes"]
        ]
        if all_ep_combined:
            ep_fields = [
                "group", "ckpt_id", "stage", "train_seed", "sim_mode", "condition", "suite", "regime", "eval_seed",
                "total_s", "surv_s", "fell", "term_reason", "vx_rmse_alive", "vx_rmse_pen", "vy_rmse_alive", "wz_rmse_alive",
                "p99_abs_pitch_deg", "max_abs_pitch_deg", "min_z_m", "foot_width_mean_m", "foot_width_below_d0_pct",
                "bwd_yaw_deg_s", "mean_vy_achieved", "mean_wz_achieved", "action_rate_l2_mean", "peak_torque_nm",
            ]
            with (TABLE_DIR / "step1_episode_level.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=ep_fields)
                w.writeheader()
                for e in all_ep_combined:
                    w.writerow({k: e.get(k) for k in ep_fields})
        # Write Post-WM CSV
        if wm_map:
            wm_rows = []
            for lbl, d in wm_map.items():
                wm_rows.append({
                    "wm_label": lbl,
                    "ideal_old6_h1": round(d["ideal_old6_val"]["h1"]["vxy"], 5),
                    "ideal_old6_h8": round(d["ideal_old6_val"]["h8"]["vxy"], 5),
                    "ideal_old6_h24": round(d["ideal_old6_val"]["h24"]["vxy"], 5),
                    "rs_old6_h1": round(d["rs_old6_val"]["h1"]["vxy"], 5),
                    "rs_old6_h8": round(d["rs_old6_val"]["h8"]["vxy"], 5),
                    "rs_old6_h24": round(d["rs_old6_val"]["h24"]["vxy"], 5),
                    "hard_sw_rs_h24": round(d["hard_switch_rs"]["h24"]["vxy"], 5),
                    "tgt_ho_rs_h24": round(d["target_holdout_rs"]["h24"]["vxy"], 5),
                })
            with (TABLE_DIR / "step1_post_wm_audit.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(wm_rows[0].keys()))
                w.writeheader()
                w.writerows(wm_rows)
        # Write gate verdict JSON
        gate_verdict = {
            "thresholds": {
                "rs_old3_60s_fall_mean_pct_le": 3.0,
                "rs_old3_60s_fall_std_train_pct_le": 5.0,
                "rs_target_key3_fall_mean_pct_le": 5.0,
                "lat_asym_pct_le": 3.0,
                "rs_unloaded_bwd30_abs_yaw_deg_s_le": 1.0,
            },
            "eval10_verdicts": {g: gd["gates"] for g, gd in summary10.items()},
            "eval20_verdicts": {g: gd["gates"] for g, gd in summary20.items()},
        }
        (TABLE_DIR / "step1_gate_verdict.json").write_text(json.dumps(gate_verdict, indent=2), encoding="utf-8")
        (TABLE_DIR / "step1_results.json").write_text(json.dumps(master, indent=2, default=_json_default), encoding="utf-8")
        print(f"=== Aggregation Done: 10-seed={len(eps10)} eps, 20-seed={len(eps20)} eps -> {TABLE_DIR} ===", flush=True)
        for r in rows10:
            print(
                f"  [10s] {r['group']:32s} | Old3={r.get('rs_old3_stress60_fall')}%±{r.get('rs_old3_stress60_fall_std_tr')}% "
                f"| TgtK3={r.get('rs_tgt_key3_fall')}%±{r.get('rs_tgt_key3_fall_std_tr')}% "
                f"| lat(GPU/RS)={r.get('gpu_lat_asym_pct')}/{r.get('rs_unl_lat_asym_pct')}% "
                f"| |yaw|={r.get('rs_unl_bwd30_abs_yaw')}°/s | {r.get('gate_pass')}",
                flush=True,
            )
        if rows20:
            print("  --- 20-Seed Expanded Finalists ---", flush=True)
            for r in rows20:
                print(
                    f"  [20s] {r['group']:32s} | Old3={r.get('rs_old3_stress60_fall')}%±{r.get('rs_old3_stress60_fall_std_tr')}% "
                    f"| TgtK3={r.get('rs_tgt_key3_fall')}%±{r.get('rs_tgt_key3_fall_std_tr')}% "
                    f"| lat(GPU/RS)={r.get('gpu_lat_asym_pct')}/{r.get('rs_unl_lat_asym_pct')}% "
                    f"| |yaw|={r.get('rs_unl_bwd30_abs_yaw')}°/s | {r.get('gate_pass')}",
                    flush=True,
                )
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 1 PPO-WM Mechanism Fix & Same-Domain Replay Orchestrator")
    ap.add_argument(
        "--phase",
        choices=("train", "post_wm_audit", "imagined_gap", "eval10", "eval20", "aggregate", "all"),
        required=True,
    )
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(TRAIN_SEEDS))
    ap.add_argument("--eval20-groups", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    STEP1_ROOT.mkdir(parents=True, exist_ok=True)
    if args.phase == "train":
        run_train(args.groups, args.seeds, args.device)
    elif args.phase == "post_wm_audit":
        run_post_wm_audit(args.device)
    elif args.phase == "imagined_gap":
        run_imagined_gap_audit(args.device)
    elif args.phase == "eval10":
        run_eval10(args.workers, args.device, cpu_only=args.cpu_only, gpu_only=args.gpu_only)
    elif args.phase == "eval20":
        run_eval20(args.eval20_groups, args.workers)
    elif args.phase == "aggregate":
        aggregate_results(write_files=True)
    elif args.phase == "all":
        run_train(args.groups, args.seeds, args.device)
        run_post_wm_audit(args.device)
        run_imagined_gap_audit(args.device)
        run_eval10(args.workers, args.device)
        run_eval20(args.eval20_groups, args.workers)
        aggregate_results(write_files=True)


if __name__ == "__main__":
    main()
