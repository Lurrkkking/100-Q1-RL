#!/usr/bin/env python3
"""Real-Style SIM Few-Shot Joint Continual Learning Matrix & Full Section 6 Evaluator.

All arms initialize from `D_group_10500` with identical fixed conventional SIM replay
(25% SIM_GT + 25% SIM_RTS) + 50% Real-style new-dynamics data (NO target-load GT ever
enters WM labels, Actor input, or Encoder history):
  1. Baseline               : D_group_10500 unmodified
  2. REALSTYLE-WM0          : Comp data, WM frozen, Encoder frozen, Actor BPTT60, JVP OFF
  3. REALSTYLE-Joint-RTS    : RTS data,  WM100 + Enc + Actor BPTT60, JVP OFF
  4. REALSTYLE-Joint-Comp   : Comp data, WM100 + Enc + Actor BPTT60, JVP OFF
  5. REALSTYLE-Joint-Comp-JVP : Comp data, WM100 + Enc + Actor BPTT60, JVP=0.05 (SIM_GT FD ONLY)

Unified config:
  - WM100 (batch=256, lr=1e-4, H=8), BPTT60 (batch=512, H=24)
  - Save checkpoints at step 0 / 5 / 10 / 20 / 40 / 60
  - Preserve Foot Width Reward & Anchor=2.0, Mirror Loss OFF
"""
from __future__ import annotations

import argparse
import hashlib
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
from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.deep_diagnostics import (
    eval_encoder_health_and_drift,
    eval_multistep_sensitivity_and_return_grad_vs_mujoco,
    eval_pred_vs_true_reward_gap,
)
from q1_supermimic.continual.diagnostics import eval_action_jacobians_suite, eval_wm_horizons
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    eval_policy_realstyle_closed_loop,
    eval_target_load_jacobian_retgrad_and_gap,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    save_continual_checkpoint,
    train_anchored_bptt,
)
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")
SAVE_STEPS = (0, 5, 10, 20, 40, 60)
GAIT_EVAL_STEPS = (0, 20, 40, 60)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _json_default(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)


def _load_realstyle_pools(ds_dir: Path, prefix: str, device: str) -> dict[str, ExperiencePool]:
    out: dict[str, ExperiencePool] = {}
    for split in ("train", "holdout4"):
        for kind, prov in (
            ("sim_gt", PROVENANCE_SIM_GT),
            ("sim_rts", PROVENANCE_REAL_EST),
            ("sim_comp", PROVENANCE_REAL_EST),
        ):
            p = ds_dir / f"{prefix}_{split}_{kind}.pt"
            d = torch.load(p, map_location="cpu", weights_only=False)
            out[f"{split}_{kind}"] = build_pool_from_dict(
                d, label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device
            )
    return out


def _eval_post_wm_full(
    bundle,
    ref_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    condition: str,
    rs_cfg: RealStyleSimCfg,
    sim_gt_val: ExperiencePool,
    sim_rts_val: ExperiencePool,
    target_ho_gt: ExperiencePool,
    target_ho_rts: ExperiencePool,
    target_ho_comp: ExperiencePool,
    cached_target_probes: list[dict[str, Any]] | None,
    cached_nom_jac: dict[str, Any],
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate WM H1/H8/H24 vs independent GT, target-load FD Jacobian & H8/H24 Return Gradients, nominal FD, and Encoder drift."""
    wm_target_gt = eval_wm_horizons(bundle, rep, target_ho_gt, max_windows=512, seed=801)
    wm_target_rts = eval_wm_horizons(bundle, rep, target_ho_rts, max_windows=512, seed=802)
    wm_target_comp = eval_wm_horizons(bundle, rep, target_ho_comp, max_windows=512, seed=803)
    wm_sim_gt = eval_wm_horizons(bundle, rep, sim_gt_val, max_windows=512, seed=701)
    wm_sim_rts = eval_wm_horizons(bundle, rep, sim_rts_val, max_windows=512, seed=704)

    target_jac_ret, probes_out = eval_target_load_jacobian_retgrad_and_gap(
        bundle,
        rep,
        tmp_env,
        condition,
        cfg=rs_cfg,
        n_probes=8,
        return_horizons=(8, 24),
        eps=0.01,
        seed=777,
        device=device,
        cached_probes=cached_target_probes,
    )

    jac_nom, probes_n, base_jacs_n, fd_jacs_n = eval_action_jacobians_suite(
        bundle,
        ref_bundle,
        rep,
        sim_gt_val,
        probes=cached_nom_jac.get("probes"),
        base_jacs=cached_nom_jac.get("base_jacs"),
        fd_jacs=cached_nom_jac.get("fd_jacs"),
        n_probes=12,
        seed=314,
    )
    cached_nom_jac["probes"] = probes_n
    cached_nom_jac["base_jacs"] = base_jacs_n
    cached_nom_jac["fd_jacs"] = fd_jacs_n

    ms_nom = eval_multistep_sensitivity_and_return_grad_vs_mujoco(
        bundle, rep, tmp_env, sim_gt_val, horizons=(1, 8, 24), return_horizons=(8, 24), n_probes=8, eps=0.01, seed=414
    )
    enc = eval_encoder_health_and_drift(bundle, ref_bundle, sim_gt_val, target_ho_comp)

    return (
        {
            "wm_target_holdout_gt": wm_target_gt,
            "wm_target_holdout_rts": wm_target_rts,
            "wm_target_holdout_comp": wm_target_comp,
            "wm_sim_val_gt": wm_sim_gt,
            "wm_sim_val_rts": wm_sim_rts,
            "target_load_jacobian_and_retgrad": target_jac_ret,
            "nominal_jacobian": jac_nom,
            "nominal_multistep_and_retgrad": ms_nom,
            "encoder_health_and_drift": enc,
        },
        probes_out,
    )


def _run_arm(
    arm_name: str,
    *,
    condition: str,
    rs_cfg: RealStyleSimCfg,
    new_train_pool: ExperiencePool,
    freeze_wm: bool,
    lam_jvp: float,
    wm_seed: int,
    bptt_seed: int,
    base_payload: dict[str, Any],
    ref_bundle,
    rep,
    tmp_env: Q1VelocityEnv,
    sim_gt_train: ExperiencePool,
    sim_gt_val: ExperiencePool,
    sim_rts_train: ExperiencePool,
    sim_rts_val: ExperiencePool,
    target_ho_gt: ExperiencePool,
    target_ho_rts: ExperiencePool,
    target_ho_comp: ExperiencePool,
    jvp_bank: dict[str, torch.Tensor] | None,
    env_cache: dict[str, tuple],
    rs_target_model,
    rs_unloaded_model,
    cached_target_probes: list[dict[str, Any]] | None,
    cached_nom_jac: dict[str, Any],
    out_dir: Path,
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.time()
    print(
        f"\n=== [Condition={condition} | Arm={arm_name}] freeze_wm={freeze_wm} | JVP={lam_jvp} | new_prov={new_train_pool.provenance} ===",
        flush=True,
    )
    bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)

    # 1. WM100 phase (or frozen for WM0)
    if freeze_wm:
        wm_res = {
            "wm_time_s": 0.0,
            "frozen": True,
            "lam_jvp": 0.0,
            "loss_hist": [],
            "jvp_grad_telemetry": [],
        }
        print("  [WM] Frozen (REALSTYLE-WM0)", flush=True)
    else:
        wm_cfg = ContinualWMCfg(
            wm_steps=100,
            wm_batch=256,
            wm_lr=1e-4,
            wm_horizon=8,
            new_fraction=0.50,
            sim_rts_fraction=0.25,
            seed=wm_seed,
        )
        wm_res = train_continual_wm_3pool_optional_jvp(
            bundle,
            rep,
            base_payload["config"]["wm"],
            sim_gt_train,
            sim_rts_train,
            new_train_pool,
            wm_cfg,
            jvp_bank=jvp_bank if lam_jvp > 0.0 else None,
            lam_jvp=lam_jvp,
            jvp_batch=32,
            jvp_eps=0.01,
        )
        print(
            f"  [WM100] done in {wm_res['wm_time_s']}s | loss_end={wm_res['loss_hist'][-1] if wm_res['loss_hist'] else {}}",
            flush=True,
        )

    # 2. Post-WM mechanistic diagnostics (against independent GT & true target-load MuJoCo FD!)
    post_wm, cached_target_probes = _eval_post_wm_full(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        condition,
        rs_cfg,
        sim_gt_val,
        sim_rts_val,
        target_ho_gt,
        target_ho_rts,
        target_ho_comp,
        cached_target_probes,
        cached_nom_jac,
        device,
    )
    wt = post_wm["wm_target_holdout_gt"]
    tj = post_wm["target_load_jacobian_and_retgrad"]
    print(
        f"  [Post-WM Target GT] H1/H8/H24 vxy={wt['h1']['vxy']:.4f}/{wt['h8']['vxy']:.4f}/{wt['h24']['vxy']:.4f} | "
        f"Target J_dvx cos={tj['J_dvx_vs_target_fd']['cos_mean']:.3f} (sgn={tj['J_dvx_vs_target_fd']['sign_agree_mean']:.2f}) | "
        f"Target retGrad H8/H24={tj['return_grads_vs_target_fd']['h8']['cos_mean']:.3f}/{tj['return_grads_vs_target_fd']['h24']['cos_mean']:.3f} | "
        f"Target gap={tj['imagined_vs_true_return']['signed_per_step_gap_wm_minus_true']:+.4f}",
        flush=True,
    )

    # 3. Actor BPTT60 phase (Anchor=2.0, Foot Width preserved, Mirror OFF, save step 0/5/10/20/40/60)
    stages: dict[str, Any] = {}
    ckpt_dir = out_dir / "checkpoints" / arm_name

    def _cb(step: int, cur_bundle, cur_critic):
        ckpt_p = save_continual_checkpoint(
            base_payload,
            cur_bundle,
            cur_critic,
            ckpt_dir / f"ckpt_step{step:03d}.pt",
            counters_update={"condition": condition, "arm": arm_name, "bptt_step": step},
        )
        # Independent real-style closed-loop on TARGET load + UNLOADED
        cl_target = eval_policy_realstyle_closed_loop(
            cur_bundle, condition, cfg=rs_cfg, eval_steps=300, seed=9001, device=device, cached_model=rs_target_model
        )
        cl_unloaded = eval_policy_realstyle_closed_loop(
            cur_bundle, "unloaded", cfg=rs_cfg, eval_steps=300, seed=9501, device=device, cached_model=rs_unloaded_model
        )
        # Nominal pred-vs-true reward gap + target-load imagined-vs-true return gap
        rgap_nom = eval_pred_vs_true_reward_gap(cur_bundle, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616)
        # Re-evaluate target imagined return with current policy/WM on the shared probe bank?
        # Even better: also evaluate imagined vs true return gap along the CURRENT policy's own target rollout!
        target_diag_cur, _ = eval_target_load_jacobian_retgrad_and_gap(
            cur_bundle,
            rep,
            tmp_env,
            condition,
            cfg=rs_cfg,
            n_probes=8,
            return_horizons=(8, 24),
            eps=0.01,
            seed=777,
            device=device,
            cached_probes=cached_target_probes,
        )
        ev: dict[str, Any] = {
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": _sha256_file(ckpt_p),
            "realstyle_target_closed_loop": cl_target,
            "realstyle_unloaded_closed_loop": cl_unloaded,
            "pred_vs_true_gap_nominal": rgap_nom,
            "imagined_vs_true_return_target": target_diag_cur["imagined_vs_true_return"],
        }
        if step in GAIT_EVAL_STEPS:
            ev["old6_retention"] = _eval_old6(cur_bundle, env_cache, device)
            ev["gait_symmetry_unloaded"] = evaluate_gait_and_symmetry(cur_bundle, device=device, envs_per_regime=4, eval_steps=300)
        stages[f"step{step}"] = ev

        st = cl_target["summary"]
        su = cl_unloaded["summary"]
        print(
            f"  [step{step:02d}] TARGET({condition}): surv={st['mean_surv_s']:.2f}s fall={st['fall_pct']:4.1f}% "
            f"vx={st['mean_vx_rmse']:.4f} vy={st['mean_vy_rmse']:.4f} trans={st['mean_transient_vxy_rmse']:.4f} "
            f"maxP={st['max_abs_pitch_deg']:4.1f}° ov={st['max_vx_overshoot']:.3f} | "
            f"UNL: fall={su['fall_pct']:3.1f}% vx={su['mean_vx_rmse']:.4f} fw={su['foot_width_mean_m']:.3f} "
            f"latAsym={su['lat_lr_asym_pct']:.1f}% | gap(nom/tgt)={rgap_nom['signed_gap_wm_minus_true']:+.3f}/{target_diag_cur['imagined_vs_true_return']['signed_per_step_gap_wm_minus_true']:+.3f}",
            flush=True,
        )
        return {"saved": True}

    bptt_cfg = ContinualBPTTCfg(
        bptt_steps=60,
        bptt_batch=512,
        bptt_horizon=24,
        new_start_fraction=0.50,
        sim_rts_start_fraction=0.25,
        anchor_weight=2.0,
        anchor_new_fraction=0.0,
        anchor_sim_rts_fraction=0.50,
        enable_mirror_loss=False,
        seed=bptt_seed,
    )
    bptt_res = train_anchored_bptt(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        base_payload,
        sim_gt_train,
        new_train_pool,
        bptt_cfg,
        sim_rts_pool=sim_rts_train,
        save_actor_steps=SAVE_STEPS,
        save_actor_callback=_cb,
    )

    return (
        {
            "arm_name": arm_name,
            "condition": condition,
            "freeze_wm": freeze_wm,
            "lam_jvp": lam_jvp,
            "wm_seed": wm_seed,
            "bptt_seed": bptt_seed,
            "elapsed_s": round(time.time() - t0, 2),
            "wm_result": wm_res,
            "post_wm_diagnostics": post_wm,
            "bptt_exposures": bptt_res["bptt_exposures"],
            "bptt_log": bptt_res["bptt_log"],
            "stages": stages,
        },
        cached_target_probes,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 5-arm Real-Style SIM Comp Few-Shot Matrix.")
    ap.add_argument("--condition", type=str, required=True, choices=("heavy6kg", "rear_pendulum_2p5kg", "front_pendulum_2p5kg"))
    ap.add_argument("--scale", type=str, default="scale_a", choices=("scale_a", "scale_b"))
    ap.add_argument("--arms", type=str, default="ALL", help="Comma-separated arms or ALL.")
    ap.add_argument("--report-file", type=Path, default=None, help="Optional per-worker report JSON for parallel execution.")
    ap.add_argument("--skip-baseline", action="store_true", help="Skip Baseline evaluation (already saved in main JSON).")
    ap.add_argument("--wm-seed", type=int, default=42)
    ap.add_argument("--bptt-seed", type=int, default=142)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    tag = f"{args.condition}_{args.scale}"
    ds_dir = OUT_ROOT / "datasets" / tag
    exp_dir = OUT_ROOT / "experiments" / tag
    exp_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_file if args.report_file is not None else (exp_dir / f"experiment_results_{tag}.json")
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save() -> None:
        report_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")

    device = args.device
    rs_cfg = RealStyleSimCfg()
    print(f"\n================ [RealStyle Few-Shot Matrix: {tag}] ================", flush=True)
    base_payload = torch.load(DGROUP_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    # Fixed conventional SIM replay pools (identical across all arms!)
    sim_gt_train = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    sim_rts_train = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    sim_gt_val = build_pool_from_dict(
        torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    sim_rts_val = build_pool_from_dict(
        torch.load(DG_SIM_RTS_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )

    # Load same-trajectory paired Real-Style pools for this condition & scale
    rs_pools = _load_realstyle_pools(ds_dir, tag, device=device)
    rs_target_model = build_realstyle_mjmodel(args.condition, cfg=rs_cfg, include_visuals=False)
    rs_unloaded_model = build_realstyle_mjmodel("unloaded", cfg=rs_cfg, include_visuals=False)
    env_cache = {p: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}

    cached_target_probes: list[dict[str, Any]] | None = None
    cached_nom_jac: dict[str, Any] = {}

    report["meta"] = {
        "condition": args.condition,
        "scale": args.scale,
        "init_ckpt": str(DGROUP_10500_CKPT),
        "init_ckpt_sha256": _sha256_file(DGROUP_10500_CKPT),
        "realstyle_cfg": rs_cfg.to_dict(),
        "wm_seed": args.wm_seed,
        "bptt_seed": args.bptt_seed,
    }

    # 1. Baseline (D_group_10500 unmodified)
    if (not args.skip_baseline) and ("Baseline" not in report):
        print(f"\n=== [Condition={args.condition} | Arm=Baseline (D_group_10500)] ===", flush=True)
        post_wm_b, cached_target_probes = _eval_post_wm_full(
            ref_bundle,
            ref_bundle,
            rep,
            tmp_env,
            args.condition,
            rs_cfg,
            sim_gt_val,
            sim_rts_val,
            rs_pools["holdout4_sim_gt"],
            rs_pools["holdout4_sim_rts"],
            rs_pools["holdout4_sim_comp"],
            cached_target_probes,
            cached_nom_jac,
            device,
        )
        cl_t = eval_policy_realstyle_closed_loop(
            ref_bundle, args.condition, cfg=rs_cfg, eval_steps=300, seed=9001, device=device, cached_model=rs_target_model
        )
        cl_u = eval_policy_realstyle_closed_loop(
            ref_bundle, "unloaded", cfg=rs_cfg, eval_steps=300, seed=9501, device=device, cached_model=rs_unloaded_model
        )
        old6_b = _eval_old6(ref_bundle, env_cache, device)
        gait_b = evaluate_gait_and_symmetry(ref_bundle, device=device, envs_per_regime=4, eval_steps=300)
        rgap_b = eval_pred_vs_true_reward_gap(ref_bundle, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616)
        report["Baseline"] = {
            "post_wm_diagnostics": post_wm_b,
            "realstyle_target_closed_loop": cl_t,
            "realstyle_unloaded_closed_loop": cl_u,
            "old6_retention": old6_b,
            "gait_symmetry_unloaded": gait_b,
            "pred_vs_true_gap_nominal": rgap_b,
            "imagined_vs_true_return_target": post_wm_b["target_load_jacobian_and_retgrad"]["imagined_vs_true_return"],
        }
        _save()
        st = cl_t["summary"]
        wt = post_wm_b["wm_target_holdout_gt"]
        tj = post_wm_b["target_load_jacobian_and_retgrad"]
        print(
            f"  [Baseline] TARGET surv={st['mean_surv_s']:.2f}s fall={st['fall_pct']:.1f}% vx={st['mean_vx_rmse']:.4f} "
            f"maxP={st['max_abs_pitch_deg']:.1f}° | WM GT H1/H8/H24={wt['h1']['vxy']:.4f}/{wt['h8']['vxy']:.4f}/{wt['h24']['vxy']:.4f} | "
            f"J_dvx={tj['J_dvx_vs_target_fd']['cos_mean']:.3f} retGrad H8/H24={tj['return_grads_vs_target_fd']['h8']['cos_mean']:.3f}/{tj['return_grads_vs_target_fd']['h24']['cos_mean']:.3f}",
            flush=True,
        )

    # 2. Precompute SIM_GT-only JVP bank once (NEVER uses new-load GT!)
    arm_specs = [
        ("REALSTYLE-WM0", rs_pools["train_sim_comp"], True, 0.0),
        ("REALSTYLE-Joint-RTS", rs_pools["train_sim_rts"], False, 0.0),
        ("REALSTYLE-Joint-Comp", rs_pools["train_sim_comp"], False, 0.0),
        ("REALSTYLE-Joint-Comp-JVP", rs_pools["train_sim_comp"], False, 0.05),
    ]
    if args.arms != "ALL":
        req = {x.strip() for x in args.arms.split(",") if x.strip()}
        arm_specs = [s for s in arm_specs if s[0] in req]

    need_jvp = any(s[3] > 0.0 and s[0] not in report.get("arms", {}) for s in arm_specs)
    jvp_bank = (
        precompute_sim_gt_jvp_bank(sim_gt_train, ref_bundle.env_cfg, rep, n_samples=256, eps=0.01, device=device)
        if need_jvp
        else None
    )

    report.setdefault("arms", {})
    for arm_name, new_pool, freeze_wm, lam_jvp in arm_specs:
        if arm_name in report["arms"]:
            print(f"  [Skip] {arm_name} already completed.", flush=True)
            continue
        arm_res, cached_target_probes = _run_arm(
            arm_name,
            condition=args.condition,
            rs_cfg=rs_cfg,
            new_train_pool=new_pool,
            freeze_wm=freeze_wm,
            lam_jvp=lam_jvp,
            wm_seed=args.wm_seed,
            bptt_seed=args.bptt_seed,
            base_payload=base_payload,
            ref_bundle=ref_bundle,
            rep=rep,
            tmp_env=tmp_env,
            sim_gt_train=sim_gt_train,
            sim_gt_val=sim_gt_val,
            sim_rts_train=sim_rts_train,
            sim_rts_val=sim_rts_val,
            target_ho_gt=rs_pools["holdout4_sim_gt"],
            target_ho_rts=rs_pools["holdout4_sim_rts"],
            target_ho_comp=rs_pools["holdout4_sim_comp"],
            jvp_bank=jvp_bank,
            env_cache=env_cache,
            rs_target_model=rs_target_model,
            rs_unloaded_model=rs_unloaded_model,
            cached_target_probes=cached_target_probes,
            cached_nom_jac=cached_nom_jac,
            out_dir=exp_dir,
            device=device,
        )
        report["arms"][arm_name] = arm_res
        _save()

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    print(f"\n[COMPLETE] {tag} -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
