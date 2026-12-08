#!/usr/bin/env python3
"""Section 5: Parallel Continual-Learning Mechanism Diagnostics (Fixed Init: BASE_10500).

Isolated from from-scratch D-group training. Runs:
  - 5.1 Module Update Ablation: WM0_ctrl, Dyn_only, Enc_only, Slow_only, Fast_only, Joint, SIM_ONLY
        (recording step0 post-WM/pre-Actor + step5/10/20 Actor checkpoints).
  - 5.2 Action Jacobian vs True MuJoCo FD (Nominal & Rear Payload), H1/H8/H24 Multi-step Sensitivity,
        H8 BPTT Return Gradient vs True MuJoCo FD, Pred-vs-True Sim Reward Gap, SIM-vs-REAL Actor
        Gradient Conflict, WM-budget Encoder Drift & Pre-Actor Action Shift (WM0/25/50/100/300),
        and Actor Anchor=2 Audit + Regularization Ablation (anchor_weight in {0.0, 0.5, 2.0}).
  - 5.3 Sim-Real Mixing Ratio Ablation: 100:0, 50:50, 70:30, 80:20 (matched total budget) PLUS
        80:20 matched-real-exposure control (wm_steps=250 -> identical 12,800 real WM exposures as 50:50@100)
        to cleanly separate reduced-exposure forgetting mitigation from improved real dynamics learning.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from q1_supermimic.continual.collector import (
    OLD_DR_PRESETS,
    ShiftSpec,
    build_shift_eval_env,
    eval_shift_policy_live,
)
from q1_supermimic.continual.deep_diagnostics import (
    eval_encoder_health_and_drift,
    eval_multistep_sensitivity_and_return_grad_vs_mujoco,
    eval_pred_vs_true_reward_gap,
    eval_rear_payload_1step_jacobian_vs_mujoco,
    eval_sim_real_actor_grad_conflict_and_anchor_audit,
)
from q1_supermimic.continual.diagnostics import (
    eval_action_jacobians_suite,
    eval_wm_horizons,
)
from q1_supermimic.continual.payload_eval import (
    build_payload_mjmodel,
    eval_payload_suite,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    save_continual_checkpoint,
    train_anchored_bptt,
    train_continual_wm,
)
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

BASE_10500_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
SIM_TRAIN_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt")
SIM_VAL_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt")
REAL_INDEX_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json")

PAYLOAD_MODES = (
    "unloaded",
    "rear_rigid",
    "rear_pendulum",
    "front_rigid",
    "front_pendulum",
    "front_pendulum_coll",
)
PAYLOAD_REGIMES = ("stand", "fwd_05", "bwd_04", "lat_l", "yaw_p", "start_stop_fwd")


def _load_real_pools(device: str) -> tuple[ExperiencePool, ExperiencePool, ExperiencePool]:
    idx = json.loads(REAL_INDEX_JSON.read_text(encoding="utf-8"))
    train_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "train"]
    holdout_paths = [Path(r["npz_path"]) for r in idx if r["split"] in ("holdout", "holdout_r3")]
    challenge_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "latest_10_eval_challenge"]
    assert len(train_paths) == 22, f"Expected 22 train sessions, got {len(train_paths)}"
    assert len(holdout_paths) == 4, f"Expected 4 fixed holdout sessions, got {len(holdout_paths)}"
    assert len(challenge_paths) == 10, f"Expected 10 challenge sessions, got {len(challenge_paths)}"

    real_train = build_pool_from_npz_sessions(
        train_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device
    )
    real_holdout = build_pool_from_npz_sessions(
        holdout_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device
    )
    real_challenge = build_pool_from_npz_sessions(
        challenge_paths, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device
    )
    return real_train, real_holdout, real_challenge


def _eval_old6(bundle, env_cache: dict[str, tuple], device: str) -> dict[str, Any]:
    per_preset: dict[str, Any] = {}
    for preset in OLD_DR_PRESETS:
        per_preset[preset] = eval_shift_policy_live(
            bundle, ShiftSpec(preset, preset), device=device, cached_env=env_cache[preset]
        )
    vals = list(per_preset.values())
    return {
        "nominal": per_preset["nominal"],
        "old6_mean_rew": round(sum(v["rew_rate"] for v in vals) / len(vals), 3),
        "old6_mean_fall_pct": round(sum(v["fall_pct"] for v in vals) / len(vals), 2),
        "old6_mean_vx_rmse": round(sum(v["vx_rmse"] for v in vals) / len(vals), 4),
        "per_preset": per_preset,
    }


def _eval_stage(
    bundle,
    ref_bundle,
    rep,
    env_cache: dict[str, tuple],
    payload_models: dict[str, Any],
    sim_val: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    device: str,
    *,
    include_wm_eval: bool = False,
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "old6": _eval_old6(bundle, env_cache, device),
        "payload": eval_payload_suite(
            bundle,
            modes=PAYLOAD_MODES,
            regimes=PAYLOAD_REGIMES,
            mass_kg=2.5,
            eval_steps=300,
            device=device,
            cached_models=payload_models,
        ),
    }
    if include_wm_eval:
        res["wm_sim_val"] = eval_wm_horizons(bundle, rep, sim_val, max_windows=512, seed=701)
        res["wm_real_holdout_4"] = eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702)
        res["wm_real_challenge_10"] = eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703)
        res["encoder_health"] = eval_encoder_health_and_drift(bundle, ref_bundle, sim_val, real_holdout)
    return res


def _run_experiment(
    name: str,
    *,
    base_ckpt: Path,
    ref_bundle,
    base_payload: dict[str, Any],
    rep,
    tmp_env: Q1VelocityEnv,
    sim_train: ExperiencePool,
    sim_val: ExperiencePool,
    real_train: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    env_cache: dict[str, tuple],
    payload_models: dict[str, Any],
    wm_cfg: ContinualWMCfg,
    bptt_cfg: ContinualBPTTCfg,
    save_steps: tuple[int, ...],
    out_dir: Path,
    device: str,
    eval_reward_gap_steps: tuple[int, ...] = (),
) -> dict[str, Any]:
    t0 = time.time()
    print(f"\n=== [{name}] WM(steps={wm_cfg.wm_steps}, new_frac={wm_cfg.new_fraction}, "
          f"dyn={wm_cfg.update_dynamics}, slow={wm_cfg.update_slow_encoder}, fast={wm_cfg.update_fast_encoder}) "
          f"-> BPTT(steps={bptt_cfg.bptt_steps}, new_frac={bptt_cfg.new_start_fraction}, anc={bptt_cfg.anchor_weight}) ===",
          flush=True)

    bundle = load_checkpoint_bundle(base_ckpt, device=device)
    wm_cfg_dict = base_payload["config"]["wm"]

    wm_res = train_continual_wm(bundle, rep, wm_cfg_dict, sim_train, real_train, wm_cfg)
    print(f"  WM done in {wm_res['wm_time_s']}s | exposures={wm_res['wm_exposures']} | updated={wm_res['updated_modules']}", flush=True)

    # Evaluate WM & Encoder health right after WM phase (step0 pre-Actor)
    step0_wm_eval = {
        "wm_sim_val": eval_wm_horizons(bundle, rep, sim_val, max_windows=512, seed=701),
        "wm_real_holdout_4": eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702),
        "wm_real_challenge_10": eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703),
        "encoder_health": eval_encoder_health_and_drift(bundle, ref_bundle, sim_val, real_holdout),
    }
    print(
        f"  [post-WM] sim_h8_vxy={step0_wm_eval['wm_sim_val']['h8']['vxy']:.4f} "
        f"real4_h8_vxy={step0_wm_eval['wm_real_holdout_4']['h8']['vxy']:.4f} "
        f"real10_h8_vxy={step0_wm_eval['wm_real_challenge_10']['h8']['vxy']:.4f} "
        f"preAct_rms(sim/real)={step0_wm_eval['encoder_health']['sim_action_shift']['pre_actor_rms']:.4f}/"
        f"{step0_wm_eval['encoder_health']['real_action_shift']['pre_actor_rms']:.4f}",
        flush=True,
    )

    stages: dict[str, Any] = {}
    ckpt_dir = out_dir / "checkpoints" / name

    def _cb(step: int, cur_bundle, cur_critic):
        ev = _eval_stage(
            cur_bundle,
            ref_bundle,
            rep,
            env_cache,
            payload_models,
            sim_val,
            real_holdout,
            real_challenge,
            device,
            include_wm_eval=False,
        )
        if step in eval_reward_gap_steps:
            ev["pred_vs_true_reward_gap"] = eval_pred_vs_true_reward_gap(
                cur_bundle, rep, tmp_env, sim_val, horizon=24, n_starts=32, seed=616
            )
        if step in (0, max(save_steps)):
            save_continual_checkpoint(
                base_payload,
                cur_bundle,
                cur_critic,
                ckpt_dir / f"ckpt_step{step:03d}.pt",
                counters_update={"continual_exp": name, "bptt_step": step},
            )
        stages[f"step{step}"] = ev
        nom = ev["old6"]["nominal"]
        rr = ev["payload"]["rear_rigid"]["summary"]
        rp = ev["payload"]["rear_pendulum"]["summary"]
        fp = ev["payload"]["front_pendulum"]["summary"]
        fpc = ev["payload"]["front_pendulum_coll"]["summary"]
        print(
            f"  [step{step:02d}] nom(rew={nom['rew_rate']:.2f},fall={nom['fall_pct']:.1f}%) "
            f"old6(rew={ev['old6']['old6_mean_rew']:.2f},fall={ev['old6']['old6_mean_fall_pct']:.1f}%) | "
            f"rear_rig(surv={rr['mean_surv_s']:.2f}s,vx={rr['mean_vx_rmse']:.3f}) "
            f"rear_pnd(surv={rp['mean_surv_s']:.2f}s,vx={rp['mean_vx_rmse']:.3f}) | "
            f"front_pnd(surv={fp['mean_surv_s']:.2f}s) front_coll(surv={fpc['mean_surv_s']:.2f}s,con={fpc['total_payload_leg_contacts']})",
            flush=True,
        )
        return {"logged": True}

    bptt_res = train_anchored_bptt(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        base_payload,
        sim_train,
        real_train,
        bptt_cfg,
        save_actor_steps=save_steps,
        save_actor_callback=_cb,
    )

    return {
        "name": name,
        "elapsed_s": round(time.time() - t0, 2),
        "wm_cfg": vars(wm_cfg),
        "bptt_cfg": vars(bptt_cfg),
        "wm_result": wm_res,
        "post_wm_eval": step0_wm_eval,
        "bptt_exposures": bptt_res["bptt_exposures"],
        "bptt_log": bptt_res["bptt_log"],
        "stages": stages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Section 5 Continual-Learning Mechanism Diagnostics (BASE_10500).")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/section5_diagnostics"))
    ap.add_argument("--parts", type=str, default="5.1,5.2,5.3", help="Comma-separated parts to run.")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--wm-steps", type=int, default=100)
    ap.add_argument("--bptt-steps", type=int, default=20)
    args = ap.parse_args()

    parts = {p.strip() for p in args.parts.split(",") if p.strip()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "section5_diagnostics_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    device = args.device
    print(f"[Section 5] Loading BASE_10500 & pools on {device}...", flush=True)
    base_payload = torch.load(BASE_10500_CKPT, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(BASE_10500_CKPT, device=device)

    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    sim_train = build_pool_from_dict(
        torch.load(SIM_TRAIN_PT, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    sim_val = build_pool_from_dict(
        torch.load(SIM_VAL_PT, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    real_train, real_holdout, real_challenge = _load_real_pools(device)
    env_cache = {
        preset: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(preset, preset), device=device)
        for preset in OLD_DR_PRESETS
    }
    payload_models = {m: build_payload_mjmodel(m, mass_kg=2.5, include_visuals=False) for m in PAYLOAD_MODES}

    # Always record unmodified BASE_10500 reference baseline once
    if "base_10500_ref" not in report:
        print("\n=== Evaluating unmodified BASE_10500 Reference ===", flush=True)
        report["base_10500_ref"] = _eval_stage(
            ref_bundle,
            ref_bundle,
            rep,
            env_cache,
            payload_models,
            sim_val,
            real_holdout,
            real_challenge,
            device,
            include_wm_eval=True,
        )
        report["base_10500_ref"]["pred_vs_true_reward_gap"] = eval_pred_vs_true_reward_gap(
            ref_bundle, rep, tmp_env, sim_val, horizon=24, n_starts=32, seed=616
        )
        _save()

    # ------------------------------------------------------------------
    # Section 5.1: Module Update Ablation
    # ------------------------------------------------------------------
    if "5.1" in parts:
        report.setdefault("part_5_1_module_ablation", {})
        s51_specs = [
            ("WM0_ctrl", dict(wm_steps=0, new_fraction=0.5, update_dynamics=False, update_slow_encoder=False, update_fast_encoder=False, update_latent_dynamics=False), 0.5),
            ("Dyn_only", dict(wm_steps=args.wm_steps, new_fraction=0.5, update_dynamics=True, update_slow_encoder=False, update_fast_encoder=False, update_latent_dynamics=True), 0.5),
            ("Enc_only", dict(wm_steps=args.wm_steps, new_fraction=0.5, update_dynamics=False, update_slow_encoder=True, update_fast_encoder=True, update_latent_dynamics=False), 0.5),
            ("Slow_only", dict(wm_steps=args.wm_steps, new_fraction=0.5, update_dynamics=False, update_slow_encoder=True, update_fast_encoder=False, update_latent_dynamics=False), 0.5),
            ("Fast_only", dict(wm_steps=args.wm_steps, new_fraction=0.5, update_dynamics=False, update_slow_encoder=False, update_fast_encoder=True, update_latent_dynamics=False), 0.5),
            ("Joint", dict(wm_steps=args.wm_steps, new_fraction=0.5, update_dynamics=True, update_slow_encoder=True, update_fast_encoder=True, update_latent_dynamics=True), 0.5),
            ("SIM_ONLY", dict(wm_steps=args.wm_steps, new_fraction=0.0, update_dynamics=True, update_slow_encoder=True, update_fast_encoder=True, update_latent_dynamics=True), 0.0),
        ]
        for exp_name, wm_kw, bptt_new_frac in s51_specs:
            wm_cfg = ContinualWMCfg(wm_batch=256, wm_lr=1e-4, wm_horizon=8, seed=42, **wm_kw)
            bptt_cfg = ContinualBPTTCfg(
                bptt_steps=args.bptt_steps,
                bptt_batch=512,
                bptt_horizon=24,
                new_start_fraction=bptt_new_frac,
                anchor_weight=2.0,
                anchor_new_fraction=0.0,
                seed=142,
            )
            gap_steps = (0, 5, args.bptt_steps) if exp_name in ("WM0_ctrl", "Joint", "Dyn_only", "Enc_only") else ()
            report["part_5_1_module_ablation"][exp_name] = _run_experiment(
                f"s51_{exp_name}",
                base_ckpt=BASE_10500_CKPT,
                ref_bundle=ref_bundle,
                base_payload=base_payload,
                rep=rep,
                tmp_env=tmp_env,
                sim_train=sim_train,
                sim_val=sim_val,
                real_train=real_train,
                real_holdout=real_holdout,
                real_challenge=real_challenge,
                env_cache=env_cache,
                payload_models=payload_models,
                wm_cfg=wm_cfg,
                bptt_cfg=bptt_cfg,
                save_steps=(0, 5, 10, args.bptt_steps),
                out_dir=args.out_dir,
                device=device,
                eval_reward_gap_steps=gap_steps,
            )
            _save()

    # ------------------------------------------------------------------
    # Section 5.2: Action Jacobian, Multi-step Sensitivity, BPTT Grad & Anchor=2 Diagnostics
    # ------------------------------------------------------------------
    if "5.2" in parts:
        print("\n=== Running Section 5.2: Jacobian / Multi-Step Sensitivity / BPTT Grad / Anchor=2 Diagnostics ===", flush=True)
        s52: dict[str, Any] = {"wm_budget_sweep": {}, "anchor_weight_ablation": {}}
        cached_probes = None
        cached_base_jacs = None
        cached_fd_jacs = None
        wm_cfg_dict = base_payload["config"]["wm"]

        for budget in (0, 25, 50, 100, 300):
            print(f"\n  [5.2 Budget WM={budget}]", flush=True)
            cand_b = load_checkpoint_bundle(BASE_10500_CKPT, device=device)
            wm_cfg = ContinualWMCfg(wm_steps=budget, wm_batch=256, wm_lr=1e-4, wm_horizon=8, new_fraction=0.5, seed=42)
            wm_res = train_continual_wm(cand_b, rep, wm_cfg_dict, sim_train, real_train, wm_cfg)

            # 1-step nominal Jacobian vs true MuJoCo FD (and vs BASE_10500)
            jac_nom, cached_probes, cached_base_jacs, cached_fd_jacs = eval_action_jacobians_suite(
                cand_b,
                ref_bundle,
                rep,
                sim_val,
                probes=cached_probes,
                base_jacs=cached_base_jacs,
                fd_jacs=cached_fd_jacs,
                n_probes=16,
                seed=314,
            )
            # 1-step rear_rigid 2.5kg payload Jacobian vs true MuJoCo FD
            jac_rear = eval_rear_payload_1step_jacobian_vs_mujoco(cand_b, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device)
            # H1/H8/H24 multi-step action sensitivity + H8 return grad vs true MuJoCo FD
            ms_ret = eval_multistep_sensitivity_and_return_grad_vs_mujoco(
                cand_b, rep, tmp_env, sim_val, horizons=(1, 8, 24), return_horizon=8, n_probes=8, eps=0.01, seed=414
            )
            # Encoder drift & pre-Actor action shift
            enc_drift = eval_encoder_health_and_drift(cand_b, ref_bundle, sim_val, real_holdout)
            # SIM vs REAL Actor BPTT gradient conflict + Anchor=2 audit
            grad_audit = eval_sim_real_actor_grad_conflict_and_anchor_audit(
                cand_b,
                ref_bundle,
                rep,
                tmp_env,
                base_payload,
                sim_train,
                real_train,
                ContinualBPTTCfg(bptt_horizon=24, anchor_weight=2.0, seed=142),
                diag_batch=128,
            )
            # WM prediction errors (sim_val + real_holdout_4 + real_challenge_10)
            wm_sim = eval_wm_horizons(cand_b, rep, sim_val, max_windows=512, seed=701)
            wm_r4 = eval_wm_horizons(cand_b, rep, real_holdout, max_windows=512, seed=702)
            wm_r10 = eval_wm_horizons(cand_b, rep, real_challenge, max_windows=512, seed=703)
            # Pre-Actor closed-loop check (shows how much WM/Encoder drift alone degrades/changes policy!)
            pre_actor_old6 = _eval_old6(cand_b, env_cache, device)
            pre_actor_rear = eval_payload_suite(
                cand_b,
                modes=("rear_rigid", "rear_pendulum"),
                regimes=PAYLOAD_REGIMES,
                mass_kg=2.5,
                eval_steps=300,
                device=device,
                cached_models=payload_models,
            )

            s52["wm_budget_sweep"][f"WM{budget}"] = {
                "wm_steps": budget,
                "wm_exposures": wm_res["wm_exposures"],
                "wm_sim_val": wm_sim,
                "wm_real_holdout_4": wm_r4,
                "wm_real_challenge_10": wm_r10,
                "jac_nominal": jac_nom,
                "jac_rear_rigid_vs_mujoco_fd": jac_rear,
                "multistep_and_return_grad_vs_mujoco_fd": ms_ret,
                "encoder_drift_and_pre_actor_shift": enc_drift,
                "sim_real_grad_conflict_and_anchor2_audit": grad_audit,
                "pre_actor_old6": pre_actor_old6,
                "pre_actor_rear_payload": pre_actor_rear,
            }
            print(
                f"    WM{budget}: real4_h8_vxy={wm_r4['h8']['vxy']:.4f} | "
                f"J_dvx_vs_FD(nom={jac_nom['cand_vs_mujoco_fd']['J_dvx']['cos_mean']:.3f}/mag={jac_nom['cand_vs_mujoco_fd']['J_dvx']['mag_ratio_mean']:.2f}/sgn={jac_nom['cand_vs_mujoco_fd']['J_dvx']['sign_agree_mean']:.2f}, "
                f"rear={jac_rear['J_dvx_vs_mujoco_fd']['cos_mean']:.3f}) | "
                f"H8_retGrad_cos={ms_ret['return_grad_wm_vs_mujoco_fd']['cos_mean']:.3f} | "
                f"cos(gSim,gReal)={grad_audit['cos_rl_sim_vs_rl_real']:.3f} | "
                f"anc2/rl={grad_audit['ratio_anc2_sim_over_rl_mix']:.3f} | "
                f"preAct_rms={enc_drift['sim_action_shift']['pre_actor_rms']:.4f}",
                flush=True,
            )
            report["part_5_2_jacobian_bptt_anchor"] = s52
            _save()

        # Anchor weight ablation on fixed Joint WM=100
        for aw in (0.0, 0.5, 2.0):
            tag = f"anc_{str(aw).replace('.', 'p')}"
            wm_cfg = ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, wm_horizon=8, new_fraction=0.5, seed=42)
            bptt_cfg = ContinualBPTTCfg(
                bptt_steps=args.bptt_steps,
                bptt_batch=512,
                bptt_horizon=24,
                new_start_fraction=0.5,
                anchor_weight=aw,
                anchor_new_fraction=0.0,
                seed=142,
            )
            s52["anchor_weight_ablation"][tag] = _run_experiment(
                f"s52_{tag}",
                base_ckpt=BASE_10500_CKPT,
                ref_bundle=ref_bundle,
                base_payload=base_payload,
                rep=rep,
                tmp_env=tmp_env,
                sim_train=sim_train,
                sim_val=sim_val,
                real_train=real_train,
                real_holdout=real_holdout,
                real_challenge=real_challenge,
                env_cache=env_cache,
                payload_models=payload_models,
                wm_cfg=wm_cfg,
                bptt_cfg=bptt_cfg,
                save_steps=(0, 5, 10, args.bptt_steps),
                out_dir=args.out_dir,
                device=device,
                eval_reward_gap_steps=(args.bptt_steps,),
            )
            report["part_5_2_jacobian_bptt_anchor"] = s52
            _save()

    # ------------------------------------------------------------------
    # Section 5.3: Sim-Real Mixing Ratio Ablation
    # ------------------------------------------------------------------
    if "5.3" in parts:
        report.setdefault("part_5_3_sim_real_mix_ablation", {})
        # First 4 share identical total WM=100, BPTT=20 budget; 5th matches exact real exposures of 50:50@100
        s53_specs = [
            ("SIM100_REAL00", 0.0, args.wm_steps, args.bptt_steps),
            ("SIM50_REAL50", 0.5, args.wm_steps, args.bptt_steps),
            ("SIM70_REAL30", 0.3, args.wm_steps, args.bptt_steps),
            ("SIM80_REAL20", 0.2, args.wm_steps, args.bptt_steps),
            ("SIM80_REAL20_matched_real_exp", 0.2, int(round(args.wm_steps * 2.5)), args.bptt_steps),
        ]
        for exp_name, new_frac, wm_st, bptt_st in s53_specs:
            wm_cfg = ContinualWMCfg(
                wm_steps=wm_st, wm_batch=256, wm_lr=1e-4, wm_horizon=8, new_fraction=new_frac, seed=42
            )
            bptt_cfg = ContinualBPTTCfg(
                bptt_steps=bptt_st,
                bptt_batch=512,
                bptt_horizon=24,
                new_start_fraction=new_frac,
                anchor_weight=2.0,
                anchor_new_fraction=0.0,
                seed=142,
            )
            report["part_5_3_sim_real_mix_ablation"][exp_name] = _run_experiment(
                f"s53_{exp_name}",
                base_ckpt=BASE_10500_CKPT,
                ref_bundle=ref_bundle,
                base_payload=base_payload,
                rep=rep,
                tmp_env=tmp_env,
                sim_train=sim_train,
                sim_val=sim_val,
                real_train=real_train,
                real_holdout=real_holdout,
                real_challenge=real_challenge,
                env_cache=env_cache,
                payload_models=payload_models,
                wm_cfg=wm_cfg,
                bptt_cfg=bptt_cfg,
                save_steps=(0, 5, 10, bptt_st),
                out_dir=args.out_dir,
                device=device,
                eval_reward_gap_steps=(bptt_st,),
            )
            _save()

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    print(f"\n[Section 5] COMPLETE -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
