#!/usr/bin/env python3
"""Section 6 & 7: Post-Pretrain Continual Learning Validation & Unified Evaluation.

Compares under identical 22 REAL_RTS train / 4 fixed holdout / 10 latest challenge sessions and
matched training budgets:
  1. BASE_10500 (pure GT pretrain) + Joint REAL_RTS continual learning (50% SIM_GT + 50% REAL_RTS)
  2. D_group_10500 (GT/RTS + Foot Width + Mirror pretrain) + Joint REAL_RTS continual learning:
       - 25% SIM_GT + 25% SIM_RTS + 50% REAL_RTS  (Section 6 initial reference split)
       - 35% SIM_GT + 35% SIM_RTS + 30% REAL_RTS  (higher SIM replay keeping 50:50 GT/RTS)
       - 50% SIM_GT +  0% SIM_RTS + 50% REAL_RTS  (ablation: dropping SIM_RTS during continual phase)
       - WM0 diagnostic control (frozen WM/Enc + Actor BPTT; diagnostic contrast ONLY)
  3. Optional GT_gait_10500 (pure GT + Foot Width + Mirror control) + Joint REAL_RTS continual learning
     (isolates gait reward/mirror loss from SIM_RTS WM supervision).
"""
from __future__ import annotations

import argparse
import json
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
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.sim_e1_adapter import collect_paired_sim_gt_and_e1

BASE_10500_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_DGROUP_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
BASE_SIM_TRAIN_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt")
BASE_SIM_VAL_PT = Path("/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt")
REAL_INDEX_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/real_data_audit/verified_policy_version_index.json")

PAYLOAD_MODES = (
    "unloaded",
    "center_mass",
    "rear_rigid",
    "rear_pendulum",
    "front_rigid",
    "front_pendulum",
    "front_pendulum_coll",
)
PAYLOAD_REGIMES = ("stand", "fwd_05", "bwd_04", "lat_l", "yaw_p", "start_stop_fwd")

# Same verified 200 Hz sensor noise used in D-group pretraining
REAL_VERIFIED_SENSOR_NOISE = {
    "q_std": 5e-4,
    "dq_std": 8e-3,
    "w_b_std": 8e-3,
    "a_b_std": 0.03,
    "acc_bias_std": 0.015,
    "gyro_bias_std": 0.002,
}


def _load_real_pools(device: str) -> tuple[ExperiencePool, ExperiencePool, ExperiencePool]:
    idx = json.loads(REAL_INDEX_JSON.read_text(encoding="utf-8"))
    train_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "train"]
    holdout_paths = [Path(r["npz_path"]) for r in idx if r["split"] in ("holdout", "holdout_r3")]
    challenge_paths = [Path(r["npz_path"]) for r in idx if r["split"] == "latest_10_eval_challenge"]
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


def _concat_pool_dicts(dicts: list[dict[str, Any]], *, provenance: str) -> dict[str, Any]:
    keys = ["state_57", "enc97", "actor72", "action", "prev_action", "command", "starts", "terminated", "truncated", "conf", "valid"]
    out: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": provenance,
    }
    for k in keys:
        if k in dicts[0] and torch.is_tensor(dicts[0][k]):
            out[k] = torch.cat([d[k] for d in dicts], dim=0)
    return out


def collect_or_load_paired_sim_pools(
    ckpt_path: Path,
    cache_dir: Path,
    tag: str,
    *,
    device: str = "cuda:0",
    train_envs_per_preset: int = 24,  # 6 presets * 24 * 500 = 72,000 transitions
    val_envs_per_preset: int = 8,     # 6 presets *  8 * 500 = 24,000 transitions
    steps: int = 500,
    include_rts: bool = True,
) -> dict[str, Path]:
    """Collect (or load cached) paired SIM_GT and SIM_RTS pools across all 6 OLD_DR_PRESETS."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "gt_train": cache_dir / f"{tag}_sim_gt_train_72k_prestep.pt",
        "gt_val": cache_dir / f"{tag}_sim_gt_val_24k_prestep.pt",
        "rts_train": cache_dir / f"{tag}_sim_rts_train_72k_prestep.pt",
        "rts_val": cache_dir / f"{tag}_sim_rts_val_24k_prestep.pt",
    }
    need_keys = ["gt_train", "gt_val"] + (["rts_train", "rts_val"] if include_rts else [])
    if all(paths[k].exists() for k in need_keys):
        print(f"  [Pool Cache Hit] Reusing cached pools for {tag} in {cache_dir}", flush=True)
        return paths

    print(f"  [Collecting Paired Pools] {tag} (include_rts={include_rts})...", flush=True)
    t0 = time.time()
    bundle = load_checkpoint_bundle(ckpt_path, device=device)

    for split_name, n_env, seed_base in (
        ("train", train_envs_per_preset, 4100),
        ("val", val_envs_per_preset, 5100),
    ):
        gt_parts, rts_parts = [], []
        for pi, preset in enumerate(OLD_DR_PRESETS):
            res = collect_paired_sim_gt_and_e1(
                bundle,
                ShiftSpec(preset, preset),
                num_envs=n_env,
                steps=steps,
                device=device,
                seed=seed_base + pi * 37,
                piecewise_cmds=True,
                cmd_switch_interval=100,
                sensor_noise_cfg=REAL_VERIFIED_SENSOR_NOISE if include_rts else None,
                include_rts=include_rts,
                rts_device=device,
            )
            gt_parts.append(res["sim_gt"])
            if include_rts:
                rts_parts.append(res["sim_rts"])
        torch.save(_concat_pool_dicts(gt_parts, provenance=PROVENANCE_SIM_GT), paths[f"gt_{split_name}"])
        if include_rts:
            torch.save(_concat_pool_dicts(rts_parts, provenance=PROVENANCE_REAL_EST), paths[f"rts_{split_name}"])
    print(f"  [Pool Collection Done] {tag} in {time.time() - t0:.1f}s", flush=True)
    return paths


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


def _full_baseline_eval(
    name: str,
    ckpt_path: Path,
    sim_val_gt: ExperiencePool,
    sim_val_rts: ExperiencePool | None,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    payload_models: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    print(f"\n=== [Full Section 7 Pretrain Baseline Eval: {name}] ===", flush=True)
    bundle = load_checkpoint_bundle(ckpt_path, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=bundle.env_cfg.reward),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )
    env_cache = {
        preset: build_shift_eval_env(bundle.env_cfg, ShiftSpec(preset, preset), device=device)
        for preset in OLD_DR_PRESETS
    }
    old6 = _eval_old6(bundle, env_cache, device)
    for item in env_cache.values():
        item[0].close()

    gait_sym = evaluate_gait_and_symmetry(bundle, device=device, envs_per_regime=4, eval_steps=300)
    payload = eval_payload_suite(
        bundle,
        modes=PAYLOAD_MODES,
        regimes=PAYLOAD_REGIMES,
        mass_kg=2.5,
        eval_steps=300,
        device=device,
        cached_models=payload_models,
    )
    wm_sim_gt = eval_wm_horizons(bundle, rep, sim_val_gt, max_windows=512, seed=701)
    wm_sim_rts = eval_wm_horizons(bundle, rep, sim_val_rts, max_windows=512, seed=704) if sim_val_rts is not None else None
    wm_r4 = eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702)
    wm_r10 = eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703)
    jac_nom, _, _, _ = eval_action_jacobians_suite(bundle, bundle, rep, sim_val_gt, n_probes=16, seed=314)
    jac_rear = eval_rear_payload_1step_jacobian_vs_mujoco(bundle, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device)
    ms_ret = eval_multistep_sensitivity_and_return_grad_vs_mujoco(
        bundle, rep, tmp_env, sim_val_gt, horizons=(1, 8, 24), return_horizon=8, n_probes=8, eps=0.01, seed=414
    )
    enc_health = eval_encoder_health_and_drift(bundle, bundle, sim_val_gt, real_holdout)
    rew_gap = eval_pred_vs_true_reward_gap(bundle, rep, tmp_env, sim_val_gt, horizon=24, n_starts=32, seed=616)
    tmp_env.close()

    res = {
        "name": name,
        "ckpt_path": str(ckpt_path),
        "old6": old6,
        "gait_symmetry": gait_sym,
        "payload": payload,
        "wm_sim_val_gt": wm_sim_gt,
        "wm_sim_val_rts": wm_sim_rts,
        "wm_real_holdout_4": wm_r4,
        "wm_real_challenge_10": wm_r10,
        "jac_nominal": jac_nom,
        "jac_rear_rigid_vs_mujoco_fd": jac_rear,
        "multistep_and_return_grad_vs_mujoco_fd": ms_ret,
        "encoder_health": enc_health,
        "pred_vs_true_reward_gap": rew_gap,
    }
    gs = gait_sym["summary"]
    rr = payload["rear_rigid"]["summary"]
    rp = payload["rear_pendulum"]["summary"]
    fp = payload["front_pendulum"]["summary"]
    fpc = payload["front_pendulum_coll"]["summary"]
    print(
        f"  [{name}] nom(rew={old6['nominal']['rew_rate']:.2f},fall={old6['nominal']['fall_pct']:.1f}%) "
        f"old6(rew={old6['old6_mean_rew']:.2f},fall={old6['old6_mean_fall_pct']:.1f}%) | "
        f"GAIT(fw={gs['foot_width_mean_m']:.4f}m, <d0={gs['foot_width_below_d0_pct']:.1f}%, "
        f"latAsym={gs['lateral_vy_asym_pct']:.1f}%, yawDrift={gs['fwd08_yaw_drift_deg_s']:.2f}d/s) | "
        f"REAL4_H8(vxy={wm_r4['h8']['vxy']:.4f}) REAL10_H8(vxy={wm_r10['h8']['vxy']:.4f}) | "
        f"REAR(rig={rr['mean_surv_s']:.2f}s, pnd={rp['mean_surv_s']:.2f}s) "
        f"FRONT(pnd={fp['mean_surv_s']:.2f}s, coll={fpc['mean_surv_s']:.2f}s/con={fpc['total_payload_leg_contacts']})",
        flush=True,
    )
    return res


def _run_continual_arm(
    arm_name: str,
    *,
    init_ckpt: Path,
    sim_gt_train: ExperiencePool,
    sim_gt_val: ExperiencePool,
    sim_rts_train: ExperiencePool | None,
    sim_rts_val: ExperiencePool | None,
    real_train: ExperiencePool,
    real_holdout: ExperiencePool,
    real_challenge: ExperiencePool,
    payload_models: dict[str, Any],
    wm_cfg: ContinualWMCfg,
    bptt_cfg: ContinualBPTTCfg,
    out_dir: Path,
    device: str,
) -> dict[str, Any]:
    t0 = time.time()
    print(
        f"\n=== [Section 6 Continual Arm: {arm_name}] init={init_ckpt.name} "
        f"WM(steps={wm_cfg.wm_steps}, new={wm_cfg.new_fraction}, sim_rts={wm_cfg.sim_rts_fraction}) "
        f"BPTT(steps={bptt_cfg.bptt_steps}, new={bptt_cfg.new_start_fraction}, sim_rts={bptt_cfg.sim_rts_start_fraction}) ===",
        flush=True,
    )
    base_payload = torch.load(init_ckpt, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(init_ckpt, device=device)
    bundle = load_checkpoint_bundle(init_ckpt, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )
    env_cache = {
        preset: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(preset, preset), device=device)
        for preset in OLD_DR_PRESETS
    }

    wm_res = train_continual_wm(
        bundle, rep, base_payload["config"]["wm"], sim_gt_train, real_train, wm_cfg, sim_rts_pool=sim_rts_train
    )
    print(f"  WM done in {wm_res['wm_time_s']}s | split={wm_res['batch_split']} | exposures={wm_res['wm_exposures']}", flush=True)

    # Full post-WM / pre-Actor mechanistic diagnostics
    post_wm = {
        "wm_sim_val_gt": eval_wm_horizons(bundle, rep, sim_gt_val, max_windows=512, seed=701),
        "wm_sim_val_rts": eval_wm_horizons(bundle, rep, sim_rts_val, max_windows=512, seed=704) if sim_rts_val is not None else None,
        "wm_real_holdout_4": eval_wm_horizons(bundle, rep, real_holdout, max_windows=512, seed=702),
        "wm_real_challenge_10": eval_wm_horizons(bundle, rep, real_challenge, max_windows=512, seed=703),
        "jac_nominal": eval_action_jacobians_suite(bundle, ref_bundle, rep, sim_gt_val, n_probes=16, seed=314)[0],
        "jac_rear_rigid_vs_mujoco_fd": eval_rear_payload_1step_jacobian_vs_mujoco(bundle, rep, mass_kg=2.5, n_probes=8, eps=0.01, device=device),
        "multistep_and_return_grad_vs_mujoco_fd": eval_multistep_sensitivity_and_return_grad_vs_mujoco(
            bundle, rep, tmp_env, sim_gt_val, horizons=(1, 8, 24), return_horizon=8, n_probes=8, eps=0.01, seed=414
        ),
        "encoder_health_and_drift": eval_encoder_health_and_drift(bundle, ref_bundle, sim_gt_val, real_holdout),
        "sim_real_grad_conflict_and_anchor2_audit": eval_sim_real_actor_grad_conflict_and_anchor_audit(
            bundle, ref_bundle, rep, tmp_env, base_payload, sim_gt_train, real_train, bptt_cfg, diag_batch=128
        ),
    }

    stages: dict[str, Any] = {}
    save_steps = (0, 5, 10, bptt_cfg.bptt_steps)
    ckpt_dir = out_dir / "checkpoints" / arm_name

    def _cb(step: int, cur_bundle, cur_critic):
        ev: dict[str, Any] = {
            "old6": _eval_old6(cur_bundle, env_cache, device),
            "payload": eval_payload_suite(
                cur_bundle,
                modes=PAYLOAD_MODES,
                regimes=PAYLOAD_REGIMES,
                mass_kg=2.5,
                eval_steps=300,
                device=device,
                cached_models=payload_models,
            ),
        }
        if step in (0, bptt_cfg.bptt_steps):
            ev["pred_vs_true_reward_gap"] = eval_pred_vs_true_reward_gap(
                cur_bundle, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616
            )
            ev["gait_symmetry"] = evaluate_gait_and_symmetry(
                cur_bundle, device=device, envs_per_regime=4, eval_steps=300
            )
        save_continual_checkpoint(
            base_payload,
            cur_bundle,
            cur_critic,
            ckpt_dir / f"ckpt_step{step:03d}.pt",
            counters_update={"continual_arm": arm_name, "bptt_step": step},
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
            f"rear(rig={rr['mean_surv_s']:.2f}s/vx={rr['mean_vx_rmse']:.3f}, pnd={rp['mean_surv_s']:.2f}s/vx={rp['mean_vx_rmse']:.3f}) | "
            f"front(pnd={fp['mean_surv_s']:.2f}s, coll={fpc['mean_surv_s']:.2f}s/con={fpc['total_payload_leg_contacts']})",
            flush=True,
        )
        return {"saved": True}

    bptt_res = train_anchored_bptt(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        base_payload,
        sim_gt_train,
        real_train,
        bptt_cfg,
        sim_rts_pool=sim_rts_train,
        save_actor_steps=save_steps,
        save_actor_callback=_cb,
    )

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()

    return {
        "arm_name": arm_name,
        "init_ckpt": str(init_ckpt),
        "elapsed_s": round(time.time() - t0, 2),
        "wm_cfg": vars(wm_cfg),
        "bptt_cfg": vars(bptt_cfg),
        "wm_result": wm_res,
        "post_wm_diagnostics": post_wm,
        "bptt_exposures": bptt_res["bptt_exposures"],
        "bptt_log": bptt_res["bptt_log"],
        "stages": stages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Section 6 & 7 Post-Pretrain Continual Learning Validation.")
    ap.add_argument("--dgroup-ckpt", type=Path, default=DEFAULT_DGROUP_CKPT)
    ap.add_argument("--gt-gait-ckpt", type=Path, default=None, help="Optional matched pure-GT + gait control ckpt.")
    ap.add_argument("--out-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/section6_validation"))
    ap.add_argument("--pool-cache-dir", type=Path, default=Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group"))
    ap.add_argument("--wm-steps", type=int, default=100)
    ap.add_argument("--bptt-steps", type=int, default=20)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.out_dir / "section6_validation_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save():
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    device = args.device
    real_train, real_holdout, real_challenge = _load_real_pools(device)
    payload_models = {m: build_payload_mjmodel(m, mass_kg=2.5, include_visuals=False) for m in PAYLOAD_MODES}

    # 1. Load BASE_10500 SIM_GT pools and collect/load paired D-group SIM_GT + SIM_RTS pools
    base_sim_gt_train = build_pool_from_dict(
        torch.load(BASE_SIM_TRAIN_PT, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    base_sim_gt_val = build_pool_from_dict(
        torch.load(BASE_SIM_VAL_PT, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )

    dg_paths = collect_or_load_paired_sim_pools(
        args.dgroup_ckpt, args.pool_cache_dir, "d_group_10500", device=device, include_rts=True
    )
    dg_sim_gt_train = build_pool_from_dict(
        torch.load(dg_paths["gt_train"], map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    dg_sim_gt_val = build_pool_from_dict(
        torch.load(dg_paths["gt_val"], map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    dg_sim_rts_train = build_pool_from_dict(
        torch.load(dg_paths["rts_train"], map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )
    dg_sim_rts_val = build_pool_from_dict(
        torch.load(dg_paths["rts_val"], map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )

    # 2. Pretrain Baseline Comparisons (Zero-Shot BEFORE Continual Learning)
    report.setdefault("pretrain_baselines", {})
    if "BASE_10500" not in report["pretrain_baselines"]:
        report["pretrain_baselines"]["BASE_10500"] = _full_baseline_eval(
            "BASE_10500", BASE_10500_CKPT, base_sim_gt_val, dg_sim_rts_val, real_holdout, real_challenge, payload_models, device
        )
        _save()
    if "D_group_10500" not in report["pretrain_baselines"]:
        report["pretrain_baselines"]["D_group_10500"] = _full_baseline_eval(
            "D_group_10500", args.dgroup_ckpt, dg_sim_gt_val, dg_sim_rts_val, real_holdout, real_challenge, payload_models, device
        )
        _save()

    # 3. Continual Learning Arms (Joint WM + Slow/Fast Encoder + Actor)
    report.setdefault("continual_arms", {})
    arms = [
        (
            "BASE10500_Joint_50GT_50REAL",
            BASE_10500_CKPT,
            base_sim_gt_train,
            base_sim_gt_val,
            None,
            dg_sim_rts_val,
            ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.50, sim_rts_fraction=0.00, seed=42),
            ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.50, sim_rts_start_fraction=0.00, anchor_weight=2.0, seed=142),
        ),
        (
            "DGroup_Joint_25GT_25RTS_50REAL",
            args.dgroup_ckpt,
            dg_sim_gt_train,
            dg_sim_gt_val,
            dg_sim_rts_train,
            dg_sim_rts_val,
            ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.50, sim_rts_fraction=0.25, seed=42),
            ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.50, sim_rts_start_fraction=0.25, anchor_weight=2.0, anchor_sim_rts_fraction=0.50, seed=142),
        ),
        (
            "DGroup_Joint_35GT_35RTS_30REAL",
            args.dgroup_ckpt,
            dg_sim_gt_train,
            dg_sim_gt_val,
            dg_sim_rts_train,
            dg_sim_rts_val,
            ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.30, sim_rts_fraction=0.35, seed=42),
            ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.30, sim_rts_start_fraction=0.35, anchor_weight=2.0, anchor_sim_rts_fraction=0.50, seed=142),
        ),
        (
            "DGroup_Joint_50GT_0RTS_50REAL",
            args.dgroup_ckpt,
            dg_sim_gt_train,
            dg_sim_gt_val,
            None,
            dg_sim_rts_val,
            ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.50, sim_rts_fraction=0.00, seed=42),
            ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.50, sim_rts_start_fraction=0.00, anchor_weight=2.0, seed=142),
        ),
        (
            "DGroup_WM0_diag_ctrl",
            args.dgroup_ckpt,
            dg_sim_gt_train,
            dg_sim_gt_val,
            dg_sim_rts_train,
            dg_sim_rts_val,
            ContinualWMCfg(
                wm_steps=0,
                wm_batch=256,
                new_fraction=0.50,
                sim_rts_fraction=0.25,
                update_dynamics=False,
                update_slow_encoder=False,
                update_fast_encoder=False,
                update_latent_dynamics=False,
                seed=42,
            ),
            ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.50, sim_rts_start_fraction=0.25, anchor_weight=2.0, anchor_sim_rts_fraction=0.50, seed=142),
        ),
    ]

    if args.gt_gait_ckpt is not None and args.gt_gait_ckpt.exists():
        gtg_paths = collect_or_load_paired_sim_pools(
            args.gt_gait_ckpt, args.pool_cache_dir, "gt_gait_10500", device=device, include_rts=False
        )
        gtg_sim_gt_train = build_pool_from_dict(
            torch.load(gtg_paths["gt_train"], map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT,
            step_convention=STEP_CONVENTION_PRE,
            device=device,
        )
        gtg_sim_gt_val = build_pool_from_dict(
            torch.load(gtg_paths["gt_val"], map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT,
            step_convention=STEP_CONVENTION_PRE,
            device=device,
        )
        if "GT_gait_10500" not in report["pretrain_baselines"]:
            report["pretrain_baselines"]["GT_gait_10500"] = _full_baseline_eval(
                "GT_gait_10500", args.gt_gait_ckpt, gtg_sim_gt_val, dg_sim_rts_val, real_holdout, real_challenge, payload_models, device
            )
            _save()
        arms.append(
            (
                "GTGait_Joint_50GT_50REAL",
                args.gt_gait_ckpt,
                gtg_sim_gt_train,
                gtg_sim_gt_val,
                None,
                dg_sim_rts_val,
                ContinualWMCfg(wm_steps=args.wm_steps, wm_batch=256, wm_lr=1e-4, new_fraction=0.50, sim_rts_fraction=0.00, seed=42),
                ContinualBPTTCfg(bptt_steps=args.bptt_steps, bptt_batch=512, new_start_fraction=0.50, sim_rts_start_fraction=0.00, anchor_weight=2.0, seed=142),
            )
        )

    for arm_name, ckpt, sgt_tr, sgt_va, srts_tr, srts_va, wcfg, bcfg in arms:
        if arm_name in report["continual_arms"]:
            print(f"  [Skip] {arm_name} already present in {report_path}", flush=True)
            continue
        report["continual_arms"][arm_name] = _run_continual_arm(
            arm_name,
            init_ckpt=ckpt,
            sim_gt_train=sgt_tr,
            sim_gt_val=sgt_va,
            sim_rts_train=srts_tr,
            sim_rts_val=srts_va,
            real_train=real_train,
            real_holdout=real_holdout,
            real_challenge=real_challenge,
            payload_models=payload_models,
            wm_cfg=wcfg,
            bptt_cfg=bcfg,
            out_dir=args.out_dir,
            device=device,
        )
        _save()

    print(f"\n[Section 6 & 7] COMPLETE -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
