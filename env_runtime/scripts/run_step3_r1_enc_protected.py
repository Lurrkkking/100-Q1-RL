#!/usr/bin/env python3
"""Step 3 Task 2.4 Protected-Encoder Round 1 Run (`fast_enc_lr_scale=0.0, slow_enc_lr_scale=0.1`).

Preserves the initial `(1.0, 1.0)` Round 1 run intact as a controlled ablation, records the
`it0` encoder-drift yaw/symmetry diagnostic, and runs full 3-seed (142, 1142, 2142) Round 1
WM100 + PPO-WM (it60, it120) with `(0.0, 0.1)` encoder protection + 20-seed acceptance evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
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
from q1_supermimic.continual.step3_wm import Step3WMCfg, train_continual_wm_step3
from q1_supermimic.continual.trainer import save_continual_checkpoint
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from step3_eval_and_collect import EVAL_SEEDS_20, eval_checkpoint_step3

STEP2P5_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix")
E_SYM_LOCKED_CKPT = STEP2P5_ROOT / "E_group_sym_locked.pt"
OLD6_GT_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
OLD6_RTS_TRAIN = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
OLD6_GT_VAL = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
OLD6_JVP_BANK = STEP2P5_ROOT / "datasets" / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"

STEP3_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step3_final_continual_and_real_pipe")
T2_DIR = STEP3_ROOT / "task2_round1"
PROT_DIR = T2_DIR / "enc_0p0_0p1"
CKPT_DIR = PROT_DIR / "checkpoints"
AUDIT_DIR = PROT_DIR / "audit"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

run_seeds: tuple[int, ...] = (142, 1142, 2142)
PPO_SAVE_ITERS: tuple[int, ...] = (60, 120)


def _lp(path: Path, prov: str, device: str):
    return build_pool_from_dict(
        torch.load(path, map_location="cpu", weights_only=False),
        label_mode=prov,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast-sc", type=float, default=0.0)
    ap.add_argument("--slow-sc", type=float, default=0.1)
    ap.add_argument("--subdir", type=str, default="enc_0p0_0p1")
    ap.add_argument("--seeds", type=str, default="142,1142,2142")
    ap.add_argument("--no-override-main", action="store_true")
    args = ap.parse_args()
    run_seeds = tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip())

    FAST_SC = float(args.fast_sc)
    SLOW_SC = float(args.slow_sc)
    prot_dir = T2_DIR / args.subdir
    ckpt_dir = prot_dir / "checkpoints"
    audit_dir = prot_dir / "audit"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda:0"
    vel_method = json.loads(
        (STEP3_ROOT / "task1_vel_select" / "task1_vel_selection_and_ingest_audit.json").read_text(encoding="utf-8")
    )["selection_decision"]["locked_vel_method"]

    if not args.no_override_main:
        # Record verified it0 symmetry & yaw audit (from 20-seed diagnostic)
        it0_sym_audit = {
            "E_sym_R0": {"rs_lat_asym_pct": 1.40, "unl_bwd30_abs_yaw_deg_s": 0.52},
            "it0_enc_1p0_1p0": {"rs_lat_asym_pct": 0.62, "unl_bwd30_abs_yaw_deg_s": 1.68, "it0_bwd_yaw_le_0p8_pass": False},
            "it0_enc_0p1_0p2": {"rs_lat_asym_pct": 0.59, "unl_bwd30_abs_yaw_deg_s": 0.55, "it0_bwd_yaw_le_0p8_pass": True},
            "it0_enc_0p0_0p1": {"rs_lat_asym_pct": 0.79, "unl_bwd30_abs_yaw_deg_s": 0.35, "it0_bwd_yaw_le_0p8_pass": True},
            "locked_after_it0_yaw_guard": {"selected_tag": "enc_0p0_0p1", "fast_enc_lr_scale": FAST_SC, "slow_enc_lr_scale": SLOW_SC},
        }
        (T2_DIR / "audit" / "task2_it0_enc_symmetry_yaw_audit.json").write_text(
            json.dumps(it0_sym_audit, indent=2), encoding="utf-8"
        )

        # Update locked WM enc config cleanly (recording both original retGrad pick and yaw-guarded final lock)
        guard_p = T2_DIR / "audit" / "task2_encoder_guard_and_ou_retgrad.json"
        guard_d = json.loads(guard_p.read_text(encoding="utf-8"))
        guard_d["it0_symmetry_yaw_check"] = it0_sym_audit
        guard_d["locked_wm_enc_config"] = {
            "selected_tag": "enc_0p0_0p1",
            "any_gate_pass": True,
            "fast_enc_lr_scale": FAST_SC,
            "slow_enc_lr_scale": SLOW_SC,
            "selection_note": "enc_1p0_1p0 failed it0 Unl bwd30 yaw guard (1.68 deg/s > 0.8); enc_0p0_0p1 passes all it0 gates (0.35 deg/s, Actor0_MSE=1.03e-5) with higher retGrad_H8 (0.2645) & retGrad_H24 (0.0589) than enc_0p1_0p2.",
        }
        guard_p.write_text(json.dumps(guard_d, indent=2), encoding="utf-8")

    # 1. Train 3 seeds with enc_0p0_0p1
    print(f"=== [Task 2.4 Protected] Round 1 Training (3 seeds, fast={FAST_SC}, slow={SLOW_SC}, vel={vel_method}) ===", flush=True)
    p_r1 = T2_DIR / "datasets" / f"r1_rear2p5kg_ou006_{vel_method}_mir2x.pt"
    old_gt = _lp(OLD6_GT_TRAIN, PROVENANCE_SIM_GT, device)
    old_rts = _lp(OLD6_RTS_TRAIN, PROVENANCE_REAL_EST, device)
    old_gt_val = _lp(OLD6_GT_VAL, PROVENANCE_SIM_GT, device)
    r1_new = _lp(p_r1, PROVENANCE_REAL_EST, device)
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
        "fast_enc_lr_scale": FAST_SC,
        "slow_enc_lr_scale": SLOW_SC,
        "seeds": {},
    }

    for seed in run_seeds:
        print(f"\n--- Protected R1 Seed {seed} ---", flush=True)
        b = load_checkpoint_bundle(E_SYM_LOCKED_CKPT, device=device)
        wm_info = train_continual_wm_step3(
            b, rep, payload_base["config"]["wm"],
            [(old_gt, 0.425), (old_rts, 0.425), (r1_new, 0.15)],
            Step3WMCfg(
                wm_steps=100, wm_batch=256, wm_lr=1e-4, wm_horizon=8,
                fast_enc_lr_scale=FAST_SC, slow_enc_lr_scale=SLOW_SC,
                real_est_lin_vel_scale=0.25, real_est_height_scale=0.10,
                lam_jvp=0.05, seed=int(seed),
            ),
            jvp_bank=jvp_bank, ref_bundle_for_drift=ref_bundle, drift_eval_pool=old_gt_val,
        )
        wm_ckpt = ckpt_dir / f"r1_prot_postwm_s{seed}.pt"
        save_continual_checkpoint(payload_base, b, None, wm_ckpt, counters_update={"round": 1, "enc": args.subdir, "seed": seed})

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
            p = ckpt_dir / f"r1_prot_ppo_it{it:03d}_s{_s}.pt"
            save_continual_checkpoint(payload_base, cur_b, cur_critic, p, counters_update={"round": 1, "enc": args.subdir, "seed": _s, "iter": it})
            saved_paths[f"it{it}"] = str(p)
            print(f"  [R1-Prot s{_s} it{it}] saved {p.name} (wall={stats['train_wall_s']:.1f}s)", flush=True)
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
            f"  [R1-Prot s{seed} Done] wall={ppo_res['train_wall_s']:.1f}s | "
            f"kl_old={np.mean(kl_old_vals):.4f}/{np.max(kl_old_vals):.4f} | "
            f"kl_new={np.mean(kl_new_vals):.4f}/{np.max(kl_new_vals):.4f} | "
            f"lr_min/end={np.min(lr_vals):.2e}/{lr_vals[-1]:.2e}",
            flush=True,
        )
        train_summary["seeds"][str(seed)] = {
            "wm_ckpt": str(wm_ckpt),
            "wm_info": wm_info,
            "ppo_ckpts": saved_paths,
            "train_wall_s": ppo_res["train_wall_s"],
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

    (audit_dir / "round1_prot_train_summary.json").write_text(json.dumps(train_summary, indent=2), encoding="utf-8")
    tmp_env.close()

    # 2. 20-seed evaluation of all 6 protected checkpoints
    print("\n=== [Task 2.4 Protected] Round 1 20-Seed Evaluation ===", flush=True)
    eval_all: dict[str, Any] = {"fast_enc_lr_scale": FAST_SC, "slow_enc_lr_scale": SLOW_SC, "per_iter": {}}
    for it in PPO_SAVE_ITERS:
        per_seed: dict[str, Any] = {}
        for seed in run_seeds:
            ckpt = ckpt_dir / f"r1_prot_ppo_it{it:03d}_s{seed}.pt"
            ev = eval_checkpoint_step3(ckpt, mode="full_r1", eval_seeds=EVAL_SEEDS_20, n_workers=14)
            ev["ckpt_sha256"] = sha256_short(ckpt)
            (audit_dir / f"eval20_r1_prot_it{it:03d}_s{seed}.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
            per_seed[str(seed)] = ev
            print(
                f"  [R1-Prot it{it:03d} s{seed}] Old6={ev['rs_old6_60s']['fall_pct']:.1f}% "
                f"Old3={ev['rs_old3_60s']['fall_pct']:.1f}% | Key3={ev['target_key3']['fall_pct']:.1f}% "
                f"omni60(step/ramp)={ev['metrics']['tgt_omni60_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_omni60_ramp2']['fall_pct']:.1f}% "
                f"long120_mix(s/r)={ev['metrics']['tgt_long120_mixed_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_long120_mixed_ramp2']['fall_pct']:.1f}% "
                f"long120_bwd(s/r)={ev['metrics']['tgt_long120_bwd_step']['fall_pct']:.1f}%/{ev['metrics']['tgt_long120_bwd_ramp2']['fall_pct']:.1f}% "
                f"| Unl120={ev['metrics']['unl_long120_mixed']['fall_pct']:.1f}% "
                f"lat_asym={ev['rs_symmetry']['lat_asym_pct_mean']:.2f}% bwd_yaw={ev['metrics']['unl_steady30_bwd04']['abs_yaw_deg_s']:.2f}",
                flush=True,
            )

        def _ms(vals: list[float]) -> dict[str, Any]:
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean": round(float(arr.mean()), 3),
                "std_train": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 3),
                "per_seed": [round(float(x), 3) for x in vals],
            }

        s_list = [per_seed[str(s)] for s in run_seeds]
        agg = {
            "rs_old6_60s_fall_pct": _ms([e["rs_old6_60s"]["fall_pct"] for e in s_list]),
            "rs_old3_60s_fall_pct": _ms([e["rs_old3_60s"]["fall_pct"] for e in s_list]),
            "target_key3_fall_pct": _ms([e["target_key3"]["fall_pct"] for e in s_list]),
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
        eval_all["per_iter"][f"it{it}"] = {"aggregate": agg, "gates": gates}
        print(
            f"\n>>> [R1-Prot it{it} AGG] Old6={agg['rs_old6_60s_fall_pct']['mean']:.2f}±{agg['rs_old6_60s_fall_pct']['std_train']:.2f}% | "
            f"Old3={agg['rs_old3_60s_fall_pct']['mean']:.2f}±{agg['rs_old3_60s_fall_pct']['std_train']:.2f}% | "
            f"Key3={agg['target_key3_fall_pct']['mean']:.2f}±{agg['target_key3_fall_pct']['std_train']:.2f}% | "
            f"Unl120={agg['unl_long120_fall_pct']['mean']:.2f}% | lat_asym={agg['rs_lat_asym_pct']['mean']:.2f}% | "
            f"bwd_yaw={agg['unl_bwd30_abs_yaw_deg_s']['mean']:.2f} | ALL_PASS={gates['all_round1_gates_pass']} <<<",
            flush=True,
        )

    best_it = max(
        PPO_SAVE_ITERS,
        key=lambda it: (
            int(eval_all["per_iter"][f"it{it}"]["gates"]["all_round1_gates_pass"]),
            -eval_all["per_iter"][f"it{it}"]["aggregate"]["target_key3_fall_pct"]["mean"]
            - 0.5 * eval_all["per_iter"][f"it{it}"]["aggregate"]["tgt_omni60_ramp2_fall_pct"]["mean"]
            - 2.0 * eval_all["per_iter"][f"it{it}"]["aggregate"]["rs_old3_60s_fall_pct"]["mean"],
        ),
    )
    s_scores = []
    for s in run_seeds:
        ev = json.loads((audit_dir / f"eval20_r1_prot_it{best_it:03d}_s{s}.json").read_text(encoding="utf-8"))
        ok = int(ev["rs_symmetry"]["lat_asym_pct_mean"] <= 3.0 and ev["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"] <= 0.8 and ev["rs_old3_60s"]["fall_pct"] <= 2.0)
        sc = ev["target_key3"]["fall_pct"] + 0.5 * ev["metrics"]["tgt_omni60_ramp2"]["fall_pct"] + 2.0 * ev["rs_old3_60s"]["fall_pct"]
        s_scores.append((ok, -sc, s))
    s_scores.sort(reverse=True)
    best_seed = s_scores[0][2]
    best_ckpt = ckpt_dir / f"r1_prot_ppo_it{best_it:03d}_s{best_seed}.pt"

    eval_all["selected_r1_for_r2"] = {
        "iter": int(best_it),
        "seed": int(best_seed),
        "ckpt": str(best_ckpt),
        "ckpt_sha256": sha256_short(best_ckpt),
        "all_round1_gates_pass": eval_all["per_iter"][f"it{best_it}"]["gates"]["all_round1_gates_pass"],
    }
    (audit_dir / "round1_prot_eval20_summary.json").write_text(json.dumps(eval_all, indent=2), encoding="utf-8")

    if not args.no_override_main:
        main_r1_p = T2_DIR / "audit" / "round1_eval20_summary.json"
        main_r1 = json.loads(main_r1_p.read_text(encoding="utf-8"))
        main_r1["ablation_enc_1p0_1p0_selected"] = main_r1["selected_r1_for_r2"]
        main_r1["selected_r1_for_r2"] = eval_all["selected_r1_for_r2"]
        main_r1["protected_enc_0p0_0p1_summary"] = str(audit_dir / "round1_prot_eval20_summary.json")
        main_r1_p.write_text(json.dumps(main_r1, indent=2), encoding="utf-8")
    print(f"\n>>> DONE [{args.subdir}]: best={best_ckpt.name} <<<", flush=True)


if __name__ == "__main__":
    main()
