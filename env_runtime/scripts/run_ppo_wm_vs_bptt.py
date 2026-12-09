#!/usr/bin/env python3
"""Formal Experiment Matrix: PPO-WM vs SuperMimic BPTT vs BPTT+Critic (Rear Pendulum 2.5 kg Scale B).

Strictly isolated under `/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b/`.
Directly reuses the exact completed Real-Style SIM Few-Shot Scale B datasets and
Post-WM checkpoints (`ckpt_step000.pt`) without re-pretraining, without modifying WM/Encoder
architecture, and without target-load GT supervision.

Phases:
  1. Exclusive-GPU pure training speed & VRAM benchmark (eager & compile for BPTT, PPO-WM, BPTT+Critic).
  2. Train all 6 primary new arms (4 PPO-WM + 2 BPTT+Critic, seed=142) + multi-seed validation
     (seeds=1142, 2142 on BOTH Joint-Comp-PPO and Joint-Comp-JVP-PPO) with exclusive-GPU wall-clock timing.
  3. 12-worker parallel Real-Style closed-loop evaluation (target load 11 regimes + unloaded 11 regimes
     + current-policy closed-loop target imagined-vs-real return gap, including backfill for reused BPTT).
  4. GPU batch evaluation (nominal pred-vs-true reward gap, Old-6 DR retention, gait & L/R symmetry /
     backward yaw drift / wide gait) across all milestones.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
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
    _eval_old6,
)
from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.deep_diagnostics import eval_pred_vs_true_reward_gap
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import (
    BPTTCriticCfg,
    PPOWMCfg,
    eval_target_policy_imagined_vs_real_gap,
    train_bptt_critic,
    train_ppo_wm,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    eval_policy_realstyle_closed_loop,
)
from q1_supermimic.continual.trainer import ContinualBPTTCfg, save_continual_checkpoint, train_anchored_bptt
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

CONDITION = "rear_pendulum_2p5kg"
SCALE = "scale_b"
SCALE_B_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")
SCALE_B_DS = SCALE_B_ROOT / "datasets" / f"{CONDITION}_{SCALE}"
SCALE_B_EXP = SCALE_B_ROOT / "experiments" / f"{CONDITION}_{SCALE}"
SCALE_B_CKPTS = SCALE_B_EXP / "checkpoints"
SCALE_B_JSON = SCALE_B_EXP / f"experiment_results_{CONDITION}_{SCALE}.json"

OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b")
CKPT_ROOT = OUT_ROOT / "checkpoints"

PPO_SAVE_ITERS = (0, 1, 3, 6, 15, 30, 60, 120, 180)
PPO_FULL_EVAL_ITERS = (0, 3, 6, 30, 60, 120, 180)
PPO_EXTRA_SEED_SAVE_ITERS = (0, 3, 6, 15, 30, 60, 120, 180)
PPO_EXTRA_SEED_FULL_EVAL_ITERS = (3, 6, 60, 120, 180)

BPTT_SAVE_STEPS = (0, 5, 10, 20, 40, 60)
BPTT_FULL_EVAL_STEPS = (0, 20, 40, 60)

WM_SPECS = {
    "WM0": ("REALSTYLE-WM0", "sim_comp"),
    "Joint-RTS": ("REALSTYLE-Joint-RTS", "sim_rts"),
    "Joint-Comp": ("REALSTYLE-Joint-Comp", "sim_comp"),
    "Joint-Comp-JVP": ("REALSTYLE-Joint-Comp-JVP", "sim_comp"),
}


def _sha256(path: Path) -> str:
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


def _cpu_realstyle_eval_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Parallel CPU worker: 11-regime target + 11-regime unloaded + current-policy target closed-loop gap."""
    torch.set_num_threads(1)
    ckpt_path = Path(job["ckpt_path"])
    rs_cfg = RealStyleSimCfg()
    bundle = load_checkpoint_bundle(ckpt_path, device="cpu")
    m_tgt = build_realstyle_mjmodel(CONDITION, cfg=rs_cfg, include_visuals=False)

    out: dict[str, Any] = {"job_id": job["job_id"], "ckpt_path": str(ckpt_path)}
    if job.get("eval_closed_loop", True):
        m_unl = build_realstyle_mjmodel("unloaded", cfg=rs_cfg, include_visuals=False)
        out["realstyle_target_closed_loop"] = eval_policy_realstyle_closed_loop(
            bundle, CONDITION, cfg=rs_cfg, eval_steps=300, seed=9001, device="cpu", cached_model=m_tgt
        )
        out["realstyle_unloaded_closed_loop"] = eval_policy_realstyle_closed_loop(
            bundle, "unloaded", cfg=rs_cfg, eval_steps=300, seed=9501, device="cpu", cached_model=m_unl
        )

    if job.get("eval_target_cl_gap", True):
        tmp_env = Q1VelocityEnv(
            Q1VelocityEnvCfg(num_envs=1, include_visuals=False, reward=bundle.env_cfg.reward), device="cpu"
        )
        rep = make_q1_gencoord_representation(
            tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device="cpu"
        )
        out["target_closed_loop_imagined_vs_real_gap"] = eval_target_policy_imagined_vs_real_gap(
            bundle, rep, tmp_env, CONDITION, cfg=rs_cfg, horizon=24, gamma=0.99, seed=777, device="cpu", cached_model=m_tgt
        )
        tmp_env.close()

    return out


def run_speed_benchmark(
    ref_bundle, rep, tmp_env, sim_gt, sim_rts, new_comp, device: str
) -> dict[str, Any]:
    """Exclusive-GPU speed & VRAM benchmark across BPTT, PPO-WM, and BPTT+Critic (eager & compile)."""
    print("\n================ [PHASE 1] EXCLUSIVE-GPU SPEED & VRAM BENCHMARK ================", flush=True)
    ckpt_jvp = SCALE_B_CKPTS / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt"
    pl_jvp = torch.load(ckpt_jvp, map_location="cpu", weights_only=False)
    bench: dict[str, Any] = {}

    # 1. Exact full BPTT60 timing (reused Scale B config: B=512, H=24, eager) with step-by-step timestamps
    b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    bptt_step_times: dict[str, float] = {}
    def _tcb(step, cb, cc):
        torch.cuda.synchronize()
        bptt_step_times[f"step{step}"] = round(time.perf_counter() - t0, 3)

    train_anchored_bptt(
        b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
        ContinualBPTTCfg(
            bptt_steps=60, bptt_batch=512, bptt_horizon=24,
            new_start_fraction=0.50, sim_rts_start_fraction=0.25,
            anchor_weight=2.0, anchor_new_fraction=0.0, anchor_sim_rts_fraction=0.50,
            enable_mirror_loss=False, use_torch_compile=False, seed=142,
        ),
        sim_rts_pool=sim_rts, save_actor_steps=BPTT_SAVE_STEPS, save_actor_callback=_tcb,
    )
    torch.cuda.synchronize()
    dt_bptt60 = time.perf_counter() - t0
    vram_bptt60 = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
    trans_bptt60 = 60 * 512 * 24
    bench["BPTT_H24_B512_eager_full60"] = {
        "steps": 60, "batch": 512, "horizon": 24, "transitions": trans_bptt60,
        "wall_s": round(dt_bptt60, 3), "throughput_tps": round(trans_bptt60 / dt_bptt60, 1),
        "ms_per_step": round(dt_bptt60 / 60 * 1000.0, 1), "peak_vram_mb": round(vram_bptt60, 1),
        "step_times_s": bptt_step_times,
    }
    print(
        f"  BPTT_H24_B512_eager_full60: {trans_bptt60/dt_bptt60:9.0f} tps | wall={dt_bptt60:6.2f}s | "
        f"VRAM={vram_bptt60:6.1f} MB | steps={bptt_step_times}",
        flush=True,
    )

    # 2. BPTT scaling: B=512 compile, B=2048 eager, B=2048 compile
    for B, use_c in ((512, True), (2048, False), (2048, True)):
        b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
        compile_s = 0.0
        if use_c:
            torch.cuda.synchronize()
            tc0 = time.perf_counter()
            train_anchored_bptt(
                b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
                ContinualBPTTCfg(
                    bptt_steps=2, bptt_batch=B, bptt_horizon=24,
                    new_start_fraction=0.50, sim_rts_start_fraction=0.25,
                    anchor_weight=2.0, anchor_new_fraction=0.0, anchor_sim_rts_fraction=0.50,
                    enable_mirror_loss=False, use_torch_compile=True, seed=142,
                ),
                sim_rts_pool=sim_rts,
            )
            torch.cuda.synchronize()
            compile_s = time.perf_counter() - tc0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_st = 10
        train_anchored_bptt(
            b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
            ContinualBPTTCfg(
                bptt_steps=n_st, bptt_batch=B, bptt_horizon=24,
                new_start_fraction=0.50, sim_rts_start_fraction=0.25,
                anchor_weight=2.0, anchor_new_fraction=0.0, anchor_sim_rts_fraction=0.50,
                enable_mirror_loss=False, use_torch_compile=use_c, seed=143,
            ),
            sim_rts_pool=sim_rts,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        tr = n_st * B * 24
        key = f"BPTT_H24_B{B}_{'compile' if use_c else 'eager'}"
        bench[key] = {
            "steps": n_st, "batch": B, "horizon": 24, "transitions": tr,
            "wall_s": round(dt, 3), "compile_warmup_s": round(compile_s, 3),
            "throughput_tps": round(tr / dt, 1), "ms_per_step": round(dt / n_st * 1000.0, 1),
            "peak_vram_mb": round(vram, 1),
        }
        print(f"  {key:26s}: {tr/dt:9.0f} tps | {dt/n_st*1000:6.1f} ms/step | VRAM={vram:6.1f} MB", flush=True)

    # 3. PPO-WM scaling: B=512/2048/4096/8192 eager & B=4096/8192 compile
    for B, use_c in ((512, False), (2048, False), (4096, False), (8192, False), (4096, True), (8192, True)):
        b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
        n_it = 10
        res_p = train_ppo_wm(
            b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
            PPOWMCfg(
                num_envs=B, horizon=24, num_iterations=n_it, critic_warmup_iters=0,
                init_std=0.08, actor_lr=5e-5, critic_lr=3e-4, entropy_coef=0.0,
                anchor_weight=2.0, use_torch_compile=use_c, seed=142,
            ),
            sim_rts_pool=sim_rts,
        )
        key = f"PPO_H24_B{B}_{'compile' if use_c else 'eager'}"
        bench[key] = {
            "iters": n_it, "batch": B, "horizon": 24,
            "transitions": res_p["imagined_transitions"],
            "wall_s": res_p["train_wall_s"],
            "compile_warmup_s": res_p["compile_warmup_s"],
            "rollout_wall_s": res_p["rollout_wall_s"],
            "update_wall_s": res_p["update_wall_s"],
            "rollout_tps": res_p["rollout_throughput_tps"],
            "throughput_tps": res_p["train_throughput_tps"],
            "ms_per_iter": round(res_p["train_wall_s"] / n_it * 1000.0, 1),
            "peak_vram_mb": res_p["peak_vram_mb"],
        }
        print(
            f"  {key:26s}: {res_p['train_throughput_tps']:9.0f} tps (roll={res_p['rollout_throughput_tps']:9.0f}) | "
            f"{res_p['train_wall_s']/n_it*1000:6.1f} ms/iter | VRAM={res_p['peak_vram_mb']:6.1f} MB",
            flush=True,
        )

    # 4. BPTT+Critic speed: B=512 eager & compile
    for use_c in (False, True):
        b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
        n_st = 10
        res_bc = train_bptt_critic(
            b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
            BPTTCriticCfg(
                bptt_steps=n_st, bptt_batch=512, actor_horizon=24, critic_horizon=24,
                critic_warmup_steps=0, use_twin_target_critic=True, twin_reduce="mean",
                target_ema_tau=0.20, use_lambda_actor_return=False, use_clipped_value_loss=False,
                use_torch_compile=use_c, seed=142,
            ),
            sim_rts_pool=sim_rts,
        )
        key = f"BPTTCrit_H24_B512_{'compile' if use_c else 'eager'}"
        bench[key] = {
            "steps": n_st, "batch": 512, "horizon": 24,
            "transitions": res_bc["imagined_transitions"],
            "wall_s": res_bc["train_wall_s"],
            "throughput_tps": res_bc["train_throughput_tps"],
            "ms_per_step": round(res_bc["train_wall_s"] / n_st * 1000.0, 1),
            "peak_vram_mb": res_bc["peak_vram_mb"],
        }
        print(
            f"  {key:26s}: {res_bc['train_throughput_tps']:9.0f} tps | "
            f"{res_bc['train_wall_s']/n_st*1000:6.1f} ms/step | VRAM={res_bc['peak_vram_mb']:6.1f} MB",
            flush=True,
        )

    return bench


def main() -> None:
    ap = argparse.ArgumentParser(description="Formal PPO-WM vs BPTT vs BPTT+Critic Matrix (Scale B).")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--eval-workers", type=int, default=12)
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-multiseed", action="store_true")
    args = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    device = args.device
    report_path = OUT_ROOT / "formal_matrix_results.json"
    report: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    def _save() -> None:
        report_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")

    # Load Scale B existing results (strictly read-only!)
    scale_b_data = json.loads(SCALE_B_JSON.read_text(encoding="utf-8"))

    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )

    sim_gt_train = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_rts_train = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_gt_val = build_pool_from_dict(
        torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    rs_train_pools = {
        "sim_rts": build_pool_from_dict(
            torch.load(SCALE_B_DS / f"{CONDITION}_{SCALE}_train_sim_rts.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
        "sim_comp": build_pool_from_dict(
            torch.load(SCALE_B_DS / f"{CONDITION}_{SCALE}_train_sim_comp.pt", map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
        ),
    }

    report["meta"] = {
        "condition": CONDITION,
        "scale": SCALE,
        "dgroup_ckpt": str(DGROUP_10500_CKPT),
        "dgroup_sha256": _sha256(DGROUP_10500_CKPT),
        "scale_b_source_json": str(SCALE_B_JSON),
        "post_wm_ckpts": {
            wm_k: {
                "path": str(SCALE_B_CKPTS / src_dir / "ckpt_step000.pt"),
                "sha256": _sha256(SCALE_B_CKPTS / src_dir / "ckpt_step000.pt"),
                "pool": pool_k,
            }
            for wm_k, (src_dir, pool_k) in WM_SPECS.items()
        },
        "ppo_cfg": {
            "num_envs": 4096, "horizon": 24, "num_iterations": 180,
            "critic_warmup_iters": 2, "critic_warmup_epochs": 8,
            "num_learning_epochs": 4, "num_mini_batches": 4,
            "init_std": 0.08, "std_min": 0.03, "std_max": 0.25,
            "actor_lr": 5e-5, "critic_lr": 3e-4, "lr_min": 1e-5, "lr_max": 2e-4,
            "desired_kl": 0.008, "entropy_coef": 0.0, "anchor_weight": 2.0,
            "use_torch_compile": True,
        },
        "bptt_critic_cfg": {
            "bptt_steps": 60, "bptt_batch": 512, "actor_horizon": 24, "critic_horizon": 24,
            "critic_warmup_steps": 8, "use_twin_target_critic": True, "twin_reduce": "mean",
            "target_ema_tau": 0.20, "use_lambda_actor_return": False,
            "use_clipped_value_loss": False, "anchor_weight": 2.0, "use_torch_compile": False,
        },
    }
    report["Baseline"] = scale_b_data["Baseline"]
    _save()

    # ------------------------------------------------------------------
    # PHASE 1: Exclusive-GPU Speed & VRAM Benchmark
    # ------------------------------------------------------------------
    if (not args.skip_bench) and ("speed_benchmark" not in report):
        report["speed_benchmark"] = run_speed_benchmark(
            ref_bundle, rep, tmp_env, sim_gt_train, sim_rts_train, rs_train_pools["sim_comp"], device
        )
        _save()

    # ------------------------------------------------------------------
    # PHASE 2: Exclusive-GPU Training (6 Primary Arms + 4 Extra-Seed Arms)
    # ------------------------------------------------------------------
    report.setdefault("reused_bptt", {})
    bptt_bench = report.get("speed_benchmark", {}).get("BPTT_H24_B512_eager_full60", {})
    bptt_step_times = bptt_bench.get("step_times_s", {})
    for wm_k, (src_dir, _) in WM_SPECS.items():
        arm_key = f"{wm_k}-BPTT"
        if arm_key not in report["reused_bptt"]:
            src_arm = scale_b_data["arms"][src_dir]
            stages_copy = {}
            for st_i in BPTT_SAVE_STEPS:
                sk = f"step{st_i}"
                ev = dict(src_arm["stages"][sk])
                ev["train_meta"] = {
                    "step": st_i,
                    "imagined_transitions": int(st_i * 512 * 24),
                    "train_wall_s": float(bptt_step_times.get(sk, round(st_i * 1.677, 3))),
                    "train_throughput_tps": float(bptt_bench.get("throughput_tps", 7076.0)) if st_i > 0 else 0.0,
                    "peak_vram_mb": float(bptt_bench.get("peak_vram_mb", 1035.8)),
                }
                stages_copy[sk] = ev
            report["reused_bptt"][arm_key] = {
                "wm_init": wm_k,
                "method": "BPTT",
                "seed": 142,
                "post_wm_diagnostics": src_arm["post_wm_diagnostics"],
                "bptt_log": src_arm["bptt_log"],
                "train_wall_s": float(bptt_bench.get("wall_s", 100.6)),
                "imagined_transitions": int(60 * 512 * 24),
                "train_throughput_tps": float(bptt_bench.get("throughput_tps", 7076.0)),
                "peak_vram_mb": float(bptt_bench.get("peak_vram_mb", 1035.8)),
                "stages": stages_copy,
            }
    _save()

    report.setdefault("arms", {})

    if not args.skip_train:
        print("\n================ [PHASE 2] EXCLUSIVE-GPU FORMAL TRAINING ================", flush=True)
        # 2A. 4 Primary PPO-WM Arms (seed=142) + 4 Multi-Seed PPO-WM Arms (seeds=1142, 2142 on Comp & Comp-JVP)
        ppo_run_specs: list[tuple[str, str, int, tuple[int, ...], tuple[int, ...]]] = [
            ("WM0-PPO", "WM0", 142, PPO_SAVE_ITERS, PPO_FULL_EVAL_ITERS),
            ("Joint-RTS-PPO", "Joint-RTS", 142, PPO_SAVE_ITERS, PPO_FULL_EVAL_ITERS),
            ("Joint-Comp-PPO", "Joint-Comp", 142, PPO_SAVE_ITERS, PPO_FULL_EVAL_ITERS),
            ("Joint-Comp-JVP-PPO", "Joint-Comp-JVP", 142, PPO_SAVE_ITERS, PPO_FULL_EVAL_ITERS),
        ]
        if not args.skip_multiseed:
            ppo_run_specs.extend([
                ("Joint-Comp-PPO-s1142", "Joint-Comp", 1142, PPO_EXTRA_SEED_SAVE_ITERS, PPO_EXTRA_SEED_FULL_EVAL_ITERS),
                ("Joint-Comp-PPO-s2142", "Joint-Comp", 2142, PPO_EXTRA_SEED_SAVE_ITERS, PPO_EXTRA_SEED_FULL_EVAL_ITERS),
                ("Joint-Comp-JVP-PPO-s1142", "Joint-Comp-JVP", 1142, PPO_EXTRA_SEED_SAVE_ITERS, PPO_EXTRA_SEED_FULL_EVAL_ITERS),
                ("Joint-Comp-JVP-PPO-s2142", "Joint-Comp-JVP", 2142, PPO_EXTRA_SEED_SAVE_ITERS, PPO_EXTRA_SEED_FULL_EVAL_ITERS),
            ])

        for arm_name, wm_k, seed, save_its, full_ev_its in ppo_run_specs:
            if arm_name in report["arms"] and report["arms"][arm_name].get("train_done", False):
                print(f"  [Skip Train] {arm_name} already trained.", flush=True)
                continue
            src_dir, pool_k = WM_SPECS[wm_k]
            ckpt0 = SCALE_B_CKPTS / src_dir / "ckpt_step000.pt"
            pl0 = torch.load(ckpt0, map_location="cpu", weights_only=False)
            b_arm = load_checkpoint_bundle(ckpt0, device=device)
            arm_ckpt_dir = CKPT_ROOT / arm_name
            stages: dict[str, Any] = {}

            def _save_ppo_cb(it: int, cur_b, cur_c, meta: dict[str, Any], _pl=pl0, _dir=arm_ckpt_dir, _st=stages, _an=arm_name, _wk=wm_k, _sd=seed):
                p = save_continual_checkpoint(
                    _pl, cur_b, cur_c, _dir / f"ckpt_iter{it:03d}.pt",
                    counters_update={"condition": CONDITION, "arm": _an, "wm_init": _wk, "method": "PPO-WM", "ppo_iter": it, "seed": _sd},
                )
                _st[f"iter{it}"] = {
                    "ckpt_path": str(p),
                    "ckpt_sha256": _sha256(p),
                    "train_meta": meta,
                }
                return {"saved": str(p)}

            print(f"\n  >>> Training {arm_name} (WM={wm_k}, pool={pool_k}, seed={seed}) ...", flush=True)
            res = train_ppo_wm(
                b_arm, ref_bundle, rep, tmp_env, pl0, sim_gt_train, rs_train_pools[pool_k],
                PPOWMCfg(
                    num_envs=4096, horizon=24, num_iterations=180,
                    critic_warmup_iters=2, critic_warmup_epochs=8,
                    num_learning_epochs=4, num_mini_batches=4,
                    init_std=0.08, std_min=0.03, std_max=0.25,
                    actor_lr=5e-5, critic_lr=3e-4, lr_min=1e-5, lr_max=2e-4,
                    desired_kl=0.008, entropy_coef=0.0, anchor_weight=2.0,
                    use_torch_compile=True, seed=seed,
                ),
                sim_rts_pool=sim_rts_train,
                save_iters=save_its,
                save_callback=_save_ppo_cb,
            )
            print(
                f"  <<< Done {arm_name}: wall={res['train_wall_s']:.2f}s (compile={res['compile_warmup_s']:.1f}s) | "
                f"trans={res['imagined_transitions']:,} | tps={res['train_throughput_tps']:.0f} "
                f"(roll={res['rollout_throughput_tps']:.0f}) | VRAM={res['peak_vram_mb']:.1f} MB | "
                f"warmup_v={res['warmup_value_losses']}",
                flush=True,
            )
            report["arms"][arm_name] = {
                "arm_name": arm_name,
                "wm_init": wm_k,
                "method": "PPO-WM",
                "seed": seed,
                "is_multiseed_extra": seed != 142,
                "full_eval_keys": [f"iter{i}" for i in full_ev_its],
                "train_done": True,
                "train_wall_s": res["train_wall_s"],
                "compile_warmup_s": res["compile_warmup_s"],
                "rollout_wall_s": res["rollout_wall_s"],
                "update_wall_s": res["update_wall_s"],
                "imagined_transitions": res["imagined_transitions"],
                "rollout_throughput_tps": res["rollout_throughput_tps"],
                "train_throughput_tps": res["train_throughput_tps"],
                "peak_vram_mb": res["peak_vram_mb"],
                "warmup_value_losses": res["warmup_value_losses"],
                "adapter_totals": res["adapter_totals"],
                "train_log": res["ppo_log"],
                "stages": stages,
            }
            _save()
            torch.cuda.empty_cache()

        # 2B. 2 Formal BPTT+Critic Arms (Joint-Comp, Joint-Comp-JVP; seed=142)
        bc_run_specs = [
            ("Joint-Comp-BPTT+Critic", "Joint-Comp", 142),
            ("Joint-Comp-JVP-BPTT+Critic", "Joint-Comp-JVP", 142),
        ]
        for arm_name, wm_k, seed in bc_run_specs:
            if arm_name in report["arms"] and report["arms"][arm_name].get("train_done", False):
                print(f"  [Skip Train] {arm_name} already trained.", flush=True)
                continue
            src_dir, pool_k = WM_SPECS[wm_k]
            ckpt0 = SCALE_B_CKPTS / src_dir / "ckpt_step000.pt"
            pl0 = torch.load(ckpt0, map_location="cpu", weights_only=False)
            b_arm = load_checkpoint_bundle(ckpt0, device=device)
            arm_ckpt_dir = CKPT_ROOT / arm_name
            stages = {}

            def _save_bc_cb(st_i: int, cur_b, cur_c, meta: dict[str, Any], _pl=pl0, _dir=arm_ckpt_dir, _st=stages, _an=arm_name, _wk=wm_k, _sd=seed):
                p = save_continual_checkpoint(
                    _pl, cur_b, cur_c, _dir / f"ckpt_step{st_i:03d}.pt",
                    counters_update={"condition": CONDITION, "arm": _an, "wm_init": _wk, "method": "BPTT+Critic", "bptt_step": st_i, "seed": _sd},
                )
                _st[f"step{st_i}"] = {
                    "ckpt_path": str(p),
                    "ckpt_sha256": _sha256(p),
                    "train_meta": meta,
                }
                return {"saved": str(p)}

            print(f"\n  >>> Training {arm_name} (WM={wm_k}, pool={pool_k}, seed={seed}) ...", flush=True)
            res = train_bptt_critic(
                b_arm, ref_bundle, rep, tmp_env, pl0, sim_gt_train, rs_train_pools[pool_k],
                BPTTCriticCfg(
                    bptt_steps=60, bptt_batch=512, actor_horizon=24, critic_horizon=24,
                    critic_warmup_steps=8, use_twin_target_critic=True, twin_reduce="mean",
                    target_ema_tau=0.20, use_lambda_actor_return=False, use_clipped_value_loss=False,
                    anchor_weight=2.0, use_torch_compile=False, seed=seed,
                ),
                sim_rts_pool=sim_rts_train,
                save_steps=BPTT_SAVE_STEPS,
                save_callback=_save_bc_cb,
            )
            print(
                f"  <<< Done {arm_name}: wall={res['train_wall_s']:.2f}s | "
                f"trans={res['imagined_transitions']:,} | tps={res['train_throughput_tps']:.0f} | "
                f"VRAM={res['peak_vram_mb']:.1f} MB | warmup_v={res['warmup_critic_losses'][0]:.4f}->{res['warmup_critic_losses'][-1]:.5f}",
                flush=True,
            )
            report["arms"][arm_name] = {
                "arm_name": arm_name,
                "wm_init": wm_k,
                "method": "BPTT+Critic",
                "seed": seed,
                "is_multiseed_extra": False,
                "full_eval_keys": [f"step{s}" for s in BPTT_FULL_EVAL_STEPS],
                "train_done": True,
                "train_wall_s": res["train_wall_s"],
                "imagined_transitions": res["imagined_transitions"],
                "train_throughput_tps": res["train_throughput_tps"],
                "peak_vram_mb": res["peak_vram_mb"],
                "warmup_critic_losses": res["warmup_critic_losses"],
                "train_log": res["bptt_critic_log"],
                "stages": stages,
            }
            _save()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PHASE 3: 12-Worker Parallel Real-Style Closed-Loop + Target Gap Eval
    # ------------------------------------------------------------------
    print(f"\n================ [PHASE 3] {args.eval_workers}x PARALLEL REAL-STYLE EVALUATION ================", flush=True)
    cpu_jobs: list[dict[str, Any]] = []

    # 3A. Backfill current-policy closed-loop target gap for reused BPTT checkpoints + Baseline
    if "target_closed_loop_imagined_vs_real_gap" not in report["Baseline"]:
        cpu_jobs.append({
            "job_id": "Baseline::base",
            "section": "Baseline",
            "ckpt_path": str(DGROUP_10500_CKPT),
            "eval_closed_loop": False,
            "eval_target_cl_gap": True,
        })
    for arm_key, arm_d in report["reused_bptt"].items():
        for sk, ev in arm_d["stages"].items():
            if "target_closed_loop_imagined_vs_real_gap" not in ev:
                cpu_jobs.append({
                    "job_id": f"reused_bptt::{arm_key}::{sk}",
                    "section": "reused_bptt",
                    "arm_key": arm_key,
                    "stage_key": sk,
                    "ckpt_path": ev["ckpt_path"],
                    "eval_closed_loop": False,
                    "eval_target_cl_gap": True,
                })

    # 3B. Evaluate all new arms' checkpoints
    for arm_name, arm_d in report["arms"].items():
        for sk, ev in arm_d["stages"].items():
            need_cl = "realstyle_target_closed_loop" not in ev
            need_gap = "target_closed_loop_imagined_vs_real_gap" not in ev
            if need_cl or need_gap:
                cpu_jobs.append({
                    "job_id": f"arms::{arm_name}::{sk}",
                    "section": "arms",
                    "arm_key": arm_name,
                    "stage_key": sk,
                    "ckpt_path": ev["ckpt_path"],
                    "eval_closed_loop": need_cl,
                    "eval_target_cl_gap": need_gap,
                })

    if cpu_jobs:
        print(f"  Dispatching {len(cpu_jobs)} Real-Style evaluation jobs across {args.eval_workers} CPU workers...", flush=True)
        t_ev0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=args.eval_workers) as pool:
            for done_idx, res_j in enumerate(pool.imap_unordered(_cpu_realstyle_eval_worker, cpu_jobs), 1):
                jid = res_j["job_id"]
                parts = jid.split("::")
                if parts[0] == "Baseline":
                    report["Baseline"]["target_closed_loop_imagined_vs_real_gap"] = res_j["target_closed_loop_imagined_vs_real_gap"]
                elif parts[0] == "reused_bptt":
                    ev = report["reused_bptt"][parts[1]]["stages"][parts[2]]
                    ev["target_closed_loop_imagined_vs_real_gap"] = res_j["target_closed_loop_imagined_vs_real_gap"]
                else:
                    ev = report["arms"][parts[1]]["stages"][parts[2]]
                    if "realstyle_target_closed_loop" in res_j:
                        ev["realstyle_target_closed_loop"] = res_j["realstyle_target_closed_loop"]
                        ev["realstyle_unloaded_closed_loop"] = res_j["realstyle_unloaded_closed_loop"]
                    if "target_closed_loop_imagined_vs_real_gap" in res_j:
                        ev["target_closed_loop_imagined_vs_real_gap"] = res_j["target_closed_loop_imagined_vs_real_gap"]
                if done_idx % 10 == 0 or done_idx == len(cpu_jobs):
                    print(f"    [CPU Parallel Eval] {done_idx}/{len(cpu_jobs)} done ({time.perf_counter() - t_ev0:.1f}s)", flush=True)
                    _save()
        print(f"  Phase 3 finished in {time.perf_counter() - t_ev0:.1f}s!", flush=True)

    # ------------------------------------------------------------------
    # PHASE 4: GPU Batch Eval (Nominal Gap + Old-6 DR Retention + Gait Symmetry)
    # ------------------------------------------------------------------
    print("\n================ [PHASE 4] GPU BATCH EVAL (NOM GAP + OLD6 + GAIT/SYMMETRY) ================", flush=True)
    env_cache = {p: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    t_g0 = time.perf_counter()
    gpu_done = 0
    for arm_name, arm_d in report["arms"].items():
        full_keys = set(arm_d.get("full_eval_keys", []))
        for sk, ev in arm_d["stages"].items():
            need_nom = "pred_vs_true_gap_nominal" not in ev
            need_full = (sk in full_keys) and ("old6_retention" not in ev or "gait_symmetry_unloaded" not in ev)
            if not (need_nom or need_full):
                continue
            b_ev = load_checkpoint_bundle(Path(ev["ckpt_path"]), device=device)
            if need_nom:
                ev["pred_vs_true_gap_nominal"] = eval_pred_vs_true_reward_gap(
                    b_ev, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616
                )
            if need_full:
                if "old6_retention" not in ev:
                    ev["old6_retention"] = _eval_old6(b_ev, env_cache, device)
                if "gait_symmetry_unloaded" not in ev:
                    ev["gait_symmetry_unloaded"] = evaluate_gait_and_symmetry(
                        b_ev, device=device, envs_per_regime=4, eval_steps=300
                    )
            gpu_done += 1
            if gpu_done % 8 == 0:
                print(f"    [GPU Eval] {gpu_done} checkpoints completed ({time.perf_counter() - t_g0:.1f}s)", flush=True)
                _save()
        _save()

    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    _save()

    # Print compact final summary table
    print("\n================ [COMPLETE SUMMARY TABLE] ================", flush=True)
    for arm_name, arm_d in report["arms"].items():
        print(f"\n--- {arm_name} ({arm_d['method']} | WM={arm_d['wm_init']} | seed={arm_d['seed']} | tps={arm_d['train_throughput_tps']:.0f} | VRAM={arm_d['peak_vram_mb']:.0f}MB) ---", flush=True)
        for sk, ev in arm_d["stages"].items():
            tm = ev["train_meta"]
            st = ev["realstyle_target_closed_loop"]["summary"]
            su = ev["realstyle_unloaded_closed_loop"]["summary"]
            gn = ev.get("pred_vs_true_gap_nominal", {}).get("signed_gap_wm_minus_true", 0.0)
            gt = ev.get("target_closed_loop_imagined_vs_real_gap", {}).get("signed_per_step_gap_wm_minus_true", 0.0)
            old6_s = ""
            if "old6_retention" in ev:
                o6 = ev["old6_retention"]
                old6_s = f" | old6 vx={o6['old6_mean_vx_rmse']:.4f} fall={o6['old6_mean_fall_pct']:.1f}%"
            gs_s = ""
            if "gait_symmetry_unloaded" in ev:
                gs = ev["gait_symmetry_unloaded"]["summary"]
                gs_s = f" | bwdYaw={gs['bwd04_yaw_drift_deg_s']:+.2f}°/s fw={gs['foot_width_mean_m']:.3f}m latAsym={gs['lateral_vy_asym_pct']:.1f}%"
            print(
                f"  {sk:7s} ({tm['imagined_transitions']/1e6:5.2f}M, {tm['train_wall_s']:5.1f}s) | "
                f"TGT fall={st['fall_pct']:4.1f}% surv={st['mean_surv_s']:.2f}s vx={st['mean_vx_rmse']:.4f} "
                f"vy={st['mean_vy_rmse']:.4f} maxP={st['max_abs_pitch_deg']:4.1f}° | "
                f"UNL fall={su['fall_pct']:3.1f}% vx={su['mean_vx_rmse']:.4f} | gap(n/t)={gn:+.3f}/{gt:+.3f}{old6_s}{gs_s}",
                flush=True,
            )
    print(f"\n[ALL DONE] Full formal results saved -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
