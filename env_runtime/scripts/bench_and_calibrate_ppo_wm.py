#!/usr/bin/env python3
"""GPU Speed Scaling Benchmark (PPO-WM vs BPTT) & Fast Calibrated Pilot (8x Parallel Eval)."""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from run_final_mechanism_validation import DGROUP_10500_CKPT, DG_SIM_GT_TRAIN, DG_SIM_RTS_TRAIN
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import (
    BPTTCriticCfg,
    PPOWMCfg,
    train_bptt_critic,
    train_ppo_wm,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    eval_policy_realstyle_closed_loop,
)
from q1_supermimic.continual.trainer import ContinualBPTTCfg, save_continual_checkpoint, train_anchored_bptt
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

SCALE_B_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")
SCALE_B_CKPTS = SCALE_B_DIR / "experiments" / "rear_pendulum_2p5kg_scale_b" / "checkpoints"
SCALE_B_DS = SCALE_B_DIR / "datasets" / "rear_pendulum_2p5kg_scale_b"
OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b/speed_and_pilot")


def _eval_ckpt_cpu_worker(args: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    label, ckpt_path = args
    torch.set_num_threads(2)
    rs_cfg = RealStyleSimCfg()
    b = load_checkpoint_bundle(Path(ckpt_path), device="cpu")
    m_tgt = build_realstyle_mjmodel("rear_pendulum_2p5kg", cfg=rs_cfg, include_visuals=False)
    m_unl = build_realstyle_mjmodel("unloaded", cfg=rs_cfg, include_visuals=False)
    ct = eval_policy_realstyle_closed_loop(b, "rear_pendulum_2p5kg", cfg=rs_cfg, eval_steps=300, seed=9001, device="cpu", cached_model=m_tgt)
    cu = eval_policy_realstyle_closed_loop(b, "unloaded", cfg=rs_cfg, eval_steps=300, seed=9501, device="cpu", cached_model=m_unl)
    return label, {"tgt": ct["summary"], "unl": cu["summary"]}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ck_tmp = OUT_DIR / "tmp_ckpts"
    ck_tmp.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    ckpt_jvp = SCALE_B_CKPTS / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step000.pt"
    ckpt_comp = SCALE_B_CKPTS / "REALSTYLE-Joint-Comp" / "ckpt_step000.pt"
    pl_jvp = torch.load(ckpt_jvp, map_location="cpu", weights_only=False)
    pl_comp = torch.load(ckpt_comp, map_location="cpu", weights_only=False)
    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )
    sim_gt = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_rts = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    new_comp = build_pool_from_dict(
        torch.load(SCALE_B_DS / "rear_pendulum_2p5kg_scale_b_train_sim_comp.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )

    print("================ [1/2] GPU SPEED & VRAM SCALING BENCHMARK ================", flush=True)
    speed_bench: dict[str, Any] = {}

    # A. BPTT speed (B=512, B=2048 eager)
    for B in (512, 2048):
        b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        n_steps = 10
        train_anchored_bptt(
            b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
            ContinualBPTTCfg(
                bptt_steps=n_steps, bptt_batch=B, bptt_horizon=24,
                new_start_fraction=0.50, sim_rts_start_fraction=0.25,
                anchor_weight=2.0, anchor_new_fraction=0.0, anchor_sim_rts_fraction=0.50,
                enable_mirror_loss=False, use_torch_compile=False, seed=142,
            ),
            sim_rts_pool=sim_rts,
        )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        trans = n_steps * B * 24
        key = f"BPTT_H24_B{B}_eager"
        speed_bench[key] = {
            "steps": n_steps, "batch": B, "horizon": 24, "transitions": trans,
            "wall_s": round(dt, 3), "throughput_tps": round(trans / dt, 1),
            "ms_per_step": round(dt / n_steps * 1000.0, 1), "peak_vram_mb": round(vram, 1),
        }
        print(f"  {key:26s}: {trans/dt:9.0f} trans/s | {dt/n_steps*1000:6.1f} ms/step | peak VRAM={vram:6.1f} MB", flush=True)

    # B. PPO-WM speed (B=512, 2048, 4096, 8192 eager; plus B=4096 compile)
    for B, use_comp in ((512, False), (2048, False), (4096, False), (8192, False), (4096, True)):
        b_t = load_checkpoint_bundle(ckpt_jvp, device=device)
        n_iters = 10
        res_s = train_ppo_wm(
            b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
            PPOWMCfg(
                num_envs=B, horizon=24, num_iterations=n_iters, critic_warmup_iters=0,
                anchor_weight=2.0, init_std=0.08, actor_lr=5e-5, critic_lr=3e-4,
                entropy_coef=0.0, use_torch_compile=use_comp, seed=142,
            ),
            sim_rts_pool=sim_rts,
        )
        # Re-run 10 iters after compile warmup if use_comp=True so steady-state speed is clean
        if use_comp:
            res_s = train_ppo_wm(
                b_t, ref_bundle, rep, tmp_env, pl_jvp, sim_gt, new_comp,
                PPOWMCfg(
                    num_envs=B, horizon=24, num_iterations=n_iters, critic_warmup_iters=0,
                    anchor_weight=2.0, init_std=0.08, actor_lr=5e-5, critic_lr=3e-4,
                    entropy_coef=0.0, use_torch_compile=True, seed=143,
                ),
                sim_rts_pool=sim_rts,
            )
        tag = "compile" if use_comp else "eager"
        key = f"PPO_H24_B{B}_{tag}"
        speed_bench[key] = {
            "iters": n_iters, "batch": B, "horizon": 24,
            "transitions": res_s["imagined_transitions"],
            "wall_s": res_s["train_wall_s"],
            "rollout_wall_s": res_s["rollout_wall_s"],
            "update_wall_s": res_s["update_wall_s"],
            "rollout_tps": res_s["rollout_throughput_tps"],
            "throughput_tps": res_s["train_throughput_tps"],
            "ms_per_iter": round(res_s["train_wall_s"] / n_iters * 1000.0, 1),
            "peak_vram_mb": res_s["peak_vram_mb"],
        }
        print(
            f"  {key:26s}: {res_s['train_throughput_tps']:9.0f} trans/s (roll={res_s['rollout_throughput_tps']:9.0f}) | "
            f"{res_s['train_wall_s']/n_iters*1000:6.1f} ms/iter | peak VRAM={res_s['peak_vram_mb']:6.1f} MB",
            flush=True,
        )

    print("\n================ [2/2] CALIBRATED PILOT (TRAIN GPU -> 8x PARALLEL EVAL) ================", flush=True)
    eval_jobs: list[tuple[str, str]] = []
    train_meta: dict[str, Any] = {}

    # Pilot A: Calibrated PPO-WM B=4096 (init_std=0.08, warmup=8, actor_lr=5e-5, ent=0.0, anc=2.0) on JVP & Comp
    for wm_lbl, ck_p, pl in (("PPO_JVP_std08_B4096", ckpt_jvp, pl_jvp), ("PPO_Comp_std08_B4096", ckpt_comp, pl_comp)):
        b_p = load_checkpoint_bundle(ck_p, device=device)
        def _save_p(it, cb, cc, meta, _lbl=wm_lbl, _pl=pl):
            p = save_continual_checkpoint(_pl, cb, cc, ck_tmp / f"{_lbl}_it{it:03d}.pt")
            eval_jobs.append((f"{_lbl}@it{it}", str(p)))
            train_meta[f"{_lbl}@it{it}"] = meta
        res_p = train_ppo_wm(
            b_p, ref_bundle, rep, tmp_env, pl, sim_gt, new_comp,
            PPOWMCfg(
                num_envs=4096, horizon=24, num_iterations=60, critic_warmup_iters=8,
                init_std=0.08, std_min=0.03, std_max=0.25,
                actor_lr=5e-5, critic_lr=3e-4, lr_min=1e-5, lr_max=2e-4,
                desired_kl=0.008, entropy_coef=0.0, anchor_weight=2.0,
                use_torch_compile=False, seed=142,
            ),
            sim_rts_pool=sim_rts, save_iters=(5, 15, 30, 60), save_callback=_save_p,
        )
        print(
            f"  [Trained {wm_lbl}] wall={res_p['train_wall_s']:.2f}s | trans={res_p['imagined_transitions']} | "
            f"tps={res_p['train_throughput_tps']:.0f} | vram={res_p['peak_vram_mb']:.1f}MB | "
            f"warmup_v={res_p['warmup_value_losses'][0]:.3f}->{res_p['warmup_value_losses'][-1]:.4f}",
            flush=True,
        )

    # Pilot B: Fixed BPTT+Critic (H=12, H=16, H=24; fixed warmup, clean terminal V_tgt, twin mean, unclipped)
    for ah in (12, 16, 24):
        for wm_lbl, ck_p, pl in ((f"BPTTCrit_H{ah}_JVP", ckpt_jvp, pl_jvp), (f"BPTTCrit_H{ah}_Comp", ckpt_comp, pl_comp)):
            b_bc = load_checkpoint_bundle(ck_p, device=device)
            def _save_bc(st_i, cb, cc, meta, _lbl=wm_lbl, _pl=pl):
                p = save_continual_checkpoint(_pl, cb, cc, ck_tmp / f"{_lbl}_s{st_i:03d}.pt")
                eval_jobs.append((f"{_lbl}@s{st_i}", str(p)))
                train_meta[f"{_lbl}@s{st_i}"] = meta
            res_bc = train_bptt_critic(
                b_bc, ref_bundle, rep, tmp_env, pl, sim_gt, new_comp,
                BPTTCriticCfg(
                    bptt_steps=60, bptt_batch=512, actor_horizon=ah, critic_horizon=24,
                    critic_warmup_steps=8, use_twin_target_critic=True, twin_reduce="mean",
                    target_ema_tau=0.20, use_lambda_actor_return=False, use_clipped_value_loss=False,
                    seed=142,
                ),
                sim_rts_pool=sim_rts, save_steps=(10, 20, 40, 60), save_callback=_save_bc,
            )
            print(
                f"  [Trained {wm_lbl}] wall={res_bc['train_wall_s']:.2f}s | tps={res_bc['train_throughput_tps']:.0f} | "
                f"vram={res_bc['peak_vram_mb']:.1f}MB | warmup_v={res_bc['warmup_critic_losses'][0]:.4f}->{res_bc['warmup_critic_losses'][-1]:.5f}",
                flush=True,
            )

    tmp_env.close()
    torch.cuda.empty_cache()

    print(f"\n  Evaluating {len(eval_jobs)} checkpoints in parallel across 8 CPU workers...", flush=True)
    t_ev = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=8) as pool:
        eval_res_list = pool.map(_eval_ckpt_cpu_worker, eval_jobs)
    print(f"  Parallel evaluation finished in {time.perf_counter() - t_ev:.1f}s!\n", flush=True)

    eval_map = dict(eval_res_list)
    for lbl, _ in eval_jobs:
        ev = eval_map[lbl]
        st, su = ev["tgt"], ev["unl"]
        m = train_meta[lbl]
        print(
            f"  {lbl:28s} ({m['imagined_transitions']/1e6:5.2f}M, {m['train_wall_s']:5.1f}s) | "
            f"TGT fall={st['fall_pct']:4.1f}% surv={st['mean_surv_s']:.2f}s vx={st['mean_vx_rmse']:.4f} "
            f"vy={st['mean_vy_rmse']:.4f} maxP={st['max_abs_pitch_deg']:4.1f}° | "
            f"UNL fall={su['fall_pct']:3.1f}% vx={su['mean_vx_rmse']:.4f} fw={su['foot_width_mean_m']:.3f}",
            flush=True,
        )

    out_p = OUT_DIR / "speed_and_pilot_results.json"
    out_p.write_text(
        json.dumps({"speed_bench": speed_bench, "train_meta": train_meta, "evals": eval_map}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[SAVED] {out_p}", flush=True)


if __name__ == "__main__":
    main()
