#!/usr/bin/env python3
"""Step 2.5 Task 1: E_group Symmetry, Zero-Yaw & Standing Posture Lock Fine-Tuning (1,500 iter + optional 500 iter lock).

Starts from Step 2 checkpoint_it09000.pt (NEVER modifies Step 2 artifacts), runs 1,500 iters under
identical 4096-env Real-Style DR + AMP + Foot Width + 50% SIM_GT / 50% SIM_RTS with:
  - Multi-step pure Actor Mirror Loss: mirror_rollout_steps=(0, 4, 8, 12, 16, 20), mirror_loss_weight=2.0
    (strictly ZERO gradient to WM / Encoders / Critic).
  - Cosine LR annealing: actor_lr 1.2e-4 -> 1.5e-5; wm_lr 0.5x -> 0.1x (1.5e-4 -> 3.0e-5).
  - Saves symfix_it00300..01500.pt every 300 iters, scans all milestones on GPU gait symmetry +
    CPU Real-Style (lat_asym, fwd05/fwd08/bwd04/stand yaw, wz RMSE, standing arm antisymmetry).
  - If no milestone passes all symmetry/yaw/standing-arm locks, automatically runs +500 iter lock
    at actor_lr=1.0e-5, mirror_loss_weight=2.5 (saving symfix_it01750 / symfix_it02000).
  - Selects the optimal passing checkpoint and copies it to:
      `/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix/E_group_sym_locked.pt`
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner
from q1_supermimic.algo.symmetry import mirror_q1_dof
from q1_supermimic.continual.payload_eval import _quat_pitch_roll_yaw
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
    build_realstyle_mjmodel,
)
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import evaluate_policy_and_wm
from run_ppo_wm_predeploy_acceptance import _compute_sym_pairs, load_lightweight_policy, run_batched_episodes
from train_e_group_realstyle import build_e_group_cfg

E_IT09000_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it09000.pt"
)
OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix")
CKPT_DIR = OUT_ROOT / "checkpoints"
AUDIT_DIR = OUT_ROOT / "audit"
LOCKED_CKPT = OUT_ROOT / "E_group_sym_locked.pt"


def _measure_standing_audit(ckpt_path: Path, *, enabled_realstyle: bool, seeds: tuple[int, ...] = (7000, 7001, 7002, 7003)) -> dict[str, Any]:
    """Measure pure cmd=(0,0,0) standing for 6s (stats over 1-6s): foot_z, ROM, dq_rms, |yaw|, arm antisymmetry."""
    cfg = RealStyleSimCfg(enabled=enabled_realstyle)
    model = build_realstyle_mjmodel("unloaded", cfg=cfg)
    pol = load_lightweight_policy(ckpt_path)
    lf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    rows = []
    with torch.inference_mode():
        for sd in seeds:
            st = RealStyleQ1Stepper(model, cfg, seed=sd)
            st.reset()
            o0, e0, _, _ = st.get_onboard_obs(allow_stale=False)
            h = np.repeat(o0[None, None, :], 4, axis=1).astype(np.float32)
            enc_len = int(pol.slow_enc.history_length)
            fast_len = int(pol.fast_enc.history_length)
            ctx_int = max(1, int(pol.slow_enc.cfg.context_update_interval_steps))
            e = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
            mk = np.zeros((1, enc_len), dtype=bool)
            mk[0, -1] = True
            sm = CausalContextSmoother(
                1,
                pol.slow_enc.output_dim,
                enabled=pol.slow_enc.cfg.context_smoothing_enabled,
                beta=pol.slow_enc.cfg.context_smoothing_beta,
                num_anchors=pol.slow_enc.cfg.context_smoothing_num_anchors,
                device="cpu",
            )
            zs = torch.zeros((1, pol.slow_enc.output_dim))
            idx0 = torch.tensor([0], dtype=torch.long)
            qs, dqs, wzs, fz_max = [], [], [], 0.0
            for t in range(300):
                o, ef, _, _ = st.get_onboard_obs(allow_stale=(t > 0))
                if t > 0:
                    h[0, :-1] = h[0, 1:]
                    h[0, -1] = o
                    e[0, :-1] = e[0, 1:]
                    e[0, -1] = ef
                    mk[0, :-1] = mk[0, 1:]
                    mk[0, -1] = True
                if t % ctx_int == 0:
                    zs = sm.push_and_compute(idx0, pol.slow_enc(torch.from_numpy(e), torch.from_numpy(mk)).float())
                zf = pol.fast_enc(torch.from_numpy(e[:, -fast_len:]), torch.from_numpy(mk[:, -fast_len:])).float()
                obs_d = {"history": torch.from_numpy(h), "command": torch.zeros((1, 3))}
                if pol.actor_uses_ctx:
                    obs_d["context"] = torch.cat([zs, zf], dim=-1)
                act = np.clip(pol.actor(obs_d).float()[0].numpy(), -pol.action_bound, pol.action_bound)
                st.step_50hz(act, action_scale=pol.action_scale, action_bound=pol.action_bound)
                if t >= 50:
                    qs.append(st.data.qpos[7:29].copy())
                    dqs.append(st.data.qvel[6:28].copy())
                    wzs.append(math.degrees(float(st.data.qvel[5])))
                    fz_max = max(fz_max, float(st.data.xpos[lf, 2]) - 0.035, float(st.data.xpos[rf, 2]) - 0.035)
            qs_a = np.asarray(qs, dtype=np.float64)
            dqs_a = np.asarray(dqs, dtype=np.float64)
            q_mean = torch.tensor(qs_a.mean(axis=0), dtype=torch.float32)
            q_mir = mirror_q1_dof(q_mean)
            arm_diff = (q_mean[14:18] - q_mir[14:18]).abs().numpy()
            rows.append({
                "max_foot_z_m": fz_max,
                "max_leg_rom_rad": float(np.ptp(qs_a[:, :12], axis=0).max()),
                "max_arm_rom_rad": float(np.ptp(qs_a[:, 14:22], axis=0).max()),
                "dq_rms": float(np.sqrt(np.mean(dqs_a ** 2))),
                "yaw_signed_deg_s": float(np.mean(wzs)),
                "abs_yaw_deg_s": abs(float(np.mean(wzs))),
                "arm_asym_mean_rad": float(arm_diff.mean()),
                "arm_asym_max_rad": float(arm_diff.max()),
                "arm_asym_per_joint_rad": [round(float(x), 4) for x in arm_diff],
            })
    return {
        "n_seeds": len(seeds),
        "max_foot_z_m": round(float(np.mean([r["max_foot_z_m"] for r in rows])), 5),
        "max_leg_rom_rad": round(float(np.mean([r["max_leg_rom_rad"] for r in rows])), 4),
        "max_arm_rom_rad": round(float(np.mean([r["max_arm_rom_rad"] for r in rows])), 4),
        "dq_rms": round(float(np.mean([r["dq_rms"] for r in rows])), 4),
        "yaw_signed_deg_s": round(float(np.mean([r["yaw_signed_deg_s"] for r in rows])), 4),
        "abs_yaw_deg_s": round(float(np.mean([r["abs_yaw_deg_s"] for r in rows])), 4),
        "arm_asym_mean_rad": round(float(np.mean([r["arm_asym_mean_rad"] for r in rows])), 4),
        "arm_asym_mean_deg": round(math.degrees(float(np.mean([r["arm_asym_mean_rad"] for r in rows]))), 2),
        "arm_asym_max_rad": round(float(np.mean([r["arm_asym_max_rad"] for r in rows])), 4),
        "arm_asym_per_joint_rad": [
            round(float(np.mean([r["arm_asym_per_joint_rad"][j] for r in rows])), 4) for j in range(4)
        ],
    }


def _quick_cpu_rs_worker(args: tuple[str, str]) -> dict[str, Any]:
    torch.set_num_threads(1)
    tag, ckpt_str = args
    ckpt = Path(ckpt_str)
    seeds = [7000, 7001, 7002, 7003]
    cfg = RealStyleSimCfg(enabled=True)
    m = build_realstyle_mjmodel("unloaded", cfg=cfg)
    pol = load_lightweight_policy(ckpt)
    # 1. RS lat_asym on 4 seeds (unloaded omni6 lat_l / lat_r)
    eps_l, _ = run_batched_episodes(pol, m, cfg, "unloaded", "omni6", "lat_l", seeds)
    eps_r, _ = run_batched_episodes(pol, m, cfg, "unloaded", "omni6", "lat_r", seeds)
    lat_pairs = _compute_sym_pairs(eps_l + eps_r, "unloaded", "omni6", "lat_l", "lat_r")
    # 2. RS steady12 yaw on 4 seeds (fwd05 / fwd08 / bwd04)
    enc_len = int(pol.slow_enc.history_length)
    fast_len = int(pol.fast_enc.history_length)
    ctx_int = max(1, int(pol.slow_enc.cfg.context_update_interval_steps))
    rs_yaws = {}
    with torch.inference_mode():
        for rname, vx in (("fwd05", 0.5), ("fwd08", 0.8), ("bwd04", -0.4)):
            vals = []
            cmd = np.array([[vx, 0.0, 0.0]], dtype=np.float32)
            for sd in seeds:
                st = RealStyleQ1Stepper(m, cfg, seed=sd + 100)
                st.reset()
                o0, e0, _, _ = st.get_onboard_obs(allow_stale=False)
                h = np.repeat(o0[None, None, :], 4, axis=1).astype(np.float32)
                e = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
                mk = np.zeros((1, enc_len), dtype=bool)
                mk[0, -1] = True
                sm = CausalContextSmoother(
                    1, pol.slow_enc.output_dim,
                    enabled=pol.slow_enc.cfg.context_smoothing_enabled,
                    beta=pol.slow_enc.cfg.context_smoothing_beta,
                    num_anchors=pol.slow_enc.cfg.context_smoothing_num_anchors,
                    device="cpu",
                )
                zs = torch.zeros((1, pol.slow_enc.output_dim))
                idx0 = torch.tensor([0], dtype=torch.long)
                wzs = []
                for t in range(600):  # 12s steady
                    o, ef, _, _ = st.get_onboard_obs(allow_stale=(t > 0))
                    if t > 0:
                        h[0, :-1] = h[0, 1:]; h[0, -1] = o
                        e[0, :-1] = e[0, 1:]; e[0, -1] = ef
                        mk[0, :-1] = mk[0, 1:]; mk[0, -1] = True
                    if t % ctx_int == 0:
                        zs = sm.push_and_compute(idx0, pol.slow_enc(torch.from_numpy(e), torch.from_numpy(mk)).float())
                    zf = pol.fast_enc(torch.from_numpy(e[:, -fast_len:]), torch.from_numpy(mk[:, -fast_len:])).float()
                    act = np.clip(
                        pol.actor({"history": torch.from_numpy(h), "command": torch.from_numpy(cmd), "context": torch.cat([zs, zf], -1)}).float()[0].numpy(),
                        -pol.action_bound, pol.action_bound,
                    )
                    st.step_50hz(act, action_scale=pol.action_scale, action_bound=pol.action_bound)
                    if t >= 100:
                        wzs.append(math.degrees(float(st.data.qvel[5])))
                vals.append(abs(float(np.mean(wzs))))
            rs_yaws[rname] = round(float(np.mean(vals)), 3)

    # 3. Standing audit (Ideal & RealStyle)
    st_rs = _measure_standing_audit(ckpt, enabled_realstyle=True, seeds=tuple(seeds))
    st_id = _measure_standing_audit(ckpt, enabled_realstyle=False, seeds=(7000, 7001))
    return {
        "tag": tag,
        "rs_lat_asym_4s": round(float(np.mean(lat_pairs)), 3),
        "rs_abs_yaw_4s": rs_yaws,
        "stand_rs": st_rs,
        "stand_ideal": st_id,
    }


def scan_milestones(ckpt_map: list[tuple[str, Path]], device: str = "cuda:0") -> dict[str, Any]:
    print(f"=== Scanning {len(ckpt_map)} milestones (GPU Gait + Parallel 4-seed CPU RS & Standing Audit) ===", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(6, len(ckpt_map))) as pool:
        cpu_list = pool.map(_quick_cpu_rs_worker, [(tag, str(p)) for tag, p in ckpt_map])
    cpu_by_tag = {r["tag"]: r for r in cpu_list}

    out: dict[str, Any] = {}
    for tag, p in ckpt_map:
        g = evaluate_gait_and_symmetry(p, device=device)
        gs = g["summary"]
        pr = g["per_regime"]
        c = cpu_by_tag[tag]
        gpu_max_yaw = max(abs(gs["fwd05_yaw_drift_deg_s"]), abs(gs["fwd08_yaw_drift_deg_s"]), abs(gs["bwd04_yaw_drift_deg_s"]))
        rs_max_yaw = max(c["rs_abs_yaw_4s"].values())
        st_max_yaw = max(c["stand_rs"]["abs_yaw_deg_s"], c["stand_ideal"]["abs_yaw_deg_s"], abs(pr["stand"]["yaw_drift_deg_s"]))
        all_pass = bool(
            gs["foot_width_below_12cm_pct"] == 0.0
            and 0.185 <= gs["foot_width_mean_m"] <= 0.205
            and gs["lateral_vy_asym_pct"] <= 3.0
            and c["rs_lat_asym_4s"] <= 3.0
            and gpu_max_yaw <= 0.8
            and rs_max_yaw <= 0.8
            and c["stand_rs"]["abs_yaw_deg_s"] <= 0.6
            and c["stand_ideal"]["abs_yaw_deg_s"] <= 0.6
            and c["stand_rs"]["arm_asym_mean_rad"] <= 0.08
        )
        # Composite score (lower is better; prioritize passing all gates + low asymmetry/yaw/wz)
        score = (
            max(gs["lateral_vy_asym_pct"], 0.0)
            + 1.5 * max(c["rs_lat_asym_4s"], 0.0)
            + 4.0 * gpu_max_yaw
            + 5.0 * rs_max_yaw
            + 5.0 * st_max_yaw
            + 20.0 * c["stand_rs"]["arm_asym_mean_rad"]
            + 10.0 * gs["turn_wz_rmse_mean"]
        )
        rec = {
            "ckpt_path": str(p),
            "gpu_fw_mean_m": gs["foot_width_mean_m"],
            "gpu_fw_lt12cm_pct": gs["foot_width_below_12cm_pct"],
            "gpu_lat_asym_pct": gs["lateral_vy_asym_pct"],
            "gpu_turn_wz_rmse": gs["turn_wz_rmse_mean"],
            "gpu_yaw_05_08_bwd_st": [
                gs["fwd05_yaw_drift_deg_s"],
                gs["fwd08_yaw_drift_deg_s"],
                gs["bwd04_yaw_drift_deg_s"],
                pr["stand"]["yaw_drift_deg_s"],
            ],
            "rs_lat_asym_4s": c["rs_lat_asym_4s"],
            "rs_abs_yaw_4s": c["rs_abs_yaw_4s"],
            "stand_rs_abs_yaw": c["stand_rs"]["abs_yaw_deg_s"],
            "stand_ideal_abs_yaw": c["stand_ideal"]["abs_yaw_deg_s"],
            "stand_rs_arm_asym_rad": c["stand_rs"]["arm_asym_mean_rad"],
            "stand_rs_arm_asym_deg": c["stand_rs"]["arm_asym_mean_deg"],
            "stand_rs_arm_per_joint": c["stand_rs"]["arm_asym_per_joint_rad"],
            "stand_ideal_arm_asym_rad": c["stand_ideal"]["arm_asym_mean_rad"],
            "quick_all_pass": all_pass,
            "composite_score": round(float(score), 3),
        }
        out[tag] = rec
        print(
            f"  [{tag:14s}] fw={rec['gpu_fw_mean_m']:.4f} | GPU/RS lat={rec['gpu_lat_asym_pct']:5.2f}%/{rec['rs_lat_asym_4s']:5.2f}% | "
            f"GPU yaw={rec['gpu_yaw_05_08_bwd_st']} | RS yaw={rec['rs_abs_yaw_4s']} | "
            f"stand |yaw|(RS/Id)={rec['stand_rs_abs_yaw']:.2f}/{rec['stand_ideal_abs_yaw']:.2f} | "
            f"arm_asym(RS)={rec['stand_rs_arm_asym_rad']:.4f}rad({rec['stand_rs_arm_asym_deg']:.1f}d) | "
            f"turn_wz={rec['gpu_turn_wz_rmse']:.4f} | PASS={all_pass} score={rec['composite_score']}",
            flush=True,
        )
    return out


def run_finetune_phase(
    *,
    run_name: str,
    init_ckpt: Path,
    max_iters: int,
    save_interval: int,
    actor_lr_start: float,
    actor_lr_end: float,
    wm_lr_scale: float,
    wm_lr_end_scale: float,
    mirror_weight: float,
    iter_offset: int = 0,
    seed: int = 2501,
    device: str = "cuda:0",
) -> list[tuple[str, Path]]:
    cfg = build_e_group_cfg(
        run_name=run_name,
        output_root=str(OUT_ROOT),
        max_iterations=max_iters,
        num_envs=4096,
        device=device,
        seed=seed,
    )
    cfg.finetune_reset_counters = True
    cfg.wm_pretrain_iters = 0
    cfg.expl_noise_start = 0.02
    cfg.expl_noise_end = 0.02
    cfg.expl_noise_decay_iters = 1
    cfg.log_interval = 100
    cfg.save_interval = save_interval
    cfg.eval_interval = max_iters  # run quick eval at phase end

    cfg.wm.wm_lr_scale = wm_lr_scale
    cfg.wm.wm_lr_end_scale = wm_lr_end_scale
    cfg.policy.lr = actor_lr_start
    cfg.policy.actor_lr_end = actor_lr_end
    cfg.policy.enable_mirror_loss = True
    cfg.policy.mirror_loss_weight = mirror_weight
    cfg.policy.mirror_rollout_steps = (0, 4, 8, 12, 16, 20)

    print(
        f"\n=== Launching Step 2.5 Phase [{run_name}] ({max_iters} iters from {init_ckpt.name}) ===\n"
        f"    actor_lr: {actor_lr_start:.2e} -> {actor_lr_end:.2e} | "
        f"wm_lr_scale: {wm_lr_scale:.2f}x -> {wm_lr_end_scale:.2f}x | "
        f"mirror: w={mirror_weight} steps={cfg.policy.mirror_rollout_steps}",
        flush=True,
    )
    runner = Q1SuperMimicRunner(cfg)
    runner.load_checkpoint(init_ckpt)
    assert runner.iteration == 0

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    saved_tags: list[tuple[str, Path]] = []

    def _eval_cb(r: Q1SuperMimicRunner, it: int) -> None:
        ev = evaluate_policy_and_wm(
            actor=r.actor,
            dynamics=r.dynamics,
            context_provider=r.context_provider,
            env_cfg=r.cfg.env,
            history_length=r.cfg.history_length,
            history_encoder=r.history_encoder,
            fast_encoder=r.fast_encoder,
            latent_dynamics=r.latent_dynamics,
            amp_module=r.amp_module,
            device=r.device,
            envs_per_regime=4,
            eval_steps=300,
            render_video_path=None,
        )
        ov = ev["overall"]
        wm = ev["wm_open_loop_audit"]
        print(
            f"  [Phase End Eval it={it + iter_offset}] fall={ov['fall_rate']:.2f} "
            f"vx={ov['vx_rmse']:.4f} vy={ov['vy_rmse']:.4f} wz={ov['wz_rmse']:.4f} "
            f"WM_h1/8/24={wm['open_loop_h1']['lin_vel_rmse_mps']:.4f}/"
            f"{wm['open_loop_h8']['lin_vel_rmse_mps']:.4f}/{wm['open_loop_h24']['lin_vel_rmse_mps']:.4f}",
            flush=True,
        )
        (r.run_dir / "eval_history.jsonl").open("a", encoding="utf-8").write(json.dumps({**ev, "iter": it + iter_offset}) + "\n")

    runner.run(eval_callback=_eval_cb)
    runner.env.close()

    # Copy every saved milestone checkpoint to clean symfix_itXXXXX.pt names under OUT_ROOT/checkpoints
    for it in range(save_interval, max_iters + 1, save_interval):
        src = runner.ckpt_dir / f"checkpoint_it{it:05d}.pt"
        if src.exists():
            tag = f"symfix_it{it + iter_offset:05d}"
            dst = CKPT_DIR / f"{tag}.pt"
            shutil.copy2(src, dst)
            saved_tags.append((tag, dst))
    torch.cuda.empty_cache()
    return saved_tags


def main() -> None:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Phase 1: 1,500 iter from E_group checkpoint_it09000.pt
    phase1_ckpts = [
        (f"symfix_it{it:05d}", CKPT_DIR / f"symfix_it{it:05d}.pt")
        for it in (300, 600, 900, 1200, 1500)
    ]
    if not all(p.exists() for _, p in phase1_ckpts):
        phase1_ckpts = run_finetune_phase(
            run_name="phase1_symfix_1500",
            init_ckpt=E_IT09000_CKPT,
            max_iters=1500,
            save_interval=300,
            actor_lr_start=1.2e-4,
            actor_lr_end=1.5e-5,
            wm_lr_scale=0.5,
            wm_lr_end_scale=0.1,
            mirror_weight=2.0,
            iter_offset=0,
            seed=2501,
        )
    else:
        print("[Cache Hit] Phase 1 checkpoints symfix_it00300..01500 already exist.", flush=True)

    scan1 = scan_milestones(phase1_ckpts)
    all_scans = dict(scan1)

    passing = [t for t, r in scan1.items() if r["quick_all_pass"]]
    ran_phase2 = False
    if not passing:
        print("\n=== No Phase-1 checkpoint passed ALL quick gates -> Auto-extending +500 iter lock (actor_lr=1.0e-5, w_mirror=2.5) ===", flush=True)
        ran_phase2 = True
        # Continue from symfix_it01500.pt (or best late checkpoint >= it00900)
        best_start_tag = min(("symfix_it00900", "symfix_it01200", "symfix_it01500"), key=lambda t: scan1[t]["composite_score"])
        start_p = Path(scan1[best_start_tag]["ckpt_path"])
        print(f"  Starting +500 iter lock from {best_start_tag} ({start_p})", flush=True)
        phase2_ckpts = run_finetune_phase(
            run_name="phase2_lock_500",
            init_ckpt=start_p,
            max_iters=500,
            save_interval=250,
            actor_lr_start=1.0e-5,
            actor_lr_end=5.0e-6,
            wm_lr_scale=0.1,
            wm_lr_end_scale=0.05,
            mirror_weight=2.5,
            iter_offset=1500,
            seed=2502,
        )
        scan2 = scan_milestones(phase2_ckpts)
        all_scans.update(scan2)
        passing = [t for t, r in all_scans.items() if r["quick_all_pass"]]

    if passing:
        best_tag = min(passing, key=lambda t: all_scans[t]["composite_score"])
    else:
        best_tag = min(all_scans.keys(), key=lambda t: all_scans[t]["composite_score"])

    best_src = Path(all_scans[best_tag]["ckpt_path"])
    shutil.copy2(best_src, LOCKED_CKPT)
    summary = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "init_checkpoint": str(E_IT09000_CKPT),
        "ran_phase2_extension": ran_phase2,
        "selected_tag": best_tag,
        "selected_quick_all_pass": all_scans[best_tag]["quick_all_pass"],
        "locked_checkpoint": str(LOCKED_CKPT),
        "milestones": all_scans,
    }
    out_json = AUDIT_DIR / "task1_milestone_selection_scan.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE in {summary['wall_s']}s] Selected {best_tag} (PASS={summary['selected_quick_all_pass']}) -> {LOCKED_CKPT}", flush=True)
    print(f"Saved milestone scan to {out_json}", flush=True)


if __name__ == "__main__":
    main()
