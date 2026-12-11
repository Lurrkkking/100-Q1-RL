#!/usr/bin/env python3
"""Step 2.5 Task 2: Full 20-Seed Gate Audit, Standing Arm-Symmetry Audit, 1x3 Video & Final 72k/24k Pool Export.

Evaluates `E_group_sym_locked.pt` alongside `D_group_10500` and `E_group_10500` under identical
Step 2 20-paired-seed Real-Style 200 Hz protocols:
  - Gate 1 (Foot Width): GPU & CPU RS <12 cm = 0.0%, GPU mean in [0.185, 0.205] m.
  - Gate 2 (Walking Yaw & Turn wz RMSE): GPU & CPU RS (20 seeds) fwd05/fwd08/bwd04 |yaw| <= 0.8 deg/s.
  - Gate 3 (Lateral Symmetry): CPU RS (20 seeds) RS lat_asym <= 3.0% AND GPU lat_asym <= 3.0%.
  - Gate 4 (cmd=0 Standing Posture Audit): Ideal & RS 6s pure cmd=(0,0,0) (stats 1-6s):
      max_foot_z, ROM, dq_rms, stand |yaw| <= 0.6 deg/s, and left-right arm static antisymmetry
      |q_L_arm - q_R_arm_mirrored| across (shoulder_pitch, shoulder_roll, shoulder_yaw, elbow).
  - Gate 5 (Long-Horizon Stability & WM0 Prediction):
      20-seed RS Old-6 60s, RS Old-3 60s, RS Unloaded long120, 1.25x Stress 60s ALL 0.0% fall;
      and same-domain WM0 H24 vxy <= 0.020 m/s on E_group_sym_locked's own 24k RS val pool.
  - Exports final paired 72k/24k pools + JVP bank under `step2p5_e_group_symfix/datasets/`.
  - Renders 10 s 1x3 side-by-side comparison video `compare_stand_walk_stand_D_vs_E_vs_Esym.mp4`
    (0-3s stand -> 3-7s fwd 0.6 -> 7-10s stand) under Real-Style 200 Hz.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy as media
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from audit_5_6_identifiability_coverage import extract_slow_fast_latents, knn_overlap_distance, load_pt_trajs, load_real_splits
from collect_e_group_realstyle_72k import build_e_group_jvp_bank, collect_split
from eval_step2_e_vs_d_audit import EVAL_SEEDS_20, _cpu_eval_worker, _summarize_cpu_model
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.algo.symmetry import mirror_q1_dof
from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.diagnostics import eval_wm_horizons
from q1_supermimic.continual.payload_eval import _quat_pitch_roll_yaw
from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, PROVENANCE_SIM_GT, STEP_CONVENTION_PRE, build_pool_from_dict
from q1_supermimic.continual.realstyle_sim import RealStyleQ1Stepper, RealStyleSimCfg, _quat_to_rotmat
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from render_step2_gait_videos import _build_schedule, build_realstyle_visual_model
from run_final_mechanism_validation import DGROUP_10500_CKPT, DG_SIM_GT_TRAIN, DG_SIM_GT_VAL, _eval_old6, _load_real_pools
from run_ppo_wm_predeploy_acceptance import load_lightweight_policy
from train_step2p5_e_group_symfix import _measure_standing_audit

EGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
STEP2_AUDIT_JSON = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/audit/task4_e_vs_d_full_audit.json")
OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2p5_e_group_symfix")
LOCKED_CKPT = OUT_ROOT / "E_group_sym_locked.pt"
DS_OUT = OUT_ROOT / "datasets"
AUDIT_OUT = OUT_ROOT / "audit"
TABLE_OUT = OUT_ROOT / "tables"
VIDEO_OUT = OUT_ROOT / "videos"


def _sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def _render_1x3_worker(args: tuple[str, str, int]) -> dict[str, Any]:
    os.environ["MUJOCO_GL"] = "egl"
    torch.set_num_threads(1)
    ckpt_str, model_label, seed = args
    segments = [
        ("STAND (0-3s)", 3.0, (0.0, 0.0, 0.0)),
        ("WALK FWD 0.6 (3-7s)", 4.0, (0.6, 0.0, 0.0)),
        ("STOP & STAND (7-10s)", 3.0, (0.0, 0.0, 0.0)),
    ]
    cmds, phase_tags = _build_schedule(segments)
    n_steps = len(cmds)

    cfg = RealStyleSimCfg(enabled=True)
    model = build_realstyle_visual_model(cfg)
    stepper = RealStyleQ1Stepper(model, cfg, seed=seed)
    stepper.reset()
    policy = load_lightweight_policy(Path(ckpt_str))

    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
    o0, e0, _, _ = stepper.get_onboard_obs(allow_stale=False)
    hist_np = np.repeat(o0[None, None, :], 4, axis=1).astype(np.float32)
    enc_np = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
    mask_np = np.zeros((1, enc_len), dtype=bool)
    mask_np[0, -1] = True
    smoother = CausalContextSmoother(
        1, policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((1, policy.slow_enc.output_dim), dtype=torch.float32)
    idx0 = torch.tensor([0], dtype=torch.long)

    lfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")

    width, height = 480, 380
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames_iso: list[np.ndarray] = []
    frames_front: list[np.ndarray] = []

    hdr_col = (24, 52, 92) if "D_group" in model_label else ((130, 52, 16) if "E_group_10500" in model_label else (22, 102, 58))
    with torch.inference_mode():
        for t in range(n_steps):
            o72, e97, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
            if t > 0:
                hist_np[0, :-1] = hist_np[0, 1:]; hist_np[0, -1] = o72
                enc_np[0, :-1] = enc_np[0, 1:]; enc_np[0, -1] = e97
                mask_np[0, :-1] = mask_np[0, 1:]; mask_np[0, -1] = True
            if t % ctx_int == 0:
                z_slow = smoother.push_and_compute(idx0, policy.slow_enc(torch.from_numpy(enc_np), torch.from_numpy(mask_np)).float())
            z_fast = policy.fast_enc(torch.from_numpy(enc_np[:, -fast_len:]), torch.from_numpy(mask_np[:, -fast_len:])).float()
            obs_d = {"history": torch.from_numpy(hist_np), "command": torch.from_numpy(cmds[t : t + 1].copy())}
            if policy.actor_uses_ctx:
                obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
            act = np.clip(policy.actor(obs_d).float()[0].numpy(), -policy.action_bound, policy.action_bound)
            stepper.step_50hz(act, action_scale=policy.action_scale, action_bound=policy.action_bound)

            if t % 2 == 0:  # 25 fps
                R_gt = _quat_to_rotmat(stepper.data.qpos[3:7])
                v_b = R_gt.T @ stepper.data.qvel[0:3]
                w_b = stepper.data.qvel[3:6]
                q_t = torch.tensor(stepper.data.qpos[7:29], dtype=torch.float32)
                arm_asym = float((q_t[14:18] - mirror_q1_dof(q_t)[14:18]).abs().mean().item())
                dp_b = R_gt.T @ (stepper.data.xpos[lfoot_id] - stepper.data.xpos[rfoot_id])
                fw_m = float(dp_b[1])

                for cam, out_list in (("iso_front_right", frames_iso), ("front_track", frames_front)):
                    renderer.update_scene(stepper.data, camera=cam)
                    rgb = renderer.render()
                    img = Image.fromarray(rgb)
                    dr = ImageDraw.Draw(img)
                    dr.rectangle([0, 0, width, 46], fill=hdr_col)
                    dr.text((8, 4), f"{model_label} | {phase_tags[t]}  t={t*0.02:4.1f}s", fill=(255, 255, 255))
                    dr.text(
                        (8, 24),
                        f"vx={v_b[0]:+.2f} wz={math.degrees(w_b[2]):+.1f}d/s FW={fw_m:.3f}m armAsym={arm_asym:.2f}r",
                        fill=(238, 244, 252),
                    )
                    out_list.append(np.asarray(img))
    renderer.close()
    return {"label": model_label, "iso": frames_iso, "front": frames_front}


def export_sym_72k_pools(device: str = "cuda:0") -> dict[str, Any]:
    DS_OUT.mkdir(parents=True, exist_ok=True)
    p_tr_gt = DS_OUT / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
    p_tr_rts = DS_OUT / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
    p_va_gt = DS_OUT / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
    p_va_rts = DS_OUT / "e_group_sym_realstyle_sim_rts_val_24k_prestep.pt"
    p_jvp = DS_OUT / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"
    p_audit = AUDIT_OUT / "task2_e_group_sym_72k_pool_audit.json"

    if all(p.exists() for p in (p_tr_gt, p_tr_rts, p_va_gt, p_va_rts, p_jvp, p_audit)):
        print(f"[Cache Hit] Final E_group_sym 72k/24k pools already exist under {DS_OUT}.", flush=True)
        return json.loads(p_audit.read_text(encoding="utf-8"))

    t_all = time.perf_counter()
    print("=== Exporting Final E_group_sym_locked Real-Style 72k/24k Pools & JVP Bank ===", flush=True)
    tr_gt, tr_rts, tr_meta, nom_snaps = collect_split(
        LOCKED_CKPT, "train", DG_SIM_GT_TRAIN, pad_steps=8, seed_base=81000, workers=6, record_nom_snaps=True
    )
    torch.save(tr_gt, p_tr_gt)
    torch.save(tr_rts, p_tr_rts)
    print(f"  [Saved Train] valid={tr_meta['contract_and_leak_audit']['valid_frames']} falls={tr_meta['total_falls']} ({tr_meta['traj_fall_rate_pct']}%)", flush=True)

    va_gt, va_rts, va_meta, _ = collect_split(
        LOCKED_CKPT, "val", DG_SIM_GT_VAL, pad_steps=8, seed_base=91000, workers=6, record_nom_snaps=False
    )
    torch.save(va_gt, p_va_gt)
    torch.save(va_rts, p_va_rts)
    print(f"  [Saved Val]   valid={va_meta['contract_and_leak_audit']['valid_frames']} falls={va_meta['total_falls']} ({va_meta['traj_fall_rate_pct']}%)", flush=True)

    assert nom_snaps is not None
    jvp_bank, jvp_diag = build_e_group_jvp_bank(LOCKED_CKPT, tr_gt, nom_snaps, n_samples=256, eps=0.01, seed=2026, device=device)
    torch.save(jvp_bank, p_jvp)

    report = {
        "policy_checkpoint": str(LOCKED_CKPT),
        "policy_sha256": _sha256_short(LOCKED_CKPT),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "files": {
            "train_sim_gt": {"path": str(p_tr_gt), "sha256": _sha256_short(p_tr_gt)},
            "train_sim_rts": {"path": str(p_tr_rts), "sha256": _sha256_short(p_tr_rts)},
            "val_sim_gt": {"path": str(p_va_gt), "sha256": _sha256_short(p_va_gt)},
            "val_sim_rts": {"path": str(p_va_rts), "sha256": _sha256_short(p_va_rts)},
            "jvp_bank_realstyle": {"path": str(p_jvp), "sha256": _sha256_short(p_jvp)},
        },
        "train": tr_meta,
        "val": va_meta,
        "jvp_bank_realstyle_diag": jvp_diag,
    }
    p_audit.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  [Pool Done in {report['wall_s']}s] JVP cos={jvp_diag} -> {p_audit}", flush=True)
    return report


def main() -> None:
    t0 = time.perf_counter()
    assert LOCKED_CKPT.exists(), f"Missing {LOCKED_CKPT}"
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    TABLE_OUT.mkdir(parents=True, exist_ok=True)
    VIDEO_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"

    step2_audit = json.loads(STEP2_AUDIT_JSON.read_text(encoding="utf-8"))

    # 1. Parallel 20-seed CPU Real-Style + 1.25x Stress + Ideal eval for E_group_sym_locked
    cpu_cache_p = AUDIT_OUT / "task2_esym_cpu20_cache.json"
    if cpu_cache_p.exists():
        esym_cpu = json.loads(cpu_cache_p.read_text(encoding="utf-8"))
        print(f"=== Loaded cached 20-seed CPU audit for E_group_sym_locked from {cpu_cache_p} ===", flush=True)
    else:
        print("=== Phase 1: Parallel 20-Seed CPU Real-Style & 1.25x Stress Audit (E_group_sym_locked) ===", flush=True)
        chunks = [list(EVAL_SEEDS_20[i : i + 3]) for i in range(0, 20, 3)]
        work = [("E_group_sym_locked", str(LOCKED_CKPT), ch) for ch in chunks]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(work)) as pool:
            raw_cpu = pool.map(_cpu_eval_worker, work)
        eps = [e for r in raw_cpu for e in r["episodes"]]
        grows = [g for r in raw_cpu for g in r["gait_rows"]]
        ieps = [e for r in raw_cpu for e in r["ideal_episodes"]]
        esym_cpu = _summarize_cpu_model(eps, grows, ieps)
        cpu_cache_p.write_text(json.dumps(esym_cpu, indent=2), encoding="utf-8")

    print(
        f"  [CPU 20-seed E_group_sym_locked] RS Old-6={esym_cpu['rs_old6_60s']['fall_pct']:.1f}% (vx={esym_cpu['rs_old6_60s']['vx_rmse_alive']:.4f}) | "
        f"RS Old-3={esym_cpu['rs_old3_60s']['fall_pct']:.1f}% | Unl120={esym_cpu['rs_unl_long120_mixed']['fall_pct']:.1f}% | "
        f"1.25x Stress={esym_cpu['rs_stress_125x_60s']['fall_pct']:.1f}% (surv={esym_cpu['rs_stress_125x_60s']['surv_s_mean']:.1f}s) | "
        f"RS lat_asym={esym_cpu['rs_symmetry']['lat_asym_pct_mean']:.2f}% | "
        f"RS yaw(05/08/bwd)={esym_cpu['rs_gait_steady30']['rs_steady30_fwd05']['abs_yaw_deg_s']:.2f}/"
        f"{esym_cpu['rs_gait_steady30']['rs_steady30_fwd08']['abs_yaw_deg_s']:.2f}/"
        f"{esym_cpu['rs_gait_steady30']['rs_steady30_bwd04']['abs_yaw_deg_s']:.2f} d/s",
        flush=True,
    )

    # 2. Gate 4 Standing Posture Special Audit (Ideal & Real-Style, 10 seeds RS / 4 seeds Ideal) for ALL 3 models
    print("=== Phase 2: cmd=(0,0,0) Standing Posture & Arm Antisymmetry Special Audit (3 models) ===", flush=True)
    standing_audit: dict[str, Any] = {}
    for mname, ckpt in (
        ("D_group_10500", DGROUP_10500_CKPT),
        ("E_group_10500", EGROUP_10500_CKPT),
        ("E_group_sym_locked", LOCKED_CKPT),
    ):
        st_rs = _measure_standing_audit(ckpt, enabled_realstyle=True, seeds=tuple(range(7000, 7010)))
        st_id = _measure_standing_audit(ckpt, enabled_realstyle=False, seeds=(7000, 7001, 7002, 7003))
        standing_audit[mname] = {"realstyle_10s": st_rs, "ideal_4s": st_id}
        print(
            f"  [Stand {mname:18s}] RS: |yaw|={st_rs['abs_yaw_deg_s']:.2f}d/s arm_asym={st_rs['arm_asym_mean_rad']:.4f}rad({st_rs['arm_asym_mean_deg']:.1f}d) "
            f"perJ={st_rs['arm_asym_per_joint_rad']} fz={st_rs['max_foot_z_m']*1000:.1f}mm dq={st_rs['dq_rms']:.3f} | "
            f"Ideal: |yaw|={st_id['abs_yaw_deg_s']:.2f}d/s arm_asym={st_id['arm_asym_mean_rad']:.4f}rad({st_id['arm_asym_mean_deg']:.1f}d)",
            flush=True,
        )

    # 3. Export final E_group_sym_locked 72k/24k pools + JVP bank
    pool_report = export_sym_72k_pools(device=device)

    # 4. GPU Gait Symmetry, GPU Old-6, WM0 Open-Loop (IdealO6, E_sym_RSO6 GT & RTS, REAL4, REAL10), Real kNN
    print("=== Phase 3: GPU Gait, GPU Old-6, WM0 Open-Loop & Real kNN Alignment (E_group_sym_locked) ===", flush=True)
    esym_gpu_gait = evaluate_gait_and_symmetry(LOCKED_CKPT, device=device)
    b_ref = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    env_cache = {p: build_shift_eval_env(b_ref.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    del b_ref
    b_sym = load_checkpoint_bundle(LOCKED_CKPT, device=device)
    esym_gpu_old6 = _eval_old6(b_sym, env_cache, device)
    for item in env_cache.values():
        item[0].close()

    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=b_sym.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)
    p_ideal_val = build_pool_from_dict(torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    p_sym_gt_val = build_pool_from_dict(torch.load(DS_OUT / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt", map_location="cpu", weights_only=False), label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device)
    p_sym_rts_val = build_pool_from_dict(torch.load(DS_OUT / "e_group_sym_realstyle_sim_rts_val_24k_prestep.pt", map_location="cpu", weights_only=False), label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device)
    _, p_real4, p_real10 = _load_real_pools(device=device)

    wm0_esym = {}
    for bn, pl in (
        ("ideal_old6_val", p_ideal_val),
        ("esym_rso6_gt_val", p_sym_gt_val),
        ("esym_rso6_rts_val", p_sym_rts_val),
        ("real_holdout4", p_real4),
        ("real_challenge10", p_real10),
    ):
        wm0_esym[bn] = eval_wm_horizons(b_sym, rep, pl, horizons=(1, 8, 24), max_windows=512, seed=2026)
    tmp_env.close()
    print(
        f"  [WM0 E_group_sym_locked] E-Sym-RSO6 GT H1/8/24={wm0_esym['esym_rso6_gt_val']['h1']['vxy']:.4f}/"
        f"{wm0_esym['esym_rso6_gt_val']['h8']['vxy']:.4f}/{wm0_esym['esym_rso6_gt_val']['h24']['vxy']:.4f} | "
        f"RTS H24={wm0_esym['esym_rso6_rts_val']['h24']['vxy']:.4f} | "
        f"REAL4 H1/8/24={wm0_esym['real_holdout4']['h1']['vxy']:.4f}/{wm0_esym['real_holdout4']['h8']['vxy']:.4f}/{wm0_esym['real_holdout4']['h24']['vxy']:.4f} | "
        f"REAL10 H24={wm0_esym['real_challenge10']['h24']['vxy']:.4f}",
        flush=True,
    )

    real_splits = load_real_splits()
    sym_rts_trajs = load_pt_trajs(DS_OUT / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt", max_b=36)
    zs_ref, zf_ref = extract_slow_fast_latents(sym_rts_trajs, LOCKED_CKPT, max_samples=3500)
    knn_esym = {}
    for qname, qtrajs in (
        ("real_train22", real_splits["train"]),
        ("real_holdout4", real_splits["holdout_4"]),
        ("real_challenge10", real_splits["challenge_10"]),
    ):
        zs_q, zf_q = extract_slow_fast_latents(qtrajs, LOCKED_CKPT, max_samples=3500)
        knn_esym[qname] = {
            "z_slow": knn_overlap_distance(zs_ref, zs_q),
            "z_fast": knn_overlap_distance(zf_ref, zf_q),
        }
        print(
            f"  [kNN E_group_sym_locked <- {qname:16s}] z_slow={knn_esym[qname]['z_slow']['nn_ratio_p50']:.2f}x | "
            f"z_fast={knn_esym[qname]['z_fast']['nn_ratio_p50']:.2f}x",
            flush=True,
        )

    # 5. Render 10s 1x3 side-by-side Stand -> Walk -> Stand comparison video (D vs E_10500 vs E_sym_locked)
    print("=== Phase 4: Rendering 10s 1x3 Stand->Walk->Stand Video (D_10500 vs E_10500 vs E_sym_locked) ===", flush=True)
    v_jobs = [
        (str(DGROUP_10500_CKPT), "D_group_10500 (Ideal DR)", 7000),
        (str(EGROUP_10500_CKPT), "E_group_10500 (Step 2)", 7000),
        (str(LOCKED_CKPT), "E_group_sym_locked (Step 2.5)", 7000),
    ]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=3) as pool:
        v_res = pool.map(_render_1x3_worker, v_jobs)

    vid_iso = VIDEO_OUT / "compare_stand_walk_stand_D_vs_E_vs_Esym.mp4"
    vid_front = VIDEO_OUT / "compare_stand_walk_stand_D_vs_E_vs_Esym_front.mp4"
    n_f = min(len(r["iso"]) for r in v_res)
    iso_frames = [np.concatenate([v_res[0]["iso"][i], v_res[1]["iso"][i], v_res[2]["iso"][i]], axis=1) for i in range(n_f)]
    front_frames = [np.concatenate([v_res[0]["front"][i], v_res[1]["front"][i], v_res[2]["front"][i]], axis=1) for i in range(n_f)]
    media.write_video(str(vid_iso), iso_frames, fps=25)
    media.write_video(str(vid_front), front_frames, fps=25)
    # Save 3 keyframe preview PNGs (t=2.5s stand, t=5.5s walk, t=9.5s stop-stand)
    for tag, fidx in (("preview_t2p5_stand.png", 62), ("preview_t5p5_walk.png", 137), ("preview_t9p5_stop_stand.png", 237)):
        Image.fromarray(iso_frames[min(fidx, n_f - 1)]).save(VIDEO_OUT / tag)
    print(f"  [Saved 1x3 Videos] {vid_iso} & {vid_front} ({n_f} frames @ 25 fps)", flush=True)

    # 6. Formal 5-Gate Verdict for E_group_sym_locked
    eg = esym_gpu_gait["summary"]
    ec = esym_cpu
    st_rs = standing_audit["E_group_sym_locked"]["realstyle_10s"]
    st_id = standing_audit["E_group_sym_locked"]["ideal_4s"]
    gates = {
        "gate1_foot_width_pass": bool(
            eg["foot_width_below_12cm_pct"] == 0.0
            and 0.185 <= eg["foot_width_mean_m"] <= 0.205
            and all(ec["rs_gait_steady30"][k]["foot_width_below_12cm_pct"] == 0.0 for k in ("rs_steady30_fwd05", "rs_steady30_fwd08", "rs_steady30_bwd04"))
        ),
        "gate2_walking_yaw_le_0p8_pass": bool(
            max(abs(eg["fwd05_yaw_drift_deg_s"]), abs(eg["fwd08_yaw_drift_deg_s"]), abs(eg["bwd04_yaw_drift_deg_s"])) <= 0.8
            and max(ec["rs_gait_steady30"][k]["abs_yaw_deg_s"] for k in ("rs_steady30_fwd05", "rs_steady30_fwd08", "rs_steady30_bwd04")) <= 0.8
        ),
        "gate3_lat_asym_le_3pct_pass": bool(
            eg["lateral_vy_asym_pct"] <= 3.0 and ec["rs_symmetry"]["lat_asym_pct_mean"] <= 3.0
        ),
        "gate4_standing_yaw_le_0p6_and_arm_sym_pass": bool(
            st_rs["abs_yaw_deg_s"] <= 0.6
            and st_id["abs_yaw_deg_s"] <= 0.6
            and st_rs["arm_asym_mean_rad"] <= 0.10
            and st_id["arm_asym_mean_rad"] <= 0.10
        ),
        "gate5_stability_0pct_and_wm0_le_0p020_pass": bool(
            ec["rs_old6_60s"]["fall_pct"] == 0.0
            and ec["rs_old3_60s"]["fall_pct"] == 0.0
            and ec["rs_unl_long120_mixed"]["fall_pct"] == 0.0
            and ec["rs_stress_125x_60s"]["fall_pct"] == 0.0
            and wm0_esym["esym_rso6_gt_val"]["h24"]["vxy"] <= 0.020
        ),
    }
    gates["all_5_gates_pass"] = bool(all(gates.values()))

    full_report = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "locked_ckpt": str(LOCKED_CKPT),
        "locked_ckpt_sha256": _sha256_short(LOCKED_CKPT),
        "cpu_realstyle_and_stress_20s": {
            "D_group_10500": step2_audit["cpu_realstyle_and_stress"]["D_group_10500"],
            "E_group_10500": step2_audit["cpu_realstyle_and_stress"]["E_group_10500"],
            "E_group_sym_locked": esym_cpu,
        },
        "gpu_gait_symmetry": {
            "D_group_10500": step2_audit["gpu_gait_symmetry"]["D_group_10500"],
            "E_group_10500": step2_audit["gpu_gait_symmetry"]["E_group_10500"],
            "E_group_sym_locked": esym_gpu_gait["summary"],
        },
        "gpu_gait_per_regime_esym": esym_gpu_gait["per_regime"],
        "gpu_old6_retention": {
            "D_group_10500": step2_audit["gpu_old6_retention"]["D_group_10500"],
            "E_group_10500": step2_audit["gpu_old6_retention"]["E_group_10500"],
            "E_group_sym_locked": esym_gpu_old6,
        },
        "standing_posture_audit": standing_audit,
        "wm0_open_loop_esym": wm0_esym,
        "real_to_sim_knn_esym": knn_esym,
        "pool_export_summary": {
            "train_valid": pool_report["train"]["contract_and_leak_audit"]["valid_frames"],
            "train_falls": pool_report["train"]["total_falls"],
            "val_valid": pool_report["val"]["contract_and_leak_audit"]["valid_frames"],
            "val_falls": pool_report["val"]["total_falls"],
            "jvp_diag": pool_report["jvp_bank_realstyle_diag"],
        },
        "videos": {
            "iso_1x3": str(vid_iso),
            "front_1x3": str(vid_front),
        },
        "step2p5_gates": gates,
    }
    out_j = AUDIT_OUT / "task2_step2p5_full_audit.json"
    out_j.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    # Export clean 3-way comparison CSV
    rows = []
    for mname in ("D_group_10500", "E_group_10500", "E_group_sym_locked"):
        c = full_report["cpu_realstyle_and_stress_20s"][mname]
        g = full_report["gpu_gait_symmetry"][mname]
        go6 = full_report["gpu_old6_retention"][mname]
        sr = standing_audit[mname]["realstyle_10s"]
        si = standing_audit[mname]["ideal_4s"]
        if mname == "D_group_10500":
            wm_own = step2_audit["wm0_open_loop"]["D_group_10500"]["d_rso6_val"]["h24"]["vxy"]
            kn_r4 = step2_audit["real_to_sim_knn_alignment"]["D_group_10500"]["own_ideal_dg_rts"]["real_holdout4"]["z_slow"]["nn_ratio_p50"]
        elif mname == "E_group_10500":
            wm_own = step2_audit["wm0_open_loop"]["E_group_10500"]["e_rso6_val"]["h24"]["vxy"]
            kn_r4 = step2_audit["real_to_sim_knn_alignment"]["E_group_10500"]["own_e_realstyle_rts"]["real_holdout4"]["z_slow"]["nn_ratio_p50"]
        else:
            wm_own = wm0_esym["esym_rso6_gt_val"]["h24"]["vxy"]
            kn_r4 = knn_esym["real_holdout4"]["z_slow"]["nn_ratio_p50"]
        rows.append({
            "model": mname,
            "gpu_fw_mean_m": g["foot_width_mean_m"],
            "gpu_fw_lt12cm_pct": g["foot_width_below_12cm_pct"],
            "gpu_lat_asym_pct": g["lateral_vy_asym_pct"],
            "gpu_turn_wz_rmse": g["turn_wz_rmse_mean"],
            "gpu_fwd05_yaw": g["fwd05_yaw_drift_deg_s"],
            "gpu_fwd08_yaw": g["fwd08_yaw_drift_deg_s"],
            "gpu_bwd04_yaw": g["bwd04_yaw_drift_deg_s"],
            "gpu_old6_wz_rmse_nom": go6["nominal"]["wz_rmse"],
            "rs_lat_asym_pct": c["rs_symmetry"]["lat_asym_pct_mean"],
            "rs_fwd05_abs_yaw": c["rs_gait_steady30"]["rs_steady30_fwd05"]["abs_yaw_deg_s"],
            "rs_fwd08_abs_yaw": c["rs_gait_steady30"]["rs_steady30_fwd08"]["abs_yaw_deg_s"],
            "rs_bwd04_abs_yaw": c["rs_gait_steady30"]["rs_steady30_bwd04"]["abs_yaw_deg_s"],
            "stand_rs_abs_yaw": sr["abs_yaw_deg_s"],
            "stand_ideal_abs_yaw": si["abs_yaw_deg_s"],
            "stand_rs_arm_asym_rad": sr["arm_asym_mean_rad"],
            "stand_ideal_arm_asym_rad": si["arm_asym_mean_rad"],
            "stand_rs_max_foot_z_mm": round(sr["max_foot_z_m"] * 1000.0, 2),
            "stand_rs_dq_rms": sr["dq_rms"],
            "rs_old6_60s_fall": c["rs_old6_60s"]["fall_pct"],
            "rs_old6_60s_vx": c["rs_old6_60s"]["vx_rmse_alive"],
            "rs_old3_60s_fall": c["rs_old3_60s"]["fall_pct"],
            "rs_unl_long120_fall": c["rs_unl_long120_mixed"]["fall_pct"],
            "stress_125x_60s_fall": c["rs_stress_125x_60s"]["fall_pct"],
            "wm0_own_rso6_h24_vxy": wm_own,
            "knn_real4_zslow_ratio": kn_r4,
        })
    csv_p = TABLE_OUT / "step2p5_3way_comparison.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n[DONE in {full_report['wall_s']}s] Saved {out_j} & {csv_p}", flush=True)
    print(f"Step 2.5 Gates:\n{json.dumps(gates, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
