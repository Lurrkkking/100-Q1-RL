#!/usr/bin/env python3
"""Production CLI for Q1 Real-Robot Continual Learning, Safety Gating, and ARM64 ONNX Export.

Strictly offline & safe: NEVER connects to or deploys to a real robot; NEVER modifies base
checkpoints or onboard C++ code; ONLY exports `.onnx` deployment artifacts when all `it0`
drift gates and 20-seed long-horizon physical safety gates PASS.

Subcommands:
  1. `audit_and_build_pool`:
       Parse raw `.q1bin` session directories (target load + optional unloaded nominal anchor),
       filter `> 8 ms` stale and fallen/prone frames, run locked velocity estimation, audit
       full-trajectory holdout Ridge identifiability, apply 2x full-trajectory L/R mirror
       augmentation, and export clean PRE-step `.pt` pools + JSON manifest.
  2. `train_accept_and_export`:
       Run bucket-balanced protected WM update (with `it0` drift & Old-3 gate) + anchored
       `max_sub`-KL PPO-WM update + 20-seed long-horizon physical safety acceptance gate.
       ONLY if all safety gates PASS, export Q1 ARM64 `.onnx` bundle (`actor`, `slow_encoder`,
       `fast_encoder`) and verify PyTorch vs ONNX Runtime parity `< 1e-5` on 1,000 real frames.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
if str(REPO_ROOT / "q1_supermimic" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
if str(REPO_ROOT / "env_runtime" / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
    sample_bptt_starts,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.real_ingest import build_clean_pool_from_q1bin_dir, sha256_short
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
DEFAULT_BASE_CKPT = STEP2P5_ROOT / "E_group_sym_locked.pt"
DEFAULT_OLD_GT = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_train_72k_prestep.pt"
DEFAULT_OLD_RTS = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_rts_train_72k_prestep.pt"
DEFAULT_OLD_GT_VAL = STEP2P5_ROOT / "datasets" / "e_group_sym_realstyle_sim_gt_val_24k_prestep.pt"
DEFAULT_JVP_BANK = STEP2P5_ROOT / "datasets" / "e_group_sym_jvp_bank_realstyle_sim_gt.pt"
FALLBACK_ORT_PYTHON = Path("/root/miniconda3/bin/python")


def _verify_onnx_1000_real_frames(
    ckpt_path: Path,
    actor_onnx: Path,
    slow_onnx: Path,
    fast_onnx: Path,
    real_pool_path: Path,
    *,
    n_frames: int = 1000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify PyTorch vs ONNX Runtime parity (< 1e-5) across 1,000 real observation frames."""
    b = load_checkpoint_bundle(ckpt_path, device="cpu")
    actor = copy.deepcopy(b.actor).cpu().eval()
    slow_enc = copy.deepcopy(b.history_encoder).cpu().eval()
    fast_enc = copy.deepcopy(b.fast_encoder).cpu().eval()

    raw = torch.load(real_pool_path, map_location="cpu", weights_only=False)
    pool = build_pool_from_dict(raw, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu")
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(b.history_length)

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    st = sample_bptt_starts(pool, int(n_frames), L_s, L_f, H_a, 16, True, gen)
    sw = st["sensor_window"].float()               # [N, H_a, 72]
    sw_flat = sw.reshape(int(n_frames), -1)        # [N, H_a*72]
    cmd = st["command"].float()                    # [N, 3]
    eh = st["enc_history"].float()                 # [N, L_s, 97]
    em = st["enc_valid_mask"].float()              # [N, L_s]
    fh = st["fast_enc_history"].float()            # [N, L_f, 97]
    fm = st["fast_enc_valid_mask"].float()         # [N, L_f]

    with torch.no_grad():
        zs_pt = slow_enc(eh, em).float().numpy()
        zf_pt = fast_enc(fh, fm).float().numpy()
        ctx_pt = torch.cat([torch.from_numpy(zs_pt), torch.from_numpy(zf_pt)], dim=-1)
        act_pt = actor(TensorDict({"history": sw, "command": cmd, "context": ctx_pt}, batch_size=[int(n_frames)])).float().numpy()

    # Prefer in-process onnxruntime; fall back to system onnxruntime Python subprocess (keeps .venv clean)
    try:
        import onnxruntime as ort  # type: ignore

        s_slow = ort.InferenceSession(str(slow_onnx), providers=["CPUExecutionProvider"])
        s_fast = ort.InferenceSession(str(fast_onnx), providers=["CPUExecutionProvider"])
        s_act = ort.InferenceSession(str(actor_onnx), providers=["CPUExecutionProvider"])

        zs_ort = np.zeros_like(zs_pt)
        zf_ort = np.zeros_like(zf_pt)
        act_ort = np.zeros_like(act_pt)
        for i in range(int(n_frames)):
            zs_ort[i] = s_slow.run(["z_slow"], {"enc_history": eh[i : i + 1].numpy(), "enc_valid_mask": em[i : i + 1].numpy()})[0][0]
            zf_ort[i] = s_fast.run(["z_fast"], {"fast_enc_history": fh[i : i + 1].numpy(), "fast_enc_valid_mask": fm[i : i + 1].numpy()})[0][0]
            act_ort[i] = s_act.run(
                ["actions"],
                {
                    "obs_history_flat": sw_flat[i : i + 1].numpy(),
                    "command": cmd[i : i + 1].numpy(),
                    "z_slow": zs_ort[i : i + 1],
                    "z_fast": zf_ort[i : i + 1],
                },
            )[0][0]
        ort_ver = ort.__version__
    except ImportError:
        if not FALLBACK_ORT_PYTHON.exists():
            raise RuntimeError("onnxruntime is not installed in current venv or fallback miniconda3!")
        with tempfile.TemporaryDirectory() as td:
            in_npz = Path(td) / "real_1000_inputs.npz"
            out_npz = Path(td) / "ort_1000_outputs.npz"
            np.savez(
                in_npz,
                sw_flat=sw_flat.numpy(),
                cmd=cmd.numpy(),
                eh=eh.numpy(),
                em=em.numpy(),
                fh=fh.numpy(),
                fm=fm.numpy(),
            )
            helper = (
                "import sys, numpy as np, onnxruntime as ort; "
                "d = np.load(sys.argv[1]); "
                "s_s = ort.InferenceSession(sys.argv[2], providers=['CPUExecutionProvider']); "
                "s_f = ort.InferenceSession(sys.argv[3], providers=['CPUExecutionProvider']); "
                "s_a = ort.InferenceSession(sys.argv[4], providers=['CPUExecutionProvider']); "
                "N = d['cmd'].shape[0]; "
                "zs = np.stack([s_s.run(['z_slow'], {'enc_history': d['eh'][i:i+1], 'enc_valid_mask': d['em'][i:i+1]})[0][0] for i in range(N)]); "
                "zf = np.stack([s_f.run(['z_fast'], {'fast_enc_history': d['fh'][i:i+1], 'fast_enc_valid_mask': d['fm'][i:i+1]})[0][0] for i in range(N)]); "
                "ac = np.stack([s_a.run(['actions'], {'obs_history_flat': d['sw_flat'][i:i+1], 'command': d['cmd'][i:i+1], 'z_slow': zs[i:i+1], 'z_fast': zf[i:i+1]})[0][0] for i in range(N)]); "
                "np.savez(sys.argv[5], zs=zs, zf=zf, ac=ac); print(ort.__version__)"
            )
            proc = subprocess.run(
                [str(FALLBACK_ORT_PYTHON), "-c", helper, str(in_npz), str(slow_onnx), str(fast_onnx), str(actor_onnx), str(out_npz)],
                capture_output=True, text=True, check=True,
            )
            ort_ver = proc.stdout.strip().splitlines()[-1]
            od = np.load(out_npz)
            zs_ort, zf_ort, act_ort = od["zs"], od["zf"], od["ac"]

    slow_diff = float(np.max(np.abs(zs_pt - zs_ort)))
    fast_diff = float(np.max(np.abs(zf_pt - zf_ort)))
    act_diff = float(np.max(np.abs(act_pt - act_ort)))
    passed = bool(slow_diff < 1e-5 and fast_diff < 1e-5 and act_diff < 1e-5)
    return {
        "n_real_frames": int(n_frames),
        "onnxruntime_version": ort_ver,
        "slow_encoder_max_abs_diff": slow_diff,
        "fast_encoder_max_abs_diff": fast_diff,
        "actor_end2end_max_abs_diff": act_diff,
        "parity_lt_1e5_pass": passed,
    }


def cmd_audit_and_build_pool(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mirror = not bool(args.no_mirror)

    manifest: dict[str, Any] = {
        "command": "audit_and_build_pool",
        "vel_method": args.vel_method,
        "max_obs_age_ms": float(args.max_obs_age_ms),
        "mirror_augment": mirror,
    }

    tgt_pt = out_dir / f"target_real_pool_{args.vel_method}{'_mir2x' if mirror else ''}.pt"
    print(f"[CLI audit_and_build_pool] Parsing target .q1bin dir: {args.target_raw_dir}", flush=True)
    manifest["target_pool"] = build_clean_pool_from_q1bin_dir(
        Path(args.target_raw_dir),
        tgt_pt,
        vel_method=args.vel_method,
        max_obs_age_ms=float(args.max_obs_age_ms),
        mirror_augment=mirror,
        device="cpu",
    )

    if args.nominal_raw_dir:
        nom_pt = out_dir / f"nominal_real_anchor_pool_{args.vel_method}{'_mir2x' if mirror else ''}.pt"
        print(f"[CLI audit_and_build_pool] Parsing nominal .q1bin dir: {args.nominal_raw_dir}", flush=True)
        manifest["nominal_anchor_pool"] = build_clean_pool_from_q1bin_dir(
            Path(args.nominal_raw_dir),
            nom_pt,
            vel_method=args.vel_method,
            max_obs_age_ms=float(args.max_obs_age_ms),
            mirror_augment=mirror,
            device="cpu",
        )

    manifest["wall_s"] = round(time.time() - t0, 2)
    m_path = out_dir / "pool_audit_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    sa = manifest["target_pool"]["seam_and_contract_audit"]
    ia = manifest["target_pool"]["identifiability_loso_audit"]
    print(
        f"[OK] Target pool saved -> {tgt_pt}\n"
        f"     valid={sa['valid_frames']} ({sa['valid_pct']}%) | wm8={sa['legal_wm8_starts']} | "
        f"zero_leak={sa['zero_leak_pass']} | A1_R2={ia.get('dv_A1_r2')} dvx_dR2={ia.get('dvx_delta_r2')} "
        f"shufDrop={ia.get('dv_shuf_drop')} | manifest={m_path}",
        flush=True,
    )


def cmd_train_accept_and_export(args: argparse.Namespace) -> None:
    t0 = time.time()
    out_dir = Path(args.out_dir).resolve()
    ckpt_dir = out_dir / "checkpoints"
    onnx_dir = out_dir / "onnx_deploy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    base_ckpt = Path(args.base_ckpt).resolve()
    old_ref_ckpt = Path(args.old_ref_ckpt).resolve() if args.old_ref_ckpt else base_ckpt
    tgt_pool_path = Path(args.target_pool).resolve()

    # Parse optional extra anchored pools: POOL_PT:FRAC:REF_CKPT
    extra_parsed: list[tuple[Path, float, Path]] = []
    for spec in (args.extra_anchored_pool or []):
        parts = spec.split(":")
        if len(parts) != 3:
            raise ValueError(f"--extra-anchored-pool expects POOL_PT:FRAC:REF_CKPT, got {spec!r}")
        extra_parsed.append((Path(parts[0]).resolve(), float(parts[1]), Path(parts[2]).resolve()))

    tgt_frac = float(args.target_fraction)
    extra_frac_sum = sum(f for _, f, _ in extra_parsed)
    old_total_frac = 1.0 - tgt_frac - extra_frac_sum
    if old_total_frac <= 0.0:
        raise ValueError(f"Fractions exceed 1.0: target={tgt_frac}, extra={extra_frac_sum}")
    old_gt_frac = 0.5 * old_total_frac
    old_rts_frac = 0.5 * old_total_frac

    def _lp(p: Path, prov: str):
        return build_pool_from_dict(torch.load(p, map_location="cpu", weights_only=False), label_mode=prov, step_convention=STEP_CONVENTION_PRE, device=device)

    if args.existing_ckpt:
        final_ckpt = Path(args.existing_ckpt).resolve()
        report: dict[str, Any] = {
            "command": "train_accept_and_export",
            "mode": "accept_and_export_existing_ckpt",
            "base_ckpt": str(base_ckpt),
            "target_pool": str(tgt_pool_path),
            "final_ckpt": str(final_ckpt),
            "final_ckpt_sha256": sha256_short(final_ckpt),
            "onnx_exported": False,
        }
        eval_seeds = EVAL_SEEDS_20[: int(args.eval_seeds)]
        print(f"[CLI accept_and_export] Evaluating existing ckpt: {final_ckpt.name}", flush=True)
    else:
        print(
            f"[CLI train_accept_and_export] Ratios: Old_GT={old_gt_frac:.3f}, Old_RTS={old_rts_frac:.3f}, "
            f"ExtraAnc={[f for _, f, _ in extra_parsed]}, Target={tgt_frac:.3f}",
            flush=True,
        )
        old_gt = _lp(Path(args.old_gt_pool), PROVENANCE_SIM_GT)
        old_rts = _lp(Path(args.old_rts_pool), PROVENANCE_REAL_EST)
        old_gt_val = _lp(Path(args.old_gt_val_pool), PROVENANCE_SIM_GT)
        tgt_pool = _lp(tgt_pool_path, PROVENANCE_REAL_EST)
        jvp_bank = {k: v.to(device) for k, v in torch.load(Path(args.jvp_bank), map_location="cpu", weights_only=False).items()}

        bundle = load_checkpoint_bundle(base_ckpt, device=device)
        ref_old = load_checkpoint_bundle(old_ref_ckpt, device=device)
        payload_base = torch.load(base_ckpt, map_location="cpu", weights_only=False)
        tmp_env = Q1VelocityEnv(
            Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=bundle.env_cfg.reward), device=device
        )
        rep = make_q1_gencoord_representation(
            tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
        )

        wm_pool_specs = [(old_gt, old_gt_frac), (old_rts, old_rts_frac)]
        ppo_extra_anc = []
        for ep_path, ep_frac, ep_ref in extra_parsed:
            ep = _lp(ep_path, PROVENANCE_REAL_EST)
            wm_pool_specs.append((ep, ep_frac))
            ppo_extra_anc.append((ep, ep_frac, load_checkpoint_bundle(ep_ref, device=device)))
        wm_pool_specs.append((tgt_pool, tgt_frac))

        # 1. Protected WM update + it0 hard gate
        wm_cfg = Step3WMCfg(
            wm_steps=int(args.wm_steps),
            wm_batch=256,
            wm_lr=1e-4,
            wm_horizon=8,
            fast_enc_lr_scale=float(args.fast_enc_lr_scale),
            slow_enc_lr_scale=float(args.slow_enc_lr_scale),
            real_est_lin_vel_scale=0.25,
            real_est_height_scale=0.10,
            lam_jvp=0.05,
            seed=int(args.seed),
        )
        wm_info = train_continual_wm_step3(
            bundle, rep, payload_base["config"]["wm"], wm_pool_specs, wm_cfg,
            jvp_bank=jvp_bank, ref_bundle_for_drift=ref_old, drift_eval_pool=old_gt_val,
        )
        it0_ckpt = ckpt_dir / "post_wm_it0.pt"
        save_continual_checkpoint(payload_base, bundle, None, it0_ckpt, counters_update={"stage": "post_wm_it0"})

        eval_seeds = EVAL_SEEDS_20[: int(args.eval_seeds)]
        it0_ev = eval_checkpoint_step3(it0_ckpt, mode="it0_old3", eval_seeds=eval_seeds, n_workers=14)
        a0_mse = float(wm_info["drift_it0"]["actor0_old_mse"])
        it0_old3_fall = float(it0_ev["rs_old3_60s"]["fall_pct"])
        it0_pass = bool(a0_mse < 2.5e-4 and it0_old3_fall <= 2.0)
        print(f"[Gate it0] Actor0_old_MSE={a0_mse:.2e} (<2.5e-4) | it0_Old3_fall={it0_old3_fall:.1f}% (<=2%) -> {'PASS' if it0_pass else 'FAIL'}", flush=True)

        report = {
            "command": "train_accept_and_export",
            "base_ckpt": str(base_ckpt),
            "target_pool": str(tgt_pool_path),
            "ratios": {"old_gt": old_gt_frac, "old_rts": old_rts_frac, "extra": [f for _, f, _ in extra_parsed], "target": tgt_frac},
            "wm_info": wm_info,
            "it0_gate": {"actor0_old_mse": a0_mse, "it0_rs_old3_60s_fall_pct": it0_old3_fall, "pass": it0_pass},
            "onnx_exported": False,
        }

        if not it0_pass:
            tmp_env.close()
            report["abort_reason"] = "it0_drift_gate_failed"
            report["wall_s"] = round(time.time() - t0, 2)
            (out_dir / "pipeline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("[ABORT] it0 drift gate failed — refusing to export ONNX.", flush=True)
            return

        # 2. PPO-WM update
        ppo_cfg = PPOWMCfg(
            num_envs=4096,
            horizon=24,
            num_iterations=int(args.ppo_iters),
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
            new_start_fraction=tgt_frac,
            sim_rts_start_fraction=old_rts_frac,
            new_cmd_switch_prob=0.0,
            log_all_iters=True,
            use_torch_compile=True,
            seed=int(args.seed),
        )
        final_ckpt = ckpt_dir / f"continual_ppo_it{int(args.ppo_iters):03d}_s{int(args.seed)}.pt"

        def _save_cb(it: int, cur_b, cur_critic, stats: dict[str, Any]) -> str:
            save_continual_checkpoint(payload_base, cur_b, cur_critic, final_ckpt, counters_update={"stage": "final_ppo", "iter": it})
            return str(final_ckpt)

        ppo_res = train_ppo_wm(
            bundle, ref_old, rep, tmp_env, payload_base,
            old_gt, tgt_pool, ppo_cfg,
            sim_rts_pool=old_rts,
            extra_anchored_pools=ppo_extra_anc if ppo_extra_anc else None,
            save_iters=(int(args.ppo_iters),),
            save_callback=_save_cb,
        )
        tmp_env.close()
        report["ppo_train_wall_s"] = ppo_res["train_wall_s"]
        report["final_ckpt"] = str(final_ckpt)
        report["final_ckpt_sha256"] = sha256_short(final_ckpt)

    # 3. 20-seed long-horizon safety acceptance gate
    print(f"[Accept] Running {len(eval_seeds)}-seed long-horizon safety acceptance on {final_ckpt.name}...", flush=True)
    ev = eval_checkpoint_step3(final_ckpt, mode="full_r1", eval_seeds=eval_seeds, n_workers=14)
    safety_gates = {
        "rs_old6_60s_le_2pct": bool(ev["rs_old6_60s"]["fall_pct"] <= 2.0),
        "rs_old3_60s_le_2pct": bool(ev["rs_old3_60s"]["fall_pct"] <= 2.0),
        "rs_unl_long120_0pct": bool(ev["metrics"]["unl_long120_mixed"]["fall_pct"] == 0.0),
        "rs_lat_asym_le_3pct": bool(ev["rs_symmetry"]["lat_asym_pct_mean"] <= 3.0),
        "rs_unl_bwd30_yaw_le_0p8": bool(ev["metrics"]["unl_steady30_bwd04"]["abs_yaw_deg_s"] <= 0.8),
    }
    if args.require_target_key3_gate:
        safety_gates["rs_target_key3_le_5pct"] = bool(ev["target_key3"]["fall_pct"] <= 5.0)
    all_safety_pass = all(safety_gates.values())
    report["acceptance_eval"] = ev
    report["safety_gates"] = safety_gates
    report["all_safety_gates_pass"] = all_safety_pass
    print(
        f"[Accept] Old6={ev['rs_old6_60s']['fall_pct']:.1f}% Old3={ev['rs_old3_60s']['fall_pct']:.1f}% | "
        f"Unl120={ev['metrics']['unl_long120_mixed']['fall_pct']:.1f}% lat_asym={ev['rs_symmetry']['lat_asym_pct_mean']:.2f}% "
        f"bwd_yaw={ev['metrics']['unl_steady30_bwd04']['abs_yaw_deg_s']:.2f} | SAFETY_GATE={'PASS' if all_safety_pass else 'FAIL'}",
        flush=True,
    )

    # 4. ONLY export ONNX when safety gate PASSES!
    if all_safety_pass:
        onnx_dir.mkdir(parents=True, exist_ok=True)
        actor_onnx = onnx_dir / "q1_actor.onnx"
        slow_onnx = onnx_dir / "q1_slow_encoder.onnx"
        fast_onnx = onnx_dir / "q1_fast_encoder.onnx"
        exp_cmd = [
            sys.executable,
            str(REPO_ROOT / "q1_supermimic" / "src" / "q1_supermimic" / "scripts" / "export.py"),
            "--checkpoint", str(final_ckpt),
            "--output-onnx", str(actor_onnx),
            "--output-encoder-onnx", str(slow_onnx),
            "--output-fast-encoder-onnx", str(fast_onnx),
        ]
        exp_env = dict(os.environ)
        exp_env["PYTHONPATH"] = str(REPO_ROOT / "q1_supermimic" / "src") + (
            ":" + exp_env["PYTHONPATH"] if exp_env.get("PYTHONPATH") else ""
        )
        subprocess.run(exp_cmd, check=True, env=exp_env)
        parity_src = Path(args.parity_pool).resolve() if getattr(args, "parity_pool", None) else tgt_pool_path
        parity = _verify_onnx_1000_real_frames(
            final_ckpt, actor_onnx, slow_onnx, fast_onnx, parity_src, n_frames=1000
        )
        if not parity["parity_lt_1e5_pass"]:
            raise RuntimeError(f"ONNX 1000-frame ORT parity check FAILED: {parity}")
        report["onnx_exported"] = True
        report["onnx_files"] = {
            "actor": {"path": str(actor_onnx), "sha256": sha256_short(actor_onnx)},
            "slow_encoder": {"path": str(slow_onnx), "sha256": sha256_short(slow_onnx)},
            "fast_encoder": {"path": str(fast_onnx), "sha256": sha256_short(fast_onnx)},
        }
        report["onnx_1000_real_frame_parity"] = parity
        print(
            f"[OK] Exported Q1 ARM64 ONNX bundle -> {onnx_dir}\n"
            f"     ORT {parity['onnxruntime_version']} 1000-frame max_abs_diff: "
            f"slow={parity['slow_encoder_max_abs_diff']:.2e}, fast={parity['fast_encoder_max_abs_diff']:.2e}, "
            f"actor_e2e={parity['actor_end2end_max_abs_diff']:.2e} (<1e-5 PASS)",
            flush=True,
        )
    else:
        print("[BLOCKED] Safety gate FAILED — ONNX export strictly withheld.", flush=True)

    report["wall_s"] = round(time.time() - t0, 2)
    r_path = out_dir / "pipeline_report.json"
    r_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Report saved -> {r_path} (wall={report['wall_s']}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Q1 Real-Robot Continual Learning & Safety-Gated ONNX CLI")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p1 = sub.add_parser("audit_and_build_pool", help="Parse .q1bin, filter, estimate vel, audit, 2x mirror & export .pt")
    p1.add_argument("--target-raw-dir", required=True, help="Directory containing target-load raw .q1bin session(s)")
    p1.add_argument("--nominal-raw-dir", default=None, help="Optional directory containing unloaded nominal reference .q1bin session(s)")
    p1.add_argument("--out-dir", required=True, help="Output directory for exported .pt pools and audit manifest")
    p1.add_argument("--vel-method", default="RTS_adapt_s15", choices=["RTS_adapt_s15", "Comp_fc1p5_disjoint"])
    p1.add_argument("--max-obs-age-ms", type=float, default=8.0)
    p1.add_argument("--no-mirror", action="store_true")

    p2 = sub.add_parser("train_accept_and_export", help="Protected WM + PPO-WM + 20-seed safety gate + ONNX export")
    p2.add_argument("--base-ckpt", default=str(DEFAULT_BASE_CKPT))
    p2.add_argument("--old-ref-ckpt", default=None, help="Frozen Old-6 anchor ref checkpoint (defaults to --base-ckpt)")
    p2.add_argument("--old-gt-pool", default=str(DEFAULT_OLD_GT))
    p2.add_argument("--old-rts-pool", default=str(DEFAULT_OLD_RTS))
    p2.add_argument("--old-gt-val-pool", default=str(DEFAULT_OLD_GT_VAL))
    p2.add_argument("--jvp-bank", default=str(DEFAULT_JVP_BANK))
    p2.add_argument("--target-pool", required=True, help="Cleaned target .pt pool (unanchored)")
    p2.add_argument("--target-fraction", type=float, default=0.15)
    p2.add_argument("--extra-anchored-pool", action="append", default=[], help="Repeatable POOL_PT:FRAC:REF_CKPT")
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--fast-enc-lr-scale", type=float, default=0.0)
    p2.add_argument("--slow-enc-lr-scale", type=float, default=0.1)
    p2.add_argument("--wm-steps", type=int, default=100)
    p2.add_argument("--ppo-iters", type=int, default=120)
    p2.add_argument("--eval-seeds", type=int, default=20)
    p2.add_argument("--seed", type=int, default=142)
    p2.add_argument("--require-target-key3-gate", action="store_true")
    p2.add_argument("--parity-pool", default=None, help="Optional real .pt pool used for 1000-frame ONNX parity verification")
    p2.add_argument("--existing-ckpt", default=None, help="Optional existing checkpoint to run through 20-seed safety gate + ONNX export directly")

    args = ap.parse_args()
    if args.subcmd == "audit_and_build_pool":
        cmd_audit_and_build_pool(args)
    else:
        cmd_train_accept_and_export(args)


if __name__ == "__main__":
    main()
