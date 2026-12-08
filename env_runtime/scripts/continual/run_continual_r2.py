#!/usr/bin/env python3
"""Unified Formal Continual Learning Entrypoint (P1 Sim Positive Control & P2 Real R2).

Strictly enforces:
  1. Unified imports from the repaired `main`/10500 branch (NEVER shadows with legacy 922565c).
  2. Always starts from original 10500 checkpoint (NEVER inherits R1/R1b weights).
  3. Canonical PRE-step contract across all pools (`state[t], action[t] -> state[t+1]`).
  4. Proper 3-way provenance (`SIM_GT` 0.01 m, `REAL_MOCAP` 0.05 m, `REAL_EST` 0.05 m)
     with confidence & validity weighting across all WM loss terms.
  5. Mandatory P0-4 WM->BPTT Admission Gate BEFORE allowing any BPTT update!
  6. Saves complete checkpoints (WM, Encoders, Actor, AND updated Critic) plus intermediate
     Actor checkpoints (`step0`, `step15`, `step30`, `step45`, `step60`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

import q1_supermimic
from q1_supermimic.continual.collector import (
    RETENTION_PRESETS,
    TARGET_SHIFTS,
    ShiftSpec,
    build_shift_eval_env,
    eval_shift_policy_live,
)
from q1_supermimic.continual.diagnostics import (
    WMGateCfg,
    compute_mujoco_fd_jacobians,
    compute_wm_action_jacobians,
    eval_wm_horizons,
    run_wm_to_bptt_admission_gate,
    select_nominal_probe_states,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_REAL_MOCAP,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    normalize_step_convention,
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

DEFAULT_BASE_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_SIM_TRAIN = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"
DEFAULT_SIM_VAL = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt"
DEFAULT_TGT_TRAIN = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/target_shift_heavy_6kg_com_train_3k_prestep.pt"
DEFAULT_TGT_VAL = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/target_shift_heavy_6kg_com_val_12k_prestep.pt"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _discover_real_sessions(replay_root: Path, *, expected_supervision: str) -> list[Path]:
    replay_root = Path(replay_root)
    if not replay_root.exists():
        raise FileNotFoundError(f"Real replay root does not exist: {replay_root}")
    npzs = sorted(replay_root.rglob("*.npz"))
    if not npzs:
        raise ValueError(f"No .npz sessions found under {replay_root}")
    for npz in npzs:
        meta_p = npz.with_suffix(".meta.json")
        man_p = npz.parent / "review_manifest.json"
        if not meta_p.exists() or not man_p.exists():
            raise FileNotFoundError(f"Missing sidecar .meta.json or review_manifest.json for {npz}")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if str(meta.get("data_provenance", "")) != "REAL":
            raise PermissionError(f"Non-REAL data_provenance in {meta_p}: {meta.get('data_provenance')!r}")
        if str(meta.get("state_supervision_type", "")) != expected_supervision:
            raise ValueError(
                f"Expected state_supervision_type={expected_supervision!r} in {meta_p}, got {meta.get('state_supervision_type')!r}"
            )
        if normalize_step_convention(meta.get("step_convention")) != STEP_CONVENTION_PRE:
            raise ValueError(f"Expected step_convention=PRE/PRE_STEP in {meta_p}, got {meta.get('step_convention')!r}")
    return npzs


def _eval_live_suite(bundle, target_spec: ShiftSpec, env_cache: dict[str, tuple], device: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "target": eval_shift_policy_live(bundle, target_spec, device=device, cached_env=env_cache["target"]),
        "retention": {},
    }
    for rn in RETENTION_PRESETS:
        out["retention"][rn] = eval_shift_policy_live(
            bundle, ShiftSpec(rn, rn), device=device, cached_env=env_cache[rn]
        )
    ret_vals = list(out["retention"].values())
    out["retention_mean_rew"] = round(sum(v["rew_rate"] for v in ret_vals) / len(ret_vals), 3)
    out["retention_mean_fall"] = round(sum(v["fall_pct"] for v in ret_vals) / len(ret_vals), 2)
    out["retention_mean_vx"] = round(sum(v["vx_rmse"] for v in ret_vals) / len(ret_vals), 4)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Fleet V3 Continual Learning R2 Runner (P1 & P2)")
    p.add_argument("--mode", required=True, choices=["sim_positive_control", "real_mocap_v2", "real_est_e1"])
    p.add_argument("--base-ckpt", default=DEFAULT_BASE_CKPT)
    p.add_argument("--hist-sim-train", default=DEFAULT_SIM_TRAIN)
    p.add_argument("--hist-sim-val", default=DEFAULT_SIM_VAL)
    p.add_argument("--new-sim-train", default=DEFAULT_TGT_TRAIN)
    p.add_argument("--new-sim-val", default=DEFAULT_TGT_VAL)
    p.add_argument("--target-shift", default="shift_heavy_6kg_com")
    p.add_argument("--real-replay-root", default=None)
    p.add_argument("--real-holdout-frac", type=float, default=0.0, help="Optional tail holdout fraction (e.g. 0.2) per real session for WM generalization audit")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--wm-steps", type=int, default=300)
    p.add_argument("--wm-batch", type=int, default=256)
    p.add_argument("--wm-horizon", type=int, default=8)
    p.add_argument("--wm-lr", type=float, default=1e-4)
    p.add_argument("--bptt-steps", type=int, default=60)
    p.add_argument("--bptt-batch", type=int, default=512)
    p.add_argument("--bptt-horizon", type=int, default=24)
    p.add_argument("--actor-lr", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--anchor-weight", type=float, default=2.0)
    p.add_argument("--anchor-new-fraction", type=float, default=None)
    p.add_argument("--new-fraction", type=float, default=0.5)
    p.add_argument("--real-mocap-root-pos-nom", type=float, default=0.05)
    p.add_argument("--real-est-root-pos-nom", type=float, default=0.05)
    p.add_argument("--wm-only", action="store_true", help="Stop right after WM update + P0-4 WM->BPTT admission gate (do NOT run BPTT)")
    p.add_argument("--save-actor-steps", default="0,15,30,45,60")
    p.add_argument("--export-onnx", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy 922565c import: {pkg_path}"

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    base_ckpt = Path(args.base_ckpt)
    base_sha = _sha256_file(base_ckpt)
    print(f"[init] q1_supermimic={pkg_path}", flush=True)
    print(f"[init] base_ckpt={base_ckpt} (sha256={base_sha[:12]}...)", flush=True)

    # 1. Load base 10500 bundle & frozen teacher reference
    bundle = load_checkpoint_bundle(base_ckpt, device=device)
    ref_bundle = load_checkpoint_bundle(base_ckpt, device=device)
    payload_base = torch.load(base_ckpt, map_location=device, weights_only=False)
    env_cfg = bundle.env_cfg

    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
        ),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        device,
    )

    # 2. Load historical 10500 PRE-step SIM_GT train (72k) & val (24k)
    hist_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_train), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )
    sim_val_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_val), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )

    new_val_pool = None
    real_holdout_pool = None
    target_spec: ShiftSpec | None = None
    env_cache: dict[str, tuple] | None = None

    if args.mode == "sim_positive_control":
        target_spec = TARGET_SHIFTS[args.target_shift]
        new_pool = build_pool_from_dict(
            torch.load(Path(args.new_sim_train), map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT,
            device=device,
            verify_contract=True,
        )
        new_val_pool = build_pool_from_dict(
            torch.load(Path(args.new_sim_val), map_location="cpu", weights_only=False),
            label_mode=PROVENANCE_SIM_GT,
            device=device,
            verify_contract=True,
        )
        anchor_new_frac = 0.0 if args.anchor_new_fraction is None else float(args.anchor_new_fraction)
        # Build cached live MuJoCo eval envs
        env_cache = {
            "target": build_shift_eval_env(env_cfg, target_spec, device=device, envs_per_regime=4, eval_steps=300)
        }
        for rn in RETENTION_PRESETS:
            env_cache[rn] = build_shift_eval_env(env_cfg, ShiftSpec(rn, rn), device=device, envs_per_regime=4, eval_steps=300)
    else:
        assert args.real_replay_root is not None, f"--real-replay-root required for {args.mode} mode"
        exp_prov = PROVENANCE_REAL_MOCAP if args.mode == "real_mocap_v2" else PROVENANCE_REAL_EST
        npzs = _discover_real_sessions(Path(args.real_replay_root), expected_supervision=exp_prov)
        if args.real_holdout_frac > 0.0:
            import numpy as _np
            tr_slices, ho_slices = [], []
            for p_npz in npzs:
                T_s = int(_np.load(p_npz)["starts"].shape[1])
                cut = int(round((1.0 - float(args.real_holdout_frac)) * T_s))
                tr_slices.append(slice(0, cut))
                ho_slices.append(slice(cut, T_s))
            new_pool = build_pool_from_npz_sessions(
                npzs, provenance=exp_prov, step_convention=STEP_CONVENTION_PRE, device=device, t_slices=tr_slices, verify_contract=True
            )
            real_holdout_pool = build_pool_from_npz_sessions(
                npzs, provenance=exp_prov, step_convention=STEP_CONVENTION_PRE, device=device, t_slices=ho_slices, verify_contract=True
            )
        else:
            new_pool = build_pool_from_npz_sessions(
                npzs, provenance=exp_prov, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
            )
        # Default dual-pool SIM + REAL action anchor for real R2!
        anchor_new_frac = 0.5 if args.anchor_new_fraction is None else float(args.anchor_new_fraction)

    # 3. Pre-update 10500 baseline evaluation (WM + Jacobians + Live policy if sim mode)
    print("[baseline] Evaluating 10500 baseline WM, Jacobians & MuJoCo FD reference...", flush=True)
    probes = select_nominal_probe_states(sim_val_pool, nominal_traj_count=8, n_probes=16, min_age=64, seed=314)
    base_jacs = compute_wm_action_jacobians(ref_bundle, rep, sim_val_pool, probes)
    fd_jacs = compute_mujoco_fd_jacobians(env_cfg, probes, device=device)
    base_sim_val_wm = eval_wm_horizons(ref_bundle, rep, sim_val_pool, max_windows=512, seed=702)
    base_new_val_wm = (
        eval_wm_horizons(ref_bundle, rep, new_val_pool, max_windows=512, seed=704)
        if new_val_pool is not None
        else eval_wm_horizons(ref_bundle, rep, new_pool, max_windows=512, seed=703)
    )
    cached_base_eval = {
        "sim_val_heldout": base_sim_val_wm,
        "probes": probes,
        "base_jacs": base_jacs,
        "fd_jacs": fd_jacs,
    }

    before_policy_eval = None
    if target_spec is not None and env_cache is not None:
        before_policy_eval = _eval_live_suite(ref_bundle, target_spec, env_cache, device)
        tp = before_policy_eval["target"]
        print(
            f"[baseline 10500] TGT({target_spec.name}) fall={tp['fall_pct']:.1f}% vx={tp['vx_rmse']:.4f} "
            f"rew={tp['rew_rate']:.3f} | OLD fall={before_policy_eval['retention_mean_fall']:.1f}% "
            f"rew={before_policy_eval['retention_mean_rew']:.3f}",
            flush=True,
        )

    # 4. Stage 1: Continual WM Update
    wm_cfg = ContinualWMCfg(
        wm_steps=args.wm_steps,
        wm_batch=args.wm_batch,
        wm_lr=args.wm_lr,
        wm_horizon=args.wm_horizon,
        new_fraction=args.new_fraction,
        sim_gt_root_pos_nominal_error=0.01,
        real_mocap_root_pos_nominal_error=args.real_mocap_root_pos_nom,
        real_est_root_pos_nominal_error=args.real_est_root_pos_nom,
        use_confidence_weight=True,
        use_validity_mask=True,
        min_age=16,
        seed=args.seed,
    )
    bptt_cfg = ContinualBPTTCfg(
        bptt_steps=args.bptt_steps,
        bptt_batch=args.bptt_batch,
        bptt_horizon=args.bptt_horizon,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
        new_start_fraction=args.new_fraction,
        anchor_weight=args.anchor_weight,
        anchor_batch=args.bptt_batch,
        anchor_new_fraction=anchor_new_frac,
        min_age=16,
        seed=args.seed + 100,
    )

    print(f"[stage 1] Running {wm_cfg.wm_steps} WM updates (batch={wm_cfg.wm_batch}, H={wm_cfg.wm_horizon})...", flush=True)
    wm_info = train_continual_wm(bundle, rep, payload_base["config"]["wm"], hist_pool, new_pool, wm_cfg)
    print(f"[stage 1] WM done in {wm_info['wm_time_s']}s | loss_hist={wm_info['loss_hist']}", flush=True)

    # Save post-WM checkpoint BEFORE admission gate / BPTT
    post_wm_ckpt = save_continual_checkpoint(
        payload_base,
        bundle,
        None,
        out_dir / "post_wm_ckpt.pt",
        counters_update={
            "continual_stage": "post_wm",
            "continual_mode": args.mode,
            "parent_ckpt": str(base_ckpt),
            "parent_ckpt_sha256": base_sha,
            "wm_steps_done": int(args.wm_steps),
        },
    )

    # 5. Mandatory P0-4 WM -> BPTT Admission Gate!
    print("[gate] Running P0-4 WM->BPTT admission gate...", flush=True)
    gate_report = run_wm_to_bptt_admission_gate(
        cand_bundle=bundle,
        base_bundle=ref_bundle,
        rep=rep,
        tmp_env=tmp_env,
        payload=payload_base,
        hist_pool=hist_pool,
        sim_val_pool=sim_val_pool,
        new_train_pool=new_pool,
        new_val_pool=new_val_pool,
        bptt_cfg=bptt_cfg,
        gate_cfg=WMGateCfg(),
        real_holdout_pool=real_holdout_pool,
        cached_base_eval=cached_base_eval,
    )
    (out_dir / "wm_admission_gate.json").write_text(json.dumps(gate_report, indent=2) + "\n", encoding="utf-8")

    jb = gate_report["action_jacobians"]["cand_vs_10500_base"]
    print(
        f"[gate] passed={gate_report['passed']} | "
        f"cos(J_dvx)={jb['J_dvx']['cos_mean']} (mag={jb['J_dvx']['mag_ratio_mean']}) | "
        f"cos(J_dw)={jb['J_dw']['cos_mean']} (mag={jb['J_dw']['mag_ratio_mean']}) | "
        f"cos(J_prop)={jb['J_dvj_prop']['cos_mean']} (mag={jb['J_dvj_prop']['mag_ratio_mean']}) | "
        f"sim_val_h8_vxy={gate_report['wm_horizons']['sim_val_heldout']['h8']['vxy']} | "
        f"zfast_h8={gate_report['wm_horizons']['sim_val_heldout']['h8']['z_fast']} | "
        f"fail_reasons={gate_report['fail_reasons']}",
        flush=True,
    )

    if not gate_report["passed"]:
        print("[BLOCKED] WM admission gate FAILED -> BPTT is strictly prohibited!", flush=True)
        tmp_env.close()
        if env_cache is not None:
            for e_t in env_cache.values():
                e_t[0].close()
        return 2

    if args.wm_only:
        print("[wm-only] WM update & P0-4 admission gate completed; stopping BEFORE BPTT as requested.", flush=True)
        base_real_holdout_wm = (
            eval_wm_horizons(ref_bundle, rep, real_holdout_pool, max_windows=512, seed=705)
            if real_holdout_pool is not None
            else None
        )
        tmp_env.close()
        if env_cache is not None:
            for e_t in env_cache.values():
                e_t[0].close()
        summary_wm_only: dict[str, Any] = {
            "ok": True,
            "wm_only": True,
            "mode": args.mode,
            "q1_supermimic_source": pkg_path,
            "base_ckpt": str(base_ckpt),
            "base_ckpt_sha256": base_sha,
            "post_wm_ckpt": str(post_wm_ckpt),
            "post_wm_ckpt_sha256": _sha256_file(post_wm_ckpt),
            "wm_cfg": vars(wm_cfg),
            "bptt_cfg_planned": vars(bptt_cfg),
            "wm_info": wm_info,
            "new_pool_contract": new_pool.verify_pre_step_contract(strict=False),
            "base_10500_new_val_wm": base_new_val_wm,
            "base_10500_real_holdout_wm": base_real_holdout_wm,
            "wm_admission_gate": gate_report,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        }
        sum_p = out_dir / "wm_only_summary.json"
        sum_p.write_text(json.dumps(summary_wm_only, indent=2) + "\n", encoding="utf-8")
        print(f"[done] Saved WM-only summary to {sum_p} ({summary_wm_only['total_wall_s']}s)", flush=True)
        return 0

    # 6. Stage 2: Anchored Actor BPTT (with intermediate Actor checkpoints + Critic write-back!)
    save_steps = tuple(sorted({int(x.strip()) for x in args.save_actor_steps.split(",") if x.strip()}))
    inter_dir = out_dir / "intermediate_actors"
    inter_dir.mkdir(parents=True, exist_ok=True)

    def _on_save_actor(step_i: int, cur_bundle, cur_critic) -> dict[str, Any]:
        p_step = inter_dir / f"actor_step{step_i:03d}.pt"
        torch.save(
            {
                "step": int(step_i),
                "actor": {k: v.detach().cpu() for k, v in cur_bundle.actor.state_dict().items()},
                "critic": {k: v.detach().cpu() for k, v in cur_critic.state_dict().items()},
            },
            p_step,
        )
        rec: dict[str, Any] = {"step": int(step_i), "path": str(p_step)}
        if target_spec is not None and env_cache is not None:
            was_train = cur_bundle.actor.training
            ev = _eval_live_suite(cur_bundle, target_spec, env_cache, device)
            if was_train:
                cur_bundle.actor.train()
            rec["live_eval"] = ev
            print(
                f"  [bptt step {step_i:02d}] TGT fall={ev['target']['fall_pct']:4.1f}% "
                f"vx={ev['target']['vx_rmse']:.4f} rew={ev['target']['rew_rate']:.3f} | "
                f"OLD fall={ev['retention_mean_fall']:4.1f}% rew={ev['retention_mean_rew']:.3f}",
                flush=True,
            )
        return rec

    print(
        f"[stage 2] Running {bptt_cfg.bptt_steps} BPTT updates "
        f"(batch={bptt_cfg.bptt_batch}, H={bptt_cfg.bptt_horizon}, lr={bptt_cfg.actor_lr}, "
        f"anc_w={bptt_cfg.anchor_weight}, anc_new_frac={bptt_cfg.anchor_new_fraction})...",
        flush=True,
    )
    bptt_out = train_anchored_bptt(
        bundle,
        ref_bundle,
        rep,
        tmp_env,
        payload_base,
        hist_pool,
        new_pool,
        bptt_cfg,
        save_actor_steps=save_steps,
        save_actor_callback=_on_save_actor,
    )

    # 7. Save COMPLETE final checkpoint (WM + Encoders + Actor + updated Critic!)
    final_ckpt = save_continual_checkpoint(
        payload_base,
        bundle,
        bptt_out["critic"],
        out_dir / "updated_ckpt.pt",
        counters_update={
            "continual_stage": "post_bptt",
            "continual_mode": args.mode,
            "parent_ckpt": str(base_ckpt),
            "parent_ckpt_sha256": base_sha,
            "anchor_ref_ckpt": str(base_ckpt),
            "wm_steps_done": int(args.wm_steps),
            "bptt_steps_done": int(args.bptt_steps),
            "actor_lr": float(args.actor_lr),
            "anchor_weight": float(args.anchor_weight),
            "anchor_new_fraction": float(anchor_new_frac),
            "critic_updated_and_saved": True,
        },
    )

    # Verify Critic write-back explicitly
    reloaded = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    critic_diff = sum(
        float((reloaded["critic"][k].float() - payload_base["critic"][k].detach().cpu().float()).abs().sum().item())
        for k in reloaded["critic"]
    )
    assert critic_diff > 1e-4, f"Critic did not change in saved checkpoint (diff={critic_diff})!"

    after_policy_eval = None
    if target_spec is not None and env_cache is not None:
        after_policy_eval = _eval_live_suite(bundle, target_spec, env_cache, device)

    onnx_hashes: dict[str, str] = {}
    if args.export_onnx:
        export_script = Path(q1_supermimic.__file__).resolve().parent / "scripts" / "export.py"
        onnx_dir = out_dir / "onnx"
        onnx_dir.mkdir(parents=True, exist_ok=True)
        actor_onnx = onnx_dir / "q1_fleet_v3_actor.onnx"
        slow_onnx = onnx_dir / "q1_fleet_v3_slow_encoder.onnx"
        fast_onnx = onnx_dir / "q1_fleet_v3_fast_encoder.onnx"
        subprocess.run(
            [
                sys.executable,
                str(export_script),
                "--checkpoint", str(final_ckpt),
                "--output-onnx", str(actor_onnx),
                "--output-encoder-onnx", str(slow_onnx),
                "--output-fast-encoder-onnx", str(fast_onnx),
            ],
            check=True,
        )
        for fp in (actor_onnx, slow_onnx, fast_onnx):
            onnx_hashes[fp.name] = _sha256_file(fp)

    tmp_env.close()
    if env_cache is not None:
        for e_t in env_cache.values():
            e_t[0].close()

    summary: dict[str, Any] = {
        "ok": True,
        "mode": args.mode,
        "q1_supermimic_source": pkg_path,
        "base_ckpt": str(base_ckpt),
        "base_ckpt_sha256": base_sha,
        "post_wm_ckpt": str(post_wm_ckpt),
        "updated_ckpt": str(final_ckpt),
        "updated_ckpt_sha256": _sha256_file(final_ckpt),
        "critic_l1_change_verified": round(critic_diff, 4),
        "wm_cfg": vars(wm_cfg),
        "bptt_cfg": vars(bptt_cfg),
        "wm_info": wm_info,
        "base_10500_new_val_wm": base_new_val_wm,
        "wm_admission_gate": gate_report,
        "bptt_time_s": bptt_out["bptt_time_s"],
        "bptt_log": bptt_out["bptt_log"],
        "intermediate_actors": bptt_out["saved_callbacks"],
        "policy_eval_before_10500": before_policy_eval,
        "policy_eval_after_updated": after_policy_eval,
        "onnx_sha256": onnx_hashes,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    sum_p = out_dir / "run_summary.json"
    sum_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved complete summary to {sum_p} ({summary['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
