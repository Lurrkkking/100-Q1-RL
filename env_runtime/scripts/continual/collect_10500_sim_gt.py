#!/usr/bin/env python3
"""Collect frozen-10500 On-Policy PRE-step SIM_GT Replays (P0-1) + Few-Shot Target Shift GT (P1).

Produces strictly isolated PRE-step archives under `--out-dir` (default:
`/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/`), NEVER overwriting the legacy 10000
replays or any R1/R1b artifacts:
  1. `sim_gt_10500_train_72k_prestep.pt` : 6 standard DR presets x 24 trajs x 500 = 72,000 transitions
  2. `sim_gt_10500_val_24k_prestep.pt`   : 6 standard DR presets x 8 trajs x 500  = 24,000 transitions
     (strictly disjoint trajectories & random seeds)
  3. `target_shift_heavy_6kg_com_train_3k_prestep.pt` : 6 trajs x 500 = 3,000 transitions
     (piecewise multi-cmd walking covering stand/fwd/bwd/lat/turn)
  4. `target_shift_heavy_6kg_com_val_12k_prestep.pt`  : 24 trajs x 500 = 12,000 transitions
     (strictly disjoint eval GT for target shift)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

import q1_supermimic
from q1_supermimic.continual.collector import (
    OLD_DR_PRESETS,
    TARGET_SHIFTS,
    ShiftSpec,
    collect_pre_step_sim_gt,
    concat_sim_packs,
    verify_policy_action_consistency,
)
from q1_supermimic.continual.pool import PROVENANCE_SIM_GT, STEP_CONVENTION_PRE, build_pool_from_dict
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

DEFAULT_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_OUT = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()


def _serialize_preset(name: str) -> dict[str, Any]:
    p = Q1_DR_EVAL_PRESETS[name]
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in p.items()}


def _audit_and_save(
    packs: list[dict[str, Any]],
    diags: list[dict[str, Any]],
    *,
    out_path: Path,
    bundle,
    ckpt_path: Path,
    ckpt_sha: str,
    seed_base: int,
    preset_names: list[str],
    device: str,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": PROVENANCE_SIM_GT,
        "policy_checkpoint": str(ckpt_path),
        "policy_checkpoint_sha256": ckpt_sha,
        "q1_supermimic_source": str(Path(q1_supermimic.__file__).resolve()),
        "seed_base": int(seed_base),
        "dr_preset_names": list(preset_names),
        "dr_preset_params": {n: _serialize_preset(n) for n in preset_names if n in Q1_DR_EVAL_PRESETS},
        "per_condition_diag": diags,
    }
    ds = concat_sim_packs(packs, metadata=meta)

    # Strict PRE-step contract & 10500 policy inference consistency verification
    pool = build_pool_from_dict(ds, label_mode=PROVENANCE_SIM_GT, device=device, verify_contract=True)
    contract_audit = pool.verify_pre_step_contract(strict=True)
    action_audit = verify_policy_action_consistency(bundle, pool, max_samples=4096, seed=seed_base + 77)
    assert action_audit["passed"], f"Policy action consistency check FAILED for {out_path}: {action_audit}"

    ds["metadata"]["contract_audit"] = contract_audit
    ds["metadata"]["action_consistency_audit"] = action_audit

    torch.save(ds, out_path)
    return {
        "path": str(out_path),
        "sha256": _sha256(out_path),
        "shape": list(pool.shape),
        "n_transitions": int(pool.n_transitions),
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": PROVENANCE_SIM_GT,
        "contract_audit": contract_audit,
        "action_consistency_audit": action_audit,
        "per_condition_diag": diags,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Collect 10500 On-Policy PRE-step SIM_GT Replays")
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out-dir", default=DEFAULT_OUT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--train-trajs-per-preset", type=int, default=24)  # 6 x 24 x 500 = 72,000
    p.add_argument("--val-trajs-per-preset", type=int, default=8)     # 6 x 8 x 500 = 24,000
    p.add_argument("--target-shift", default="shift_heavy_6kg_com")
    p.add_argument("--target-train-trajs", type=int, default=6)       # 6 x 500 = 3,000
    p.add_argument("--target-val-trajs", type=int, default=24)        # 24 x 500 = 12,000
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy 922565c import: {pkg_path}"

    t0 = time.time()
    ckpt_path = Path(args.ckpt)
    ckpt_sha = _sha256(ckpt_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_checkpoint_bundle(ckpt_path, device=args.device)
    summary: dict[str, Any] = {
        "policy_checkpoint": str(ckpt_path),
        "policy_checkpoint_sha256": ckpt_sha,
        "q1_supermimic_source": pkg_path,
        "datasets": {},
    }

    # 1. Historical 72k SIM_GT train replay (6 DR presets x 24 trajs x 500 steps)
    p_train = out_dir / "sim_gt_10500_train_72k_prestep.pt"
    if args.force or not p_train.exists():
        ts = time.time()
        packs, diags = [], []
        for pi, pname in enumerate(OLD_DR_PRESETS):
            pk, dg = collect_pre_step_sim_gt(
                bundle,
                ShiftSpec(pname, pname),
                num_envs=args.train_trajs_per_preset,
                steps=args.steps,
                seed=10500 + pi * 17,
                device=args.device,
                piecewise_cmds=True,
                cmd_switch_interval=100,
                preset_id=pi,
            )
            packs.append(pk)
            diags.append(dg)
            print(f"  [train-72k] {pname:15s} trajs={dg['num_envs']} terms={dg['terminated_count']} mass={dg['robot_mass_kg']}kg", flush=True)
        summary["datasets"]["sim_gt_train_72k"] = _audit_and_save(
            packs, diags, out_path=p_train, bundle=bundle, ckpt_path=ckpt_path, ckpt_sha=ckpt_sha,
            seed_base=10500, preset_names=OLD_DR_PRESETS, device=args.device,
        )
        print(f"[saved] {p_train} in {time.time() - ts:.1f}s | action_diff_max={summary['datasets']['sim_gt_train_72k']['action_consistency_audit']['max_abs_diff']:.2e}", flush=True)

    # 2. Disjoint 24k SIM_GT validation replay (6 DR presets x 8 trajs x 500 steps, independent seeds)
    p_val = out_dir / "sim_gt_10500_val_24k_prestep.pt"
    if args.force or not p_val.exists():
        ts = time.time()
        packs, diags = [], []
        for pi, pname in enumerate(OLD_DR_PRESETS):
            pk, dg = collect_pre_step_sim_gt(
                bundle,
                ShiftSpec(pname, pname),
                num_envs=args.val_trajs_per_preset,
                steps=args.steps,
                seed=20500 + pi * 23,
                device=args.device,
                piecewise_cmds=True,
                cmd_switch_interval=100,
                preset_id=pi,
            )
            packs.append(pk)
            diags.append(dg)
            print(f"  [val-24k]   {pname:15s} trajs={dg['num_envs']} terms={dg['terminated_count']} mass={dg['robot_mass_kg']}kg", flush=True)
        summary["datasets"]["sim_gt_val_24k"] = _audit_and_save(
            packs, diags, out_path=p_val, bundle=bundle, ckpt_path=ckpt_path, ckpt_sha=ckpt_sha,
            seed_base=20500, preset_names=OLD_DR_PRESETS, device=args.device,
        )
        print(f"[saved] {p_val} in {time.time() - ts:.1f}s | action_diff_max={summary['datasets']['sim_gt_val_24k']['action_consistency_audit']['max_abs_diff']:.2e}", flush=True)

    # 3. Target shift train (3,000 transitions) & disjoint val (12,000 transitions) for P1 positive control
    spec = TARGET_SHIFTS[args.target_shift]
    p_tgt_tr = out_dir / f"target_{spec.name}_train_3k_prestep.pt"
    if args.force or not p_tgt_tr.exists():
        ts = time.time()
        pk, dg = collect_pre_step_sim_gt(
            bundle,
            spec,
            num_envs=args.target_train_trajs,
            steps=args.steps,
            seed=30500,
            device=args.device,
            piecewise_cmds=True,
            cmd_switch_interval=80,
            preset_id=0,
        )
        summary["datasets"][f"{spec.name}_train_3k"] = _audit_and_save(
            [pk], [dg], out_path=p_tgt_tr, bundle=bundle, ckpt_path=ckpt_path, ckpt_sha=ckpt_sha,
            seed_base=30500, preset_names=[spec.name], device=args.device,
        )
        print(f"[saved] {p_tgt_tr} in {time.time() - ts:.1f}s | terms={dg['terminated_count']} mass={dg['robot_mass_kg']}kg", flush=True)

    p_tgt_va = out_dir / f"target_{spec.name}_val_12k_prestep.pt"
    if args.force or not p_tgt_va.exists():
        ts = time.time()
        pk, dg = collect_pre_step_sim_gt(
            bundle,
            spec,
            num_envs=args.target_val_trajs,
            steps=args.steps,
            seed=40500,
            device=args.device,
            piecewise_cmds=True,
            cmd_switch_interval=100,
            preset_id=0,
        )
        summary["datasets"][f"{spec.name}_val_12k"] = _audit_and_save(
            [pk], [dg], out_path=p_tgt_va, bundle=bundle, ckpt_path=ckpt_path, ckpt_sha=ckpt_sha,
            seed_base=40500, preset_names=[spec.name], device=args.device,
        )
        print(f"[saved] {p_tgt_va} in {time.time() - ts:.1f}s | terms={dg['terminated_count']} mass={dg['robot_mass_kg']}kg", flush=True)

    summary["total_wall_s"] = round(time.time() - t0, 2)
    sum_path = out_dir / "collection_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Saved summary to {sum_path} ({summary['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
