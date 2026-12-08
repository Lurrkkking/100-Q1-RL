#!/usr/bin/env python3
"""Paired SIM_GT / SIM_RTS / SIM_COMP Pool Collector (Unified Supervision Prep for Next Round).

Collects exact same-trajectory paired `SIM_GT`, `SIM_RTS` (`RTS_adapt_s15`), and
`SIM_COMP` (`Comp_RTS_IMU_fc1p5_lp15`) across all 6 `OLD_DR_PRESETS` using a frozen
checkpoint (default `D_group_10500`), sharing 100% identical `enc97`, `actor72`, `action`,
`prev_action`, `command`, `starts`, `terminated`, `truncated`, and 200 Hz sensor noise.

All three velocity tracks (`est_v_b_e1`, `est_v_b_rts`, `est_v_b_comp`) are preserved
inside `sim_comp` without overwriting existing `sim_gt` or `sim_rts` pools.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
if str(REPO_ROOT / "q1_supermimic" / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))

from q1_supermimic.continual.collector import ShiftSpec
from q1_supermimic.continual.pool import PROVENANCE_REAL_EST, PROVENANCE_SIM_GT, STEP_CONVENTION_PRE
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from q1_supermimic.state_estimation.complementary_imu import COMP_CONFIGS
from q1_supermimic.state_estimation.sim_e1_adapter import collect_paired_sim_gt_and_e1

OLD_DR_PRESETS = ("nominal", "heavy_mass", "low_fric", "weak_act", "com_back", "com_fwd")
REAL_VERIFIED_SENSOR_NOISE = {
    "q_std": 0.0008,
    "dq_std": 0.04,
    "gyro_std": 0.015,
    "acc_std": 0.35,
}
DEFAULT_D_GROUP_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)


def _concat_dicts(dicts: list[dict[str, Any]], *, provenance: str, extra_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    keys = [
        "state_57", "enc97", "actor72", "action", "prev_action", "command",
        "starts", "terminated", "truncated", "conf", "valid",
        "est_v_b_e1", "est_v_b_rts", "est_v_b_comp", "est_z_rts", "est_z_comp",
        "est_v_b_std", "est_contact_prob", "est_slip", "est_reinit",
    ]
    out: dict[str, Any] = {
        "step_convention": STEP_CONVENTION_PRE,
        "provenance": provenance,
    }
    if extra_meta:
        out.update(extra_meta)
    for k in keys:
        if k in dicts[0] and torch.is_tensor(dicts[0][k]):
            out[k] = torch.cat([d[k] for d in dicts], dim=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect paired SIM_GT / SIM_RTS / SIM_COMP pools.")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_D_GROUP_CKPT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="d_group_10500")
    ap.add_argument("--comp-cfg", type=str, default="Comp_RTS_IMU_fc1p5_lp15", choices=list(COMP_CONFIGS.keys()))
    ap.add_argument("--train-envs-per-preset", type=int, default=24)
    ap.add_argument("--val-envs-per-preset", type=int, default=8)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    comp_cfg = COMP_CONFIGS[args.comp_cfg]
    bundle = load_checkpoint_bundle(args.ckpt, device=args.device)

    for split_name, n_env, seed_base in (
        ("train", args.train_envs_per_preset, 4100),
        ("val", args.val_envs_per_preset, 5100),
    ):
        t0 = time.time()
        gt_parts, rts_parts, comp_parts = [], [], []
        for pi, preset in enumerate(OLD_DR_PRESETS):
            res = collect_paired_sim_gt_and_e1(
                bundle,
                ShiftSpec(preset, preset),
                num_envs=n_env,
                steps=args.steps,
                device=args.device,
                seed=seed_base + pi * 37,
                piecewise_cmds=True,
                cmd_switch_interval=100,
                sensor_noise_cfg=REAL_VERIFIED_SENSOR_NOISE,
                include_rts=True,
                include_comp=True,
                comp_cfg=comp_cfg,
                rts_device=args.device,
            )
            gt_parts.append(res["sim_gt"])
            rts_parts.append(res["sim_rts"])
            comp_parts.append(res["sim_comp"])

        total_k = (n_env * len(OLD_DR_PRESETS) * args.steps) // 1000
        p_gt = args.out_dir / f"{args.tag}_sim_gt_{split_name}_{total_k}k_prestep.pt"
        p_rts = args.out_dir / f"{args.tag}_sim_rts_{split_name}_{total_k}k_prestep.pt"
        p_comp = args.out_dir / f"{args.tag}_sim_comp_{split_name}_{total_k}k_prestep.pt"
        torch.save(_concat_dicts(gt_parts, provenance=PROVENANCE_SIM_GT), p_gt)
        torch.save(_concat_dicts(rts_parts, provenance=PROVENANCE_REAL_EST, extra_meta={"estimator_type": "RTS_adapt_s15"}), p_rts)
        torch.save(_concat_dicts(comp_parts, provenance=PROVENANCE_REAL_EST, extra_meta={"estimator_type": comp_cfg.name}), p_comp)
        print(f"[OK] {split_name} ({total_k}k) saved in {time.time() - t0:.1f}s -> {p_comp.name}", flush=True)


if __name__ == "__main__":
    main()
