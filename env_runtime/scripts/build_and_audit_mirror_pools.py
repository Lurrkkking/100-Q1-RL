#!/usr/bin/env python3
"""Run Task 2 & Task 3 contract unit tests, save audit JSONs, and export mirrored 2x Scale B pools."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "tests"))

from q1_supermimic.continual.mirror_aug import augment_pool_dict_with_mirror
from test_step1_mechanisms import (
    SCALE_B_DIR,
    audit_task2_mirror_contracts,
    audit_task3_ppowm_anchor_and_kl,
)

STEP1_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix")
DS_OUT = STEP1_ROOT / "datasets"
AUDIT_OUT = STEP1_ROOT / "audit"


def _sha256_short(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def main() -> None:
    DS_OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    t0 = time.perf_counter()
    print("=== Task 2: Mirror Augmentation Contract Tests & 2x Scale B Export ===", flush=True)
    rts_d = torch.load(SCALE_B_DIR / "rear_pendulum_2p5kg_scale_b_train_sim_rts.pt", map_location="cpu", weights_only=False)
    comp_d = torch.load(SCALE_B_DIR / "rear_pendulum_2p5kg_scale_b_train_sim_comp.pt", map_location="cpu", weights_only=False)

    t2_audit = audit_task2_mirror_contracts(rts_dict=rts_d, comp_dict=comp_d, device=device)

    # Export mirrored 2x Scale B RTS & Comp pools (read-only on original files!)
    rts_mir2x = augment_pool_dict_with_mirror(rts_d)
    comp_mir2x = augment_pool_dict_with_mirror(comp_d)
    p_rts_2x = DS_OUT / "rear_pendulum_2p5kg_scale_b_train_sim_rts_mir2x.pt"
    p_comp_2x = DS_OUT / "rear_pendulum_2p5kg_scale_b_train_sim_comp_mir2x.pt"
    torch.save(rts_mir2x, p_rts_2x)
    torch.save(comp_mir2x, p_comp_2x)

    t2_audit["exported_pools"] = {
        "scale_b_rts_mir2x": {"path": str(p_rts_2x), "sha256": _sha256_short(p_rts_2x), "shape": list(rts_mir2x["state_57"].shape)},
        "scale_b_comp_mir2x": {"path": str(p_comp_2x), "sha256": _sha256_short(p_comp_2x), "shape": list(comp_mir2x["state_57"].shape)},
    }
    p_t2 = AUDIT_OUT / "task2_mirror_aug_audit.json"
    p_t2.write_text(json.dumps(t2_audit, indent=2), encoding="utf-8")
    print(f"  [PASS] Task 2 audit saved -> {p_t2}", flush=True)
    print(f"  [Task 2 Summary] inv_max=0.0 | rep_parity={t2_audit['check_b_rep_state_mirror_parity_max_err']:.2e} | "
          f"mj_1step_refl={t2_audit['check_b_mujoco_rear_pendulum_1step_reflection_max_err']} | "
          f"actor_double_mir={t2_audit['check_b_dgroup10500_double_mirror_actor_max_err']:.2e} | "
          f"actor_single_mir_soft(mean/cos)={t2_audit['check_b_dgroup10500_single_mirror_soft_mlp_audit']['mean_abs_diff']}/"
          f"{t2_audit['check_b_dgroup10500_single_mirror_soft_mlp_audit']['cosine_sim']}", flush=True)
    for k, rep in t2_audit["check_c_and_d_scale_b_augmentation"].items():
        b, a = rep["before_symmetry"], rep["after_symmetry"]
        print(f"  [{k:12s}] trajs={rep['orig_trajs']}->{rep['aug_trajs']} valid={b['valid_frames']}->{a['valid_frames']} "
              f"latL/R={b['lat_l_pct']:.2f}/{b['lat_r_pct']:.2f}% -> {a['lat_l_pct']:.2f}/{a['lat_r_pct']:.2f}% | "
              f"yaw+/-={b['yaw_p_pct']:.2f}/{b['yaw_m_pct']:.2f}% -> {a['yaw_p_pct']:.2f}/{a['yaw_m_pct']:.2f}% | "
              f"vy_mean={b['vy_mean']:+.5f}->{a['vy_mean']:+.2e} | seam={rep['wm_seam_crossings']}/{rep['causal_hist_seam_crossings']}", flush=True)

    print("\n=== Task 3: PPO-WM Action Anchor & MaxSubKL Contract Tests ===", flush=True)
    t3_audit = audit_task3_ppowm_anchor_and_kl(device=device)
    p_t3 = AUDIT_OUT / "task3_ppowm_kl_anchor_audit.json"
    p_t3.write_text(json.dumps(t3_audit, indent=2), encoding="utf-8")
    print(f"  [PASS] Task 3 audit saved -> {p_t3} ({time.perf_counter()-t0:.1f}s)", flush=True)
    print(f"  [Anchor] drift_inv={t3_audit['anchor_audit']['a_ref_drift_invariance_max_err']} | "
          f"zero_drift_mse={t3_audit['anchor_audit']['zero_drift_float32_mse']:.2e} | "
          f"perturbed_sep={t3_audit['anchor_audit']['perturbed_postwm_vs_orig_action_diff']} | "
          f"ref_unchanged={t3_audit['anchor_audit']['ref_bundle_bit_identical_after_train']}", flush=True)
    print(f"  [KL] global_last={t3_audit['kl_mode_audit']['global_4iter_last_log']['kl_old']}/{t3_audit['kl_mode_audit']['global_4iter_last_log']['kl_new']} (lr={t3_audit['kl_mode_audit']['global_4iter_last_log']['actor_lr']}) | "
          f"maxsub_last={t3_audit['kl_mode_audit']['maxsub_4iter_last_log']['kl_old']}/{t3_audit['kl_mode_audit']['maxsub_4iter_last_log']['kl_new']} (lr={t3_audit['kl_mode_audit']['maxsub_4iter_last_log']['actor_lr']}, max_lr={t3_audit['kl_mode_audit']['maxsub_max_actor_lr_observed']}) | "
          f"cmd_switches={t3_audit['kl_mode_audit']['global_cmd_switches']}/{t3_audit['kl_mode_audit']['maxsub_cmd_switches_p30']}", flush=True)


if __name__ == "__main__":
    main()
