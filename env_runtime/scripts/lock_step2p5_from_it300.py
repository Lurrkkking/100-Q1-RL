#!/usr/bin/env python3
"""Surgical 300-iter low-LR symmetry lock starting from symfix_it00300.pt (saves lock_it00100/200/300)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from train_step2p5_e_group_symfix import AUDIT_DIR, CKPT_DIR, LOCKED_CKPT, run_finetune_phase, scan_milestones


def main() -> None:
    src300 = CKPT_DIR / "symfix_it00300.pt"
    assert src300.exists(), f"Missing {src300}"
    new_ckpts = run_finetune_phase(
        run_name="phase3_lock300_from_it00300",
        init_ckpt=src300,
        max_iters=300,
        save_interval=100,
        actor_lr_start=1.2e-5,
        actor_lr_end=3.0e-6,
        wm_lr_scale=0.08,
        wm_lr_end_scale=0.02,
        mirror_weight=3.0,
        iter_offset=3000,
        seed=2503,
    )
    scan_new = scan_milestones(new_ckpts)
    scan_p = AUDIT_DIR / "task1_milestone_selection_scan.json"
    summary = json.loads(scan_p.read_text(encoding="utf-8"))
    summary["milestones"].update(scan_new)
    summary["ran_phase3_lock_from_it00300"] = True

    all_m = summary["milestones"]
    passing = [t for t, r in all_m.items() if r["quick_all_pass"]]
    if passing:
        best_tag = min(passing, key=lambda t: all_m[t]["composite_score"])
    else:
        best_tag = min(all_m.keys(), key=lambda t: all_m[t]["composite_score"])

    summary["selected_tag"] = best_tag
    summary["selected_quick_all_pass"] = all_m[best_tag]["quick_all_pass"]
    shutil.copy2(Path(all_m[best_tag]["ckpt_path"]), LOCKED_CKPT)
    scan_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[LOCK DONE] Selected {best_tag} (PASS={summary['selected_quick_all_pass']}, "
        f"score={all_m[best_tag]['composite_score']}) -> {LOCKED_CKPT}",
        flush=True,
    )


if __name__ == "__main__":
    main()
