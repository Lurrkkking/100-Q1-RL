#!/usr/bin/env python3
"""Plot publication-quality curves for the Final Concentrated Mechanism Validation (2x2 Matrix + Baselines)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation")
REPORT_JSON = ROOT / "final_mechanism_validation_report.json"
OUT_DIR = ROOT / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARM_STYLES = {
    "D-Joint": ("#1f77b4", "o", "-"),
    "D-Mirror": ("#ff7f0e", "s", "--"),
    "D-JVP": ("#2ca02c", "^", "-"),
    "D-Mirror-JVP": ("#d62728", "D", "--"),
}
STEPS = [0, 5, 10, 20, 30, 40, 60]
GAIT_STEPS = [0, 20, 40, 60]


def main() -> None:
    d = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    arms = d["matrix_arms"]
    bases = d["baselines"]

    # Figure 1: 2x3 Closed-Loop Dynamics, Exploitation & Symmetry Trajectories (step 0..60)
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)

    # (0,0) Rear Rigid vx_rmse
    ax = axes[0, 0]
    for arm, (col, mk, ls) in ARM_STYLES.items():
        ys = [arms[arm]["stages"][f"step{s}"]["payload"]["rear_rigid"]["summary"]["mean_vx_rmse"] for s in STEPS]
        ax.plot(STEPS, ys, color=col, marker=mk, linestyle=ls, lw=2.0, label=arm)
    ax.axhline(bases["D_group_10500"]["payload"]["rear_rigid"]["summary"]["mean_vx_rmse"], color="gray", ls=":", lw=1.5, label="D_group (pretrain)")
    ax.axhline(bases["BASE10500_Joint_step60"]["payload"]["rear_rigid"]["summary"]["mean_vx_rmse"], color="black", ls="-.", lw=1.2, label="BASE_Joint (s60)")
    ax.set_title("Rear Rigid 2.5kg: vx RMSE (lower=better)")
    ax.set_xlabel("Actor BPTT Step")
    ax.set_ylabel("vx RMSE (m/s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (0,1) Rear Pendulum vx_rmse
    ax = axes[0, 1]
    for arm, (col, mk, ls) in ARM_STYLES.items():
        ys = [arms[arm]["stages"][f"step{s}"]["payload"]["rear_pendulum"]["summary"]["mean_vx_rmse"] for s in STEPS]
        ax.plot(STEPS, ys, color=col, marker=mk, linestyle=ls, lw=2.0, label=arm)
    ax.axhline(bases["D_group_10500"]["payload"]["rear_pendulum"]["summary"]["mean_vx_rmse"], color="gray", ls=":", lw=1.5, label="D_group (pretrain)")
    ax.axhline(bases["BASE10500_Joint_step60"]["payload"]["rear_pendulum"]["summary"]["mean_vx_rmse"], color="black", ls="-.", lw=1.2, label="BASE_Joint (s60)")
    ax.set_title("Rear Pendulum 2.5kg: vx RMSE (lower=better)")
    ax.set_xlabel("Actor BPTT Step")
    ax.set_ylabel("vx RMSE (m/s)")
    ax.grid(alpha=0.3)

    # (0,2) Front Pendulum Collision Count
    ax = axes[0, 2]
    for arm, (col, mk, ls) in ARM_STYLES.items():
        ys = [arms[arm]["stages"][f"step{s}"]["payload"]["front_pendulum_coll"]["summary"]["total_payload_leg_contacts"] for s in STEPS]
        ax.plot(STEPS, ys, color=col, marker=mk, linestyle=ls, lw=2.0, label=arm)
    ax.axhline(bases["D_group_10500"]["payload"]["front_pendulum_coll"]["summary"]["total_payload_leg_contacts"], color="gray", ls=":", lw=1.5, label="D_group (pretrain)")
    ax.set_title("Front Pendulum (Collision): Leg Contacts (lower=better)")
    ax.set_xlabel("Actor BPTT Step")
    ax.set_ylabel("Total Contacts")
    ax.grid(alpha=0.3)

    # (1,0) Imagined vs True Sim Return Gap (Model Exploitation)
    ax = axes[1, 0]
    for arm, (col, mk, ls) in ARM_STYLES.items():
        ys = [arms[arm]["stages"][f"step{s}"]["pred_vs_true_reward_gap"]["signed_gap_wm_minus_true"] for s in STEPS]
        ax.plot(STEPS, ys, color=col, marker=mk, linestyle=ls, lw=2.0, label=arm)
    ax.axhline(bases["D_group_10500"]["pred_vs_true_reward_gap"]["signed_gap_wm_minus_true"], color="gray", ls=":", lw=1.5, label="D_group (pretrain)")
    ax.set_title("Model Exploitation: WM Pred - True Sim Return Gap")
    ax.set_xlabel("Actor BPTT Step")
    ax.set_ylabel("Signed Return Gap (H=24)")
    ax.grid(alpha=0.3)

    # (1,1) Gait Symmetry: fwd08 |yaw drift| & Leg ROM Asymmetry
    ax = axes[1, 1]
    for arm, (col, mk, ls) in ARM_STYLES.items():
        ys = [arms[arm]["stages"][f"step{s}"]["gait_symmetry"]["summary"]["fwd08_leg_rom_asym_pct"] for s in GAIT_STEPS]
        ax.plot(GAIT_STEPS, ys, color=col, marker=mk, linestyle=ls, lw=2.0, label=arm)
    ax.axhline(bases["D_group_10500"]["gait_symmetry"]["summary"]["fwd08_leg_rom_asym_pct"], color="gray", ls=":", lw=1.5, label="D_group (pretrain)")
    ax.axhline(bases["BASE_10500"]["gait_symmetry"]["summary"]["fwd08_leg_rom_asym_pct"], color="purple", ls="-.", lw=1.2, label="BASE_10500")
    ax.set_title("Gait Symmetry: fwd08 Leg ROM Asymmetry (%)")
    ax.set_xlabel("Actor BPTT Step")
    ax.set_ylabel("Asymmetry (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # (1,2) Post-WM Physical FD Gradient Alignment Bar Chart
    ax = axes[1, 2]
    labels = ["D-Joint", "D-Mirror", "D-JVP", "D-Mir-JVP", "BASE_J60"]
    x = np.arange(len(labels))
    w = 0.25
    h8_vals = [arms[a]["post_wm_diagnostics"]["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h8"]["cos_mean"] for a in ("D-Joint", "D-Mirror", "D-JVP", "D-Mirror-JVP")] + [bases["BASE10500_Joint_step60"]["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h8"]["cos_mean"]]
    h24_vals = [arms[a]["post_wm_diagnostics"]["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h24"]["cos_mean"] for a in ("D-Joint", "D-Mirror", "D-JVP", "D-Mirror-JVP")] + [bases["BASE10500_Joint_step60"]["multistep_and_return_grad_vs_mujoco_fd"]["return_grads_by_horizon"]["h24"]["cos_mean"]]
    sgn_vals = [arms[a]["post_wm_diagnostics"]["jac_nominal"]["cand_vs_mujoco_fd"]["J_dvx"]["sign_agree_mean"] for a in ("D-Joint", "D-Mirror", "D-JVP", "D-Mirror-JVP")] + [bases["BASE10500_Joint_step60"]["jac_nominal"]["cand_vs_mujoco_fd"]["J_dvx"]["sign_agree_mean"]]
    ax.bar(x - w, h8_vals, width=w, label="H8 retGrad cos")
    ax.bar(x, h24_vals, width=w, label="H24 retGrad cos")
    ax.bar(x + w, sgn_vals, width=w, label="1-step J_dvx sign")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Post-WM True MuJoCo FD Gradient Alignment")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Final Concentrated 2x2 Mechanism Validation (Init: D_group_10500, WM100 + BPTT60)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out1 = OUT_DIR / "final_2x2_trajectories.png"
    fig.savefig(out1)
    plt.close(fig)
    print(f"Saved {out1}")

    # Figure 2: Multi-seed replication check (if seed_replications present)
    reps = d.get("seed_replications", {})
    if reps:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
        rep_styles = [
            ("D-Joint (s42)", arms["D-Joint"], "#1f77b4", "-"),
            ("D-Joint (s1042)", reps.get("D-Joint_seed1042"), "#1f77b4", "--"),
            ("D-JVP (s42)", arms["D-JVP"], "#2ca02c", "-"),
            ("D-JVP (s1042)", reps.get("D-JVP_seed1042"), "#2ca02c", "--"),
        ]
        for label, obj, col, ls in rep_styles:
            if obj is None:
                continue
            y_rr = [obj["stages"][f"step{s}"]["payload"]["rear_rigid"]["summary"]["mean_vx_rmse"] for s in STEPS]
            y_rp = [obj["stages"][f"step{s}"]["payload"]["rear_pendulum"]["summary"]["mean_vx_rmse"] for s in STEPS]
            y_fc = [obj["stages"][f"step{s}"]["payload"]["front_pendulum_coll"]["summary"]["total_payload_leg_contacts"] for s in STEPS]
            axes[0].plot(STEPS, y_rr, color=col, ls=ls, marker="o", lw=1.8, label=label)
            axes[1].plot(STEPS, y_rp, color=col, ls=ls, marker="o", lw=1.8, label=label)
            axes[2].plot(STEPS, y_fc, color=col, ls=ls, marker="o", lw=1.8, label=label)
        axes[0].set_title("Multi-Seed: Rear Rigid vx RMSE")
        axes[1].set_title("Multi-Seed: Rear Pendulum vx RMSE")
        axes[2].set_title("Multi-Seed: Front Coll Contacts")
        for a in axes:
            a.set_xlabel("Actor BPTT Step")
            a.grid(alpha=0.3)
            a.legend(fontsize=8)
        fig.tight_layout()
        out2 = OUT_DIR / "multiseed_replication_curves.png"
        fig.savefig(out2)
        plt.close(fig)
        print(f"Saved {out2}")


if __name__ == "__main__":
    main()
