#!/usr/bin/env python3
"""Generate publication-quality diagnostic figures for REAL_VELOCITY_SUPERVISION_RECALIBRATION.md."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

d = json.loads((OUT_DIR / "velocity_supervision_recalibration.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.fontsize": 8.0,
})


def fig6_mocap_gt_estimator_tradeoff() -> None:
    mc = d["real_mocap_gt_benchmark"]["candidates"]
    sim = d["sim_h6_anchor"]["noisy_200hz_real_profile"]["candidates"]

    order = [
        ("E1_causal", "E1\ncausal", "#9467bd"),
        ("RTS_orig", "RTS\norig", "#8c564b"),
        ("RTS_light_s08_a35", "RTS\ns08/a35", "#e377c2"),
        ("RTS_mid_s10_a25", "RTS\ns10/a25", "#7f7f7f"),
        ("RTS_adapt_s15", "RTS_s15\n(Base)", "#d62728"),
        ("RTS_highQ_s15_a60", "RTS\ns15/a60", "#bcbd22"),
        ("RTS_adapt_s25", "RTS\ns25", "#ff7f0e"),
        ("RTS_imu_s40", "RTS\ns40", "#17becf"),
        ("Comp_RTS_IMU_fc1p5", "Comp\nfc1.5", "#1f77b4"),
        ("Comp_RTS_IMU_fc2p5_lp12", "Comp\n2.5/lp12", "#2ca02c"),
        ("Comp_RTS_IMU_fc1p5_lp10", "Comp\n1.5/lp10", "#006400"),
    ]
    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # (a) Gold-2 LuMo GT: vx RMSE, dvx RMSE, H8 xy RMSE
    ax = axes[0]
    w = 0.27
    vx_r = [mc[k]["gold2_vs_gt10"]["per_axis"]["vx"]["rmse"] for k, _, _ in order]
    dvx_r = [mc[k]["gold2_vs_gt10"]["per_axis"]["vx"]["dv_rmse"] for k, _, _ in order]
    h8_r = [mc[k]["gold2_vs_gt10"]["horizons"]["H8"]["dvxy_rmse"] for k, _, _ in order]
    ax.bar(x - w, vx_r, width=w, label="v_x RMSE (m/s)", color="#1f77b4", alpha=0.88)
    ax.bar(x, dvx_r, width=w, label="Δv_x RMSE (m/s)", color="#d62728", alpha=0.88)
    ax.bar(x + w, h8_r, width=w, label="H8 Δv_xy RMSE", color="#2ca02c", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in order], fontsize=7.5)
    ax.set_ylabel("RMSE vs Independent LuMo GT (m/s)")
    ax.set_title("(a) Gold-2 REAL LuMo GT Error Breakdown")
    ax.legend(loc="upper right")

    # (b) All-4 LOSO CV Action Jacobian Cosine Similarity vs Optical GT
    ax = axes[1]
    w2 = 0.35
    cos_x = [mc[k]["all4_loso_ident"]["jac_W_act_cos_vs_gt_vx"] for k, _, _ in order]
    cos_y = [mc[k]["all4_loso_ident"]["jac_W_act_cos_vs_gt_vy"] for k, _, _ in order]
    ax.bar(x - w2 / 2, cos_x, width=w2, label="cos(W_act, W_GT) ∂Δv_x/∂a", color="#1f77b4", alpha=0.9)
    ax.bar(x + w2 / 2, cos_y, width=w2, label="cos(W_act, W_GT) ∂Δv_y/∂a", color="#ff7f0e", alpha=0.9)
    ax.axhline(0.90, color="k", ls=":", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in order], fontsize=7.5)
    ax.set_ylim(0.2, 1.05)
    ax.set_ylabel("Action Jacobian Weight Cosine Similarity")
    ax.set_title("(b) All-4 REAL LuMo LOSO: Action-to-Δv Jacobian Alignment")
    ax.legend(loc="lower right")

    # (c) Historical +6 kg SIM Noisy 200Hz Anchor
    ax = axes[2]
    svx = [sim[k]["val6k_vs_gt"]["per_axis"]["vx"]["rmse"] for k, _, _ in order]
    sdvx = [sim[k]["val6k_vs_gt"]["per_axis"]["vx"]["dv_rmse"] for k, _, _ in order]
    sh8 = [sim[k]["val6k_vs_gt"]["horizons"]["H8"]["dvxy_rmse"] for k, _, _ in order]
    ax.bar(x - w, svx, width=w, label="SIM v_x RMSE", color="#1f77b4", alpha=0.88)
    ax.bar(x, sdvx, width=w, label="SIM Δv_x RMSE", color="#d62728", alpha=0.88)
    ax.bar(x + w, sh8, width=w, label="SIM H8 Δv_xy RMSE", color="#2ca02c", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l, _ in order], fontsize=7.5)
    ax.set_ylabel("RMSE vs Exact MuJoCo GT (m/s)")
    ax.set_title("(c) +6 kg SIM Anchor (Noisy 200 Hz, Unfiltered GT)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_mocap_gt_estimator_tradeoff.png")
    plt.close(fig)


def fig7_rts_parameter_math_and_psd() -> None:
    mc = d["real_mocap_gt_benchmark"]["candidates"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # (a) U-shaped RTS sigma_vel trade-off vs independent LuMo GT
    rts_sweep = [
        ("RTS_orig", 0.05),
        ("RTS_light_s08_a35", 0.08),
        ("RTS_mid_s10_a25", 0.10),
        ("RTS_adapt_s15", 0.15),
        ("RTS_adapt_s25", 0.25),
        ("RTS_imu_s40", 0.40),
    ]
    sv = [s for _, s in rts_sweep]
    ax = axes[0]
    ax.plot(sv, [mc[k]["gold2_vs_gt10"]["per_axis"]["vx"]["rmse"] for k, _ in rts_sweep], "o-", lw=2, ms=6, label="v_x RMSE (low-freq drift)")
    ax.plot(sv, [mc[k]["gold2_vs_gt10"]["per_axis"]["vx"]["dv_rmse"] for k, _ in rts_sweep], "s-", lw=2, ms=6, label="Δv_x RMSE (high-freq noise)")
    ax.plot(sv, [mc[k]["gold2_vs_gt10"]["horizons"]["H8"]["dvxy_rmse"] for k, _ in rts_sweep], "^-", lw=2, ms=6, label="H8 Δv_xy RMSE")
    ax.axvline(0.15, color="r", ls="--", lw=1.0, alpha=0.7, label="Current s15 (σ_vel=0.15)")
    # Plot Comp_RTS_IMU_fc1p5 horizontal benchmark line
    c_h8 = mc["Comp_RTS_IMU_fc1p5"]["gold2_vs_gt10"]["horizons"]["H8"]["dvxy_rmse"]
    ax.axhline(c_h8, color="#1f77b4", ls=":", lw=1.5, label=f"Comp_fc1.5 H8 ({c_h8:.4f})")
    ax.set_xlabel("RTS Measurement Noise σ_vel (m/s)  [s15 = 0.15]")
    ax.set_ylabel("RMSE vs Gold-2 LuMo GT (m/s)")
    ax.set_title("(a) RTS Parameter Trade-off: Drift vs Kinematic Spikes")
    ax.legend(loc="upper right", fontsize=7.5)

    # (b) PSD Band Energy Ratio vs Gold-2 LuMo GT (vx)
    ax = axes[1]
    bands = ["0-2Hz", "2-5Hz", "5-12Hz"]
    xb = np.arange(len(bands))
    for k, lbl, col, mk in [
        ("E1_causal", "E1_causal (spiky!)", "#9467bd", "v--"),
        ("RTS_light_s08_a35", "RTS_s08_a35", "#e377c2", "s--"),
        ("RTS_adapt_s15", "RTS_adapt_s15 (Base)", "#d62728", "o-"),
        ("Comp_RTS_IMU_fc1p5", "Comp_fc1.5 (unfiltered)", "#1f77b4", "^-"),
        ("Comp_RTS_IMU_fc2p5_lp12", "Comp_fc2.5_lp12", "#2ca02c", "d-"),
    ]:
        vals = [mc[k]["gold2_vs_gt10"]["psd_bands"][b]["vx"] for b in bands]
        ax.plot(xb, vals, mk, lw=2.0, ms=6, color=col, label=lbl)
    ax.axhline(1.0, color="k", ls=":", lw=1.2)
    ax.set_xticks(xb)
    ax.set_xticklabels(bands)
    ax.set_ylabel("PSD Band Energy Ratio (Est / LuMo GT)")
    ax.set_title("(b) Velocity PSD Energy Fidelity (1.0 = Exact Match)")
    ax.legend(loc="upper left", fontsize=7.5)

    # (c) Transient regimes dvxy RMSE vs Gold-2 LuMo GT
    ax = axes[2]
    regs = [("startup_accel", "Startup\nAccel"), ("stop_decel", "Stop\nDecel"), ("high_dact_top10", "Top-10%\n|Δa|"), ("steady_cruise", "Steady\nCruise")]
    xr = np.arange(len(regs))
    w = 0.18
    for i, (k, lbl, col) in enumerate([
        ("E1_causal", "E1_causal", "#9467bd"),
        ("RTS_light_s08_a35", "RTS_s08", "#e377c2"),
        ("RTS_adapt_s15", "RTS_s15", "#d62728"),
        ("Comp_RTS_IMU_fc1p5", "Comp_fc1.5", "#1f77b4"),
        ("Comp_RTS_IMU_fc2p5_lp12", "Comp_2.5/lp12", "#2ca02c"),
    ]):
        vals = [mc[k]["gold2_vs_gt10"]["transients"][rk]["dvxy_rmse"] for rk, _ in regs]
        ax.bar(xr + (i - 2) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax.set_xticks(xr)
    ax.set_xticklabels([l for _, l in regs])
    ax.set_ylabel("Transient Δv_xy RMSE vs LuMo GT (m/s)")
    ax.set_title("(c) Startup / Stop / High-Δa Transient Accuracy")
    ax.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_rts_parameter_math_and_psd.png")
    plt.close(fig)


if __name__ == "__main__":
    fig6_mocap_gt_estimator_tradeoff()
    fig7_rts_parameter_math_and_psd()
    print(f"Generated fig6 & fig7 in {FIG_DIR}")
