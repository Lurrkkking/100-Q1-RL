#!/usr/bin/env python3
"""Generate publication-quality diagnostic figures for SIM_REAL_DYNAMICS_DATA_AUDIT.md."""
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

p1 = json.loads((OUT_DIR / "audit_part1_physics_timing_rts.json").read_text(encoding="utf-8"))
p1b = json.loads((OUT_DIR / "audit_part1b_real_e1_vs_rts.json").read_text(encoding="utf-8"))
p2 = json.loads((OUT_DIR / "audit_part2_identifiability_coverage.json").read_text(encoding="utf-8"))
p3 = json.loads((OUT_DIR / "audit_part3_causal_isolation.json").read_text(encoding="utf-8"))

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.fontsize": 8.5,
})


def fig1_timing_and_freq_response() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # (a) 200 Hz raw lag xcorr
    xc = p1["sec2_raw_200hz_q1bin"]["xcorr_200hz"]
    lags_ms = np.array(xc["dqtgt_to_ddq"]["lags_ticks_5ms"]) * 5.0
    ax = axes[0]
    ax.plot(lags_ms, xc["tau_pd_to_effort"]["leg_mean_across_joints"], "o-", ms=3, lw=1.8, label="REAL tau_pd -> effort (peak +5ms)")
    ax.plot(lags_ms, xc["dqtgt_to_deffort"]["leg_mean_across_joints"], "s-", ms=3, lw=1.8, label="REAL Δq_tgt -> Δeffort (peak +5ms)")
    ax.plot(lags_ms, xc["dqtgt_to_ddq"]["leg_mean_across_joints"], "^-", ms=3, lw=1.8, label="REAL Δq_tgt -> Δdq (peak +10ms)")
    ax.plot(lags_ms, xc["sim_h6_dqtgt_to_ddq"]["leg_mean_across_joints"], "d--", ms=3, lw=1.8, label="SIM h6 Δq_tgt -> Δdq (peak +5ms)")
    ax.axvline(0, color="k", ls=":", lw=1.0)
    ax.set_xlim(-30, 60)
    ax.set_xlabel("Lag (ms, 200 Hz = 5 ms/tick)")
    ax.set_ylabel("Mean Leg-12 Cross-Correlation r")
    ax.set_title("(a) 200 Hz Raw Hardware vs SIM Step Response")
    ax.legend(loc="upper right", fontsize=7.5)

    # (b) 50 Hz Frequency-band PD->Effort Gain
    bands = ["0-2Hz", "2-5Hz", "5-12Hz", "12-25Hz"]
    x = np.arange(len(bands))
    w = 0.2
    ax = axes[1]
    fr = p3["freq_resp_taupd_to_eff_legs12"]
    for i, (ds, lbl, col) in enumerate([
        ("h6_gt", "SIM h6_gt", "#1f77b4"),
        ("dg_gt", "SIM dg_gt", "#2ca02c"),
        ("real_train22", "REAL train22", "#d62728"),
        ("real_challenge10", "REAL challenge10", "#ff7f0e"),
    ]):
        vals = [fr[ds][b]["gain"] for b in bands]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Transfer Gain |H(f)| (tau_pd -> effort)")
    ax.set_title("(b) 50 Hz Actuator Gain Roll-off (Legs 12)")
    ax.legend(loc="upper right", fontsize=7.5)

    # (c) 50 Hz Frequency-band Phase Lag (0-2, 2-5, 5-12 Hz where coherence > 0.55)
    bands_p = ["0-2Hz", "2-5Hz", "5-12Hz"]
    xp = np.arange(len(bands_p))
    ax = axes[2]
    for ds, lbl, col, mk in [
        ("h6_gt", "SIM h6_gt", "#1f77b4", "o-"),
        ("dg_gt", "SIM dg_gt", "#2ca02c", "s-"),
        ("real_train22", "REAL train22", "#d62728", "^-"),
        ("real_challenge10", "REAL challenge10", "#ff7f0e", "d--"),
    ]:
        ph = [fr[ds][b]["phase_deg"] for b in bands_p]
        ax.plot(xp, ph, mk, lw=2.0, ms=6, color=col, label=lbl)
    ax.set_xticks(xp)
    ax.set_xticklabels(bands_p)
    ax.set_ylabel("Phase Lag (deg, negative = delayed)")
    ax.set_title("(c) 50 Hz Actuator Phase Lag (tau_pd -> effort)")
    ax.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_timing_and_freq_response.png")
    plt.close(fig)


def fig2_per_joint_actuator_physics() -> None:
    pj_sim = p1["sec2_sec4_50hz_physics"]["dg_gt"]["per_joint_physics"]
    pj_r22 = p1["sec2_sec4_50hz_physics"]["real_train22"]["per_joint_physics"]
    pj_r10 = p1["sec2_sec4_50hz_physics"]["real_challenge10"]["per_joint_physics"]
    joints = list(pj_sim.keys())
    short_j = [j.replace("_joint", "").replace("left_", "L_").replace("right_", "R_").replace("shoulder_", "sh_").replace("ankle_", "ank_") for j in joints]
    x = np.arange(len(joints))
    w = 0.27

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.6), sharex=True)

    # Top: PD -> Effort slope
    ax = axes[0]
    ax.bar(x - w, [pj_sim[j]["pd_act_to_eff_tp1_slope"] for j in joints], width=w, label="SIM dg_gt", color="#2ca02c", alpha=0.88)
    ax.bar(x, [pj_r22[j]["pd_act_to_eff_tp1_slope"] for j in joints], width=w, label="REAL train22", color="#d62728", alpha=0.88)
    ax.bar(x + w, [pj_r10[j]["pd_act_to_eff_tp1_slope"] for j in joints], width=w, label="REAL challenge10", color="#ff7f0e", alpha=0.88)
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_ylabel("OLS Slope (logged effort / ideal PD)")
    ax.set_title("Per-Joint Actuator Response: Ideal PD Torque -> Measured Effort Slope (All 22 DoFs)")
    ax.legend(loc="upper right")

    # Bottom: Effort -> ddq correlation
    ax = axes[1]
    ax.bar(x - w, [pj_sim[j]["corr_eff_tp1_ddq"] for j in joints], width=w, label="SIM dg_gt", color="#2ca02c", alpha=0.88)
    ax.bar(x, [pj_r22[j]["corr_eff_tp1_ddq"] for j in joints], width=w, label="REAL train22", color="#d62728", alpha=0.88)
    ax.bar(x + w, [pj_r10[j]["corr_eff_tp1_ddq"] for j in joints], width=w, label="REAL challenge10", color="#ff7f0e", alpha=0.88)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(short_j, rotation=42, ha="right", fontsize=8.5)
    ax.set_ylabel("Pearson r (effort[t+1] vs Δdq/dt)")
    ax.set_title("Per-Joint Torque-to-Acceleration Coupling: Measured Effort -> Joint Acceleration (All 22 DoFs)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_per_joint_actuator_physics.png")
    plt.close(fig)


def fig3_rts_quality_and_psd() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))

    # (a) Paired SIM GT vs E1 vs RTS (vx, vy, vz RMSE & dv_RMSE)
    ax = axes[0]
    cats = ["vx RMSE", "vy RMSE", "vz RMSE", "dvx RMSE", "dvy RMSE"]
    x = np.arange(len(cats))
    w = 0.25
    for i, (k, lbl, col) in enumerate([
        ("h6_e1_vs_gt", "SIM h6 E1 vs GT", "#9467bd"),
        ("h6_rts_vs_gt", "SIM h6 RTS vs GT", "#1f77b4"),
        ("dg_rts_vs_gt", "SIM dg RTS vs GT (noisy)", "#2ca02c"),
    ]):
        pa = p1["sec3_rts_quality"][k]["per_axis"]
        vals = [pa["vx"]["rmse"], pa["vy"]["rmse"], pa["vz"]["rmse"], pa["vx"]["dv_rmse_mps"], pa["vy"]["dv_rmse_mps"]]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("RMSE (m/s)")
    ax.set_title("(a) Paired SIM Reference: E1 vs RTS Error")
    ax.legend(loc="upper right", fontsize=8)

    # (b) PSD Energy Ratio across frequency bands (vx)
    ax = axes[1]
    bands = ["0-2Hz", "2-5Hz", "5-12Hz", "12-25Hz"]
    xb = np.arange(len(bands))
    ax.plot(xb, [p1["sec3_rts_quality"]["h6_rts_vs_gt"]["psd_bands"][b]["vx"]["energy_ratio_est_over_ref"] for b in bands],
            "o-", lw=2.0, ms=6, color="#1f77b4", label="SIM h6 RTS / GT (vx)")
    ax.plot(xb, [p1["sec3_rts_quality"]["dg_rts_vs_gt"]["psd_bands"][b]["vx"]["energy_ratio_est_over_ref"] for b in bands],
            "s-", lw=2.0, ms=6, color="#2ca02c", label="SIM dg RTS / GT (vx)")
    ax.plot(xb, [p1b["psd_ratio_rts_over_e1"][b]["vx"] for b in bands],
            "^-", lw=2.2, ms=7, color="#d62728", label="REAL c10 RTS / E1 (vx)")
    ax.plot(xb, [p1b["psd_ratio_rts_over_e1"][b]["vy"] for b in bands],
            "d--", lw=2.0, ms=6, color="#ff7f0e", label="REAL c10 RTS / E1 (vy)")
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(bands)
    ax.set_ylim(0.0, 1.35)
    ax.set_ylabel("PSD Band Energy Ratio")
    ax.set_title("(b) Velocity PSD Energy Retention Across Bands")
    ax.legend(loc="lower left", fontsize=8)

    # (c) Amplitude & dv_std retention comparison
    ax = axes[2]
    labels = ["SIM h6\nRTS/GT", "SIM dg\nRTS/GT", "REAL c10\nRTS/E1"]
    xc = np.arange(len(labels))
    vx_amp = [
        p1["sec3_rts_quality"]["h6_rts_vs_gt"]["per_axis"]["vx"]["amp_std_ratio"],
        p1["sec3_rts_quality"]["dg_rts_vs_gt"]["per_axis"]["vx"]["amp_std_ratio"],
        p1b["per_axis"]["vx"]["v_std_ratio_rts_over_e1"],
    ]
    dvx_amp = [
        p1["sec3_rts_quality"]["h6_rts_vs_gt"]["per_axis"]["vx"]["dv_amp_std_ratio"],
        p1["sec3_rts_quality"]["dg_rts_vs_gt"]["per_axis"]["vx"]["dv_amp_std_ratio"],
        p1b["per_axis"]["vx"]["dv_std_ratio_rts_over_e1"],
    ]
    dvy_amp = [
        p1["sec3_rts_quality"]["h6_rts_vs_gt"]["per_axis"]["vy"]["dv_amp_std_ratio"],
        p1["sec3_rts_quality"]["dg_rts_vs_gt"]["per_axis"]["vy"]["dv_amp_std_ratio"],
        p1b["per_axis"]["vy"]["dv_std_ratio_rts_over_e1"],
    ]
    w2 = 0.24
    ax.bar(xc - w2, vx_amp, width=w2, label="v_x std ratio", color="#1f77b4", alpha=0.88)
    ax.bar(xc, dvx_amp, width=w2, label="Δv_x std ratio", color="#d62728", alpha=0.88)
    ax.bar(xc + w2, dvy_amp, width=w2, label="Δv_y std ratio", color="#ff7f0e", alpha=0.88)
    ax.axhline(1.0, color="k", ls=":", lw=1.0)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Std Ratio (Est / Ref)")
    ax.set_title("(c) Single-Step Δv Amplitude Retention")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_rts_quality_and_psd.png")
    plt.close(fig)


def fig4_action_identifiability() -> None:
    s5 = p2["sec5_action_identifiability"]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # (a) ΔR² from adding action_t (B - A1) for dvx, dvy, ddq_legs12 across SIM vs REAL
    keys = [
        ("h6_gt_4tr_2te", "h6\nSIM_GT"),
        ("h6_rts_4tr_2te", "h6\nSIM_RTS"),
        ("base_gt_24tr_12te", "BASE\nSIM_GT"),
        ("dg_gt_24tr_12te", "D_grp\nSIM_GT"),
        ("dg_rts_24tr_12te", "D_grp\nSIM_RTS"),
        ("real_22tr_to_holdout4", "REAL\n->H4"),
        ("real_22tr_to_challenge10", "REAL\n->C10"),
    ]
    x = np.arange(len(keys))
    w = 0.26
    ax = axes[0]
    dr2_dvx = [s5[k]["ridge_h1"]["B_plus_action_t"]["metrics"]["dvx"]["r2"] - s5[k]["ridge_h1"]["A1_state_hist_prev_act"]["metrics"]["dvx"]["r2"] for k, _ in keys]
    dr2_dvy = [s5[k]["ridge_h1"]["B_plus_action_t"]["metrics"]["dvy"]["r2"] - s5[k]["ridge_h1"]["A1_state_hist_prev_act"]["metrics"]["dvy"]["r2"] for k, _ in keys]
    dr2_ddq = [s5[k]["ridge_h1"]["B_plus_action_t"]["metrics"]["ddq_vel_legs12"]["r2"] - s5[k]["ridge_h1"]["A1_state_hist_prev_act"]["metrics"]["ddq_vel_legs12"]["r2"] for k, _ in keys]
    ax.bar(x - w, dr2_dvx, width=w, label="ΔR²(Δv_x)", color="#d62728", alpha=0.9)
    ax.bar(x, dr2_dvy, width=w, label="ΔR²(Δv_y)", color="#ff7f0e", alpha=0.9)
    ax.bar(x + w, dr2_ddq, width=w, label="ΔR²(Δdq_legs12)", color="#1f77b4", alpha=0.9)
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8)
    ax.set_ylabel("Marginal ΔR² = R²(B) - R²(A1)")
    ax.set_title("(a) Action Marginal Explanatory Gain (H=1 Full-Session)")
    ax.legend(loc="upper right", fontsize=8)

    # (b) State-inertia A1 vs B vs State-Matched Shuffle (dv_xyz, Ridge H=1)
    ax = axes[1]
    a1_v = [s5[k]["ridge_h1"]["A1_state_hist_prev_act"]["metrics"]["dv_xyz"]["r2"] for k, _ in keys]
    b_v = [s5[k]["ridge_h1"]["B_plus_action_t"]["metrics"]["dv_xyz"]["r2"] for k, _ in keys]
    sh_v = [s5[k]["ridge_h1"]["B_state_matched_action_shuffle"]["metrics"]["dv_xyz"]["r2"] for k, _ in keys]
    ax.bar(x - w, a1_v, width=w, label="Model A1 (No action_t)", color="#7f7f7f", alpha=0.85)
    ax.bar(x, b_v, width=w, label="Model B (+action_t)", color="#2ca02c", alpha=0.88)
    ax.bar(x + w, sh_v, width=w, label="B + State-Matched Shuffle", color="#d62728", alpha=0.82)
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=8)
    ax.set_ylabel("Out-of-Session R² (Δv_xyz)")
    ax.set_title("(b) Inertia vs Action Sensitivity (State-Matched Shuffle)")
    ax.legend(loc="lower left", fontsize=7.5)

    # (c) Causal Isolation on REAL c10 (5-fold CV): Causal E1 vs Offline RTS
    ax = axes[2]
    e1 = p3["real_c10_5fold_cv_e1_dv"]
    rt = p3["real_c10_5fold_cv_rts_dv"]
    cats = ["Inertia R²\n(Model A1)", "Action ΔR²\n(Δv_x) ×10", "Action ΔR²\n(Δv_y) ×10"]
    xc = np.arange(len(cats))
    w3 = 0.32
    ax.bar(xc - w3 / 2, [e1["dv_xyz_A1_r2"], e1["dvx_delta_r2"] * 10, e1["dvy_delta_r2"] * 10], width=w3, label="REAL Causal E1 (Raw)", color="#1f77b4", alpha=0.9)
    ax.bar(xc + w3 / 2, [rt["dv_xyz_A1_r2"], rt["dvx_delta_r2"] * 10, rt["dvy_delta_r2"] * 10], width=w3, label="REAL Offline RTS", color="#d62728", alpha=0.9)
    for i, (v1, v2) in enumerate(zip(
        [e1["dv_xyz_A1_r2"], e1["dvx_delta_r2"], e1["dvy_delta_r2"]],
        [rt["dv_xyz_A1_r2"], rt["dvx_delta_r2"], rt["dvy_delta_r2"]],
    )):
        sc = 1.0 if i == 0 else 10.0
        ax.text(i - w3 / 2, v1 * sc + 0.015, f"{v1:.4f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w3 / 2, v2 * sc + 0.015, f"{v2:.4f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("R² (or 10× ΔR²)")
    ax.set_title("(c) Same 10 REAL Sessions: RTS Inflates Inertia & Cuts Δv_x ΔR² 15×")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_action_identifiability.png")
    plt.close(fig)


def fig5_coverage_neff_and_overlap() -> None:
    cov = p2["sec6_coverage_and_neff"]
    knn = p2["sec6_sim_real_knn_overlap"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.6))

    # (a) Valid frames vs N_eff (v_b & action) & tau_int
    ax = axes[0]
    ds_list = [
        ("h6_rts", "h6_rts\n(6 trj)"),
        ("dg_rts_36", "dg_rts\n(36 trj)"),
        ("real_train22", "REAL_tr22\n(22 sess)"),
        ("real_holdout4", "REAL_H4\n(4 sess)"),
        ("real_challenge10", "REAL_C10\n(10 sess)"),
    ]
    x = np.arange(len(ds_list))
    w = 0.25
    val_k = [cov[k]["valid_frames"] / 100.0 for k, _ in ds_list]  # in hundreds
    neff_v = [cov[k]["effective_independent_samples_neff"]["by_vb_acf"] for k, _ in ds_list]
    neff_a = [cov[k]["effective_independent_samples_neff"]["by_action_acf"] for k, _ in ds_list]
    ax.bar(x - w, val_k, width=w, label="Valid Frames / 100", color="#aec7e8")
    ax.bar(x, neff_a, width=w, label="N_eff (Action ACF)", color="#1f77b4")
    ax.bar(x + w, neff_v, width=w, label="N_eff (v_b ACF)", color="#d62728")
    for i, (k, _) in enumerate(ds_list):
        tau = cov[k]["autocorr_time_frames"]["v_b"]
        ax.text(i + w, neff_v[i] + 8, f"τ={tau:.0f}f", ha="center", va="bottom", fontsize=7.5, color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in ds_list])
    ax.set_ylabel("Count (Frames/100 or N_eff)")
    ax.set_title("(a) Raw Frames vs Effective Independent Sample Count N_eff")
    ax.legend(loc="upper right", fontsize=8)

    # (b) SIM <-> REAL Distribution Overlap (fraction inside Ref p95 kNN radius)
    ax = axes[1]
    flds = ["vb", "dq_leg", "eff_leg", "q_leg", "act", "z_fast", "z_slow"]
    xf = np.arange(len(flds))
    w2 = 0.26
    for i, (pk, lbl, col) in enumerate([
        ("real_train22_vs_dg_rts", "REAL_tr22 -> SIM dg_rts", "#d62728"),
        ("real_challenge10_vs_dg_rts", "REAL_C10 -> SIM dg_rts", "#ff7f0e"),
        ("real_challenge10_vs_real_train22", "REAL_C10 -> REAL_tr22", "#1f77b4"),
    ]):
        vals = [knn[pk][f]["qry_inside_ref_p95_frac"] * 100.0 for f in flds]
        ax.bar(xf + (i - 1) * w2, vals, width=w2, label=lbl, color=col, alpha=0.88)
    ax.set_xticks(xf)
    ax.set_xticklabels(flds)
    ax.set_ylim(0, 108)
    ax.set_ylabel("% Query Samples Inside Ref p95 kNN Radius")
    ax.set_title("(b) SIM <-> REAL & Cross-Load Distribution Overlap")
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_coverage_neff_and_overlap.png")
    plt.close(fig)


if __name__ == "__main__":
    fig1_timing_and_freq_response()
    fig2_per_joint_actuator_physics()
    fig3_rts_quality_and_psd()
    fig4_action_identifiability()
    fig5_coverage_neff_and_overlap()
    print(f"Generated 5 diagnostic figures in {FIG_DIR}")
