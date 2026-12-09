#!/usr/bin/env python3
"""Plotting Suite for the Continual Learning Forgetting Attribution Study.

Generates 4 publication-grade attribution figures in
`/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study/figures/`:
  1. fig1_post_wm_prediction_forgetting.png — Post-WM H1/H8/H24 errors on Old-6 per-preset, Hard Lat/Yaw Switch & Target
  2. fig2_exp1_exp2_replay_ratio_curves.png — Exp1 (PPO ratio) vs Exp2 (WM ratio & Both) ratio ablation curves
  3. fig3_per_condition_delta_heatmap.png   — Per-condition Delta vs D_group_10500 Baseline matrix across all 8 conditions
  4. fig4_pareto_and_exp3_attribution.png   — New-load vs Old-6 Pareto front + Exp3 Normal-SIM causal ladder
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STUDY_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/forgetting_attribution_study")
TABLE_DIR = STUDY_ROOT / "tables"
FIG_DIR = STUDY_ROOT / "figures"

OLD6_PRESETS = ["nominal", "friction_low", "friction_high", "torso_payload", "arm_payload", "leg_payload"]
COND_ORDER = [
    "unloaded",
    "old6_nominal",
    "old6_friction_low",
    "old6_friction_high",
    "old6_torso_payload",
    "old6_arm_payload",
    "old6_leg_payload",
    "rear_pendulum_2p5kg",
]
COND_SHORT = {
    "unloaded": "Unloaded\n(RS)",
    "old6_nominal": "Old6:\nNom",
    "old6_friction_low": "Old6:\nFricLo",
    "old6_friction_high": "Old6:\nFricHi",
    "old6_torso_payload": "Old6:\nTorso",
    "old6_arm_payload": "Old6:\nArm",
    "old6_leg_payload": "Old6:\nLeg",
    "rear_pendulum_2p5kg": "Target:\nRear2.5",
}


def plot_fig1_post_wm_forgetting(master: dict[str, Any]) -> Path:
    wm = master.get("post_wm_forgetting_audit", {})
    wm_order = [
        k for k in [
            "WM0_Base",
            "WM_RTS_50_50", "WM_RTS_70_30", "WM_RTS_80_20", "WM_RTS_90_10",
            "WM_CompJVP_50_50", "WM_CompJVP_70_30", "WM_CompJVP_80_20", "WM_CompJVP_90_10",
            "WM_IdealGT_PureOldGT_50_50", "WM_IdealGT_50_50", "WM_IdealGT_80_20",
            "WM_RealStyleGT_50_50", "WM_RealStyleGT_80_20",
        ] if k in wm
    ]
    short = [k.replace("WM_", "").replace("_PureOldGT", "\nPureGT").replace("_", "\n", 1) for k in wm_order]

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 10.4), dpi=160)
    x = np.arange(len(wm_order))

    # Panel A: Old-6 SIM_GT H1 / H8 / H24 vxy RMSE
    ax = axes[0, 0]
    w = 0.26
    h1 = [wm[k]["old6_gt_all"]["h1"]["vxy"] for k in wm_order]
    h8 = [wm[k]["old6_gt_all"]["h8"]["vxy"] for k in wm_order]
    h24 = [wm[k]["old6_gt_all"]["h24"]["vxy"] for k in wm_order]
    ax.bar(x - w, h1, w, label="Old-6 H1 vxy", color="#93c5fd")
    ax.bar(x, h8, w, label="Old-6 H8 vxy", color="#3b82f6")
    ax.bar(x + w, h24, w, label="Old-6 H24 vxy", color="#1d4ed8")
    ax.axhline(h24[0], color="#111827", linestyle="--", linewidth=1.0, label=f"WM0 Base H24 ({h24[0]:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.0, rotation=22, ha="right")
    ax.set_ylabel("Open-Loop Velocity Prediction RMSE (m/s)")
    ax.set_title("A. Post-WM Forgetting on Old-6 Validation (H1 / H8 / H24, Before Actor Update)")
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Hard Lateral/Yaw Switch Bank H8 & H24 (Ideal vs Real-Style)
    ax = axes[0, 1]
    w2 = 0.36
    hs_id24 = [wm[k]["hard_switch_ideal"]["h24"]["vxy"] for k in wm_order]
    hs_rs24 = [wm[k]["hard_switch_realstyle"]["h24"]["vxy"] for k in wm_order]
    ax.bar(x - w2 / 2, hs_id24, w2, label="Hard Lat/Yaw Switch H24 (Ideal SIM)", color="#10b981")
    ax.bar(x + w2 / 2, hs_rs24, w2, label="Hard Lat/Yaw Switch H24 (Real-Style)", color="#f59e0b")
    ax.axhline(hs_rs24[0], color="#b45309", linestyle="--", linewidth=1.0, label=f"WM0 HardSw RS ({hs_rs24[0]:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.0, rotation=22, ha="right")
    ax.set_ylabel("H24 vxy RMSE on Hard Switch Bank (m/s)")
    ax.set_title("B. Post-WM Error on Hard Lat-Reversal / Yaw-Switch States (Torso/HiFric/Arm)")
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Trade-off Scatter — Old-6 H24 vs Target 2.5 kg Holdout GT H24
    ax = axes[1, 0]
    c_offs = {
        "WM0_Base": (6, -3),
        "WM_RTS_50_50": (6, 2),
        "WM_CompJVP_50_50": (6, -8),
        "WM_RTS_70_30": (6, 4),
        "WM_CompJVP_70_30": (6, -10),
        "WM_RTS_80_20": (6, 5),
        "WM_CompJVP_80_20": (-52, -12),
        "WM_RTS_90_10": (6, 6),
        "WM_CompJVP_90_10": (-5, 8),
        "WM_IdealGT_PureOldGT_50_50": (-25, 7),
        "WM_IdealGT_50_50": (-10, -12),
        "WM_IdealGT_80_20": (5, 5),
        "WM_RealStyleGT_50_50": (-70, 5),
        "WM_RealStyleGT_80_20": (6, 3),
    }
    for k in wm_order:
        ox = wm[k]["old6_gt_all"]["h24"]["vxy"]
        ty = wm[k]["target_holdout_realstyle_gt"]["h24"]["vxy"]
        if k == "WM0_Base":
            col, mk = "#111827", "o"
        elif "WM_RTS_" in k:
            col, mk = "#dc2626", "s"
        elif "WM_CompJVP_" in k:
            col, mk = "#2563eb", "D"
        elif "IdealGT" in k:
            col, mk = "#10b981", "^"
        else:
            col, mk = "#9333ea", "P"
        ax.scatter(ox, ty, color=col, marker=mk, s=75, zorder=5)
        ax.annotate(k.replace("WM_", ""), (ox, ty), xytext=c_offs.get(k, (5, 3)), textcoords="offset points", fontsize=6.7, color=col)
    ax.set_xlim(0.0120, 0.0200)
    ax.set_xlabel("Old-6 SIM_GT H24 vxy RMSE (m/s) [Lower = Less WM Forgetting]")
    ax.set_ylabel("Target 2.5 kg Holdout GT H24 vxy RMSE (m/s) [Lower = Better New Fit]")
    ax.set_title("C. Post-WM Old-vs-New Prediction Frontier (Before Any Actor Training)")
    ax.grid(alpha=0.3)

    # Panel D: Per-Preset Old-6 H24 Relative Delta (%) vs WM0_Base Heatmap
    ax = axes[1, 1]
    base_p = wm["WM0_Base"]["old6_gt_per_preset"]
    show_k = [k for k in wm_order if k != "WM0_Base"]
    mat = np.zeros((len(show_k), len(OLD6_PRESETS)), dtype=np.float64)
    for i, k in enumerate(show_k):
        for j, pn in enumerate(OLD6_PRESETS):
            b0 = base_p[pn]["h24"]["vxy"]
            v1 = wm[k]["old6_gt_per_preset"][pn]["h24"]["vxy"]
            mat[i, j] = 100.0 * (v1 - b0) / max(b0, 1e-6)
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=-25.0, vmax=35.0, aspect="auto")
    ax.set_xticks(np.arange(len(OLD6_PRESETS)))
    ax.set_xticklabels([p.replace("_", "\n") for p in OLD6_PRESETS], fontsize=8)
    ax.set_yticks(np.arange(len(show_k)))
    ax.set_yticklabels([k.replace("WM_", "") for k in show_k], fontsize=7.5)
    for i in range(len(show_k)):
        for j in range(len(OLD6_PRESETS)):
            v = mat[i, j]
            ax.text(j, i, f"{v:+.1f}%", ha="center", va="center", fontsize=7.2, color=("white" if abs(v) > 22 else "#111827"), fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
    ax.set_title("D. Per-Preset Old-6 H24 Prediction Error Δ vs WM0_Base (%)")

    fig.suptitle("Independent Post-WM Prediction Forgetting Audit (Strict Freeze of Actor/Critic)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig1_post_wm_prediction_forgetting.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def _best_stage(gs: dict[str, Any], prefix: str, preferred: str = "it60") -> str | None:
    if f"{prefix}@{preferred}" in gs:
        return f"{prefix}@{preferred}"
    for cand in ("it60", "it120", "it30"):
        if f"{prefix}@{cand}" in gs:
            return f"{prefix}@{cand}"
    return None


def plot_fig2_ratio_ablations(master: dict[str, Any]) -> Path:
    gs = master["group_summary"]
    ratios = [50, 70, 80, 90]
    rtags = ["50_50", "70_30", "80_20", "90_10"]

    series_defs = [
        ("Exp1 RTS (Freeze WM50, tune PPO @it120)", "RTS", "exp1", "it120", "#ef4444", "o", "--"),
        ("Exp2 RTS (Tune WM, fix PPO50 @it120)", "RTS", "exp2_wm", "it120", "#f97316", "s", ":"),
        ("Exp2 RTS (Tune BOTH WM+PPO @it120)", "RTS", "exp2_both", "it120", "#991b1b", "P", "-"),
        ("Exp1 CompJVP (Freeze WM50, tune PPO @it120)", "CompJVP", "exp1", "it120", "#60a5fa", "^", "--"),
        ("Exp2 CompJVP (Tune WM, fix PPO50 @it120)", "CompJVP", "exp2_wm", "it120", "#0284c7", "v", ":"),
        ("Exp2 CompJVP (Tune BOTH WM+PPO @it120)", "CompJVP", "exp2_both", "it120", "#1e3a8a", "D", "-"),
    ]

    def _resolve(wlbl: str, mode: str, rt: str, stage: str) -> str | None:
        if rt == "50_50":
            k = f"{wlbl}_WM50_50_PPO50_50@{stage}"
            return k if k in gs else None
        if mode == "exp1":
            k = f"E1_{wlbl}_WM50_50_PPO{rt}@{stage}"
        elif mode == "exp2_wm":
            k = f"E2_{wlbl}_WM{rt}_PPO50_50@{stage}"
        else:
            k = f"E2_BOTH_{wlbl}_{rt}@{stage}"
        return k if k in gs else None

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.0), dpi=160)
    panels = [
        (axes[0, 0], "rs_old3_stress60", "fell_pct", "A. Real-Style Old-3 Stress 60 s Fall Rate (%) vs Old Ratio", "Fall Rate (%) [Lower = Better Retention]"),
        (axes[0, 1], "rs_tgt_key3", "vx_rmse_pen", "B. Real-Style Target 2.5 kg Key-3 (bwd30+rep30_ss) vx_pen vs Old Ratio", "Penalized vx RMSE (m/s) [Lower = Better Adaptation]"),
        (axes[1, 0], "rs_unl_rep30_bwd", "vx_rmse_pen", "C. Real-Style Unloaded 30 s Repeated Bwd Start-Stop vx_pen vs Old Ratio", "Penalized vx RMSE (m/s)"),
        (axes[1, 1], "ideal_old3_stress60", "fell_pct", "D. Ideal-SIM Old-3 Stress 60 s Fall Rate (%) [Same Command Transitions]", "Ideal-SIM Fall Rate (%)"),
    ]

    for ax, dom, mk, title, ylabel in panels:
        if "D_group_10500" in gs:
            bv = gs["D_group_10500"]["domains"][dom][mk]["mean"]
            if bv is not None:
                ax.axhline(bv, color="#111827", linestyle="-.", linewidth=1.2, label=f"Baseline ({bv:.3f})" if bv < 1 else f"Baseline ({bv:.1f}%)")
        if "WM0_PPO50_50@it60" in gs:
            wv = gs["WM0_PPO50_50@it60"]["domains"][dom][mk]["mean"]
            if wv is not None:
                ax.axhline(wv, color="#64748b", linestyle=":", linewidth=1.2, label=f"WM0-PPO@it60 ({wv:.3f})" if wv < 1 else f"WM0-PPO@it60 ({wv:.1f}%)")

        for lbl, wlbl, mode, stg, col, mkr, ls in series_defs:
            xs, ys, errs = [], [], []
            for r, rt in zip(ratios, rtags):
                gk = _resolve(wlbl, mode, rt, stg)
                if gk is None:
                    continue
                v = gs[gk]["domains"][dom][mk]["mean"]
                e = gs[gk]["domains"][dom][mk]["std_train"] or 0.0
                if v is not None:
                    xs.append(r); ys.append(v); errs.append(e)
            if xs:
                ax.errorbar(xs, ys, yerr=(errs if any(e > 0 for e in errs) else None), color=col, marker=mkr, linestyle=ls, linewidth=2.0, markersize=7, capsize=3, label=lbl)
        ax.set_xticks(ratios)
        ax.set_xticklabels(["50/50", "70/30", "80/20", "90/10"])
        ax.set_xlabel("Old / New Replay Ratio (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10, fontweight="bold")
        if dom == "rs_tgt_key3":
            ax.set_ylim(0.06, 0.42)
        elif dom == "ideal_old3_stress60":
            ax.set_ylim(-1.5, 30.0)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.8, ncol=2, loc=("upper left" if dom == "rs_tgt_key3" else "best"))

    fig.suptitle("Exp 1 (Frozen WM + PPO Ratio) vs Exp 2 (WM Ratio & Joint WM+PPO Ratio) Attribution Curves", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig2_exp1_exp2_replay_ratio_curves.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_delta_heatmap(master: dict[str, Any]) -> Path:
    deltas = master["per_condition_delta"]
    idx = {(r["group"], r["condition"]): r for r in deltas}

    # Curated canonical representative stage per experiment line so heatmap is crisp & readable
    candidates = [
        "WM0_PPO50_50@it120",
        "RTS_WM50_50_PPO50_50@it60",
        "RTS_WM50_50_PPO50_50@it120",
        "E1_RTS_WM50_50_PPO70_30@it120",
        "E1_RTS_WM50_50_PPO90_10@it120",
        "E2_RTS_WM90_10_PPO50_50@it60",
        "E2_BOTH_RTS_80_20@it120",
        "E2_BOTH_RTS_90_10@it120",
        "CompJVP_WM50_50_PPO50_50@it120",
        "E1_CompJVP_WM50_50_PPO90_10@it120",
        "E2_CompJVP_WM90_10_PPO50_50@it120",
        "E2_BOTH_CompJVP_80_20@it120",
        "E2_BOTH_CompJVP_90_10@it120",
        "E3_IdealGT_PureOldGT_50_50@it60",
        "E3_IdealGT_50_50@it60",
        "E3_IdealGT_50_50@it120",
        "E3_RealStyleGT_50_50@it60",
        "E3_RealStyleGT_80_20@it60",
        "E3_OrigDR_Resume@it10600",
        "E3_OrigDR_Resume@it10650",
    ]
    rows = [g for g in candidates if (g, "rear_pendulum_2p5kg") in idx]

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 9.6), dpi=160)
    for ax, (key, title, vmin, vmax, fmt) in zip(
        axes,
        [
            ("delta_fall_pct", "A. Δ Fall Rate vs D_group_10500 (pp) [Negative = Better]", -35.0, 35.0, "{:+.1f}"),
            ("rel_vx_pen_pct", "B. Rel. Δ Penalized vx RMSE vs D_group_10500 (%) [Negative = Better]", -60.0, 60.0, "{:+.1f}%"),
        ],
    ):
        mat = np.zeros((len(rows), len(COND_ORDER)), dtype=np.float64)
        for i, g in enumerate(rows):
            for j, c in enumerate(COND_ORDER):
                mat[i, j] = float(idx[(g, c)][key])
        im = ax.imshow(mat, cmap="RdYlGn_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(COND_ORDER)))
        ax.set_xticklabels([COND_SHORT[c] for c in COND_ORDER], fontsize=8)
        ax.set_yticks(np.arange(len(rows)))
        ax.set_yticklabels(rows, fontsize=7.6)
        ax.axvline(0.5, color="#111827", linewidth=1.4)
        ax.axvline(6.5, color="#111827", linewidth=1.4)
        for i in range(len(rows)):
            for j in range(len(COND_ORDER)):
                v = mat[i, j]
                col = "white" if abs(v) > 0.60 * vmax else "#111827"
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.3, fontweight="bold", color=col)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle("Forgetting Attribution Matrix: Per-Condition Delta vs D_group_10500 Baseline (Real-Style 200 Hz)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig3_per_condition_delta_heatmap.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig4_pareto_and_exp3(master: dict[str, Any]) -> Path:
    gs = master["group_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), dpi=160)

    # Panel A: New-Load Adaptation (Target Key-3 vx_pen) vs Old-6 Retention (Old-3 Stress 60 s Fall %) Pareto
    ax = axes[0]
    exp_styles = {
        "Baseline": ("#111827", "o", 110),
        "Ref_WM0": ("#64748b", "v", 95),
        "Reused_50_50": ("#dc2626", "s", 85),
        "Exp1_PPO_Ratio": ("#f97316", "^", 75),
        "Exp2_WM_Ratio": ("#2563eb", "D", 75),
        "Exp3_SimCont": ("#10b981", "P", 90),
        "Exp3_OrigDR": ("#9333ea", "*", 130),
    }
    plotted_exp = set()
    # Select curated representative groups for a clean, legible Pareto front
    pareto_show = [
        ("D_group_10500", "Base_10500", (8, 4)),
        ("WM0_PPO50_50@it120", "WM0@120", (-2, -15)),
        ("RTS_WM50_50_PPO50_50@it60", "RTS 50/50@60 (3s)", (8, -6)),
        ("RTS_WM50_50_PPO50_50@it120", "RTS 50/50@120 (3s)", (8, 5)),
        ("CompJVP_WM50_50_PPO50_50@it120", "CompJVP 50/50@120 (3s)", (6, -16)),
        ("E1_RTS_WM50_50_PPO70_30@it120", "E1:RTS PPO70/30 (3s)", (10, 14)),
        ("E1_CompJVP_WM50_50_PPO90_10@it120", "E1:CompJVP PPO90/10 (3s)", (10, 8)),
        ("E2_RTS_WM90_10_PPO50_50@it60", "E2:RTS WM90/PPO50", (-26, -15)),
        ("E2_CompJVP_WM90_10_PPO50_50@it120", "E2:CompJVP WM90/PPO50", (8, -11)),
        ("E2_BOTH_RTS_80_20@it120", "E2:BOTH RTS 80/20 (3s)", (-72, -16)),
        ("E2_BOTH_RTS_90_10@it120", "E2:BOTH RTS 90/10 (3s)", (14, 7)),
        ("E2_BOTH_CompJVP_80_20@it120", "E2:BOTH CompJVP 80/20 (3s)", (-42, 16)),
        ("E2_BOTH_CompJVP_90_10@it120", "E2:BOTH CompJVP 90/10 (3s)", (12, 2)),
        ("E3_IdealGT_50_50@it60", "E3:IdealGT 50/50@60 (3s)", (-40, 8)),
        ("E3_IdealGT_50_50@it120", "E3:IdealGT 50/50@120 (3s)", (-70, -14)),
        ("E3_RealStyleGT_50_50@it60", "E3:RS-GT 50/50@60 (3s)", (-42, 12)),
        ("E3_RealStyleGT_80_20@it60", "E3:RS-GT 80/20@60 (3s)", (8, 4)),
        ("E3_OrigDR_Resume@it10600", "E3:OrigDR@10600", (8, -8)),
        ("E3_OrigDR_Resume@it10650", "E3:OrigDR@10650", (8, -10)),
    ]
    for g, short_g, offs in pareto_show:
        if g not in gs:
            continue
        gd = gs[g]
        ox = gd["domains"]["rs_old3_stress60"]["fell_pct"]["mean"]
        ty = gd["domains"]["rs_tgt_key3"]["vx_rmse_pen"]["mean"]
        ex = gd["domains"]["rs_old3_stress60"]["fell_pct"]["std_train"] or 0.0
        ey = gd["domains"]["rs_tgt_key3"]["vx_rmse_pen"]["std_train"] or 0.0
        if ox is None or ty is None:
            continue
        col, mk, sz = exp_styles.get(gd["exp"], ("#334155", "o", 70))
        lbl = gd["exp"] if gd["exp"] not in plotted_exp else None
        plotted_exp.add(gd["exp"])
        ax.errorbar(ox, ty, xerr=(ex if ex > 0 else None), yerr=(ey if ey > 0 else None), fmt=mk, color=col, markersize=np.sqrt(sz), capsize=3, alpha=0.88, label=lbl, zorder=5)
        ax.annotate(
            short_g, (ox, ty), xytext=offs, textcoords="offset points",
            fontsize=6.5, color=col, fontweight=("bold" if "(3s)" in short_g or "Base" in short_g else "normal"),
            arrowprops=(dict(arrowstyle="-", color=col, lw=0.6, alpha=0.65) if abs(offs[0]) > 10 or abs(offs[1]) > 10 else None),
        )
    ax.set_xlim(-5.0, 108.0)
    ax.set_ylim(0.055, 0.485)

    ax.set_xlabel("Real-Style Old-3 Stress 60 s Fall Rate (%) [Lower = Better Old Retention]")
    ax.set_ylabel("Real-Style Target 2.5 kg Key-3 Penalized vx RMSE (m/s) [Lower = Better New Adapt]")
    ax.set_title("A. Pareto Front: New-Load Adaptation vs Old-Capability Retention (3-Seed Error Bars)", fontsize=10.2, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right")

    # Panel B: Experiment 3 Causal Ladder (Ideal vs Real-Style Distribution Shift vs Estimator Noise)
    ax = axes[1]
    ladder = [
        ("D_group_10500", "Baseline\n10500"),
        ("E3_OrigDR_Resume@it10600", "Orig-DR\n@10600"),
        ("E3_OrigDR_Resume@it10650", "Orig-DR\n@10650"),
        ("E3_IdealGT_50_50@it60", "IdealGT\n50/50@60"),
        ("E3_IdealGT_50_50@it120", "IdealGT\n50/50@120"),
        ("E3_RealStyleGT_50_50@it60", "RS-GT\n50/50@60"),
        ("E3_RealStyleGT_80_20@it60", "RS-GT\n80/20@60"),
        ("RTS_WM50_50_PPO50_50@it60", "RS-RTS\n50/50@60"),
        ("E2_BOTH_RTS_80_20@it120", "BOTH-RTS\n80/20@120"),
        ("E2_BOTH_CompJVP_90_10@it120", "BOTH-JVP\n90/10@120"),
    ]
    present = [(g, lb) for g, lb in ladder if g in gs]
    x = np.arange(len(present))
    w = 0.27
    rs_old = [gs[g]["domains"]["rs_old3_stress60"]["fell_pct"]["mean"] for g, _ in present]
    id_old = [gs[g]["domains"]["ideal_old3_stress60"]["fell_pct"]["mean"] for g, _ in present]
    rs_tgt = [gs[g]["domains"]["rs_tgt_key3"]["vx_rmse_pen"]["mean"] for g, _ in present]

    ax.bar(x - w / 2, id_old, w, color="#10b981", label="Old-3 60 s Fall % (Ideal SIM)")
    ax.bar(x + w / 2, rs_old, w, color="#ef4444", label="Old-3 60 s Fall % (Real-Style)")
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in present], fontsize=7.6)
    ax.set_ylabel("Old-3 Stress 60 s Fall Rate (%)")
    ax.set_ylim(0, max(max(rs_old + id_old) * 1.32, 30.0))
    ax.grid(axis="y", alpha=0.3)

    ax2 = ax.twinx()
    ax2.plot(x, rs_tgt, color="#1d4ed8", marker="D", linewidth=2.2, label="Target 2.5 kg Key-3 vx_pen (Real-Style)")
    for xi, tv in enumerate(rs_tgt):
        ax2.text(xi, tv + 0.010, f"{tv:.3f}", ha="center", va="bottom", fontsize=7.2, color="#1e3a8a", fontweight="bold")
    ax2.set_ylabel("Target 2.5 kg Key-3 Penalized vx RMSE (m/s)", color="#1d4ed8")
    ax2.set_ylim(0.05, max(rs_tgt) * 1.25)
    ax.set_title("B. Exp 3 Causal Ladder: Ideal-SIM-GT vs Real-Style-GT vs Real-Style-RTS", fontsize=10.5, fontweight="bold")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    fig.suptitle("Continual Learning Forgetting Attribution: Pareto Frontier & Distribution-Mismatch Causal Ladder", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_p = FIG_DIR / "fig4_pareto_and_exp3_attribution.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((TABLE_DIR / "attribution_results.json").read_text(encoding="utf-8"))
    print("Generating Forgetting Attribution figures...", flush=True)
    print(" ", plot_fig1_post_wm_forgetting(master), flush=True)
    print(" ", plot_fig2_ratio_ablations(master), flush=True)
    print(" ", plot_fig3_delta_heatmap(master), flush=True)
    print(" ", plot_fig4_pareto_and_exp3(master), flush=True)
    print("[ATTRIBUTION PLOTS COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
