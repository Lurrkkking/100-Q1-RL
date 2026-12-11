#!/usr/bin/env python3
"""Generate publication-quality figures for Step 1: PPO-WM Mechanism Fix & Same-Domain Replay."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STEP1_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix")
PPO_DIR = STEP1_ROOT / "checkpoints" / "ppo"
TABLE_DIR = STEP1_ROOT / "tables"
FIG_DIR = STEP1_ROOT / "figures"

GROUPS_ORDER = [
    "S1_IdealOld_Unmir_GlobalKL",
    "S1_SameDom_Unmir_GlobalKL",
    "S1_SameDom_Mir_GlobalKL",
    "S1_Core_RTS_MaxSubKL",
    "S1_Core_CompJVP_MaxSubKL",
    "S1_Abl_RTS_H48_CmdSw",
]
SHORT_LABELS = {
    "D_group_10500": "Base\n10500",
    "S1_IdealOld_Unmir_GlobalKL": "G1: Ideal\nUnmir GlobKL",
    "S1_SameDom_Unmir_GlobalKL": "G2: SameDom\nUnmir GlobKL",
    "S1_SameDom_Mir_GlobalKL": "G3: SameDom\nMir GlobKL",
    "S1_Core_RTS_MaxSubKL": "G4: Core RTS\nMaxSubKL",
    "S1_Core_CompJVP_MaxSubKL": "G5: Core Comp\nMaxSubKL",
    "S1_Abl_RTS_H48_CmdSw": "G6: RTS H48\n+CmdSw",
}
COLORS = {
    "D_group_10500": "#4d4d4d",
    "S1_IdealOld_Unmir_GlobalKL": "#8c564b",
    "S1_SameDom_Unmir_GlobalKL": "#ff7f0e",
    "S1_SameDom_Mir_GlobalKL": "#1f77b4",
    "S1_Core_RTS_MaxSubKL": "#2ca02c",
    "S1_Core_CompJVP_MaxSubKL": "#9467bd",
    "S1_Abl_RTS_H48_CmdSw": "#d62728",
}
SEEDS = (142, 1142, 2142)


def _load_ppo_logs() -> dict[str, list[list[dict[str, Any]]]]:
    out: dict[str, list[list[dict[str, Any]]]] = {}
    for g in GROUPS_ORDER:
        curves = []
        for s in SEEDS:
            mp = PPO_DIR / f"{g}_s{s}" / "train_meta.json"
            if mp.exists():
                d = json.loads(mp.read_text(encoding="utf-8"))
                if d.get("ppo_log"):
                    curves.append(d["ppo_log"])
        if curves:
            out[g] = curves
    return out


def plot_fig1_kl_lr_dynamics(ppo_logs: dict[str, list[list[dict[str, Any]]]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=160)
    show_groups = [
        ("S1_IdealOld_Unmir_GlobalKL", "G1: IdealOld GlobKL", "#8c564b", "-"),
        ("S1_SameDom_Mir_GlobalKL", "G3: SameDom Mir GlobKL", "#1f77b4", "-"),
        ("S1_Core_RTS_MaxSubKL", "G4: Core RTS MaxSubKL", "#2ca02c", "-"),
        ("S1_Core_CompJVP_MaxSubKL", "G5: Core Comp MaxSubKL", "#9467bd", "--"),
        ("S1_Abl_RTS_H48_CmdSw", "G6: H48+CmdSw MaxSubKL", "#d62728", ":"),
    ]

    # Panel 1: kl_old vs kl_new on G1 vs G3 (GlobalKL) vs G4 (MaxSubKL)
    ax = axes[0]
    for g, lbl, col, ls in (show_groups[0], show_groups[1], show_groups[2]):
        if g not in ppo_logs:
            continue
        iters = np.array([r["iter"] for r in ppo_logs[g][0]])
        ko = np.array([[r["kl_old"] for r in c] for c in ppo_logs[g]])
        kn = np.array([[r["kl_new"] for r in c] for c in ppo_logs[g]])
        ax.plot(iters, kn.mean(0), color=col, ls="-", lw=2.0, label=f"{lbl.split(':')[0]} kl_new")
        ax.fill_between(iters, kn.mean(0) - kn.std(0), kn.mean(0) + kn.std(0), color=col, alpha=0.12)
        ax.plot(iters, ko.mean(0), color=col, ls="--", lw=1.4, label=f"{lbl.split(':')[0]} kl_old")
    ax.axhline(0.008, color="black", ls="--", lw=1.0, alpha=0.65, label="desired_kl=0.008")
    ax.axhline(0.016, color="red", ls="--", lw=1.0, alpha=0.65, label="2x desired_kl=0.016")
    ax.set_title("A. Subset KL Separation (kl_new ≈ 7× kl_old, log scale)")
    ax.set_xlabel("PPO Iteration")
    ax.set_ylabel("Mini-batch Mean KL (log scale)")
    ax.set_yscale("log")
    ax.set_ylim(3e-3, 3.0)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")

    # Panel 2: actor_lr across all 5 shown groups
    ax = axes[1]
    for g, lbl, col, ls in show_groups:
        if g not in ppo_logs:
            continue
        iters = np.array([r["iter"] for r in ppo_logs[g][0]])
        lr = np.array([[r["actor_lr"] * 1e5 for r in c] for c in ppo_logs[g]])
        ax.plot(iters, lr.mean(0), color=col, ls=ls, lw=2.0, label=lbl)
        ax.fill_between(iters, lr.mean(0) - lr.std(0), lr.mean(0) + lr.std(0), color=col, alpha=0.14)
    ax.axhline(10.0, color="red", ls="--", lw=1.1, alpha=0.7, label="max_actor_lr = 1e-4")
    ax.axhline(1.0, color="gray", ls=":", lw=1.2, alpha=0.85, label="lr_min floor = 1e-5")
    ax.set_title("B. Adaptive Actor LR (Hits lr_min=1e-5 Floor)")
    ax.set_xlabel("PPO Iteration")
    ax.set_ylabel("Actor LR (× 1e-5)")
    ax.set_ylim(0.0, 11.2)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper right")

    # Panel 3: Old-Slot Action Anchor MSE (clear 2.5x separation: IdealOld vs SameDom)
    ax = axes[2]
    for g, lbl, col, ls in show_groups:
        if g not in ppo_logs:
            continue
        iters = np.array([r["iter"] for r in ppo_logs[g][0]])
        anc = np.array([[r["anchor_mse"] * 1e3 for r in c] for c in ppo_logs[g]])
        ax.plot(iters, anc.mean(0), color=col, ls=ls, lw=2.0, label=lbl)
        ax.fill_between(iters, anc.mean(0) - anc.std(0), anc.mean(0) + anc.std(0), color=col, alpha=0.14)
    ax.set_title("C. Old-Slot Action Anchor MSE (SameDom 2.5× Drift)")
    ax.set_xlabel("PPO Iteration")
    ax.set_ylabel("Old-Slot Action Anchor MSE (× 1e-3)")
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_kl_lr_dynamics.png", dpi=160)
    plt.close(fig)


def plot_fig2_ablation_ladder(master: dict[str, Any]) -> None:
    s10 = master["group_summary"]
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), dpi=160)
    x = np.arange(len(GROUPS_ORDER) + 1)
    labels = [SHORT_LABELS["D_group_10500"]] + [SHORT_LABELS[g] for g in GROUPS_ORDER]
    w = 0.36

    def _vals(stage: str, getter):
        means, stds, dots = [], [], []
        # Base
        m0, sd0, d0 = getter(s10["D_group_10500"])
        means.append(m0)
        stds.append(sd0)
        dots.append(d0)
        for g in GROUPS_ORDER:
            key = f"{g}@{stage}"
            if key in s10:
                m, sd, ds = getter(s10[key])
            else:
                m, sd, ds = 0.0, 0.0, []
            means.append(m)
            stds.append(sd)
            dots.append(ds)
        return np.array(means), np.array(stds), dots

    # Panel A: RS Old-3 60s fall rate
    ax = axes[0, 0]
    m60, sd60, d60 = _vals("it60", lambda e: (e["domains"]["rs_old3_stress60"]["fell_pct"]["mean"], e["domains"]["rs_old3_stress60"]["fell_pct"]["std_train"], list(e["domains"]["rs_old3_stress60"]["fell_pct"]["per_seed"].values())))
    m120, sd120, d120 = _vals("it120", lambda e: (e["domains"]["rs_old3_stress60"]["fell_pct"]["mean"], e["domains"]["rs_old3_stress60"]["fell_pct"]["std_train"], list(e["domains"]["rs_old3_stress60"]["fell_pct"]["per_seed"].values())))
    ax.bar(x - w / 2, m60, w, yerr=sd60, capsize=3, color="#6baed6", edgecolor="black", lw=0.6, label="@it60 (mean ± std_train)")
    ax.bar(x + w / 2, m120, w, yerr=sd120, capsize=3, color="#08519c", edgecolor="black", lw=0.6, label="@it120 (mean ± std_train)")
    for xi, (ds6, ds12) in enumerate(zip(d60, d120)):
        if ds6:
            ax.scatter([xi - w / 2] * len(ds6), ds6, color="black", s=16, zorder=5, alpha=0.75)
        if ds12:
            ax.scatter([xi + w / 2] * len(ds12), ds12, color="gold", edgecolor="black", lw=0.5, s=22, zorder=5)
    ax.axhline(3.0, color="red", ls="--", lw=1.3, label="Step 1 Gate <= 3.0%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Fall Rate (%)")
    ax.set_title("A. RS Old-3 60 s Stress Fall Rate (10 Eval Seeds × 3 Train Seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: RS Target Key-3 fall rate
    ax = axes[0, 1]
    m60, sd60, d60 = _vals("it60", lambda e: (e["domains"]["rs_tgt_key3"]["fell_pct"]["mean"], e["domains"]["rs_tgt_key3"]["fell_pct"]["std_train"], list(e["domains"]["rs_tgt_key3"]["fell_pct"]["per_seed"].values())))
    m120, sd120, d120 = _vals("it120", lambda e: (e["domains"]["rs_tgt_key3"]["fell_pct"]["mean"], e["domains"]["rs_tgt_key3"]["fell_pct"]["std_train"], list(e["domains"]["rs_tgt_key3"]["fell_pct"]["per_seed"].values())))
    ax.bar(x - w / 2, m60, w, yerr=sd60, capsize=3, color="#74c476", edgecolor="black", lw=0.6, label="@it60 (mean ± std_train)")
    ax.bar(x + w / 2, m120, w, yerr=sd120, capsize=3, color="#006d2c", edgecolor="black", lw=0.6, label="@it120 (mean ± std_train)")
    for xi, (ds6, ds12) in enumerate(zip(d60, d120)):
        if ds6:
            ax.scatter([xi - w / 2] * len(ds6), ds6, color="black", s=16, zorder=5, alpha=0.75)
        if ds12:
            ax.scatter([xi + w / 2] * len(ds12), ds12, color="gold", edgecolor="black", lw=0.5, s=22, zorder=5)
    ax.axhline(5.0, color="red", ls="--", lw=1.3, label="Step 1 Gate <= 5.0%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Fall Rate (%)")
    ax.set_title("B. RS Target (2.5 kg Rear Pendulum) Key-3 Fall Rate")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: Lateral Asymmetry (GPU Ideal & Real-Style Unloaded @it120)
    ax = axes[1, 0]
    mg, sdg, _ = _vals("it120", lambda e: (e.get("gpu_ideal", {}).get("gait_lat_asym_pct", 0.0), e.get("gpu_ideal", {}).get("gait_lat_asym_std_tr", 0.0), []))
    mr, sdr, _ = _vals("it120", lambda e: (e["symmetry"]["rs_unl_lat_asym_pct"]["mean"] or 0.0, e["symmetry"]["rs_unl_lat_asym_pct"]["std_train"] or 0.0, []))
    ax.bar(x - w / 2, mg, w, yerr=sdg, capsize=3, color="#9e9ac8", edgecolor="black", lw=0.6, label="GPU Ideal lat_asym (@it120)")
    ax.bar(x + w / 2, mr, w, yerr=sdr, capsize=3, color="#54278f", edgecolor="black", lw=0.6, label="Real-Style Unloaded lat_asym (@it120)")
    ax.axhline(3.0, color="red", ls="--", lw=1.3, label="Step 1 Gate <= 3.0%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Lateral Asymmetry (%)")
    ax.set_title("C. Gait Lateral Symmetry (GPU Ideal & Real-Style Unloaded)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel D: Unloaded 30s Backward |yaw| (deg/s)
    ax = axes[1, 1]
    y60, sy60, _ = _vals("it60", lambda e: (e["domains"]["rs_unl_bwd30"]["abs_bwd_yaw_deg_s"]["mean"] or 0.0, e["domains"]["rs_unl_bwd30"]["abs_bwd_yaw_deg_s"]["std_train"] or 0.0, []))
    y120, sy120, _ = _vals("it120", lambda e: (e["domains"]["rs_unl_bwd30"]["abs_bwd_yaw_deg_s"]["mean"] or 0.0, e["domains"]["rs_unl_bwd30"]["abs_bwd_yaw_deg_s"]["std_train"] or 0.0, []))
    ax.bar(x - w / 2, y60, w, yerr=sy60, capsize=3, color="#fdae6b", edgecolor="black", lw=0.6, label="@it60 |yaw| (mean ± std_train)")
    ax.bar(x + w / 2, y120, w, yerr=sy120, capsize=3, color="#d94801", edgecolor="black", lw=0.6, label="@it120 |yaw| (mean ± std_train)")
    ax.axhline(1.0, color="red", ls="--", lw=1.3, label="Step 1 Gate <= 1.0 deg/s")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("|Yaw Rate| (deg/s)")
    ax.set_title("D. RS Unloaded 30 s Backward |Yaw Drift|")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_ladder_and_gates.png", dpi=160)
    plt.close(fig)


def plot_fig3_pareto_and_variance(master: dict[str, Any]) -> None:
    s10 = master["group_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)

    # Panel A: Pareto scatter (RS Old-3 60s vs RS Target Key-3) with gate box
    ax = axes[0]
    ax.axvspan(0, 3.0, ymin=0, ymax=1.0, color="#c7e9c0", alpha=0.20)
    ax.fill_between([0, 3.0], 0, 5.0, color="#74c476", alpha=0.35, label="Step 1 PASS Box (Old3<=3%, TgtK3<=5%)")
    ax.axvline(3.0, color="green", ls="--", lw=1.0)
    ax.axhline(5.0, color="green", ls="--", lw=1.0)

    # Historical references from forgetting_attribution_study (80:20 & 90:10 on Ideal Old-6)
    hist_pts = [
        ("Prev RTS 80:20@it120", 15.6, 15.6),
        ("Prev CompJVP 90:10@it120", 22.2, 8.9),
        ("Prev CompJVP 80:20@it120", 13.3, 28.9),
    ]
    for lbl, ox, ty in hist_pts:
        ax.scatter(ox, ty, marker="x", s=70, color="#7f7f7f", zorder=4)
        ax.annotate(lbl, (ox, ty), textcoords="offset points", xytext=(5, 3), fontsize=7.5, color="#555555")

    # Baseline
    b = s10["D_group_10500"]
    bx = b["domains"]["rs_old3_stress60"]["fell_pct"]["mean"]
    by = b["domains"]["rs_tgt_key3"]["fell_pct"]["mean"]
    ax.scatter(bx, by, marker="*", s=160, color="black", zorder=6, label="D_group_10500 Base")

    for g in GROUPS_ORDER:
        for stg, mk, sz in (("it60", "o", 55), ("it120", "s", 75)):
            key = f"{g}@{stg}"
            if key not in s10:
                continue
            d = s10[key]["domains"]
            ox = d["rs_old3_stress60"]["fell_pct"]["mean"]
            ox_sd = d["rs_old3_stress60"]["fell_pct"]["std_train"]
            ty = d["rs_tgt_key3"]["fell_pct"]["mean"]
            ty_sd = d["rs_tgt_key3"]["fell_pct"]["std_train"]
            ax.errorbar(
                ox, ty, xerr=ox_sd, yerr=ty_sd, fmt=mk, markersize=np.sqrt(sz),
                color=COLORS[g], capsize=3, alpha=0.88,
                label=f"{SHORT_LABELS[g].replace(chr(10), ' ')} @{stg}" if stg == "it120" else None,
            )
            ax.annotate(f"{SHORT_LABELS[g].split(':')[0]}@{stg}", (ox, ty), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=COLORS[g])
    ax.set_xlabel("RS Old-3 60 s Fall Rate (%)  [Lower is Better]")
    ax.set_ylabel("RS Target Key-3 Fall Rate (%)  [Lower is Better]")
    ax.set_title("A. New-Old Pareto Frontier (3-Seed Mean ± std_train)")
    ax.set_xlim(left=-2.0, right=105.0)
    ax.set_ylim(bottom=-3.0, top=103.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    # Panel B: std_train vs std_eval decomposition on RS Old-3 60s & RS Target Key-3 (@it120)
    ax = axes[1]
    x = np.arange(len(GROUPS_ORDER))
    w = 0.20
    o3_tr = [s10[f"{g}@it120"]["domains"]["rs_old3_stress60"]["fell_pct"]["std_train"] for g in GROUPS_ORDER]
    o3_ev = [s10[f"{g}@it120"]["domains"]["rs_old3_stress60"]["fell_pct"]["std_eval"] for g in GROUPS_ORDER]
    tk_tr = [s10[f"{g}@it120"]["domains"]["rs_tgt_key3"]["fell_pct"]["std_train"] for g in GROUPS_ORDER]
    tk_ev = [s10[f"{g}@it120"]["domains"]["rs_tgt_key3"]["fell_pct"]["std_eval"] for g in GROUPS_ORDER]
    ax.bar(x - 1.5 * w, o3_tr, w, color="#08519c", label="Old-3 std_train")
    ax.bar(x - 0.5 * w, o3_ev, w, color="#9ecae1", label="Old-3 std_eval")
    ax.bar(x + 0.5 * w, tk_tr, w, color="#006d2c", label="Target Key-3 std_train")
    ax.bar(x + 1.5 * w, tk_ev, w, color="#a1d99b", label="Target Key-3 std_eval")
    ax.axhline(5.0, color="red", ls="--", lw=1.2, label="Old-3 std_train Gate <= 5.0%")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[g] for g in GROUPS_ORDER], fontsize=8)
    ax.set_ylabel("Standard Deviation (%)")
    ax.set_title("B. Variance Decomposition: std_train vs std_eval (@it120)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_pareto_and_variance_decomposition.png", dpi=160)
    plt.close(fig)


def plot_fig4_h48_gap_and_longhorizon(master: dict[str, Any]) -> None:
    s10 = master["group_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=160)

    # Panel A: Closed-loop imagined_vs_true_gap (H=24 & H=48) across all groups (@it120)
    ax = axes[0]
    keys = ["D_group_10500"] + [f"{g}@it120" for g in GROUPS_ORDER]
    lbls = [SHORT_LABELS["D_group_10500"]] + [SHORT_LABELS[g] for g in GROUPS_ORDER]
    x = np.arange(len(keys))
    w = 0.20
    g24_s = [s10[k].get("imagined_gap", {}).get("h24_signed_mean", 0.0) for k in keys]
    g24_a = [s10[k].get("imagined_gap", {}).get("h24_abs_mean", 0.0) for k in keys]
    g48_s = [s10[k].get("imagined_gap", {}).get("h48_signed_mean", 0.0) for k in keys]
    g48_a = [s10[k].get("imagined_gap", {}).get("h48_abs_mean", 0.0) for k in keys]
    ax.bar(x - 1.5 * w, g24_s, w, color="#6baed6", edgecolor="black", lw=0.5, label="H=24 Signed (WM - True)")
    ax.bar(x - 0.5 * w, g24_a, w, color="#2171b5", edgecolor="black", lw=0.5, label="H=24 Abs Gap")
    ax.bar(x + 0.5 * w, g48_s, w, color="#fc9272", edgecolor="black", lw=0.5, label="H=48 Signed (WM - True)")
    ax.bar(x + 1.5 * w, g48_a, w, color="#cb181d", edgecolor="black", lw=0.5, label="H=48 Abs Gap")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("Per-Step Return Gap (WM - True)")
    ax.set_title("A. Closed-Loop Imagined-vs-True Return Gap on Target 2.5 kg (@it120)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel B: Long-horizon 60s/120s fall rates (@it120)
    ax = axes[1]
    o6_60 = [s10[k]["domains"]["rs_old6_omni60"]["fell_pct"]["mean"] for k in keys]
    u_120 = [s10[k]["domains"]["rs_unl_long120"]["fell_pct"]["mean"] for k in keys]
    t_60 = [s10[k]["domains"]["rs_tgt_omni60"]["fell_pct"]["mean"] for k in keys]
    t_120 = [s10[k]["domains"]["rs_tgt_long120"]["fell_pct"]["mean"] for k in keys]
    ax.bar(x - 1.5 * w, o6_60, w, color="#3182bd", label="RS Old-6 60s")
    ax.bar(x - 0.5 * w, u_120, w, color="#31a354", label="RS Unloaded 120s")
    ax.bar(x + 0.5 * w, t_60, w, color="#756bb1", label="RS Target 60s")
    ax.bar(x + 1.5 * w, t_120, w, color="#e6550d", label="RS Target 120s")
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8)
    ax.set_ylabel("Fall Rate (%)")
    ax.set_title("B. Long-Horizon Closed-Loop Fall Rates (60 s & 120 s, @it120)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_h48_cmdsw_and_longhorizon.png", dpi=160)
    plt.close(fig)


def plot_fig5_samedom_root_cause(master: dict[str, Any], rc: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.2), dpi=160)
    wm_map = master.get("post_wm_audit", {})
    s10 = master["group_summary"]

    # Panel A: Open-loop RS Old-6 H=24 vxy RMSE vs z_fast Drift & Actor0 MSE
    base_wm_key = next((k for k in wm_map if "Base" in k or "10500" in k), "WM0_Base_Dgroup10500")
    fams = [base_wm_key, "WM_IdealOld_UnmirRTS", "WM_SameDom_UnmirRTS", "WM_SameDom_MirRTS", "WM_SameDom_MirComp"]
    flbls = ["Base\n10500", "WM IdealOld\n(G1)", "WM SameDom\nUnmir (G2)", "WM SameDom\nMirRTS (G3/4/6)", "WM SameDom\nMirComp (G5)"]
    rso6_h24 = []
    dz_fast = []
    a0_mse = []
    for f in fams:
        if f == base_wm_key:
            rso6_h24.append(wm_map[base_wm_key]["rs_old6_val"]["h24"]["vxy"])
            dz_fast.append(0.0)
            a0_mse.append(0.0)
        else:
            vals = [wm_map[f"{f}_s{s}"]["rs_old6_val"]["h24"]["vxy"] for s in SEEDS if f"{f}_s{s}" in wm_map]
            rso6_h24.append(float(np.mean(vals)))
            dz_fast.append(rc["weight_and_latent_drift"][f]["latent_and_actor0"]["rs_old6_val"]["dz_fast_l2"])
            a0_mse.append(rc["weight_and_latent_drift"][f]["latent_and_actor0"]["rs_old6_val"]["actor0_mse"] * 1e4)

    x = np.arange(len(fams))
    ax = axes[0]
    w = 0.36
    b1 = ax.bar(x - w / 2, rso6_h24, w, color="#3182bd", edgecolor="black", lw=0.6, label="RS Old-6 H=24 vxy RMSE (m/s)")
    ax.set_ylabel("Open-Loop H=24 vxy RMSE (m/s)", color="#08519c")
    ax.set_xticks(x)
    ax.set_xticklabels(flbls, fontsize=8)
    ax.set_title("A. Open-Loop vs Latent Drift Paradox (Post-WM)")
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, dz_fast, w, color="#e6550d", edgecolor="black", lw=0.6, alpha=0.88, label="||dz_fast||_2 Latent Drift")
    l3 = ax2.plot(x + w / 2, np.array(a0_mse) / 10.0, "ko-", lw=1.6, ms=5, label="Actor0 dAction MSE (×1e-3)")
    ax2.set_ylabel("||dz_fast||_2  &  Actor0 MSE (×1e-3)", color="#a63603")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="upper left")

    # Panel B: Zero-PPO (it0) -> it60 -> it120 RS Old-3 60s Fall Progression
    ax = axes[1]
    it0 = rc["post_wm_it0_closed_loop"]
    stages = [0, 60, 120]
    traj_specs = [
        ("G1: IdealOld (Unmir)", "WM_IdealOld_UnmirRTS", "S1_IdealOld_Unmir_GlobalKL", "#8c564b", "-o"),
        ("G2: SameDom (Unmir)", "WM_SameDom_UnmirRTS", "S1_SameDom_Unmir_GlobalKL", "#ff7f0e", "-s"),
        ("G4: Core RTS (MaxSubKL)", "WM_SameDom_MirRTS", "S1_Core_RTS_MaxSubKL", "#2ca02c", "-^"),
        ("G5: Core Comp (MaxSubKL)", "WM_SameDom_MirComp", "S1_Core_CompJVP_MaxSubKL", "#9467bd", "--D"),
    ]
    for lbl, fam, grp, col, fmt in traj_specs:
        y = [
            it0[fam]["rs_old3_fall_pct_mean"],
            s10[f"{grp}@it60"]["domains"]["rs_old3_stress60"]["fell_pct"]["mean"],
            s10[f"{grp}@it120"]["domains"]["rs_old3_stress60"]["fell_pct"]["mean"],
        ]
        ax.plot(stages, y, fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    ax.axhline(3.0, color="red", ls="--", lw=1.1, label="Step 1 Gate <= 3.0%")
    ax.set_xticks(stages)
    ax.set_xticklabels(["Post-WM\n(it0, 0 PPO)", "PPO-WM\nit60", "PPO-WM\nit120"])
    ax.set_ylabel("RS Old-3 60 s Fall Rate (%)")
    ax.set_title("B. RS Old-3 60 s: 0% at it0 -> PPO Exploitation")
    ax.set_ylim(-2, 102)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    # Panel C: Zero-PPO (it0) -> it60 -> it120 Target Bwd30 Survival (s)
    ax = axes[2]
    for lbl, fam, grp, col, fmt in traj_specs:
        y = [
            it0[fam]["rs_tgt_bwd30_surv_s_mean"],
            s10[f"{grp}@it60"]["domains"]["rs_tgt_bwd30"]["surv_s"]["mean"],
            s10[f"{grp}@it120"]["domains"]["rs_tgt_bwd30"]["surv_s"]["mean"],
        ]
        ax.plot(stages, y, fmt, color=col, lw=2.1, ms=6.5, label=lbl)
    b0_surv = s10["D_group_10500"]["domains"]["rs_tgt_bwd30"]["surv_s"]["mean"]
    ax.axhline(b0_surv, color="black", ls=":", lw=1.3, label=f"D_group_10500 Base ({b0_surv:.1f} s)")
    ax.set_xticks(stages)
    ax.set_xticklabels(["Post-WM\n(it0, 0 PPO)", "PPO-WM\nit60", "PPO-WM\nit120"])
    ax.set_ylabel("RS Target 2.5 kg Bwd-30 s Survival (s)")
    ax.set_title("C. Target Bwd-30 s: Immediate it0 Drop (2.3 s)")
    ax.set_ylim(0, 31)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_samedom_root_cause.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((TABLE_DIR / "step1_results.json").read_text(encoding="utf-8"))
    ppo_logs = _load_ppo_logs()
    plot_fig1_kl_lr_dynamics(ppo_logs)
    plot_fig2_ablation_ladder(master)
    plot_fig3_pareto_and_variance(master)
    plot_fig4_h48_gap_and_longhorizon(master)
    rc_p = STEP1_ROOT / "audit" / "samedom_root_cause_audit.json"
    if rc_p.exists():
        rc = json.loads(rc_p.read_text(encoding="utf-8"))
        plot_fig5_samedom_root_cause(master, rc)
        print(f"[OK] Saved 5 Step 1 figures to {FIG_DIR}", flush=True)
    else:
        print(f"[OK] Saved 4 Step 1 figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
