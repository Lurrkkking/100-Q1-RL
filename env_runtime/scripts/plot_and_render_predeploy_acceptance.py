#!/usr/bin/env python3
"""Plotting & Unified Closed-Loop Video Renderer for PPO-WM Pre-Deployment Acceptance Study.

Generates:
  Figures (`.../ppo_wm_predeploy_acceptance/figures/`):
    1. fig1_delta_heatmap_vs_baseline.png   — Per-condition Delta vs D_group_10500 heatmaps (all 8 conditions)
    2. fig2_pareto_new_vs_old_and_variance.png — New-load vs Old-6 Pareto, 120s stability, train vs eval variance, actuator load
    3. fig3_bwd_startstop_velocity_curves.png — 30 s repeated backward start-stop velocity tracking curves (unloaded & target)
    4. fig4_long120_attitude_and_stability.png — 120 s zero-reset attitude (Pitch/Roll) & pelvis height curves
    5. fig5_expanded_20seed_validation.png  — 20 paired-seed expanded stress verification summary
  Videos (`.../ppo_wm_predeploy_acceptance/videos/`):
    1. vid1_target_rep30_ss_bwd.mp4         — Rear 2.5 kg repeated backward start-stop (18 s continuous)
    2. vid2_unloaded_rep30_ss_bwd.mp4       — Unloaded repeated backward start-stop & yaw (18 s continuous)
    3. vid3_target_omni60_switch.mp4        — Rear 2.5 kg continuous omnidirectional switching (30 s continuous)
    4. vid4_old6_stress_omni60.mp4          — Hardest Old-6 dynamics continuous switching (24 s continuous)
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from run_ppo_wm_predeploy_acceptance import (
    ALL_CONDITIONS,
    CANDIDATE_ORDER,
    OLD6_CONDITIONS,
    OUT_ROOT,
    STAGE1_SEEDS,
    TABLE_DIR,
    TRACE_DIR,
    build_acceptance_mjmodel,
    build_checkpoint_specs,
    load_lightweight_policy,
    make_acceptance_schedule,
    paired_episode_seed,
)
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_pitch_roll_yaw,
    _quat_to_rotmat,
)

FIG_DIR = OUT_ROOT / "figures"
VID_DIR = OUT_ROOT / "videos"

GROUP_STYLE: dict[str, tuple[str, str, str]] = {
    "D_group_10500": ("#111827", "o", "-."),
    "WM0-PPO@it60": ("#64748b", "v", "--"),
    "Joint-RTS-PPO@it30": ("#f97316", "^", "-"),
    "Joint-RTS-PPO@it60": ("#dc2626", "s", "-"),
    "Joint-RTS-PPO@it120": ("#991b1b", "P", "-"),
    "Joint-Comp-JVP-PPO@it120": ("#2563eb", "D", "-"),
    "Joint-Comp-JVP-BPTT@s40": ("#059669", "X", ":"),
}

COND_SHORT: dict[str, str] = {
    "unloaded": "Unloaded\n(Real μ=0.62)",
    "old6_nominal": "Old6:\nNominal",
    "old6_friction_low": "Old6:\nFric Low",
    "old6_friction_high": "Old6:\nFric High",
    "old6_torso_payload": "Old6:\nTorso 1.8kg",
    "old6_arm_payload": "Old6:\nArm Payl",
    "old6_leg_payload": "Old6:\nLeg Payl",
    "rear_pendulum_2p5kg": "Target:\nRear 2.5kg",
}


def plot_fig1_delta_heatmap(master: dict[str, Any]) -> Path:
    deltas = master["delta_vs_baseline_stage1"]
    groups = [g for g in CANDIDATE_ORDER if g != "D_group_10500" and any(r["group"] == g for r in deltas)]
    conds = list(ALL_CONDITIONS)
    idx = {(r["group"], r["condition"]): r for r in deltas}

    panels = [
        ("delta_fall_pct", "A. Δ Fall Rate vs Baseline (pp) [Negative = Better]", "RdYlGn_r", -25.0, 25.0, "{:+.1f}"),
        ("rel_vx_rmse_pen_pct", "B. Rel. Δ Penalized vx RMSE vs Baseline (%) [Negative = Better]", "RdYlGn_r", -50.0, 50.0, "{:+.1f}%"),
        ("delta_p99_pitch_deg", "C. Δ P99 |Pitch| vs Baseline (deg) [Negative = Better]", "RdYlGn_r", -15.0, 15.0, "{:+.1f}°"),
        ("delta_action_rate_l2", "D. Δ 50 Hz Action Rate ||Δa||₂ vs Baseline [Negative = Smoother]", "RdYlGn_r", -0.10, 0.10, "{:+.3f}"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.6), dpi=160)
    for ax, (key, title, cmap, vmin, vmax, fmt) in zip(axes.flat, panels):
        mat = np.zeros((len(groups), len(conds)), dtype=np.float64)
        for i, g in enumerate(groups):
            for j, c in enumerate(conds):
                mat[i, j] = float(idx[(g, c)][key])
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels([COND_SHORT[c] for c in conds], fontsize=8)
        ax.set_yticks(np.arange(len(groups)))
        ax.set_yticklabels(groups, fontsize=8.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        # Visual vertical separators between unloaded | old6 | target
        ax.axvline(0.5, color="#1f2937", linewidth=1.6)
        ax.axvline(6.5, color="#1f2937", linewidth=1.6)
        for i in range(len(groups)):
            for j in range(len(conds)):
                val = mat[i, j]
                norm = abs(val) / max(abs(vmax), 1e-6)
                txt_col = "white" if norm > 0.62 else "#111827"
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8, fontweight="bold", color=txt_col)
        fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)

    fig.suptitle(
        "Pre-Deployment Acceptance: Per-Condition Delta vs D_group_10500 Baseline (Stage 1: 5 Paired Eval Seeds × All Train Seeds)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig1_delta_heatmap_vs_baseline.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_pareto_and_variance(master: dict[str, Any]) -> Path:
    cs = master["candidate_summary_stage1"]
    groups = [g for g in CANDIDATE_ORDER if g in cs]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), dpi=160)

    # Panel A: New-Load Adaptation (Target Pen vx RMSE) vs Old-6 Retention (Old-6 Pen vx RMSE) Pareto
    ax = axes[0, 0]
    for g in groups:
        col, mk, _ = GROUP_STYLE[g]
        d_old = cs[g]["domains"]["old6_all"]["vx_rmse_pen"]
        d_tgt = cs[g]["domains"]["target_all"]["vx_rmse_pen"]
        f_old = cs[g]["domains"]["old6_all"]["fell_pct"]["mean"]
        f_tgt = cs[g]["domains"]["target_all"]["fell_pct"]["mean"]
        ax.errorbar(
            d_old["mean"], d_tgt["mean"],
            xerr=d_old["std_train"] if d_old["std_train"] > 0 else None,
            yerr=d_tgt["std_train"] if d_tgt["std_train"] > 0 else None,
            fmt=mk, color=col, markersize=9, elinewidth=1.6, capsize=3.5,
            label=f"{g} (oldF={f_old:.1f}%, tgtF={f_tgt:.1f}%)",
        )
        # Plot individual train seeds as small translucent dots
        for ts in d_old["per_train_seed"]:
            if ts in d_tgt["per_train_seed"] and len(d_old["per_train_seed"]) > 1:
                ax.scatter(d_old["per_train_seed"][ts], d_tgt["per_train_seed"][ts], color=col, s=22, alpha=0.45, zorder=2)
    b_old = cs["D_group_10500"]["domains"]["old6_all"]["vx_rmse_pen"]["mean"]
    b_tgt = cs["D_group_10500"]["domains"]["target_all"]["vx_rmse_pen"]["mean"]
    ax.axvline(b_old, color="#374151", linestyle=":", linewidth=1.0)
    ax.axhline(b_tgt, color="#374151", linestyle=":", linewidth=1.0)
    ax.set_xlabel("Old-6 Dynamics Penalized vx RMSE (m/s) [Lower = Better Retention]")
    ax.set_ylabel("Target Rear 2.5 kg Penalized vx RMSE (m/s) [Lower = Better Adaptation]")
    ax.set_title("A. Pareto Front: New-Load Adaptation vs Old-6 Capability Retention (Errorbar = Train-Seed Std)")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.3)

    # Panel B: 120s Long-Horizon Stability (Target 120s Fall % vs Unloaded 120s Fall % & Surv Time)
    ax = axes[0, 1]
    x = np.arange(len(groups))
    w = 0.36
    u_surv = [cs[g]["domains"]["unloaded_long120"]["surv_s"]["mean"] for g in groups]
    t_surv = [cs[g]["domains"]["target_long120"]["surv_s"]["mean"] for g in groups]
    u_fall = [cs[g]["domains"]["unloaded_long120"]["fell_pct"]["mean"] for g in groups]
    t_fall = [cs[g]["domains"]["target_long120"]["fell_pct"]["mean"] for g in groups]
    b1 = ax.bar(x - w / 2, u_surv, w, label="Unloaded 120 s Mean Survival (s)", color="#3b82f6")
    b2 = ax.bar(x + w / 2, t_surv, w, label="Target 2.5 kg 120 s Mean Survival (s)", color="#ef4444")
    for rects, fls in ((b1, u_fall), (b2, t_fall)):
        for rect, fl in zip(rects, fls):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5, f"F:{fl:.0f}%", ha="center", va="bottom", fontsize=7.2)
    ax.axhline(120.0, color="#16a34a", linestyle="--", linewidth=1.1, label="Full 120 s Target")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=7.6)
    ax.set_ylabel("Mean Continuous Survival Time (s) [Label = Fall %]")
    ax.set_ylim(0, 145)
    ax.set_title("B. 120 s Zero-Reset Long-Horizon Survival (Unloaded & Target 2.5 kg)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Cross-Seed Consistency on Unloaded rep30_ss_bwd vx RMSE & steady30_bwd04 Yaw Drift
    ax = axes[1, 0]
    w2 = 0.36
    bwd_vx = [cs[g]["domains"]["unloaded_rep30_bwd"]["vx_rmse_pen"]["mean"] for g in groups]
    bwd_tr = [cs[g]["domains"]["unloaded_rep30_bwd"]["vx_rmse_pen"]["std_train"] for g in groups]
    bwd_ev = [cs[g]["domains"]["unloaded_rep30_bwd"]["vx_rmse_pen"]["std_eval"] for g in groups]
    ax.bar(x - w2 / 2, bwd_vx, w2, yerr=bwd_tr, capsize=3, color="#f59e0b", label="Unl. rep30_ss_bwd vx RMSE (±train std)")
    # Overlay individual train seeds
    for xi, g in enumerate(groups):
        pts = list(cs[g]["domains"]["unloaded_rep30_bwd"]["vx_rmse_pen"]["per_train_seed"].values())
        ax.scatter([xi - w2 / 2] * len(pts), pts, color="#78350f", s=22, zorder=5)
    ax.set_ylabel("Unloaded rep30_ss_bwd Penalized vx RMSE (m/s)", color="#b45309")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=7.6)
    ax.set_ylim(0, max(bwd_vx) * 1.42)
    ax.grid(axis="y", alpha=0.3)

    ax2 = ax.twinx()
    yaws = [cs[g]["domains"]["unloaded_bwd30"]["bwd_yaw_deg_s"]["mean"] for g in groups]
    yaw_tr = [cs[g]["domains"]["unloaded_bwd30"]["bwd_yaw_deg_s"]["std_train"] for g in groups]
    ax2.bar(x + w2 / 2, yaws, w2, yerr=yaw_tr, capsize=3, color="#6366f1", alpha=0.78, label="Unl. 30s bwd Yaw Drift (deg/s, ±train std)")
    for xi, g in enumerate(groups):
        pts = list(cs[g]["domains"]["unloaded_bwd30"]["bwd_yaw_deg_s"]["per_train_seed"].values())
        ax2.scatter([xi + w2 / 2] * len(pts), pts, color="#1e1b4b", s=22, zorder=5)
    ax2.axhline(0.0, color="#312e81", linewidth=0.8)
    ax2.set_ylabel("Unloaded 30 s Backward Signed Yaw Drift (deg/s)", color="#4338ca")
    ax.set_title("C. Unloaded Backward Start-Stop & 30 s Yaw Drift (Dots = Individual Train Seeds)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper left")

    # Panel D: Train-Seed Std vs Eval-Seed Std Decomposition + Actuator Stress (Action Rate & Torque Sat)
    ax = axes[1, 1]
    ar_tgt = [cs[g]["domains"]["target_all"]["action_rate_l2_mean"]["mean"] for g in groups]
    ar_old = [cs[g]["domains"]["old6_all"]["action_rate_l2_mean"]["mean"] for g in groups]
    ts_tgt = [cs[g]["domains"]["target_all"]["torque_sat_rate_pct"]["mean"] for g in groups]
    ax.bar(x - w2 / 2, ar_old, w2, color="#14b8a6", label="Old-6 Action Rate L2")
    ax.bar(x + w2 / 2, ar_tgt, w2, color="#0f766e", label="Target 2.5 kg Action Rate L2")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=7.6)
    ax.set_ylabel("Mean 50 Hz Action Rate ||Δa||₂")
    ax.set_ylim(0, max(max(ar_tgt), max(ar_old)) * 1.38)
    ax.grid(axis="y", alpha=0.3)

    ax3 = ax.twinx()
    ax3.plot(x, ts_tgt, color="#dc2626", marker="o", linewidth=2.2, label="Target Torque Sat Rate (%)")
    for xi, tv in enumerate(ts_tgt):
        ax3.text(xi, tv + 0.0025, f"{tv:.3f}%", ha="center", va="bottom", fontsize=7.5, color="#b91c1c", fontweight="bold")
    ax3.set_ylabel("Target Torque Saturation Rate (% joint-steps ≥95%)", color="#dc2626")
    ax3.set_ylim(-0.003, max(max(ts_tgt) * 2.2, 0.045))
    ax.set_title("D. Deployment Hardware Smoothness: Action Rate & Torque Saturation")
    h1, l1 = ax.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h3, l1 + l3, fontsize=7.6, loc="upper left")

    fig.tight_layout()
    out_p = FIG_DIR / "fig2_pareto_new_vs_old_and_variance.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def _load_trace(ckpt_id: str, prefix: str) -> dict[str, np.ndarray] | None:
    p = TRACE_DIR / f"traces_{ckpt_id}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    out = {}
    for k in z.files:
        if k.startswith(prefix):
            out[k[len(prefix) :]] = z[k]
    return out if out else None


def plot_fig3_bwd_startstop_curves(specs: list[Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.6), dpi=160)
    by_grp = {}
    for sp in specs:
        by_grp.setdefault(sp.group, []).append(sp.ckpt_id)

    # Top row: Target 2.5 kg rep30_ss_bwd (Left: Group mean +/- eval envelope; Right: 3-seed overlay of RTS-it60 & Comp-JVP-it120)
    # Bottom row: Unloaded rep30_ss_bwd (Left: Group mean +/- eval envelope; Right: 3-seed overlay + yaw comparison)
    for row_i, (cond, c_lbl) in enumerate([("rear_pendulum_2p5kg", "Target Rear 2.5 kg"), ("unloaded", "Unloaded (Real-Style)")]):
        ax_l = axes[row_i, 0]
        ax_r = axes[row_i, 1]
        cmds, n_steps = make_acceptance_schedule("rep30_ss", "rep30_ss_bwd")
        t_cmd = np.arange(0, n_steps, 5) * 0.02
        cmd_vx = cmds[::5, 0]
        ax_l.plot(t_cmd, cmd_vx, color="#000000", linestyle="--", linewidth=1.6, label="Command vx (-0.40 m/s)", zorder=10)
        ax_r.plot(t_cmd, cmd_vx, color="#000000", linestyle="--", linewidth=1.6, label="Command vx (-0.40 m/s)", zorder=10)

        # Left panel: representative candidates averaged over all train seeds x 5 paired eval seeds
        show_groups = [
            "D_group_10500",
            "WM0-PPO@it60",
            "Joint-RTS-PPO@it30",
            "Joint-RTS-PPO@it60",
            "Joint-RTS-PPO@it120",
            "Joint-Comp-JVP-PPO@it120",
            "Joint-Comp-JVP-BPTT@s40",
        ]
        for g in show_groups:
            col, _, ls = GROUP_STYLE[g]
            curves = []
            for cid in by_grp.get(g, []):
                for s in STAGE1_SEEDS:
                    tr = _load_trace(cid, f"{cond}__rep30_ss__rep30_ss_bwd__s{s}__")
                    if tr is None:
                        continue
                    arr = np.full(len(t_cmd), np.nan, dtype=np.float64)
                    L = min(len(arr), len(tr["vx"]))
                    arr[:L] = tr["vx"][:L]
                    curves.append(arr)
            if not curves:
                continue
            mat = np.vstack(curves)
            with np.errstate(all="ignore"):
                mu = np.nanmean(mat, axis=0)
                sd = np.nanstd(mat, axis=0)
            n_alive_end = int(np.sum(~np.isnan(mat[:, -1])))
            lw = 2.1 if g in ("Joint-RTS-PPO@it60", "Joint-Comp-JVP-PPO@it120", "D_group_10500") else 1.4
            ax_l.plot(t_cmd, mu, color=col, linestyle=ls, linewidth=lw, label=f"{g} ({n_alive_end}/{len(curves)} surv)")
            if g in ("Joint-RTS-PPO@it60", "Joint-Comp-JVP-PPO@it120"):
                ax_l.fill_between(t_cmd, mu - sd, mu + sd, color=col, alpha=0.14)
        ax_l.set_title(f"{'A' if row_i == 0 else 'C'}. {c_lbl}: 30 s Repeated Backward Start-Stop (Group Mean Across Paired Seeds)")
        ax_l.set_xlabel("Time (s)")
        ax_l.set_ylabel("Body vx (m/s)")
        ax_l.set_ylim(-0.62, 0.25)
        ax_l.legend(fontsize=7.2, ncol=2, loc="lower left")
        ax_l.grid(alpha=0.3)

        # Right panel: zoom into cycles 1 & 5 (or full 30s) per-train-seed curves for RTS@it60 & RTS@it120 & Comp-JVP@it120
        seed_styles = {142: "-", 1142: "--", 2142: ":"}
        for g, col in [("Joint-RTS-PPO@it60", "#dc2626"), ("Joint-RTS-PPO@it120", "#991b1b"), ("Joint-Comp-JVP-PPO@it120", "#2563eb")]:
            for cid in by_grp.get(g, []):
                ts = int(cid.split("_s")[-1])
                curves = []
                for s in STAGE1_SEEDS:
                    tr = _load_trace(cid, f"{cond}__rep30_ss__rep30_ss_bwd__s{s}__")
                    if tr is None:
                        continue
                    arr = np.full(len(t_cmd), np.nan, dtype=np.float64)
                    L = min(len(arr), len(tr["vx"]))
                    arr[:L] = tr["vx"][:L]
                    curves.append(arr)
                if curves:
                    with np.errstate(all="ignore"):
                        mu = np.nanmean(np.vstack(curves), axis=0)
                    ax_r.plot(t_cmd, mu, color=col, linestyle=seed_styles.get(ts, "-"), linewidth=1.4, alpha=0.88, label=f"{g.replace('Joint-', '')} s{ts}")
        ax_r.set_title(f"{'B' if row_i == 0 else 'D'}. {c_lbl}: Per-Train-Seed Consistency (5-Eval-Seed Mean per Train Seed)")
        ax_r.set_xlabel("Time (s)")
        ax_r.set_ylabel("Body vx (m/s)")
        ax_r.set_ylim(-0.62, 0.25)
        ax_r.legend(fontsize=7.0, ncol=3, loc="lower left")
        ax_r.grid(alpha=0.3)

    fig.suptitle("30 s Repeated Backward Start-Stop Velocity Tracking Curves (5 Full Cycles, Zero Reset)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig3_bwd_startstop_velocity_curves.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig4_long120_attitude(specs: list[Any]) -> Path:
    # Seed 9001 full 120s zero-reset traces for seed142 representative of each group
    rep_ckpts = {
        "D_group_10500": "D_group_10500",
        "WM0-PPO@it60": "WM0-PPO@it60_s142",
        "Joint-RTS-PPO@it30": "Joint-RTS-PPO@it30_s142",
        "Joint-RTS-PPO@it60": "Joint-RTS-PPO@it60_s142",
        "Joint-RTS-PPO@it120": "Joint-RTS-PPO@it120_s142",
        "Joint-Comp-JVP-PPO@it120": "Joint-Comp-JVP-PPO@it120_s142",
        "Joint-Comp-JVP-BPTT@s40": "Joint-Comp-JVP-BPTT@s40_s142",
    }

    fig, axes = plt.subplots(3, 2, figsize=(16.5, 11.5), dpi=160, sharex=True)
    cols_cfg = [
        ("rear_pendulum_2p5kg", "long120_mixed", "Target 2.5 kg — 120 s Mixed Omni"),
        ("rear_pendulum_2p5kg", "long120_bwd_stress", "Target 2.5 kg — 120 s Backward Endurance Stress"),
    ]
    row_metrics = [
        ("pitch_deg", "Body Pitch (deg)", (-35, 35), True),
        ("roll_deg", "Body Roll (deg)", (-25, 25), False),
        ("z_m", "Pelvis Height z (m)", (0.21, 0.48), False),
    ]

    for ci, (cond, reg, ctitle) in enumerate(cols_cfg):
        for ri, (mkey, ylabel, ylim, show_leg) in enumerate(row_metrics):
            ax = axes[ri, ci]
            for g, cid in rep_ckpts.items():
                tr = _load_trace(cid, f"{cond}__long120__{reg}__s{STAGE1_SEEDS[0]}__")
                if tr is None:
                    continue
                col, mk, ls = GROUP_STYLE[g]
                t = tr["t"]
                y = tr[mkey]
                fell = bool(int(tr["fell"][0]))
                surv = float(tr["surv_s"][0])
                lw = 1.6 if g in ("Joint-RTS-PPO@it60", "Joint-Comp-JVP-PPO@it120", "Joint-Comp-JVP-BPTT@s40") else 1.1
                lbl = f"{g} ({surv:.0f}s{' FALL' if fell else ''})"
                ax.plot(t, y, color=col, linestyle=ls, linewidth=lw, alpha=0.88, label=lbl)
                if fell and len(t) > 0:
                    ax.scatter([t[-1]], [y[-1]], color=col, marker="x", s=70, linewidths=2.2, zorder=10)
            if mkey == "z_m":
                ax.axhline(0.25, color="#dc2626", linestyle="--", linewidth=1.1, label="Fall threshold z=0.25 m")
            ax.set_ylabel(ylabel)
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.28)
            if ri == 0:
                ax.set_title(ctitle, fontsize=11, fontweight="bold")
            if show_leg:
                ax.legend(fontsize=7.0, ncol=2, loc="upper right")
            if ri == 2:
                ax.set_xlabel("Continuous Closed-Loop Time (s, ZERO Resets)")

    fig.suptitle("120 s Zero-Reset Long-Horizon Physical Closed-Loop Attitude & Pelvis Height (Paired Seed 9001)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig4_long120_attitude_and_stability.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig5_expanded_20seed(master: dict[str, Any]) -> Path | None:
    s2 = master.get("expanded_20seed_stage2", {})
    if not s2:
        return None
    groups = [g for g in CANDIDATE_ORDER if g in s2]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.6), dpi=160)
    x = np.arange(len(groups))
    w = 0.35

    # Panel A: 20-Seed Fall Rate on Target 120s Mixed & 120s Bwd Stress
    ax = axes[0, 0]
    f_mix = [s2[g]["slices"]["target_long120_mixed"]["fell_pct"]["mean"] for g in groups]
    f_bwd = [s2[g]["slices"]["target_long120_bwd"]["fell_pct"]["mean"] for g in groups]
    b1 = ax.bar(x - w / 2, f_mix, w, color="#2563eb", label="Target 120 s Mixed Omni (20 seeds)")
    b2 = ax.bar(x + w / 2, f_bwd, w, color="#dc2626", label="Target 120 s Bwd Stress (20 seeds)")
    for rects in (b1, b2):
        for r in rects:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=8)
    ax.set_ylabel("Fall Rate (%)")
    ax.set_ylim(0, max(max(f_mix + f_bwd) * 1.25, 25.0))
    ax.set_title("A. 20-Seed Expanded Stress: Target 2.5 kg 120 s Long-Horizon Fall Rate")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: 20-Seed Target omni60 & rep30_ss_bwd Penalized vx RMSE (Train-Seed vs Eval-Seed Error Bars)
    ax = axes[0, 1]
    v_omni = [s2[g]["slices"]["target_omni60"]["vx_rmse_pen"]["mean"] for g in groups]
    e_tr = [s2[g]["slices"]["target_omni60"]["vx_rmse_pen"]["std_train"] for g in groups]
    e_ev = [s2[g]["slices"]["target_omni60"]["vx_rmse_pen"]["std_eval"] for g in groups]
    ax.bar(x - w / 2, v_omni, w, yerr=e_tr, capsize=3, color="#0ea5e9", label="Target omni60 vx_pen (±std_train)")
    v_bwd = [s2[g]["slices"]["target_rep30_bwd"]["vx_rmse_pen"]["mean"] for g in groups]
    eb_ev = [s2[g]["slices"]["target_rep30_bwd"]["vx_rmse_pen"]["std_eval"] for g in groups]
    ax.bar(x + w / 2, v_bwd, w, yerr=eb_ev, capsize=3, color="#f97316", label="Target rep30_ss_bwd vx_pen (±std_eval)")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=8)
    ax.set_ylabel("Penalized vx RMSE (m/s)")
    ax.set_title("B. 20-Seed Target omni60 & Repeated Backward Start-Stop Tracking")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel C: 20-Seed Unloaded 120s Fall % & 30s Bwd Yaw Drift
    ax = axes[1, 0]
    uf = [s2[g]["slices"]["unloaded_long120_bwd"]["fell_pct"]["mean"] for g in groups]
    uy = [abs(s2[g]["slices"]["unloaded_bwd30"]["bwd_yaw_deg_s"]["mean"]) for g in groups]
    uy_tr = [s2[g]["slices"]["unloaded_bwd30"]["bwd_yaw_deg_s"]["std_train"] for g in groups]
    ax.bar(x - w / 2, uf, w, color="#64748b", label="Unloaded 120 s Bwd Stress Fall (%)")
    ax.set_ylabel("Fall Rate (%)", color="#475569")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=8)
    ax.set_ylim(0, max(max(uf) * 1.4, 15.0))
    ax.grid(axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, uy, w, yerr=uy_tr, capsize=3, color="#8b5cf6", alpha=0.82, label="|Unloaded 30 s Bwd Yaw| (deg/s, ±std_train)")
    ax2.set_ylabel("|Backward Yaw Drift| (deg/s)", color="#6d28d9")
    ax.set_title("C. 20-Seed Unloaded 120 s Stability & 30 s Backward Yaw Drift")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.6, loc="upper left")

    # Panel D: 20-Seed Hardest Old-6 Stress (Low Fric + Torso + Leg Payload on rep30_ss_bwd + omni60)
    ax = axes[1, 1]
    o_vx = [s2[g]["slices"]["old6_stress_all"]["vx_rmse_pen"]["mean"] for g in groups]
    o_tr = [s2[g]["slices"]["old6_stress_all"]["vx_rmse_pen"]["std_train"] for g in groups]
    o_fl = [s2[g]["slices"]["old6_stress_all"]["fell_pct"]["mean"] for g in groups]
    bars = ax.bar(x, o_vx, 0.55, yerr=o_tr, capsize=4, color="#10b981", label="Old-6 Stress vx_pen (±std_train)")
    for r, err, fl in zip(bars, o_tr, o_fl):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + err + 0.006, f"F:{fl:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(o_vx[0], color="#111827", linestyle="--", linewidth=1.1, label=f"Baseline ({o_vx[0]:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("Joint-", "").replace("@", "\n@") for g in groups], fontsize=8)
    ax.set_ylabel("Penalized vx RMSE (m/s) [Label = Fall %]")
    ax.set_ylim(0, max(v + e for v, e in zip(o_vx, o_tr)) * 1.28)
    ax.set_title("D. 20-Seed Old-6 High-Stress Conditions (Torso + HighFric + Arm, 60 s)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Stage 2 Expanded 20-Paired-Seed Stress Acceptance (60 Episodes per 3-Seed PPO-WM Group)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_p = FIG_DIR / "fig5_expanded_20seed_validation.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


# ---------------------------------------------------------------------------
# Unified Parallel 2x2 Physical Closed-Loop Video Renderer
# ---------------------------------------------------------------------------
def _render_panel_acceptance(args: tuple[str, str, str, str, str, int, int]) -> list[np.ndarray]:
    ckpt_str, condition, suite, regime, label, max_steps, eval_seed = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    torch.set_num_threads(1)

    cfg = RealStyleSimCfg(enabled=True)
    policy = load_lightweight_policy(Path(ckpt_str), device="cpu")
    model = build_acceptance_mjmodel(condition, cfg=cfg, include_visuals=True)
    stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=paired_episode_seed(condition, regime, eval_seed))
    stepper.reset()
    cmds, _ = make_acceptance_schedule(suite, regime)
    n_steps = min(max_steps, len(cmds))

    h_len = policy.history_length
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))

    o0, e0, _, _ = stepper.get_onboard_obs(allow_stale=False)
    hist_np = np.repeat(o0[None, None, :], h_len, axis=1).astype(np.float32)
    enc_np = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
    mask_np = np.zeros((1, enc_len), dtype=bool)
    mask_np[0, -1] = True
    smoother = CausalContextSmoother(
        1,
        policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((1, policy.slow_enc.output_dim), dtype=torch.float32)
    idx0 = torch.tensor([0], dtype=torch.long)

    width, height = 480, 360
    renderer = mujoco.Renderer(model, height=height, width=width)
    frames: list[np.ndarray] = []
    fell = False
    fell_t = -1.0
    max_p = 0.0

    with torch.inference_mode():
        for t in range(n_steps):
            if not fell:
                o72, e97, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
                if t > 0:
                    hist_np[0, :-1] = hist_np[0, 1:]
                    hist_np[0, -1] = o72
                    enc_np[0, :-1] = enc_np[0, 1:]
                    enc_np[0, -1] = e97
                    mask_np[0, :-1] = mask_np[0, 1:]
                    mask_np[0, -1] = True
                if t == 0 or (t % ctx_int == 0):
                    z_slow = smoother.push_and_compute(idx0, policy.slow_enc(torch.from_numpy(enc_np), torch.from_numpy(mask_np)).float())
                z_fast = policy.fast_enc(torch.from_numpy(enc_np[:, -fast_len:]), torch.from_numpy(mask_np[:, -fast_len:])).float()
                obs_d = {
                    "history": torch.from_numpy(hist_np),
                    "command": torch.from_numpy(cmds[t : t + 1].copy()),
                }
                if policy.actor_uses_ctx:
                    obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                act = np.clip(policy.actor(obs_d).float()[0].numpy(), -policy.action_bound, policy.action_bound)
                res = stepper.step_50hz(act, action_scale=policy.action_scale, action_bound=policy.action_bound)
                if res["terminated"]:
                    fell = True
                    fell_t = (t + 1) * 0.02

            if t % 2 == 0:  # 25 fps
                renderer.update_scene(stepper.data, camera="side_track")
                rgb = renderer.render()
                R_gt = _quat_to_rotmat(stepper.data.qpos[3:7])
                v_b = R_gt.T @ stepper.data.qvel[0:3]
                w_b = R_gt.T @ stepper.data.qvel[3:6]
                pitch, _, _ = _quat_pitch_roll_yaw(stepper.data.qpos[3:7])
                if not fell:
                    max_p = max(max_p, abs(pitch))
                img = Image.fromarray(rgb)
                dr = ImageDraw.Draw(img)
                hdr_col = (180, 30, 30) if fell else (18, 26, 38)
                dr.rectangle([0, 0, width, 44], fill=hdr_col)
                dr.text((8, 4), f"{label}", fill=(255, 255, 255))
                st_str = f"FELL @ {fell_t:.2f}s" if fell else f"t={t*0.02:4.1f}s | cmd=({cmds[t,0]:+.2f},{cmds[t,1]:+.2f},{cmds[t,2]:+.2f})"
                dr.text((8, 22), f"{st_str} | vx={v_b[0]:+.2f} wz={math.degrees(w_b[2]):+.1f}d/s P={pitch:+.1f}d", fill=(235, 242, 252))
                frames.append(np.asarray(img))
    renderer.close()
    return frames


def render_2x2_video(
    out_path: Path,
    condition: str,
    suite: str,
    regime: str,
    panels: list[tuple[str, Path]],
    *,
    max_steps: int = 900,
    eval_seed: int = 9001,
) -> Path:
    jobs = [(str(p), condition, suite, regime, lbl, max_steps, eval_seed) for lbl, p in panels]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        seqs = pool.map(_render_panel_acceptance, jobs)
    n_f = min(len(s) for s in seqs)
    grid = []
    for i in range(n_f):
        top = np.concatenate([seqs[0][i], seqs[1][i]], axis=1)
        bot = np.concatenate([seqs[2][i], seqs[3][i]], axis=1)
        grid.append(np.concatenate([top, bot], axis=0))
    media.write_video(out_path, grid, fps=25)
    print(f"  [Video Saved] {out_path} ({len(grid)} frames @ 25fps)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-videos", action="store_true")
    parser.add_argument("--top1-group", default="Joint-RTS-PPO@it60")
    parser.add_argument("--top2-group", default="Joint-Comp-JVP-PPO@it120")
    parser.add_argument("--old6-video-cond", default="old6_friction_low")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    specs = build_checkpoint_specs()
    ckpt_by_id = {sp.ckpt_id: sp.path for sp in specs}

    master = json.loads((TABLE_DIR / "acceptance_results.json").read_text(encoding="utf-8"))
    print("Generating acceptance figures...", flush=True)
    print(" ", plot_fig1_delta_heatmap(master), flush=True)
    print(" ", plot_fig2_pareto_and_variance(master), flush=True)
    print(" ", plot_fig3_bwd_startstop_curves(specs), flush=True)
    print(" ", plot_fig4_long120_attitude(specs), flush=True)
    p5 = plot_fig5_expanded_20seed(master)
    if p5:
        print(" ", p5, flush=True)

    if args.skip_videos:
        return

    def _rep_path(grp: str) -> Path:
        if grp == "D_group_10500":
            return ckpt_by_id["D_group_10500"]
        return ckpt_by_id[f"{grp}_s142"]

    print("Rendering 4 unified 2x2 closed-loop acceptance videos...", flush=True)
    # 1. Rear 2.5 kg repeated backward start-stop (18 s = 3 full start-stop cycles)
    render_2x2_video(
        VID_DIR / "vid1_target_rep30_ss_bwd.mp4",
        "rear_pendulum_2p5kg",
        "rep30_ss",
        "rep30_ss_bwd",
        [
            ("Baseline (D_group_10500)", _rep_path("D_group_10500")),
            ("Joint-Comp-JVP BPTT @ s40", _rep_path("Joint-Comp-JVP-BPTT@s40")),
            (f"{args.top1_group} (s142)", _rep_path(args.top1_group)),
            (f"{args.top2_group} (s142)", _rep_path(args.top2_group)),
        ],
        max_steps=900,
    )
    # 2. Unloaded repeated backward start-stop (18 s = 3 full start-stop cycles)
    render_2x2_video(
        VID_DIR / "vid2_unloaded_rep30_ss_bwd.mp4",
        "unloaded",
        "rep30_ss",
        "rep30_ss_bwd",
        [
            ("Baseline (D_group_10500)", _rep_path("D_group_10500")),
            ("Joint-Comp-JVP BPTT @ s40", _rep_path("Joint-Comp-JVP-BPTT@s40")),
            (f"{args.top1_group} (s142)", _rep_path(args.top1_group)),
            (f"{args.top2_group} (s142)", _rep_path(args.top2_group)),
        ],
        max_steps=900,
    )
    # 3. Rear 2.5 kg continuous omnidirectional switching (30 s = first 6 segments: stand->fwd05->fwd08->stop->bwd04->latL)
    render_2x2_video(
        VID_DIR / "vid3_target_omni60_switch.mp4",
        "rear_pendulum_2p5kg",
        "omni60",
        "omni60_switch",
        [
            ("Baseline (D_group_10500)", _rep_path("D_group_10500")),
            ("WM0-PPO @ it60", _rep_path("WM0-PPO@it60")),
            (f"{args.top1_group} (s142)", _rep_path(args.top1_group)),
            (f"{args.top2_group} (s142)", _rep_path(args.top2_group)),
        ],
        max_steps=1500,
    )
    # 4. Hardest Old-6 dynamics continuous switching (25 s = stand->fwd05->fwd08->stop->bwd04)
    render_2x2_video(
        VID_DIR / "vid4_old6_stress_omni60.mp4",
        args.old6_video_cond,
        "omni60",
        "omni60_switch",
        [
            ("Baseline (D_group_10500)", _rep_path("D_group_10500")),
            ("Joint-Comp-JVP BPTT @ s40", _rep_path("Joint-Comp-JVP-BPTT@s40")),
            (f"{args.top1_group} (s142)", _rep_path(args.top1_group)),
            (f"{args.top2_group} (s142)", _rep_path(args.top2_group)),
        ],
        max_steps=1250,
    )
    print("[ACCEPTANCE PLOT & RENDER COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
