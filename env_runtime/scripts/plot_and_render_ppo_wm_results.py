#!/usr/bin/env python3
"""Plot Complete Training Curves, Performance-Time Pareto, Multi-Seed & Render 2x2 Videos."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import numpy as np

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from plot_and_render_realstyle_results import _render_single_realstyle_rollout
from q1_supermimic.continual.realstyle_sim import RealStyleSimCfg

OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b")
RES_JSON = OUT_ROOT / "formal_matrix_results.json"
FIG_DIR = OUT_ROOT / "figures"
VID_DIR = OUT_ROOT / "videos"
DGROUP_CKPT = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt")
SCALE_B_CKPTS = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot/experiments/rear_pendulum_2p5kg_scale_b/checkpoints")
NEW_CKPTS = OUT_ROOT / "checkpoints"


def _sorted_stage_items(stages: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    def _key(kv):
        sk = kv[0]
        num = int("".join(ch for ch in sk if ch.isdigit()) or "0")
        return num
    return sorted(stages.items(), key=_key)


def _extract_curve(arm_d: dict[str, Any]) -> dict[str, list[float]]:
    items = _sorted_stage_items(arm_d["stages"])
    out = {
        "trans_m": [],
        "wall_s": [],
        "fall": [],
        "surv": [],
        "vx": [],
        "vy": [],
        "maxP": [],
        "unl_fall": [],
        "unl_vx": [],
        "nom_gap": [],
        "tgt_gap": [],
    }
    for _, ev in items:
        tm = ev["train_meta"]
        st = ev["realstyle_target_closed_loop"]["summary"]
        su = ev["realstyle_unloaded_closed_loop"]["summary"]
        out["trans_m"].append(tm["imagined_transitions"] / 1e6)
        out["wall_s"].append(tm["train_wall_s"])
        out["fall"].append(st["fall_pct"])
        out["surv"].append(st["mean_surv_s"])
        out["vx"].append(st["mean_vx_rmse"])
        out["vy"].append(st["mean_vy_rmse"])
        out["maxP"].append(st["max_abs_pitch_deg"])
        out["unl_fall"].append(su["fall_pct"])
        out["unl_vx"].append(su["mean_vx_rmse"])
        out["nom_gap"].append(ev.get("pred_vs_true_gap_nominal", {}).get("signed_gap_wm_minus_true", 0.0))
        out["tgt_gap"].append(
            ev.get("target_closed_loop_imagined_vs_real_gap", {}).get("signed_per_step_gap_wm_minus_true", 0.0)
        )
    return out


def plot_fig1_training_curves(data: dict[str, Any]) -> Path:
    base_t = data["Baseline"]["realstyle_target_closed_loop"]["summary"]
    bptt = data["reused_bptt"]
    arms = data["arms"]

    series = [
        ("WM0-BPTT", bptt["WM0-BPTT"], "#94a3b8", "--", "o", 1.5),
        ("Joint-RTS-BPTT", bptt["Joint-RTS-BPTT"], "#fca5a5", "--", "s", 1.6),
        ("Joint-Comp-BPTT", bptt["Joint-Comp-BPTT"], "#6ee7b7", "--", "^", 1.8),
        ("Joint-Comp-JVP-BPTT", bptt["Joint-Comp-JVP-BPTT"], "#93c5fd", "--", "D", 1.8),
        ("Joint-Comp-BPTT+Critic", arms["Joint-Comp-BPTT+Critic"], "#059669", ":", "^", 2.0),
        ("Joint-Comp-JVP-BPTT+Critic", arms["Joint-Comp-JVP-BPTT+Critic"], "#1d4ed8", ":", "D", 2.0),
        ("WM0-PPO", arms["WM0-PPO"], "#475569", "-", "o", 2.2),
        ("Joint-RTS-PPO", arms["Joint-RTS-PPO"], "#dc2626", "-", "s", 2.4),
        ("Joint-Comp-PPO", arms["Joint-Comp-PPO"], "#10b981", "-", "^", 2.6),
        ("Joint-Comp-JVP-PPO", arms["Joint-Comp-JVP-PPO"], "#2563eb", "-", "D", 2.6),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    bptt40_s = bptt["Joint-Comp-JVP-BPTT"]["stages"]["step40"]["train_meta"]["train_wall_s"]
    bptt60_s = bptt["Joint-Comp-JVP-BPTT"]["stages"]["step60"]["train_meta"]["train_wall_s"]

    for lbl, arm_d, col, ls, mk, lw in series:
        c = _extract_curve(arm_d)
        # Row 0: vs Imagined Transitions (symlog x so both 0.06-0.74M BPTT and 0.49-17.9M PPO are crisp!)
        axes[0, 0].plot(c["trans_m"], c["fall"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)
        axes[0, 1].plot(c["trans_m"], c["vx"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)
        axes[0, 2].plot(c["trans_m"], c["tgt_gap"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)
        # Row 1: vs Pure GPU Wall-Clock Training Time (s)
        axes[1, 0].plot(c["wall_s"], c["fall"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)
        axes[1, 1].plot(c["wall_s"], c["vx"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)
        axes[1, 2].plot(c["wall_s"], c["maxP"], color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=4.5, label=lbl)

    for r in range(2):
        axes[r, 0].axhline(base_t["fall_pct"], color="k", linestyle="-.", linewidth=1.2, alpha=0.75, label="Baseline" if r == 0 else None)
        axes[r, 1].axhline(base_t["mean_vx_rmse"], color="k", linestyle="-.", linewidth=1.2, alpha=0.75)
    axes[1, 2].axhline(base_t["max_abs_pitch_deg"], color="k", linestyle="-.", linewidth=1.2, alpha=0.75)
    axes[0, 2].axhline(0.0, color="k", linewidth=0.8, alpha=0.6)

    for c_idx in range(3):
        axes[0, c_idx].set_xscale("symlog", linthresh=0.1)
        axes[0, c_idx].set_xlim(0.0, 22.0)
        axes[0, c_idx].axvline(0.49152, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.8)
        axes[0, c_idx].axvline(0.73728, color="#334155", linestyle=":", linewidth=1.1, alpha=0.8)
        axes[0, c_idx].set_xlabel("Imagined Transitions (Millions, symlog; dotted = BPTT40 / BPTT60)")
        axes[0, c_idx].grid(alpha=0.3)

        axes[1, c_idx].axvline(bptt40_s, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.8)
        axes[1, c_idx].axvline(bptt60_s, color="#334155", linestyle=":", linewidth=1.1, alpha=0.8)
        axes[1, c_idx].set_xlabel(f"Pure GPU Training Time (s; dotted = BPTT40 {bptt40_s:.0f}s / BPTT60 {bptt60_s:.0f}s)")
        axes[1, c_idx].grid(alpha=0.3)

    axes[0, 0].set_ylabel("Target Fall Rate (%)")
    axes[0, 1].set_ylabel("Target vx RMSE (m/s)")
    axes[0, 2].set_ylabel("Target Closed-Loop Gap (WM - True)")
    axes[1, 0].set_ylabel("Target Fall Rate (%)")
    axes[1, 1].set_ylabel("Target vx RMSE (m/s)")
    axes[1, 2].set_ylabel("Target Peak |Pitch| (deg)")

    axes[0, 0].set_title("A1. Fall Rate vs Imagined Transitions")
    axes[0, 1].set_title("A2. Tracking vx RMSE vs Imagined Transitions")
    axes[0, 2].set_title("A3. Target Closed-Loop Return Gap vs Transitions")
    axes[1, 0].set_title("B1. Fall Rate vs GPU Wall-Clock Time")
    axes[1, 1].set_title("B2. Tracking vx RMSE vs GPU Wall-Clock Time")
    axes[1, 2].set_title("B3. Peak |Pitch| vs GPU Wall-Clock Time")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("PPO-WM vs SuperMimic BPTT vs BPTT+Critic: Full Training Trajectories (Rear Pendulum 2.5 kg Scale B)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.075, 1, 0.96))
    out_p = FIG_DIR / "fig1_training_curves_samples_and_time.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_pareto_and_speed(data: dict[str, Any]) -> Path:
    bptt = data["reused_bptt"]
    arms = data["arms"]
    bench = data["speed_benchmark"]
    base_t = data["Baseline"]["realstyle_target_closed_loop"]["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=160)

    # Panel A & B: Performance vs Wall-Clock Time Pareto (vx RMSE & Peak Pitch)
    pareto_specs = [
        ("Joint-RTS-BPTT", bptt["Joint-RTS-BPTT"], "#f87171", "s", "--"),
        ("Joint-Comp-BPTT", bptt["Joint-Comp-BPTT"], "#34d399", "^", "--"),
        ("Joint-Comp-JVP-BPTT", bptt["Joint-Comp-JVP-BPTT"], "#60a5fa", "D", "--"),
        ("Joint-Comp-BPTT+Critic", arms["Joint-Comp-BPTT+Critic"], "#047857", "^", ":"),
        ("Joint-Comp-JVP-BPTT+Critic", arms["Joint-Comp-JVP-BPTT+Critic"], "#1e40af", "D", ":"),
        ("WM0-PPO", arms["WM0-PPO"], "#475569", "o", "-"),
        ("Joint-RTS-PPO", arms["Joint-RTS-PPO"], "#dc2626", "s", "-"),
        ("Joint-Comp-PPO", arms["Joint-Comp-PPO"], "#10b981", "^", "-"),
        ("Joint-Comp-JVP-PPO", arms["Joint-Comp-JVP-PPO"], "#2563eb", "D", "-"),
    ]
    for lbl, ad, col, mk, ls in pareto_specs:
        c = _extract_curve(ad)
        # Filter out t=0 for cleaner post-start trajectory
        ws, vxs, ps, fls = c["wall_s"][1:], c["vx"][1:], c["maxP"][1:], c["fall"][1:]
        axes[0, 0].plot(ws, vxs, color=col, linestyle=ls, linewidth=1.8, alpha=0.85, label=lbl)
        axes[0, 1].plot(ws, ps, color=col, linestyle=ls, linewidth=1.8, alpha=0.85, label=lbl)
        # Filled markers when fall == 0.0%, hollow markers when fall > 0.0%
        for x, yv, yp, f in zip(ws, vxs, ps, fls):
            mfc = col if f == 0.0 else "white"
            axes[0, 0].plot(x, yv, marker=mk, color=col, markerfacecolor=mfc, markersize=6.5, markeredgewidth=1.4)
            axes[0, 1].plot(x, yp, marker=mk, color=col, markerfacecolor=mfc, markersize=6.5, markeredgewidth=1.4)

    axes[0, 0].axhline(base_t["mean_vx_rmse"], color="k", linestyle="-.", linewidth=1.1, alpha=0.7)
    axes[0, 0].axhline(0.0985, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.6)
    axes[0, 0].text(105, 0.0995, "BPTT40-JVP (0.0985)", fontsize=8, color="#1e40af", ha="right")
    axes[0, 0].set_xlabel("Pure GPU Training Wall-Clock Time (s)")
    axes[0, 0].set_ylabel("Target vx RMSE (m/s) [lower better]")
    axes[0, 0].set_title("A. Performance-Time Pareto: vx RMSE (Filled = 0% Fall, Hollow = >0% Fall)")
    axes[0, 0].legend(fontsize=7.5, ncol=2, loc="upper right")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].axhline(base_t["max_abs_pitch_deg"], color="k", linestyle="-.", linewidth=1.1, alpha=0.7)
    axes[0, 1].set_xlabel("Pure GPU Training Wall-Clock Time (s)")
    axes[0, 1].set_ylabel("Target Peak |Pitch| (deg) [lower better]")
    axes[0, 1].set_title("B. Stability-Time Pareto: Peak |Pitch| (Filled = 0% Fall)")
    axes[0, 1].grid(alpha=0.3)

    # Panel C: Throughput & Peak VRAM Benchmark across batch sizes & eager/compile
    ax_t = axes[1, 0]
    b_keys = [
        ("BPTT\nB512\neager", "BPTT_H24_B512_eager_full60", "#93c5fd"),
        ("BPTT\nB512\ncomp", "BPTT_H24_B512_compile", "#60a5fa"),
        ("BPTT\nB2048\neager", "BPTT_H24_B2048_eager", "#3b82f6"),
        ("BPTT\nB2048\ncomp", "BPTT_H24_B2048_compile", "#1d4ed8"),
        ("BPTT+C\nB512\neager", "BPTTCrit_H24_B512_eager", "#059669"),
        ("PPO\nB512\neager", "PPO_H24_B512_eager", "#fcd34d"),
        ("PPO\nB2048\neager", "PPO_H24_B2048_eager", "#fbbf24"),
        ("PPO\nB4096\neager", "PPO_H24_B4096_eager", "#f59e0b"),
        ("PPO\nB4096\ncomp", "PPO_H24_B4096_compile", "#ea580c"),
        ("PPO\nB8192\ncomp", "PPO_H24_B8192_compile", "#dc2626"),
    ]
    valid_bk = [(lb, k, col) for lb, k, col in b_keys if k in bench]
    xs = np.arange(len(valid_bk))
    tps_vals = [bench[k]["throughput_tps"] / 1e3 for _, k, _ in valid_bk]
    vram_vals = [bench[k]["peak_vram_mb"] / 1024.0 for _, k, _ in valid_bk]
    bars = ax_t.bar(xs, tps_vals, width=0.58, color=[c for _, _, c in valid_bk], alpha=0.9)
    for b_obj, val in zip(bars, tps_vals):
        ax_t.text(b_obj.get_x() + b_obj.get_width() / 2, val + 3.0, f"{val:.0f}k", ha="center", va="bottom", fontsize=7.5)
    ax_t.set_xticks(xs)
    ax_t.set_xticklabels([lb for lb, _, _ in valid_bk], fontsize=7.5)
    ax_t.set_ylabel("End-to-End Training Throughput (k trans/s)")
    ax_t.set_title("C. Training Throughput (bars) & Peak VRAM (line) on RTX 4090 D")
    ax_t.grid(axis="y", alpha=0.3)
    ax_v = ax_t.twinx()
    ax_v.plot(xs, vram_vals, color="#0f172a", marker="o", linewidth=1.8, markersize=5, label="Peak VRAM (GB)")
    ax_v.set_ylabel("Peak GPU VRAM (GB)", color="#0f172a")
    ax_v.set_ylim(0, max(vram_vals) * 1.35)

    # Panel D: Matched-Budget Direct Bar Comparison (Matched Samples ~0.49M-0.79M vs Matched Time ~67s & ~101s)
    ax_m = axes[1, 1]
    wm_names = ["WM0", "Joint-RTS", "Joint-Comp", "Joint-Comp-JVP"]
    x_w = np.arange(len(wm_names))
    w = 0.19
    v_bptt40 = [bptt[f"{wm}-BPTT"]["stages"]["step40"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for wm in wm_names]
    v_bptt60 = [bptt[f"{wm}-BPTT"]["stages"]["step60"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for wm in wm_names]
    v_ppo_ms = [arms[f"{wm}-PPO"]["stages"]["iter6"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for wm in wm_names]
    v_ppo_mt = [arms[f"{wm}-PPO"]["stages"]["iter180"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for wm in wm_names]
    f_bptt40 = [bptt[f"{wm}-BPTT"]["stages"]["step40"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for wm in wm_names]
    f_bptt60 = [bptt[f"{wm}-BPTT"]["stages"]["step60"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for wm in wm_names]
    f_ppo_ms = [arms[f"{wm}-PPO"]["stages"]["iter6"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for wm in wm_names]
    f_ppo_mt = [arms[f"{wm}-PPO"]["stages"]["iter180"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for wm in wm_names]

    b1 = ax_m.bar(x_w - 1.5 * w, v_bptt40, w, label="BPTT @ s40 (0.49M, 67s)", color="#93c5fd")
    b2 = ax_m.bar(x_w - 0.5 * w, v_bptt60, w, label="BPTT @ s60 (0.74M, 101s)", color="#ef4444")
    b3 = ax_m.bar(x_w + 0.5 * w, v_ppo_ms, w, label="PPO-WM @ it6 (~0.79M, ~5s)", color="#fbbf24")
    b4 = ax_m.bar(x_w + 1.5 * w, v_ppo_mt, w, label="PPO-WM @ it180 (17.9M, ~101s)", color="#10b981")
    for grp, fls in ((b1, f_bptt40), (b2, f_bptt60), (b3, f_ppo_ms), (b4, f_ppo_mt)):
        for rect, fl in zip(grp, fls):
            ax_m.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.003, f"{fl:.0f}%", ha="center", va="bottom", fontsize=7)
    ax_m.axhline(base_t["mean_vx_rmse"], color="k", linestyle="-.", linewidth=1.1, label="Baseline (27% fall)")
    ax_m.set_xticks(x_w)
    ax_m.set_xticklabels(wm_names)
    ax_m.set_ylabel("Target vx RMSE (m/s) [bar label = Fall %]")
    ax_m.set_title("D. Matched Samples (it6 vs s60) & Matched Time (it180 vs s60)")
    ax_m.set_ylim(0.0, 0.185)
    ax_m.legend(fontsize=7.5, ncol=2, loc="upper center")
    ax_m.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_p = FIG_DIR / "fig2_pareto_speed_and_vram.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_multiseed_and_retention(data: dict[str, Any]) -> Path:
    bptt = data["reused_bptt"]
    arms = data["arms"]
    base_t = data["Baseline"]["realstyle_target_closed_loop"]["summary"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.8), dpi=160)

    # Panel A: 3-Seed Validation (Joint-Comp-PPO vs Joint-Comp-JVP-PPO: vx RMSE mean +/- std)
    ax = axes[0, 0]
    common_its = [0, 3, 6, 15, 30, 60, 120, 180]
    for grp_lbl, arm_keys, col, mk in [
        ("Joint-RTS-PPO (3 seeds)", ["Joint-RTS-PPO", "Joint-RTS-PPO-s1142", "Joint-RTS-PPO-s2142"], "#dc2626", "s"),
        ("Joint-Comp-PPO (3 seeds)", ["Joint-Comp-PPO", "Joint-Comp-PPO-s1142", "Joint-Comp-PPO-s2142"], "#10b981", "^"),
        ("Joint-Comp-JVP-PPO (3 seeds)", ["Joint-Comp-JVP-PPO", "Joint-Comp-JVP-PPO-s1142", "Joint-Comp-JVP-PPO-s2142"], "#2563eb", "D"),
    ]:
        present = [k for k in arm_keys if k in arms]
        if not present:
            continue
        mat_vx = np.array([[arms[k]["stages"][f"iter{i}"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for i in common_its] for k in present])
        mat_fl = np.array([[arms[k]["stages"][f"iter{i}"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for i in common_its] for k in present])
        xs = np.array([arms[present[0]]["stages"][f"iter{i}"]["train_meta"]["train_wall_s"] for i in common_its])
        mu, sd = mat_vx.mean(axis=0), mat_vx.std(axis=0)
        ax.plot(xs, mu, color=col, marker=mk, linewidth=2.2, label=f"{grp_lbl} (end fall={mat_fl[:,-1].mean():.1f}%)")
        ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.18)
    ax.axhline(base_t["mean_vx_rmse"], color="k", linestyle="-.", linewidth=1.1, label="Baseline (0.1234)")
    ax.axhline(0.0985, color="#ef4444", linestyle=":", linewidth=1.2, label="BPTT40-JVP Champion (0.0985)")
    ax.set_xlabel("Pure GPU Training Time (s)")
    ax.set_ylabel("Target vx RMSE (m/s, Mean ± Std)")
    ax.set_title("A. 3-Seed Validation: Joint-RTS vs Joint-Comp vs Joint-Comp-JVP (PPO-WM)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: 3-Seed Target Fall % & Peak Pitch at iter 60 / 120 / 180
    ax = axes[0, 1]
    for grp_lbl, arm_keys, col, mk in [
        ("Joint-RTS-PPO (3 seeds)", ["Joint-RTS-PPO", "Joint-RTS-PPO-s1142", "Joint-RTS-PPO-s2142"], "#dc2626", "s"),
        ("Joint-Comp-PPO (3 seeds)", ["Joint-Comp-PPO", "Joint-Comp-PPO-s1142", "Joint-Comp-PPO-s2142"], "#10b981", "^"),
        ("Joint-Comp-JVP-PPO (3 seeds)", ["Joint-Comp-JVP-PPO", "Joint-Comp-JVP-PPO-s1142", "Joint-Comp-JVP-PPO-s2142"], "#2563eb", "D"),
    ]:
        present = [k for k in arm_keys if k in arms]
        if not present:
            continue
        mat_p = np.array([[arms[k]["stages"][f"iter{i}"]["realstyle_target_closed_loop"]["summary"]["max_abs_pitch_deg"] for i in common_its] for k in present])
        xs = np.array([arms[present[0]]["stages"][f"iter{i}"]["train_meta"]["train_wall_s"] for i in common_its])
        mu, sd = mat_p.mean(axis=0), mat_p.std(axis=0)
        ax.plot(xs, mu, color=col, marker=mk, linewidth=2.2, label=grp_lbl)
        ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.18)
    ax.axhline(base_t["max_abs_pitch_deg"], color="k", linestyle="-.", linewidth=1.1, label="Baseline (62.2°)")
    ax.set_xlabel("Pure GPU Training Time (s)")
    ax.set_ylabel("Target Peak |Pitch| (deg, Mean ± Std)")
    ax.set_title("B. 3-Seed Stability: Peak |Pitch| vs Training Time")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: Retention & Gait Quality at Final Matched-Time Checkpoints (~100s)
    ax = axes[1, 0]
    ret_items = [
        ("Base", data["Baseline"], None),
        ("BPTT-JVP\n@s40", bptt["Joint-Comp-JVP-BPTT"]["stages"]["step40"], None),
        ("BPTT-JVP\n@s60", bptt["Joint-Comp-JVP-BPTT"]["stages"]["step60"], None),
        ("BPTT+C\nJVP@s60", arms["Joint-Comp-JVP-BPTT+Critic"]["stages"]["step60"], None),
        ("WM0-PPO\n@it180", arms["WM0-PPO"]["stages"]["iter180"], None),
        ("RTS-PPO\n@it180", arms["Joint-RTS-PPO"]["stages"]["iter180"], None),
        ("Comp-PPO\n@it180", arms["Joint-Comp-PPO"]["stages"]["iter180"], None),
        ("JVP-PPO\n@it180", arms["Joint-Comp-JVP-PPO"]["stages"]["iter180"], None),
    ]
    xs = np.arange(len(ret_items))
    w = 0.26
    unl_vx = [ev["realstyle_unloaded_closed_loop"]["summary"]["mean_vx_rmse"] for _, ev, _ in ret_items]
    old6_vx = [ev["old6_retention"]["old6_mean_vx_rmse"] for _, ev, _ in ret_items]
    fw_m = [ev["gait_symmetry_unloaded"]["summary"]["foot_width_mean_m"] for _, ev, _ in ret_items]
    ax.bar(xs - w, unl_vx, w, label="Unloaded vx RMSE (m/s)", color="#3b82f6")
    ax.bar(xs, old6_vx, w, label="Old-6 DR vx RMSE (m/s)", color="#10b981")
    ax.bar(xs + w, fw_m, w, label="Foot Width Mean (m)", color="#f59e0b")
    ax.axhline(0.1811, color="#b45309", linestyle=":", linewidth=1.0, label="d0=0.181m")
    ax.set_xticks(xs)
    ax.set_xticklabels([lb for lb, _, _ in ret_items], fontsize=7.5)
    ax.set_ylabel("Meters / (m/s)")
    ax.set_title("C. Unloaded, Old-6 DR Retention & Wide-Gait Preservation")
    ax.set_ylim(0.0, 0.238)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: Model Exploitation Trajectory (Nominal Gap vs Target Closed-Loop Gap at Matched Time)
    ax = axes[1, 1]
    for lbl, ad, col, ls, mk in [
        ("Joint-Comp-BPTT", bptt["Joint-Comp-BPTT"], "#6ee7b7", "--", "^"),
        ("Joint-Comp-JVP-BPTT", bptt["Joint-Comp-JVP-BPTT"], "#93c5fd", "--", "D"),
        ("Joint-Comp-BPTT+Critic", arms["Joint-Comp-BPTT+Critic"], "#059669", ":", "^"),
        ("Joint-Comp-JVP-BPTT+Critic", arms["Joint-Comp-JVP-BPTT+Critic"], "#1d4ed8", ":", "D"),
        ("Joint-Comp-PPO", arms["Joint-Comp-PPO"], "#10b981", "-", "^"),
        ("Joint-Comp-JVP-PPO", arms["Joint-Comp-JVP-PPO"], "#2563eb", "-", "D"),
    ]:
        c = _extract_curve(ad)
        ax.plot(c["wall_s"], c["nom_gap"], color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=4.5, label=f"{lbl} (nom)")
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xlabel("Pure GPU Training Time (s)")
    ax.set_ylabel("Nominal Pred - True Reward Gap (per step)")
    ax.set_title("D. Model Exploitation Diagnosis: Nominal Pred-True Gap vs Time")
    ax.set_ylim(0.0, 0.238)
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_p = FIG_DIR / "fig3_multiseed_and_retention.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def _render_panel_worker(args: tuple[str, str, str, str, int]) -> list[np.ndarray]:
    ckpt_str, condition, regime, label, eval_steps = args
    os.environ.setdefault("MUJOCO_GL", "egl")
    cfg = RealStyleSimCfg()
    return _render_single_realstyle_rollout(
        Path(ckpt_str), condition, regime, label, cfg, eval_steps=eval_steps, width=480, height=360, seed=9001, device="cpu"
    )


def render_2x2_parallel(
    out_path: Path,
    condition: str,
    regime: str,
    panels: list[tuple[str, Path]],
    *,
    eval_steps: int = 260,
) -> Path:
    jobs = [(str(p), condition, regime, lbl, eval_steps) for lbl, p in panels]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=4) as pool:
        seqs = pool.map(_render_panel_worker, jobs)
    n_f = min(len(s) for s in seqs)
    grid = []
    for i in range(n_f):
        top = np.concatenate([seqs[0][i], seqs[1][i]], axis=1)
        bot = np.concatenate([seqs[2][i], seqs[3][i]], axis=1)
        grid.append(np.concatenate([top, bot], axis=0))
    media.write_video(out_path, grid, fps=25)
    print(f"  [Video Saved] {out_path}", flush=True)
    return out_path


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RES_JSON.read_text(encoding="utf-8"))

    print("Generating figures...", flush=True)
    print(" ", plot_fig1_training_curves(data), flush=True)
    print(" ", plot_fig2_pareto_and_speed(data), flush=True)
    print(" ", plot_fig3_multiseed_and_retention(data), flush=True)

    print("Rendering 4 parallel 2x2 closed-loop comparison videos...", flush=True)
    # 1. Core comparison on rear_pendulum cmd_switch_omni (same ~100s training time)
    render_2x2_parallel(
        VID_DIR / "vid1_comp_bptt60_vs_ppo_cmdswitch.mp4",
        "rear_pendulum_2p5kg",
        "cmd_switch_omni",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("Joint-Comp BPTT @ s60 (~101s)", SCALE_B_CKPTS / "REALSTYLE-Joint-Comp" / "ckpt_step060.pt"),
            ("Joint-Comp PPO @ it180 (~101s)", NEW_CKPTS / "Joint-Comp-PPO" / "ckpt_iter180.pt"),
            ("Joint-Comp-JVP PPO @ it180 (~101s)", NEW_CKPTS / "Joint-Comp-JVP-PPO" / "ckpt_iter180.pt"),
        ],
    )
    # 2. All 4 WM initializations under PPO-WM on rear_pendulum cmd_switch_omni
    render_2x2_parallel(
        VID_DIR / "vid2_wm_init_ablation_ppo_cmdswitch.mp4",
        "rear_pendulum_2p5kg",
        "cmd_switch_omni",
        [
            ("WM0-PPO @ it180", NEW_CKPTS / "WM0-PPO" / "ckpt_iter180.pt"),
            ("Joint-RTS-PPO @ it180", NEW_CKPTS / "Joint-RTS-PPO" / "ckpt_iter180.pt"),
            ("Joint-Comp-PPO @ it180", NEW_CKPTS / "Joint-Comp-PPO" / "ckpt_iter180.pt"),
            ("Joint-Comp-JVP-PPO @ it180", NEW_CKPTS / "Joint-Comp-JVP-PPO" / "ckpt_iter180.pt"),
        ],
    )
    # 3. 3 optimization mechanisms on Joint-Comp-JVP (start_stop_fwd)
    render_2x2_parallel(
        VID_DIR / "vid3_bptt_vs_bpttcritic_vs_ppo_jvp_startstop.mp4",
        "rear_pendulum_2p5kg",
        "start_stop_fwd",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("JVP BPTT @ s60 (~101s)", SCALE_B_CKPTS / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step060.pt"),
            ("JVP BPTT+Critic @ s60 (~111s)", NEW_CKPTS / "Joint-Comp-JVP-BPTT+Critic" / "ckpt_step060.pt"),
            ("JVP PPO-WM @ it180 (~101s)", NEW_CKPTS / "Joint-Comp-JVP-PPO" / "ckpt_iter180.pt"),
        ],
    )
    # 4. Unloaded backward gait & yaw retention (bwd_04)
    render_2x2_parallel(
        VID_DIR / "vid4_unloaded_bwd04_gait_retention.mp4",
        "unloaded",
        "bwd_04",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("JVP BPTT @ s40 (Champion)", SCALE_B_CKPTS / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step040.pt"),
            ("Joint-Comp PPO @ it180", NEW_CKPTS / "Joint-Comp-PPO" / "ckpt_iter180.pt"),
            ("Joint-Comp-JVP PPO @ it180", NEW_CKPTS / "Joint-Comp-JVP-PPO" / "ckpt_iter180.pt"),
        ],
    )
    print("[PLOT & RENDER COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
