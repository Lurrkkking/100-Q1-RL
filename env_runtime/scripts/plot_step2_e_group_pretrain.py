#!/usr/bin/env python3
"""Generate publication-quality figures for Step 2: E_group_10500 Pretraining & Real-Style Alignment Audit."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D_RUN_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500")
E_RUN_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500")
STEP2_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain")
AUDIT_DIR = STEP2_ROOT / "audit"
FIG_DIR = STEP2_ROOT / "figures"


def _load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def plot_fig1_convergence() -> None:
    d_recs = _load_jsonl(D_RUN_DIR / "train_metrics.jsonl")
    e_recs = _load_jsonl(E_RUN_DIR / "train_metrics.jsonl")

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.0), dpi=160)
    panels = [
        ("env_reward_rate", "A. Real-Env Task Reward Rate (/s)", "Reward Rate (/s)"),
        ("env_lin_rmse", "B. Online Linear Velocity RMSE (m/s)", "Lin Vel RMSE (m/s)"),
        ("Loss/state", "C. World Model State Loss", "WM State Loss"),
        ("WM_RMSE/lin_vel", "D. WM Multi-Step Lin-Vel RMSE (m/s)", "WM v_b RMSE (m/s)"),
        ("SIM_RTS/vb_rmse_vs_gt", "E. Online SIM_RTS vs GT Vel RMSE (m/s)", "RTS vs GT RMSE (m/s)"),
        ("Policy/mirror_loss", "F. Pure Actor Mirror Loss (w=0.5)", "Actor Mirror MSE"),
    ]
    for ax, (key, title, ylabel) in zip(axes.flat, panels):
        di = [r["iter"] for r in d_recs if key in r]
        dv = [r[key] for r in d_recs if key in r]
        ei = [r["iter"] for r in e_recs if key in r]
        ev = [r[key] for r in e_recs if key in r]
        ax.plot(di, dv, color="#1f77b4", lw=1.8, alpha=0.9, label="D_group_10500 (Ideal DR)")
        ax.plot(ei, ev, color="#d95f02", lw=1.9, alpha=0.95, label="E_group_10500 (Real-Style DR)")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5)
    fig.suptitle("Step 2 From-Scratch Pretraining Convergence: E_group_10500 vs D_group_10500 (10,500 iters, 4096 envs)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_pretrain_convergence_e_vs_d.png", dpi=160)
    plt.close(fig)


def plot_fig2_gait_and_stability(audit: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)
    dc, ec = audit["cpu_realstyle_and_stress"]["D_group_10500"], audit["cpu_realstyle_and_stress"]["E_group_10500"]
    dg, eg = audit["gpu_gait_symmetry"]["D_group_10500"], audit["gpu_gait_symmetry"]["E_group_10500"]

    # Panel A: Gait Symmetry & Yaw Drift
    ax = axes[0]
    cats = ["GPU\nlat_asym (%)", "RS CPU\nlat_asym (%)", "RS fwd05\n|yaw| (°/s)", "RS fwd08\n|yaw| (°/s)", "RS bwd04\n|yaw| (°/s)"]
    dv = [
        dg["lateral_vy_asym_pct"],
        dc["rs_symmetry"]["lat_asym_pct_mean"],
        dc["rs_gait_steady30"]["rs_steady30_fwd05"]["abs_yaw_deg_s"],
        dc["rs_gait_steady30"]["rs_steady30_fwd08"]["abs_yaw_deg_s"],
        dc["rs_gait_steady30"]["rs_steady30_bwd04"]["abs_yaw_deg_s"],
    ]
    ev = [
        eg["lateral_vy_asym_pct"],
        ec["rs_symmetry"]["lat_asym_pct_mean"],
        ec["rs_gait_steady30"]["rs_steady30_fwd05"]["abs_yaw_deg_s"],
        ec["rs_gait_steady30"]["rs_steady30_fwd08"]["abs_yaw_deg_s"],
        ec["rs_gait_steady30"]["rs_steady30_bwd04"]["abs_yaw_deg_s"],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, dv, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group_10500")
    b2 = ax.bar(x + w / 2, ev, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group_10500")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(3.0, color="green", ls="--", lw=1.0, alpha=0.8, label="RS lat_asym <= 3.0%")
    ax.axhline(0.8, color="red", ls=":", lw=1.1, alpha=0.8, label="|yaw| <= 0.8 °/s")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_title("A. Individual Asymmetry & Yaw Drift (20 Seeds)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8)

    # Panel B: Long-Horizon Fall Rate (Unloaded, Old-6, Old-3, 1.25x Stress)
    ax = axes[1]
    scats = ["RS Unl\nrep30_bwd", "RS Unl\nlong120", "RS Old-6\n60s", "RS Old-3\n60s", "1.25x Stress\n60s Switch"]
    df = [
        dc["rs_unl_rep30_bwd"]["fall_pct"],
        dc["rs_unl_long120_mixed"]["fall_pct"],
        dc["rs_old6_60s"]["fall_pct"],
        dc["rs_old3_60s"]["fall_pct"],
        dc["rs_stress_125x_60s"]["fall_pct"],
    ]
    ef = [
        ec["rs_unl_rep30_bwd"]["fall_pct"],
        ec["rs_unl_long120_mixed"]["fall_pct"],
        ec["rs_old6_60s"]["fall_pct"],
        ec["rs_old3_60s"]["fall_pct"],
        ec["rs_stress_125x_60s"]["fall_pct"],
    ]
    x2 = np.arange(len(scats))
    b1 = ax.bar(x2 - w / 2, df, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group_10500")
    b2 = ax.bar(x2 + w / 2, ef, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group_10500")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(scats, fontsize=8.5)
    ax.set_ylabel("Fall Rate (%)")
    ax.set_ylim(0, max(max(df + ef) * 1.22, 12.0))
    ax.set_title("B. Real-Style 200 Hz & 1.25x Over-Envelope Stability")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: Tracking vx_rmse on Real-Style Old-6, Old-3, Unloaded 120s, 1.25x Stress
    ax = axes[2]
    vcats = ["RS Unl\nfwd05", "RS Unl\nfwd08", "RS Unl\nbwd04", "RS Old-6\n60s", "RS Old-3\n60s", "1.25x Stress\n60s"]
    dvx = [
        dc["rs_gait_steady30"]["rs_steady30_fwd05"]["vx_rmse"],
        dc["rs_gait_steady30"]["rs_steady30_fwd08"]["vx_rmse"],
        dc["rs_gait_steady30"]["rs_steady30_bwd04"]["vx_rmse"],
        dc["rs_old6_60s"]["vx_rmse_alive"],
        dc["rs_old3_60s"]["vx_rmse_alive"],
        dc["rs_stress_125x_60s"]["vx_rmse_pen"],
    ]
    evx = [
        ec["rs_gait_steady30"]["rs_steady30_fwd05"]["vx_rmse"],
        ec["rs_gait_steady30"]["rs_steady30_fwd08"]["vx_rmse"],
        ec["rs_gait_steady30"]["rs_steady30_bwd04"]["vx_rmse"],
        ec["rs_old6_60s"]["vx_rmse_alive"],
        ec["rs_old3_60s"]["vx_rmse_alive"],
        ec["rs_stress_125x_60s"]["vx_rmse_pen"],
    ]
    x3 = np.arange(len(vcats))
    ax.bar(x3 - w / 2, dvx, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group_10500")
    ax.bar(x3 + w / 2, evx, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group_10500")
    ax.set_xticks(x3)
    ax.set_xticklabels(vcats, fontsize=8)
    ax.set_ylabel("Velocity Tracking RMSE (m/s)")
    ax.set_title("C. Real-Style Closed-Loop Velocity Tracking RMSE")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_gait_symmetry_and_stability_e_vs_d.png", dpi=160)
    plt.close(fig)


def plot_fig3_domain_shock_and_wm0(audit: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)
    dw = audit["wm0_open_loop"]["D_group_10500"]
    ew = audit["wm0_open_loop"]["E_group_10500"]
    sh = audit["wm_step0_domain_shock"]

    # Panel A: Native WM0 H=24 vxy RMSE across IdealO6, own RSO6, cross RSO6, REAL4, REAL10
    ax = axes[0]
    banks = [
        ("ideal_old6_val", "Ideal\nOld-6"),
        ("d_rso6_val", "D-Policy\nRS Old-6"),
        ("e_rso6_val", "E-Policy\nRS Old-6"),
        ("real_holdout4", "Real\nHoldout4"),
        ("real_challenge10", "Real\nChallenge10"),
    ]
    x = np.arange(len(banks))
    w = 0.36
    dv = [dw[k]["h24"]["vxy"] for k, _ in banks]
    ev = [ew[k]["h24"]["vxy"] for k, _ in banks]
    b1 = ax.bar(x - w / 2, dv, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group_10500 WM0")
    b2 = ax.bar(x + w / 2, ev, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group_10500 WM0")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.3)
    ax.axhline(0.020, color="green", ls="--", lw=1.1, label="Target RSO6 H24 <= 0.020 m/s")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in banks], fontsize=8.5)
    ax.set_ylabel("Open-Loop H=24 vxy RMSE (m/s)")
    ax.set_title("A. Native WM0 H=24 Prediction Error (SIM & REAL)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8)

    # Panel B: Zero-Shot Real H1 / H8 / H24 on REAL4 & REAL10
    ax = axes[1]
    rcats = ["REAL4\nH1", "REAL4\nH8", "REAL4\nH24", "REAL10\nH1", "REAL10\nH8", "REAL10\nH24"]
    dr = [dw["real_holdout4"][h]["vxy"] for h in ("h1", "h8", "h24")] + [dw["real_challenge10"][h]["vxy"] for h in ("h1", "h8", "h24")]
    er = [ew["real_holdout4"][h]["vxy"] for h in ("h1", "h8", "h24")] + [ew["real_challenge10"][h]["vxy"] for h in ("h1", "h8", "h24")]
    x2 = np.arange(len(rcats))
    b1 = ax.bar(x2 - w / 2, dr, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group_10500 WM0")
    b2 = ax.bar(x2 + w / 2, er, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group_10500 WM0")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x2)
    ax.set_xticklabels(rcats, fontsize=8.5)
    ax.set_ylabel("Zero-Shot Real vxy RMSE (m/s)")
    ax.set_title("B. Zero-Shot Real Robot Prediction (REAL4 & REAL10)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)

    # Panel C: WM Step-0 Domain Shock (loss_state & grad_norm_pred)
    ax = axes[2]
    sk = ["D on Ideal Old-6\n(Step1 Ref)", "D on RS Old-6\n(3.4× Pure Shock)", "E on E-RS Old-6\n(Native Same-Domain)"]
    s_loss = [
        sh["D_group_on_Ideal_Old6_ref"]["step0_loss_state"],
        sh["D_group_on_D_RS_Old6"]["step0_loss_state"],
        sh["E_group_on_E_RS_Old6"]["step0_loss_state"],
    ]
    s_gn = [
        sh["D_group_on_Ideal_Old6_ref"]["step0_grad_norm_pred"],
        sh["D_group_on_D_RS_Old6"]["step0_grad_norm_pred"],
        sh["E_group_on_E_RS_Old6"]["step0_grad_norm_pred"],
    ]
    x3 = np.arange(len(sk))
    b1 = ax.bar(x3 - w / 2, s_loss, w, color="#756bb1", edgecolor="black", lw=0.6, label="Step-0 WM loss_state")
    ax.set_ylabel("Step-0 loss_state", color="#54278f")
    ax.set_xticks(x3)
    ax.set_xticklabels(sk, fontsize=8.2)
    ax.set_title("C. WM Adaptation Step-0 Domain Shock Audit")
    ax.grid(axis="y", alpha=0.25)
    ax2 = ax.twinx()
    b2 = ax2.bar(x3 + w / 2, s_gn, w, color="#31a354", edgecolor="black", lw=0.6, alpha=0.85, label="Step-0 grad_norm_pred")
    ax2.set_ylabel("Step-0 grad_norm_pred", color="#006d2c")
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f"{h:.4f}", ha="center", va="bottom", fontsize=7.5)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(s_loss) * 1.25)
    ax2.set_ylim(0, max(s_gn) * 1.25)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_domain_shock_and_wm0_openloop.png", dpi=160)
    plt.close(fig)


def plot_fig4_real_knn(audit: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), dpi=160)
    kn = audit["real_to_sim_knn_alignment"]
    qsets = ["real_train22", "real_holdout4", "real_challenge10"]
    qlbls = ["real_train22\n(22 sessions)", "real_holdout4\n(4 sessions)", "real_challenge10\n(10 sessions)"]
    x = np.arange(len(qsets))
    w = 0.25

    for ax, latent_k, title in (
        (axes[0], "z_slow", "A. Slow Latent (z_slow) Real-to-Sim kNN Median Distance Ratio"),
        (axes[1], "z_fast", "B. Fast Latent (z_fast) Real-to-Sim kNN Median Distance Ratio"),
    ):
        d_own = [kn["D_group_10500"]["own_ideal_dg_rts"][q][latent_k]["nn_ratio_p50"] for q in qsets]
        d_rs = [kn["D_group_10500"]["d_realstyle_rts"][q][latent_k]["nn_ratio_p50"] for q in qsets]
        e_own = [kn["E_group_10500"]["own_e_realstyle_rts"][q][latent_k]["nn_ratio_p50"] for q in qsets]

        b1 = ax.bar(x - w, d_own, w, color="#3182bd", edgecolor="black", lw=0.6, label="D_group vs Ideal dg_rts (own)")
        b2 = ax.bar(x, d_rs, w, color="#9ecae1", edgecolor="black", lw=0.6, label="D_group vs D-RealStyle rts")
        b3 = ax.bar(x + w, e_own, w, color="#e6550d", edgecolor="black", lw=0.6, label="E_group vs E-RealStyle rts (own)")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.15, f"{h:.2f}×", ha="center", va="bottom", fontsize=7.6)
        ax.axhline(1.0, color="green", ls="--", lw=1.1, label="1.0× (In-distribution self-NN)")
        ax.set_xticks(x)
        ax.set_xticklabels(qlbls, fontsize=9)
        ax.set_ylabel("kNN Median Distance Ratio (Lower is Better)")
        ax.set_ylim(0, max(d_own + d_rs + e_own) * 1.24)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_real_latent_alignment_knn.png", dpi=160)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads((AUDIT_DIR / "task4_e_vs_d_full_audit.json").read_text(encoding="utf-8"))
    plot_fig1_convergence()
    plot_fig2_gait_and_stability(audit)
    plot_fig3_domain_shock_and_wm0(audit)
    plot_fig4_real_knn(audit)
    print(f"[OK] Saved 4 Step 2 figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
