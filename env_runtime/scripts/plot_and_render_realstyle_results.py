#!/usr/bin/env python3
"""Plot Training/Audit Curves and Render 2x2 Real-Style Closed-Loop Comparison Videos."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw
from tensordict import TensorDict

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    build_realstyle_mjmodel,
    make_realstyle_eval_schedule,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot")
FIG_DIR = OUT_ROOT / "figures"
VID_DIR = OUT_ROOT / "videos"
FIG_DIR.mkdir(parents=True, exist_ok=True)
VID_DIR.mkdir(parents=True, exist_ok=True)

DGROUP_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)


def _load_exp(tag: str) -> dict[str, Any] | None:
    p = OUT_ROOT / "experiments" / tag / f"experiment_results_{tag}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _load_aud(tag: str) -> dict[str, Any] | None:
    p = OUT_ROOT / "datasets" / tag / f"realism_audit_{tag}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def plot_fig1_realism() -> Path:
    ref_p1 = json.loads(Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part1_physics_timing_rts.json").read_text())
    ref_p2 = json.loads(Path("/root/autodl-tmp/fleet_v4_real_aware/data_dynamics_audit/audit_part2_identifiability_coverage.json").read_text())

    a_h6 = _load_aud("heavy6kg_scale_a")
    a_rp = _load_aud("rear_pendulum_2p5kg_scale_a")
    a_fp = _load_aud("front_pendulum_2p5kg_scale_a")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=150)

    # Panel A: Actuator 2-5Hz & 5-12Hz gain vs REAL & Ideal h6
    ax = axes[0, 0]
    labels = ["Ideal h6", "REAL22", "RS Rear2.5", "RS Front2.5"]
    g_25 = [
        ref_p1["sec2_sec4_50hz_physics"]["h6_gt"]["freq_response_50hz"]["tau_pd_act_to_eff"]["2-5Hz"]["gain_legs12_mean"],
        ref_p1["sec2_sec4_50hz_physics"]["real_train22"]["freq_response_50hz"]["tau_pd_act_to_eff"]["2-5Hz"]["gain_legs12_mean"],
        a_rp["physics_50hz"]["sim_rts"]["freq_response_50hz"]["tau_pd_act_to_eff"]["2-5Hz"]["gain_legs12_mean"],
        a_fp["physics_50hz"]["sim_rts"]["freq_response_50hz"]["tau_pd_act_to_eff"]["2-5Hz"]["gain_legs12_mean"],
    ]
    g_512 = [
        ref_p1["sec2_sec4_50hz_physics"]["h6_gt"]["freq_response_50hz"]["tau_pd_act_to_eff"]["5-12Hz"]["gain_legs12_mean"],
        ref_p1["sec2_sec4_50hz_physics"]["real_train22"]["freq_response_50hz"]["tau_pd_act_to_eff"]["5-12Hz"]["gain_legs12_mean"],
        a_rp["physics_50hz"]["sim_rts"]["freq_response_50hz"]["tau_pd_act_to_eff"]["5-12Hz"]["gain_legs12_mean"],
        a_fp["physics_50hz"]["sim_rts"]["freq_response_50hz"]["tau_pd_act_to_eff"]["5-12Hz"]["gain_legs12_mean"],
    ]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, g_25, w, label="2-5 Hz Gain", color="#3b82f6")
    ax.bar(x + w / 2, g_512, w, label="5-12 Hz Gain", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Leg Mean Transfer Gain")
    ax.set_title("A. Actuator Transfer Gain (Real-Style vs REAL22 vs Ideal)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Velocity Estimator H8 dvx RMSE vs Independent GT (E1 vs RTS vs Comp)
    ax = axes[0, 1]
    conds = ["RS +6kg", "RS Rear 2.5kg", "RS Front 2.5kg"]
    auds = [a_h6, a_rp, a_fp]
    e1_h8 = [a["vel_vs_gt"]["sim_e1"]["horizon_state_change_rmse"]["H8"]["dvx_rmse"] for a in auds]
    rts_h8 = [a["vel_vs_gt"]["sim_rts"]["horizon_state_change_rmse"]["H8"]["dvx_rmse"] for a in auds]
    cmp_h8 = [a["vel_vs_gt"]["sim_comp"]["horizon_state_change_rmse"]["H8"]["dvx_rmse"] for a in auds]
    x = np.arange(len(conds))
    w = 0.25
    ax.bar(x - w, e1_h8, w, label="E1_causal", color="#ef4444")
    ax.bar(x, rts_h8, w, label="RTS_adapt_s15", color="#64748b")
    ax.bar(x + w, cmp_h8, w, label="Comp_fc1p5_lp15", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(conds)
    ax.set_ylabel("H8 dvx RMSE vs True GT (m/s)")
    ax.set_title("B. Supervision Quality vs Independent GT (H8 Δv_x RMSE)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel C: Action Identifiability dvx Marginal dR2 (RTS vs Comp vs Ideal vs REAL)
    ax = axes[1, 0]
    id_labels = ["Ideal\nh6_rts", "Ideal\ndg_rts", "REAL22\n->H4", "REAL22\n->C10", "RS +6kg\nRTS", "RS +6kg\nComp", "RS Rear\nRTS", "RS Rear\nComp"]
    def _dr2_vx(ident_d):
        rg = ident_d["ridge_h1"]
        return rg["B_plus_action_t"]["metrics"]["dvx"]["r2"] - rg["A1_state_hist_prev_act"]["metrics"]["dvx"]["r2"]
    vals = [
        _dr2_vx(ref_p2["sec5_action_identifiability"]["h6_rts_4tr_2te"]),
        _dr2_vx(ref_p2["sec5_action_identifiability"]["dg_rts_24tr_12te"]),
        _dr2_vx(ref_p2["sec5_action_identifiability"]["real_22tr_to_holdout4"]),
        _dr2_vx(ref_p2["sec5_action_identifiability"]["real_22tr_to_challenge10"]),
        _dr2_vx(a_h6["identifiability"]["sim_rts"]),
        _dr2_vx(a_h6["identifiability"]["sim_comp"]),
        _dr2_vx(a_rp["identifiability"]["sim_rts"]),
        _dr2_vx(a_rp["identifiability"]["sim_comp"]),
    ]
    colors = ["#94a3b8", "#94a3b8", "#ef4444", "#dc2626", "#3b82f6", "#10b981", "#3b82f6", "#10b981"]
    ax.bar(np.arange(len(id_labels)), vals, color=colors)
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xticks(np.arange(len(id_labels)))
    ax.set_xticklabels(id_labels, fontsize=8)
    ax.set_ylabel("H1 dvx Marginal ΔR² (B - A1)")
    ax.set_title("C. Action Identifiability Collapse Reproduced (Full-Session Holdout)")
    ax.grid(axis="y", alpha=0.3)

    # Panel D: IMU Specific Force Consistency R2 (ax, ay, az)
    ax = axes[1, 1]
    imu_names = ["Ideal dg_gt", "REAL22", "RS +6kg", "RS Rear2.5", "RS Front2.5"]
    imu_srcs = [
        ref_p1["sec2_sec4_50hz_physics"]["dg_gt"]["root_imu_accel_consistency"],
        ref_p1["sec2_sec4_50hz_physics"]["real_train22"]["root_imu_accel_consistency"],
        a_h6["physics_50hz"]["sim_rts"]["root_imu_accel_consistency"],
        a_rp["physics_50hz"]["sim_rts"]["root_imu_accel_consistency"],
        a_fp["physics_50hz"]["sim_rts"]["root_imu_accel_consistency"],
    ]
    x = np.arange(len(imu_names))
    w = 0.25
    ax.bar(x - w, [s["ax"]["vs_specific_force_r2"] for s in imu_srcs], w, label="ax R²", color="#3b82f6")
    ax.bar(x, [s["ay"]["vs_specific_force_r2"] for s in imu_srcs], w, label="ay R²", color="#10b981")
    ax.bar(x + w, [s["az"]["vs_specific_force_r2"] for s in imu_srcs], w, label="az R²", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(imu_names, fontsize=9)
    ax.set_ylabel("IMU a_b vs Specific Force R²")
    ax.set_title("D. IMU High-Freq Impact Vibration Consistency")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_p = FIG_DIR / "fig1_data_realism_vs_real_and_ideal.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig2_bptt_curves() -> Path:
    conds = [
        ("heavy6kg_scale_a", "+6 kg (Scale A, 3.4k)"),
        ("rear_pendulum_2p5kg_scale_a", "Rear Pendulum 2.5 kg (Scale A, 3.4k)"),
        ("front_pendulum_2p5kg_scale_a", "Front Pendulum 2.5 kg (Scale A, 3.0k)"),
    ]
    arms = [
        ("REALSTYLE-WM0", "#94a3b8", "--", "o"),
        ("REALSTYLE-Joint-RTS", "#ef4444", "-", "s"),
        ("REALSTYLE-Joint-Comp", "#10b981", "-", "^"),
        ("REALSTYLE-Joint-Comp-JVP", "#2563eb", "-", "D"),
    ]
    steps = [0, 5, 10, 20, 40, 60]

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=150)
    for r, (tag, title) in enumerate(conds):
        exp = _load_exp(tag)
        if exp is None:
            continue
        base_t = exp["Baseline"]["realstyle_target_closed_loop"]["summary"]
        base_u = exp["Baseline"]["realstyle_unloaded_closed_loop"]["summary"]

        for arm_name, col, ls, mk in arms:
            if arm_name not in exp["arms"]:
                continue
            st = exp["arms"][arm_name]["stages"]
            fall_t = [st[f"step{s}"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for s in steps]
            vx_t = [st[f"step{s}"]["realstyle_target_closed_loop"]["summary"]["mean_vx_rmse"] for s in steps]
            fall_u = [st[f"step{s}"]["realstyle_unloaded_closed_loop"]["summary"]["fall_pct"] for s in steps]
            gap_n = [st[f"step{s}"]["pred_vs_true_gap_nominal"]["signed_gap_wm_minus_true"] for s in steps]

            axes[r, 0].plot(steps, fall_t, color=col, linestyle=ls, marker=mk, linewidth=2, label=arm_name)
            axes[r, 1].plot(steps, vx_t, color=col, linestyle=ls, marker=mk, linewidth=2, label=arm_name)
            axes[r, 2].plot(steps, gap_n, color=col, linestyle=ls, marker=mk, linewidth=2, label=f"{arm_name} gap")

        axes[r, 0].axhline(base_t["fall_pct"], color="k", linestyle=":", linewidth=1.3, label="Baseline")
        axes[r, 1].axhline(base_t["mean_vx_rmse"], color="k", linestyle=":", linewidth=1.3, label="Baseline")
        axes[r, 0].set_ylabel(f"{title}\nTarget Fall (%)")
        axes[r, 1].set_ylabel("Target vx RMSE (m/s)")
        axes[r, 2].set_ylabel("Nominal Pred-True Gap")
        for c in range(3):
            axes[r, c].grid(alpha=0.3)
            axes[r, c].set_xticks(steps)
            if r == 2:
                axes[r, c].set_xlabel("BPTT Step")
        if r == 0:
            axes[r, 0].set_title("Target Load Fall Rate vs BPTT Step")
            axes[r, 1].set_title("Target Load vx RMSE vs BPTT Step")
            axes[r, 2].set_title("Imagined - True Return Gap (Nominal)")
            axes[r, 0].legend(fontsize=7.5, loc="best")

    fig.tight_layout()
    out_p = FIG_DIR / "fig2_scale_a_training_and_bptt_curves.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


def plot_fig3_scale_b_and_gradients() -> Path:
    exp_a = _load_exp("rear_pendulum_2p5kg_scale_a")
    exp_b = _load_exp("rear_pendulum_2p5kg_scale_b")
    exp_fp = _load_exp("front_pendulum_2p5kg_scale_a")
    exp_h6 = _load_exp("heavy6kg_scale_a")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)

    # Panel 1: Post-WM Independent GT H8 vxy RMSE across all 3 Scale A loads
    ax = axes[0]
    tags = [("heavy6kg", exp_h6), ("rear_2.5kg", exp_a), ("front_2.5kg", exp_fp)]
    x = np.arange(len(tags))
    w = 0.2
    for idx, (aname, col, lbl) in enumerate([
        ("Baseline", "#64748b", "Baseline"),
        ("REALSTYLE-Joint-RTS", "#ef4444", "Joint-RTS"),
        ("REALSTYLE-Joint-Comp", "#10b981", "Joint-Comp"),
        ("REALSTYLE-Joint-Comp-JVP", "#2563eb", "Joint-Comp-JVP"),
    ]):
        vals = []
        for _, ex in tags:
            d = ex["Baseline"] if aname == "Baseline" else ex["arms"][aname]
            vals.append(d["post_wm_diagnostics"]["wm_target_holdout_gt"]["h8"]["vxy"])
        ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tags])
    ax.set_ylabel("Target Holdout GT H8 vxy RMSE (m/s)")
    ax.set_title("Post-WM Prediction vs Independent GT (H8)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Target-load physical FD H8 & H24 Return Gradient Cosine
    ax = axes[1]
    for idx, (aname, col, lbl) in enumerate([
        ("Baseline", "#64748b", "Baseline"),
        ("REALSTYLE-Joint-RTS", "#ef4444", "Joint-RTS"),
        ("REALSTYLE-Joint-Comp", "#10b981", "Joint-Comp"),
        ("REALSTYLE-Joint-Comp-JVP", "#2563eb", "Joint-Comp-JVP"),
    ]):
        vals = []
        for _, ex in tags:
            d = ex["Baseline"] if aname == "Baseline" else ex["arms"][aname]
            vals.append(d["post_wm_diagnostics"]["target_load_jacobian_and_retgrad"]["return_grads_vs_target_fd"]["h8"]["cos_mean"])
        ax.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    ax.axhline(0.0, color="k", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tags])
    ax.set_ylabel("Target Load H8 Return Grad Cos vs MuJoCo FD")
    ax.set_title("True Physics H8 Return Gradient Alignment")
    ax.grid(axis="y", alpha=0.3)

    # Panel 3: Scale A (3.4k) vs Scale B (22.5k) on rear_pendulum_2p5kg (Fall % vs BPTT step)
    ax = axes[2]
    steps = [0, 5, 10, 20, 40, 60]
    if exp_b is not None:
        for ex, suffix, ls in [(exp_a, "ScaleA(3.4k)", "--"), (exp_b, "ScaleB(22.5k)", "-")]:
            for aname, col, short in [
                ("REALSTYLE-Joint-RTS", "#ef4444", "RTS"),
                ("REALSTYLE-Joint-Comp", "#10b981", "Comp"),
                ("REALSTYLE-Joint-Comp-JVP", "#2563eb", "Comp+JVP"),
            ]:
                if aname not in ex.get("arms", {}):
                    continue
                st = ex["arms"][aname]["stages"]
                ys = [st[f"step{s}"]["realstyle_target_closed_loop"]["summary"]["fall_pct"] for s in steps]
                ax.plot(steps, ys, color=col, linestyle=ls, marker="o", linewidth=2, label=f"{short} {suffix}")
        ax.set_title("Rear 2.5kg: Scale A (3.4k) vs Scale B (22.5k)")
        ax.set_xlabel("BPTT Step")
        ax.set_ylabel("Target Fall Rate (%)")
        ax.set_xticks(steps)
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3)
    else:
        ax.text(0.5, 0.5, "Scale B pending", ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    out_p = FIG_DIR / "fig3_wm_gt_jacobian_and_scale_b.png"
    fig.savefig(out_p)
    plt.close(fig)
    return out_p


@torch.no_grad()
def _render_single_realstyle_rollout(
    ckpt_path: Path,
    condition: str,
    regime: str,
    label: str,
    cfg: RealStyleSimCfg,
    *,
    eval_steps: int = 250,
    width: int = 480,
    height: int = 360,
    seed: int = 9001,
    device: str = "cpu",
) -> list[np.ndarray]:
    bundle = load_checkpoint_bundle(ckpt_path, device=device)
    model = build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=True)
    stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed)
    stepper.reset()
    renderer = mujoco.Renderer(model, height=height, width=width)
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "side_track")

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    h_len = int(bundle.history_length)
    enc_len = int(slow_enc.history_length)
    fast_len = int(fast_enc.history_length)
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps))
    bound = float(bundle.env_cfg.action_bound)
    act_scale = float(bundle.env_cfg.action_scale)
    actor_uses_ctx = getattr(actor, "context_dim", 0) > 0

    obs72_0, enc97_0, _, _ = stepper.get_onboard_obs(allow_stale=False)
    hist = torch.from_numpy(obs72_0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
    enc_hist = torch.from_numpy(enc97_0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((1, slow_enc.output_dim), device=device)
    smoother = CausalContextSmoother(
        1,
        slow_enc.output_dim,
        enabled=slow_enc.cfg.context_smoothing_enabled,
        beta=slow_enc.cfg.context_smoothing_beta,
        num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
        device=device,
    )
    ctx_steps = 0
    ctx_need = True
    cmds = make_realstyle_eval_schedule(regime, eval_steps)

    frames: list[np.ndarray] = []
    fell_at: int | None = None
    for t in range(eval_steps):
        if fell_at is None:
            obs72_t, enc97_t, _, _ = stepper.get_onboard_obs(allow_stale=(t > 0))
            if t > 0:
                hist = torch.cat([hist[:, 1:], torch.from_numpy(obs72_t).to(device).view(1, 1, 72)], dim=1)
                enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(enc97_t).to(device).view(1, 1, 97)], dim=1)
                enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)
            if ctx_need or ctx_steps >= ctx_int:
                z_slow = smoother.push_and_compute(torch.tensor([0], device=device), slow_enc(enc_hist, enc_mask).float())
                ctx_steps = 0
                ctx_need = False
            z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
            td_d = {"history": hist, "command": torch.from_numpy(cmds[t]).to(device).view(1, 3)}
            if actor_uses_ctx:
                td_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
            act_t = actor(TensorDict(td_d, batch_size=[1], device=device)).float()[0].cpu().numpy()
            res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
            ctx_steps += 1
            if res["terminated"]:
                fell_at = t

        if t % 2 == 0:  # 25 fps output
            renderer.update_scene(stepper.data, camera=cam_id)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            status = f"FELL @ {fell_at*0.02:.2f}s" if fell_at is not None else f"t={t*0.02:.2f}s cmd=({cmds[t,0]:+.2f},{cmds[t,1]:+.2f})"
            draw.rectangle([(4, 4), (width - 4, 28)], fill=(0, 0, 0))
            draw.text((10, 9), f"{label} | {status}", fill=(255, 110, 110) if fell_at is not None else (240, 255, 240))
            frames.append(np.asarray(img))
    renderer.close()
    return frames


def render_2x2_video(
    out_path: Path,
    condition: str,
    regime: str,
    panels: list[tuple[str, Path]],
    *,
    eval_steps: int = 250,
) -> Path:
    cfg = RealStyleSimCfg()
    seqs = [
        _render_single_realstyle_rollout(p, condition, regime, lbl, cfg, eval_steps=eval_steps, device="cpu")
        for lbl, p in panels
    ]
    n_f = min(len(s) for s in seqs)
    grid_frames = []
    for i in range(n_f):
        top = np.concatenate([seqs[0][i], seqs[1][i]], axis=1)
        bot = np.concatenate([seqs[2][i], seqs[3][i]], axis=1)
        grid_frames.append(np.concatenate([top, bot], axis=0))
    media.write_video(out_path, grid_frames, fps=25)
    print(f"[Video Saved] {out_path}", flush=True)
    return out_path


def main() -> None:
    print("Plotting figures...", flush=True)
    print(" ", plot_fig1_realism(), flush=True)
    print(" ", plot_fig2_bptt_curves(), flush=True)
    print(" ", plot_fig3_scale_b_and_gradients(), flush=True)

    print("Rendering 2x2 real-style closed-loop comparison videos...", flush=True)
    # 1. Rear pendulum 2.5kg @ step40 on cmd_switch_omni (mid/late BPTT RTS vs Comp vs Comp+JVP!)
    rp_dir = OUT_ROOT / "experiments" / "rear_pendulum_2p5kg_scale_a" / "checkpoints"
    render_2x2_video(
        VID_DIR / "compare_rear_pendulum_scaleA_step40_cmdswitch.mp4",
        "rear_pendulum_2p5kg",
        "cmd_switch_omni",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("Joint-RTS @ step40", rp_dir / "REALSTYLE-Joint-RTS" / "ckpt_step040.pt"),
            ("Joint-Comp @ step40", rp_dir / "REALSTYLE-Joint-Comp" / "ckpt_step040.pt"),
            ("Joint-Comp-JVP @ step40", rp_dir / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step040.pt"),
        ],
    )
    # 2. Front pendulum 2.5kg @ step20 on start_stop_fwd
    fp_dir = OUT_ROOT / "experiments" / "front_pendulum_2p5kg_scale_a" / "checkpoints"
    render_2x2_video(
        VID_DIR / "compare_front_pendulum_scaleA_step20_startstop.mp4",
        "front_pendulum_2p5kg",
        "start_stop_fwd",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("Joint-RTS @ step20", fp_dir / "REALSTYLE-Joint-RTS" / "ckpt_step020.pt"),
            ("Joint-Comp @ step20", fp_dir / "REALSTYLE-Joint-Comp" / "ckpt_step020.pt"),
            ("Joint-Comp-JVP @ step20", fp_dir / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step020.pt"),
        ],
    )
    # 3. Heavy +6kg @ step60 on fwd_05
    h6_dir = OUT_ROOT / "experiments" / "heavy6kg_scale_a" / "checkpoints"
    render_2x2_video(
        VID_DIR / "compare_heavy6kg_scaleA_step60_fwd05.mp4",
        "heavy6kg",
        "fwd_05",
        [
            ("Baseline (D_group_10500)", DGROUP_CKPT),
            ("Joint-RTS @ step60", h6_dir / "REALSTYLE-Joint-RTS" / "ckpt_step060.pt"),
            ("Joint-Comp @ step60", h6_dir / "REALSTYLE-Joint-Comp" / "ckpt_step060.pt"),
            ("Joint-Comp-JVP @ step60", h6_dir / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step060.pt"),
        ],
    )


if __name__ == "__main__":
    main()
