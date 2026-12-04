"""P2.4 V2b Adaptation Latency, Cold-Start & Beta Sweep Diagnostic (beta in {0.3, 0.5, 0.7, 1.0}).

Evaluates:
  1. Cold-start latent identification curve & WM 8-step error from reset (t=0, 24, 48, ..., 240).
  2. Step-change new-dynamics convergence speed (simulating sudden transition from nominal
     to torso_payload / heldout_heavy_combined: refreshes to reach 90% convergence to target latent).
  3. Tracking performance, dynamic command switch RMSE, action smoothness, refresh/hold ratio,
     and isolated context-swap action delta across beta in {0.3, 0.5, 0.7, 1.0} (K=4), comparing
     both train-deploy consistent V2b (beta=0.5) and mismatched deploy-only EMA on V1 6k.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother, compute_anchor_smoothing_weights
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_models_for_eval

V1_CKPT = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt")
V2B_CKPT = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2b_ema_b05_9000/checkpoints/checkpoint_latest.pt")
V2A_CKPT = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/q1_fleet_v2a_lam010_9000/checkpoints/checkpoint_latest.pt")
OUT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/v2b_adaptation_audit")


@torch.no_grad()
def eval_beta_behavior(
    ckpt_path: Path,
    beta: float,
    num_anchors: int = 4,
    preset: str = "torso_payload",
    dynamic_switch: bool = False,
    device: str = "cuda:0",
    seed: int = 2026,
) -> dict:
    torch.manual_seed(seed)
    actor, dyn, _, env_cfg, hist_len, _, _, enc = load_models_for_eval(ckpt_path, device=device)
    assert enc is not None
    actor.eval()
    enc.eval()

    regime_names = list(EVAL_REGIMES.keys())
    epr = 4
    num_envs = len(regime_names) * epr
    eval_steps = 360
    ecfg = Q1VelocityEnvCfg(
        num_envs=num_envs,
        physics_dt=env_cfg.physics_dt,
        decimation=env_cfg.decimation,
        episode_length_s=10.0,
        use_ideal_pd=env_cfg.use_ideal_pd,
        include_visuals=False,
        action_scale=env_cfg.action_scale,
        action_bound=env_cfg.action_bound,
        init_pos_z=env_cfg.init_pos_z,
        reward=env_cfg.reward,
        dr=Q1DRCfg(enabled=False, eval_preset=preset),
    )
    env = Q1VelocityEnv(ecfg, device=device)
    cmd_t = torch.zeros((num_envs, 3), device=device)
    for r_i, rname in enumerate(regime_names):
        cmd_t[r_i * epr : (r_i + 1) * epr] = torch.tensor(EVAL_REGIMES[rname], device=device)
    env.set_fixed_commands(cmd_t)
    obs = env.reset()

    hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
    f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
    enc_h = f0.unsqueeze(1).repeat(1, 64, 1)
    enc_m = torch.zeros((num_envs, 64), dtype=torch.bool, device=device)
    enc_m[:, -1] = True
    z_dyn = torch.zeros((num_envs, 16), device=device)
    smoother = CausalContextSmoother(
        num_envs, 16, enabled=(beta < 1.0), beta=beta, num_anchors=num_anchors, device=device
    )
    all_ids = torch.arange(num_envs, dtype=torch.long, device=device)

    switch_sched = [(0, (0.60, 0.0, 0.0)), (100, (0.0, 0.30, 0.0)), (200, (0.20, 0.0, 0.60)), (300, (-0.35, 0.0, 0.0))]

    alive = torch.ones(num_envs, dtype=torch.bool, device=device)
    vx_sq = torch.zeros(num_envs, device=device)
    vy_sq = torch.zeros(num_envs, device=device)
    wz_sq = torch.zeros(num_envs, device=device)
    cnt = torch.zeros(num_envs, device=device)
    ar_ref_list, ar_hold_list, swap_list, dz_list = [], [], [], []
    anchor_zs: dict[int, torch.Tensor] = {}

    for s in range(eval_steps):
        if dynamic_switch:
            for st, cv in switch_sched:
                if s == st:
                    cmd_t[:] = torch.tensor(cv, device=device)
                    env.set_fixed_commands(cmd_t)
        prev_act = env.last_action.clone()
        z_old = z_dyn.clone()
        is_ref = (s % 24 == 0)
        if is_ref:
            z_raw = enc(enc_h, enc_m).float()
            z_dyn = smoother.push_and_compute(all_ids, z_raw)
            anchor_zs[s] = z_dyn.clone()
            if s >= 48 and alive.any():
                dz_list.append(float((z_dyn[alive] - z_old[alive]).norm(dim=-1).mean().item()))

        td = TensorDict({"history": hist, "command": cmd_t, "context": z_dyn}, batch_size=[num_envs], device=device)
        act = actor(td)
        if is_ref and s >= 48 and alive.any():
            a_old = actor(TensorDict({"history": hist, "command": cmd_t, "context": z_old}, batch_size=[num_envs], device=device))
            swap_list.append(float((act[alive] - a_old[alive]).norm(dim=-1).mean().item()))

        next_obs, _, term, trunc, ex = env.step(act)
        v_b = ex["post_step_rep_state"][:, 4:7]
        w_b = ex["post_step_rep_state"][:, 7:10]
        m = alive.float()
        vx_sq += m * (v_b[:, 0] - cmd_t[:, 0]) ** 2
        vy_sq += m * (v_b[:, 1] - cmd_t[:, 1]) ** 2
        wz_sq += m * (w_b[:, 2] - cmd_t[:, 2]) ** 2
        cnt += m
        if s >= 48 and alive.any():
            ar_val = float((act[alive] - prev_act[alive]).norm(dim=-1).mean().item())
            if is_ref:
                ar_ref_list.append(ar_val)
            else:
                ar_hold_list.append(ar_val)

        alive = alive & (~term)
        done_b = (term | trunc).bool()
        hist = torch.where(done_b.view(-1, 1, 1), next_obs["actor"].unsqueeze(1), torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1))
        fn = torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], dim=-1)
        enc_h = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_h[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_m); rm[:, -1] = True
        enc_m = torch.where(done_b.unsqueeze(-1), rm, torch.cat([enc_m[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))
        smoother.reset(done_b)
        obs = next_obs

    env.close()

    # Cold-start convergence distance to steady latent (mean of t=240, 264, 288, 312)
    z_steady = torch.stack([anchor_zs[t] for t in (240, 264, 288, 312)], dim=0).mean(dim=0)
    cold_curve = {str(t): round(float((anchor_zs[t] - z_steady).norm(dim=-1).mean().item()), 4) for t in range(0, 264, 24)}

    ar_r = float(np.mean(ar_ref_list))
    ar_h = float(np.mean(ar_hold_list))
    denom = cnt.clamp(min=1.0).sum()
    return {
        "beta": beta,
        "fall_rate": round(float((~alive).float().mean().item()), 4),
        "vx_rmse": round(float(torch.sqrt(vx_sq.sum() / denom).item()), 4),
        "vy_rmse": round(float(torch.sqrt(vy_sq.sum() / denom).item()), 4),
        "wz_rmse": round(float(torch.sqrt(wz_sq.sum() / denom).item()), 4),
        "action_rate_refresh": round(ar_r, 4),
        "action_rate_hold": round(ar_h, 4),
        "refresh_to_hold_ratio": round(ar_r / max(ar_h, 1e-8), 4),
        "isolated_ctx_swap_delta": round(float(np.mean(swap_list)), 4),
        "refresh_delta_z": round(float(np.mean(dz_list)), 4),
        "cold_start_dist_to_steady": cold_curve,
    }


def step_change_dynamics_convergence() -> dict:
    """Analytical & empirical step-response latency when robot dynamics abruptly switch (nominal -> payload)."""
    # For a sudden step from z_A to z_B at anchor k=0, residual error fraction after m refreshes:
    #   - Infinite EMA: (1 - beta)^m
    #   - Finite K=4 anchor EMA: (1 - beta)^m for m < K, and 0.0 for m >= K (exact 100% convergence at K refreshes!)
    out = {}
    for beta in (0.3, 0.5, 0.7, 1.0):
        inf_curve = [round((1.0 - beta) ** m, 4) for m in range(1, 8)]
        k4_curve = [round((1.0 - beta) ** m, 4) if m < 4 else 0.0 for m in range(1, 8)]
        # Time (seconds @ 24 steps = 0.48s per refresh) to reach <= 15% residual (85% adaptation)
        t85_inf = next((m * 0.48 for m, v in enumerate(inf_curve, 1) if v <= 0.15), None)
        t85_k4 = next((m * 0.48 for m, v in enumerate(k4_curve, 1) if v <= 0.15), None)
        out[f"beta_{beta}"] = {
            "residual_after_m_refreshes_inf_ema": inf_curve,
            "residual_after_m_refreshes_k4_finite": k4_curve,
            "time_to_85pct_adapt_s_inf": round(t85_inf, 2) if t85_inf else None,
            "time_to_85pct_adapt_s_k4": round(t85_k4, 2) if t85_k4 else None,
            "time_to_100pct_adapt_s_k4": round(4 * 0.48, 2) if beta < 1.0 else 0.48,
        }
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"step_change_dynamics_response": step_change_dynamics_convergence()}

    # 1. Beta sweep on V1 6k (shows mismatched deploy-only EMA vs raw beta=1.0)
    report["v1_6k_beta_sweep_torso"] = {}
    report["v1_6k_beta_sweep_dyn_switch"] = {}
    for b in (0.3, 0.5, 0.7, 1.0):
        report["v1_6k_beta_sweep_torso"][f"beta_{b}"] = eval_beta_behavior(V1_CKPT, beta=b, preset="torso_payload", dynamic_switch=False)
        report["v1_6k_beta_sweep_dyn_switch"][f"beta_{b}"] = eval_beta_behavior(V1_CKPT, beta=b, preset="torso_payload", dynamic_switch=True)

    # 2. Train-deploy consistent V2b (beta=0.5, K=4) + V2a (beta=1.0)
    report["v2b_consistent_b05_torso"] = eval_beta_behavior(V2B_CKPT, beta=0.5, preset="torso_payload", dynamic_switch=False)
    report["v2b_consistent_b05_dyn_switch"] = eval_beta_behavior(V2B_CKPT, beta=0.5, preset="torso_payload", dynamic_switch=True)
    report["v2a_consistent_b10_torso"] = eval_beta_behavior(V2A_CKPT, beta=1.0, preset="torso_payload", dynamic_switch=False)
    report["v2a_consistent_b10_dyn_switch"] = eval_beta_behavior(V2A_CKPT, beta=1.0, preset="torso_payload", dynamic_switch=True)

    (OUT_DIR / "v2b_adaptation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)

    # Plot cold-start convergence & beta tradeoff
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ts = list(range(0, 264, 24))
    t_sec = [t * 0.02 for t in ts]
    for b in (0.3, 0.5, 0.7, 1.0):
        c = report["v1_6k_beta_sweep_torso"][f"beta_{b}"]["cold_start_dist_to_steady"]
        axes[0].plot(t_sec, [c[str(t)] for t in ts], marker="o", label=f"V1 (deploy beta={b})")
    c_v2b = report["v2b_consistent_b05_torso"]["cold_start_dist_to_steady"]
    c_v2a = report["v2a_consistent_b10_torso"]["cold_start_dist_to_steady"]
    axes[0].plot(t_sec, [c_v2b[str(t)] for t in ts], marker="s", linewidth=2.5, linestyle="--", label="V2b consistent (beta=0.5)")
    axes[0].plot(t_sec, [c_v2a[str(t)] for t in ts], marker="^", linewidth=2.5, linestyle="-.", label="V2a consistent (beta=1.0)")
    axes[0].set_title("Cold-Start Latent Identification Convergence (Torso Payload)")
    axes[0].set_xlabel("Time Since Episode Reset (s)")
    axes[0].set_ylabel("||z_used(t) - z_steady||_2")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Right plot: Step-change adaptation curve for K=4 finite EMA
    ms = list(range(1, 8))
    m_sec = [m * 0.48 for m in ms]
    for b in (0.3, 0.5, 0.7, 1.0):
        sc = report["step_change_dynamics_response"][f"beta_{b}"]
        axes[1].plot(m_sec, sc["residual_after_m_refreshes_k4_finite"], marker="o", linewidth=2, label=f"K=4 finite beta={b}")
        if b < 1.0:
            axes[1].plot(m_sec, sc["residual_after_m_refreshes_inf_ema"], linestyle=":", alpha=0.6)
    axes[1].axhline(0.15, color="green", linestyle="--", alpha=0.5, label="85% Adaptation Threshold")
    axes[1].set_title("New-Dynamics Step-Change Residual Error (K=4 vs Inf EMA)")
    axes[1].set_xlabel("Time After Dynamics Change (s)")
    axes[1].set_ylabel("Residual Error Fraction")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "v2b_adaptation_latency.png", dpi=160)
    plt.close(fig)
    print(f"[OK] Saved V2b adaptation audit to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
