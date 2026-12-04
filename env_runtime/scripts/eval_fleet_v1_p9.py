"""P9 Comprehensive Encoder Effectiveness, Multi-Dynamics & Latent Diagnostics Suite.

Evaluates:
  A. World Model 1/8/16/24-step open-loop accuracy on IDENTICAL held-out trajectories
     comparing: (1) Correct Context, (2) Zero Context, (3) Command+State-Matched
     Cross-Dynamics Shuffled Context, (4) Fair No-Encoder Constant-Context DR Baseline.
  B. Actor Context dependency (Correct vs Zero vs Cross-Dynamics Swapped Context vs No-Encoder Baseline).
  C. Multi-dynamics locomotion (Nominal, Friction low/high, Torso/Arm/Leg payload,
     Held-out low-friction & heavy-combined) across all 7 commands + dynamic command switching.
  D. Latent diagnostics: per-dim variance, inter-dynamics distance vs intra-dynamics command
     stability, refresh-step latent/action delta, prediction gain, and 2D PCA plot.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mediapy as media
import numpy as np
import torch
from PIL import Image
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, evaluate_policy_and_wm, load_models_for_eval

DYNAMICS_PRESETS: tuple[str, ...] = (
    "nominal",
    "friction_low",
    "friction_high",
    "torso_payload",
    "arm_payload",
    "leg_payload",
    "heldout_low_friction",
    "heldout_heavy_combined",
)


@torch.no_grad()
def collect_heldout_trajectories(
    actor,
    history_encoder,
    base_env_cfg: Q1VelocityEnvCfg,
    hist_len: int,
    presets: tuple[str, ...],
    envs_per_regime: int = 4,
    total_steps: int = 128,
    t0: int = 80,
    horizon: int = 24,
    device: str = "cuda:0",
) -> dict:
    """Collect clean held-out trajectories across all dynamics presets & 7 commands."""
    regime_names = list(EVAL_REGIMES.keys())
    n_reg = len(regime_names)
    num_envs = n_reg * envs_per_regime
    enc_len = history_encoder.history_length
    ctx_interval = max(1, history_encoder.cfg.context_update_interval_steps)

    all_s_seq = []
    all_a_seq = []
    all_enc_h = []
    all_enc_m = []
    all_z = []
    all_preset_idx = []
    all_cmd_idx = []
    refresh_stats = {"z_deltas_by_step": {}, "act_delta_refresh": [], "act_delta_hold": []}

    for p_idx, preset in enumerate(presets):
        cfg = Q1VelocityEnvCfg(
            num_envs=num_envs,
            physics_dt=base_env_cfg.physics_dt,
            decimation=base_env_cfg.decimation,
            episode_length_s=total_steps * base_env_cfg.step_dt + 2.0,
            use_ideal_pd=base_env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=base_env_cfg.action_scale,
            action_bound=base_env_cfg.action_bound,
            init_pos_z=base_env_cfg.init_pos_z,
            reward=base_env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=preset),
        )
        env = Q1VelocityEnv(cfg, device=device)
        cmd_t = torch.zeros((num_envs, 3), device=device)
        cmd_ids = torch.zeros(num_envs, dtype=torch.long, device=device)
        for r_i, rname in enumerate(regime_names):
            lo, hi = r_i * envs_per_regime, (r_i + 1) * envs_per_regime
            cmd_t[lo:hi] = torch.tensor(EVAL_REGIMES[rname], device=device)
            cmd_ids[lo:hi] = r_i
        env.set_fixed_commands(cmd_t)
        obs = env.reset()

        hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
        f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
        eh = f0.unsqueeze(1).repeat(1, enc_len, 1)
        em = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
        em[:, -1] = True
        z_dyn = torch.zeros((num_envs, history_encoder.output_dim), device=device)
        prev_act = torch.zeros((num_envs, 22), device=device)

        rec_s, rec_a, rec_alive = [], [], []
        eh_t0, em_t0, z_t0 = None, None, None
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)

        for step in range(total_steps):
            is_refresh = (step % ctx_interval == 0)
            if is_refresh:
                z_new = history_encoder(eh, em)
                if step > 0:
                    zd = float((z_new - z_dyn).norm(dim=-1).mean().item())
                    refresh_stats["z_deltas_by_step"].setdefault(str(step), []).append(zd)
                z_dyn = z_new

            td = TensorDict({"history": hist, "command": cmd_t, "context": z_dyn}, batch_size=[num_envs], device=device)
            act = actor(td)
            if step > 10:
                ad = float((act - prev_act).norm(dim=-1).mean().item())
                if is_refresh:
                    refresh_stats["act_delta_refresh"].append(ad)
                else:
                    refresh_stats["act_delta_hold"].append(ad)
            prev_act = act.clone()

            if step == t0:
                eh_t0 = eh.clone()
                em_t0 = em.clone()
                z_t0 = history_encoder(eh, em).clone()
            if t0 <= step <= t0 + horizon:
                rec_s.append(obs["full_state"].clone())
                rec_alive.append(alive.clone())
                if step < t0 + horizon:
                    rec_a.append(act.clone())

            obs, _, term, trunc, _ = env.step(act)
            alive = alive & ~term
            done_b = (term | trunc).bool()
            hist = torch.where(done_b.view(-1, 1, 1), obs["actor"].unsqueeze(1), torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1))
            fn = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
            eh = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([eh[:, 1:], fn.unsqueeze(1)], dim=1))
            rm = torch.zeros_like(em)
            rm[:, -1] = True
            em = torch.where(done_b.unsqueeze(-1), rm, torch.cat([em[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))

        s_seq = torch.stack(rec_s, dim=1)    # (N, H+1, 57)
        a_seq = torch.stack(rec_a, dim=1)    # (N, H, 22)
        alive_ok = torch.stack(rec_alive, dim=1).all(dim=1)
        assert eh_t0 is not None and em_t0 is not None and z_t0 is not None

        if alive_ok.any():
            all_s_seq.append(s_seq[alive_ok])
            all_a_seq.append(a_seq[alive_ok])
            all_enc_h.append(eh_t0[alive_ok])
            all_enc_m.append(em_t0[alive_ok])
            all_z.append(z_t0[alive_ok])
            all_preset_idx.append(torch.full((int(alive_ok.sum().item()),), p_idx, dtype=torch.long, device=device))
            all_cmd_idx.append(cmd_ids[alive_ok])
        env.close()

    return {
        "s_seq": torch.cat(all_s_seq, dim=0),
        "a_seq": torch.cat(all_a_seq, dim=0),
        "enc_h": torch.cat(all_enc_h, dim=0),
        "enc_m": torch.cat(all_enc_m, dim=0),
        "z_correct": torch.cat(all_z, dim=0),
        "preset_idx": torch.cat(all_preset_idx, dim=0),
        "cmd_idx": torch.cat(all_cmd_idx, dim=0),
        "refresh_stats": refresh_stats,
    }


@torch.no_grad()
def eval_wm_open_loop(dynamics, s_seq: torch.Tensor, a_seq: torch.Tensor, ctx: torch.Tensor) -> dict:
    """Evaluate open-loop WM prediction at horizons 1, 8, 16, 24 on identical trajectories."""
    gt_rep = compute_gencoord_state(s_seq)  # (N, H+1, 54)
    aux = s_seq[:, 0, :7]
    rep = gt_rep[:, 0]
    preds = []
    for k in range(a_seq.shape[1]):
        aux, rep = dynamics(rep, a_seq[:, k], aux, ctx)
        preds.append(rep)
    pred_seq = torch.stack(preds, dim=1)
    gt_next = gt_rep[:, 1 : 1 + a_seq.shape[1]]

    out = {}
    for h in (1, 8, 16, 24):
        pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[:, :h])
        gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[:, :h])
        out[f"h{h}"] = {
            "height_rmse_m": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item()), 5),
            "ori_g_rmse": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
            "lin_vel_rmse_mps": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
            "ang_vel_rmse_rps": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
            "joint_pos_rmse_rad": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
            "joint_vel_rmse_rps": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
        }
    return out


def build_matched_cross_dynamics_shuffle(
    z_correct: torch.Tensor,
    s_start: torch.Tensor,
    preset_idx: torch.Tensor,
    cmd_idx: torch.Tensor,
) -> torch.Tensor:
    """For each sample i (dynamics d, command c), select z_j from a DIFFERENT dynamics d' != d
    with the EXACT SAME command c and closest initial rep_state [v_b, w_b, qj]."""
    rep0 = compute_gencoord_state(s_start)
    # Match on body velocity + posture [v_b(3), w_b(3), qj(22)]
    key = torch.cat([rep0[:, 4:10], rep0[:, 10:32]], dim=-1)
    key = (key - key.mean(0, keepdim=True)) / key.std(0, keepdim=True).clamp(min=1e-4)

    N = z_correct.shape[0]
    z_shuf = torch.empty_like(z_correct)
    for i in range(N):
        cand = (preset_idx != preset_idx[i]) & (cmd_idx == cmd_idx[i])
        if not cand.any():
            cand = preset_idx != preset_idx[i]
        c_ids = torch.nonzero(cand, as_tuple=False).squeeze(-1)
        dists = (key[c_ids] - key[i : i + 1]).pow(2).sum(dim=-1)
        best = c_ids[int(torch.argmin(dists).item())]
        z_shuf[i] = z_correct[best]
    return z_shuf


def main() -> None:
    device = "cuda:0"
    v1_dir = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000")
    base_dir = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_noenc_dr_baseline_6000")
    out_dir = v1_dir / "p9_eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    v1_ckpt = v1_dir / "checkpoints/checkpoint_latest.pt"
    base_ckpt = base_dir / "checkpoints/checkpoint_latest.pt"

    actor_v1, dyn_v1, ctx_v1, env_cfg_v1, hist_len_v1, amp_v1, _, enc_v1 = load_models_for_eval(v1_ckpt, device)
    actor_b, dyn_b, ctx_b, env_cfg_b, hist_len_b, amp_b, _, enc_b = load_models_for_eval(base_ckpt, device)
    assert enc_v1 is not None and enc_b is None
    actor_v1.eval(); dyn_v1.eval(); enc_v1.eval()
    actor_b.eval(); dyn_b.eval()

    # =========================================================================
    # P9.A — World Model Open-Loop Comparison on IDENTICAL Held-out Trajectories
    # =========================================================================
    print("[P9.A] Collecting held-out trajectories across 8 dynamics presets x 7 commands...")
    traj = collect_heldout_trajectories(
        actor_v1, enc_v1, env_cfg_v1, hist_len_v1, DYNAMICS_PRESETS, envs_per_regime=4, device=device
    )
    N = traj["s_seq"].shape[0]
    z_corr = traj["z_correct"]
    z_zero = torch.zeros_like(z_corr)
    z_shuf = build_matched_cross_dynamics_shuffle(z_corr, traj["s_seq"][:, 0], traj["preset_idx"], traj["cmd_idx"])
    z_const_b = ctx_b.get_context(N, device)

    wm_overall = {
        "num_trajectories": int(N),
        "correct_context": eval_wm_open_loop(dyn_v1, traj["s_seq"], traj["a_seq"], z_corr),
        "zero_context": eval_wm_open_loop(dyn_v1, traj["s_seq"], traj["a_seq"], z_zero),
        "matched_shuffled_context": eval_wm_open_loop(dyn_v1, traj["s_seq"], traj["a_seq"], z_shuf),
        "no_encoder_dr_baseline": eval_wm_open_loop(dyn_b, traj["s_seq"], traj["a_seq"], z_const_b),
    }
    wm_per_preset = {}
    for p_idx, pname in enumerate(DYNAMICS_PRESETS):
        m = traj["preset_idx"] == p_idx
        if m.any():
            wm_per_preset[pname] = {
                "correct": eval_wm_open_loop(dyn_v1, traj["s_seq"][m], traj["a_seq"][m], z_corr[m])["h24"],
                "zero": eval_wm_open_loop(dyn_v1, traj["s_seq"][m], traj["a_seq"][m], z_zero[m])["h24"],
                "shuffled": eval_wm_open_loop(dyn_v1, traj["s_seq"][m], traj["a_seq"][m], z_shuf[m])["h24"],
                "no_enc_baseline": eval_wm_open_loop(dyn_b, traj["s_seq"][m], traj["a_seq"][m], z_const_b[m])["h24"],
            }

    # Prediction gain (Correct vs Matched Shuffled at h8 / h16 / h24)
    pred_gain = {}
    for h in ("h8", "h16", "h24"):
        pred_gain[h] = {}
        for k in wm_overall["correct_context"][h]:
            ec = wm_overall["correct_context"][h][k]
            es = wm_overall["matched_shuffled_context"][h][k]
            eb = wm_overall["no_encoder_dr_baseline"][h][k]
            pred_gain[h][k] = {
                "vs_shuffled_pct": round((es - ec) / max(es, 1e-8) * 100.0, 2),
                "vs_noenc_baseline_pct": round((eb - ec) / max(eb, 1e-8) * 100.0, 2),
            }
    print("[P9.A] WM h24 lin_vel / joint_pos:",
          "corr=", wm_overall["correct_context"]["h24"]["lin_vel_rmse_mps"], wm_overall["correct_context"]["h24"]["joint_pos_rmse_rad"],
          "zero=", wm_overall["zero_context"]["h24"]["lin_vel_rmse_mps"], wm_overall["zero_context"]["h24"]["joint_pos_rmse_rad"],
          "shuf=", wm_overall["matched_shuffled_context"]["h24"]["lin_vel_rmse_mps"], wm_overall["matched_shuffled_context"]["h24"]["joint_pos_rmse_rad"],
          "noenc=", wm_overall["no_encoder_dr_baseline"]["h24"]["lin_vel_rmse_mps"], wm_overall["no_encoder_dr_baseline"]["h24"]["joint_pos_rmse_rad"])

    # =========================================================================
    # P9.D — Latent Diagnostics (Variance, Inter-Dyn vs Intra-Cmd Stability, Refresh Deltas, PCA)
    # =========================================================================
    z_np = z_corr.cpu().numpy()
    per_dim_var = np.var(z_np, axis=0)
    per_dim_std = np.std(z_np, axis=0)

    # Mean latent per dynamics preset (for swapped-context Actor intervention & pairwise distance)
    preset_means = {}
    for p_idx, pname in enumerate(DYNAMICS_PRESETS):
        m = (traj["preset_idx"] == p_idx).cpu().numpy()
        preset_means[pname] = z_np[m].mean(axis=0)

    pairwise_l2 = {}
    for a in DYNAMICS_PRESETS:
        pairwise_l2[a] = {b: round(float(np.linalg.norm(preset_means[a] - preset_means[b])), 4) for b in DYNAMICS_PRESETS}

    # Decompose variance: inter-dynamics std (at fixed cmd) vs intra-dynamics cmd std (at fixed dyn)
    inter_dyn_stds = []
    for c_i in range(len(EVAL_REGIMES)):
        c_means = []
        for p_i in range(len(DYNAMICS_PRESETS)):
            m = ((traj["preset_idx"] == p_i) & (traj["cmd_idx"] == c_i)).cpu().numpy()
            if m.any():
                c_means.append(z_np[m].mean(axis=0))
        if len(c_means) >= 2:
            inter_dyn_stds.append(float(np.linalg.norm(np.std(np.stack(c_means), axis=0))))

    intra_cmd_stds = []
    for p_i in range(len(DYNAMICS_PRESETS)):
        p_means = []
        for c_i in range(len(EVAL_REGIMES)):
            m = ((traj["preset_idx"] == p_i) & (traj["cmd_idx"] == c_i)).cpu().numpy()
            if m.any():
                p_means.append(z_np[m].mean(axis=0))
        if len(p_means) >= 2:
            intra_cmd_stds.append(float(np.linalg.norm(np.std(np.stack(p_means), axis=0))))

    rs = traj["refresh_stats"]
    latent_diag = {
        "per_dim_var": [round(float(v), 5) for v in per_dim_var],
        "per_dim_std": [round(float(s), 5) for s in per_dim_std],
        "active_dims_std_gt_0p05": int((per_dim_std > 0.05).sum()),
        "mean_dim_std": round(float(per_dim_std.mean()), 4),
        "inter_dynamics_l2_std_at_fixed_cmd": round(float(np.mean(inter_dyn_stds)), 4),
        "intra_dynamics_l2_std_across_cmds": round(float(np.mean(intra_cmd_stds)), 4),
        "dynamics_to_command_snr": round(float(np.mean(inter_dyn_stds) / max(np.mean(intra_cmd_stds), 1e-6)), 3),
        "refresh_z_delta_by_step": {k: round(float(np.mean(v)), 4) for k, v in rs["z_deltas_by_step"].items()},
        "actor_action_delta_at_refresh": round(float(np.mean(rs["act_delta_refresh"])), 4),
        "actor_action_delta_during_hold": round(float(np.mean(rs["act_delta_hold"])), 4),
        "pairwise_preset_l2": pairwise_l2,
        "prediction_gain": pred_gain,
    }

    # Save 2D PCA visualization (clean matplotlib plot if available)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        zc = z_np - z_np.mean(axis=0, keepdims=True)
        _, svals, vt = np.linalg.svd(zc, full_matrices=False)
        evr = (svals ** 2) / np.sum(svals ** 2)
        proj = zc @ vt[:2].T
        fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=140)
        p_arr = traj["preset_idx"].cpu().numpy()
        for p_i, pname in enumerate(DYNAMICS_PRESETS):
            m = p_arr == p_i
            ax.scatter(proj[m, 0], proj[m, 1], label=pname, s=32, alpha=0.85)
        ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)")
        ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
        ax.set_title("Q1 Fleet V1 TCN Latent (z_dyn) PCA across 8 Dynamics x 7 Commands")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "latent_pca.png")
        plt.close(fig)
        latent_diag["pca_explained_var_ratio_top4"] = [round(float(x), 4) for x in evr[:4]]
    except Exception as ex:
        latent_diag["pca_plot_error"] = str(ex)

    # =========================================================================
    # P9.C — Multi-Dynamics Locomotion Performance (Fleet V1 vs No-Encoder DR Baseline)
    # =========================================================================
    print("[P9.C] Running 8-second 56-env multi-dynamics locomotion evaluations...")
    multi_dyn_v1 = {}
    multi_dyn_base = {}
    video_presets = {"nominal", "torso_payload", "friction_low", "arm_payload", "leg_payload", "heldout_heavy_combined"}
    for pname in DYNAMICS_PRESETS:
        vid_p = (out_dir / f"v1_{pname}_forward_8s.mp4") if pname in video_presets else None
        res_v1 = evaluate_policy_and_wm(
            actor=actor_v1, dynamics=dyn_v1, context_provider=ctx_v1, env_cfg=env_cfg_v1,
            history_length=hist_len_v1, history_encoder=enc_v1, amp_module=amp_v1,
            device=device, envs_per_regime=8, eval_steps=400, dr_preset=pname,
            context_mode="correct", render_video_path=vid_p,
        )
        res_b = evaluate_policy_and_wm(
            actor=actor_b, dynamics=dyn_b, context_provider=ctx_b, env_cfg=env_cfg_b,
            history_length=hist_len_b, history_encoder=None, amp_module=amp_b,
            device=device, envs_per_regime=8, eval_steps=400, dr_preset=pname,
        )
        multi_dyn_v1[pname] = {
            "overall": res_v1["overall"],
            "wm_h24": res_v1["wm_open_loop_audit"].get("open_loop_h24", {}),
            "img_gap": res_v1["wm_open_loop_audit"].get("imagination_minus_real_task_gap", 0.0),
            "per_regime": res_v1["per_regime"],
        }
        multi_dyn_base[pname] = {
            "overall": res_b["overall"],
            "wm_h24": res_b["wm_open_loop_audit"].get("open_loop_h24", {}),
            "img_gap": res_b["wm_open_loop_audit"].get("imagination_minus_real_task_gap", 0.0),
        }
        print(
            f"  [{pname:22s}] V1: surv={res_v1['overall']['survival_s']:.2f}s fall={res_v1['overall']['fall_rate']:.2f} "
            f"vx/vy/wz={res_v1['overall']['vx_rmse']:.3f}/{res_v1['overall']['vy_rmse']:.3f}/{res_v1['overall']['wz_rmse']:.3f} | "
            f"NoEnc: surv={res_b['overall']['survival_s']:.2f}s fall={res_b['overall']['fall_rate']:.2f} "
            f"vx/vy/wz={res_b['overall']['vx_rmse']:.3f}/{res_b['overall']['vy_rmse']:.3f}/{res_b['overall']['wz_rmse']:.3f}"
        )

    # Dynamic command switching test (forward -> lateral -> turn -> backward over 8s)
    dyn_switch = {}
    for pname in ("nominal", "torso_payload", "heldout_heavy_combined"):
        sw_v1 = evaluate_policy_and_wm(
            actor=actor_v1, dynamics=dyn_v1, context_provider=ctx_v1, env_cfg=env_cfg_v1,
            history_length=hist_len_v1, history_encoder=enc_v1, amp_module=amp_v1,
            device=device, envs_per_regime=4, eval_steps=400, dr_preset=pname,
            dynamic_cmd_switch=True,
        )
        sw_b = evaluate_policy_and_wm(
            actor=actor_b, dynamics=dyn_b, context_provider=ctx_b, env_cfg=env_cfg_b,
            history_length=hist_len_b, history_encoder=None, amp_module=amp_b,
            device=device, envs_per_regime=4, eval_steps=400, dr_preset=pname,
            dynamic_cmd_switch=True,
        )
        dyn_switch[pname] = {"fleet_v1": sw_v1["overall"], "no_enc_baseline": sw_b["overall"]}

    # =========================================================================
    # P9.B — Actor Context Dependency Intervention (Correct vs Zero vs Swapped Cross-Dynamics)
    # =========================================================================
    print("[P9.B] Running Actor Context intervention diagnostics (Correct vs Zero vs Swapped)...")
    actor_dep = {}
    swap_map = {
        "nominal": "heldout_heavy_combined",
        "torso_payload": "nominal",
        "friction_low": "torso_payload",
        "heldout_heavy_combined": "nominal",
    }
    for pname, swap_src in swap_map.items():
        z_swap = torch.tensor(preset_means[swap_src], dtype=torch.float32, device=device).unsqueeze(0)
        r_zero = evaluate_policy_and_wm(
            actor=actor_v1, dynamics=dyn_v1, context_provider=ctx_v1, env_cfg=env_cfg_v1,
            history_length=hist_len_v1, history_encoder=enc_v1, amp_module=amp_v1,
            device=device, envs_per_regime=8, eval_steps=400, dr_preset=pname,
            context_mode="zero",
        )
        r_swap = evaluate_policy_and_wm(
            actor=actor_v1, dynamics=dyn_v1, context_provider=ctx_v1, env_cfg=env_cfg_v1,
            history_length=hist_len_v1, history_encoder=enc_v1, amp_module=amp_v1,
            device=device, envs_per_regime=8, eval_steps=400, dr_preset=pname,
            override_context=z_swap,
        )
        actor_dep[pname] = {
            "correct": multi_dyn_v1[pname]["overall"],
            "zero": r_zero["overall"],
            f"swapped_from_{swap_src}": r_swap["overall"],
            "no_enc_baseline": multi_dyn_base[pname]["overall"],
        }
        print(
            f"  [Actor Dep {pname:22s}] "
            f"corr(fall={multi_dyn_v1[pname]['overall']['fall_rate']:.2f}, vx={multi_dyn_v1[pname]['overall']['vx_rmse']:.3f}, r={multi_dyn_v1[pname]['overall']['real_task_reward_rate']:.2f}) | "
            f"zero(fall={r_zero['overall']['fall_rate']:.2f}, vx={r_zero['overall']['vx_rmse']:.3f}, r={r_zero['overall']['real_task_reward_rate']:.2f}) | "
            f"swap({swap_src}: fall={r_swap['overall']['fall_rate']:.2f}, vx={r_swap['overall']['vx_rmse']:.3f}, r={r_swap['overall']['real_task_reward_rate']:.2f})"
        )

    # Generate 4-frame visual grids for all rendered videos
    for mp4 in sorted(out_dir.glob("*.mp4")):
        vid = media.read_video(str(mp4))
        T = len(vid)
        idxs = [int(T * f) for f in (0.15, 0.40, 0.65, 0.90)]
        strip = np.concatenate([vid[i] for i in idxs], axis=1)
        Image.fromarray(strip).save(out_dir / f"{mp4.stem}_grid4.png")

    full_report = {
        "fleet_v1_checkpoint": str(v1_ckpt),
        "no_encoder_baseline_checkpoint": str(base_ckpt),
        "p9a_world_model_comparison": {"overall": wm_overall, "per_preset_h24": wm_per_preset},
        "p9b_actor_context_dependency": actor_dep,
        "p9c_multi_dynamics_locomotion": {
            "fleet_v1": multi_dyn_v1,
            "no_encoder_dr_baseline": multi_dyn_base,
            "dynamic_cmd_switch": dyn_switch,
        },
        "p9d_latent_diagnostics": latent_diag,
    }
    out_json = out_dir / "p9_full_report.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(f"\n[DONE] P9 Comprehensive Evaluation saved to {out_json}")


if __name__ == "__main__":
    main()
