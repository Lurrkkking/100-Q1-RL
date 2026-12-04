"""Unified Fleet V2 P4 Evaluation Suite (WM, Locomotion, Motion Naturalness, Latent Diagnostics).

Supports:
  --mode pilot   : Fast screening of candidate checkpoints on shared held-out WM trajectories
                   (Correct / Same-Dyn Shuffled / Cross-Dyn Shuffled / Zero), Latent SNR &
                   temporal consistency, and Nominal/Torso/Heldout Locomotion + Naturalness.
  --mode full    : Full P4.1–P4.4 unified evaluation across all 8 DR presets, 7 fixed cmds,
                   dynamic cmd switching, unified frozen AMP scorer, refresh ±5 curves,
                   isolated old/new latent swap delta, cold-start identification curve,
                   diagnostic plots, and synchronized side-by-side comparison MP4 videos.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapy as media
import mujoco
import numpy as np
import torch
import tyro
from PIL import Image, ImageDraw
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import (
    CausalContextSmoother,
    HistoryContextEncoder,
    compute_anchor_smoothing_weights,
)
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_models_for_eval

ALL_DR_PRESETS = [
    "nominal",
    "friction_low",
    "friction_high",
    "torso_payload",
    "arm_payload",
    "leg_payload",
    "heldout_low_friction",
    "heldout_heavy_combined",
]

DYN_SWITCH_PRESETS = ["nominal", "friction_low", "torso_payload", "heldout_heavy_combined"]
DYN_SWITCH_SCHEDULE = [
    (0, (0.60, 0.0, 0.0)),
    (100, (0.0, 0.30, 0.0)),
    (200, (0.20, 0.0, 0.60)),
    (300, (-0.35, 0.0, 0.0)),
]

V1_FROZEN_CKPT = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v1/q1_fleet_wm_v1_clean_6000/checkpoints/checkpoint_latest.pt"
)
SHARED_WM_DATASET_PATH = Path(
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/shared_heldout_wm_dataset.pt"
)


@torch.no_grad()
def build_or_load_shared_wm_dataset(
    dataset_path: Path = SHARED_WM_DATASET_PATH,
    device: str = "cuda:0",
    envs_per_regime: int = 8,
    max_anchors_k: int = 5,
    seed: int = 1234,
) -> dict[str, Any]:
    """Collect ONE deterministic held-out trajectory dataset across all 8 DR presets x 7 cmds.

    Every candidate model (V1, V1-Continue, No-Enc, V2a, V2b, Fleet-B, Fleet-A-Reinit) is
    evaluated on the EXACT SAME physical trajectories, 64-frame histories, K-anchor smoothing
    windows, and 24-step action sequences.

    Records TWO steady-state anchor timepoints (t_A=96, t_B=168) per env so both
    Same-Dynamics Matched Shuffled and Cross-Dynamics Matched Shuffled have dense pools.
    """
    if dataset_path.exists():
        return torch.load(dataset_path, map_location="cpu", weights_only=False)

    print(f"[P4.1] Generating shared held-out WM dataset -> {dataset_path}", flush=True)
    torch.manual_seed(seed)
    actor, _, _, env_cfg, hist_len, _, _, enc = load_models_for_eval(V1_FROZEN_CKPT, device=device)
    assert enc is not None
    actor.eval()
    enc.eval()

    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    anchor_times = [96, 168]  # both are multiples of 24 and have >=4 prior anchors (96 -> 96,72,48,24,0)
    total_steps = 200  # 168 + 25 = 193 < 200

    all_records: dict[str, list[torch.Tensor]] = {
        "states_25": [],        # (N, 25, 57)
        "actions_24": [],       # (N, 24, 22)
        "enc_hist": [],         # (N, 64, 97)
        "enc_mask": [],         # (N, 64)
        "anchor_hists": [],     # (N, K, 64, 97)
        "anchor_masks": [],     # (N, K, 64)
        "anchor_present": [],   # (N, K)
        "preset_idx": [],       # (N,)
        "cmd_idx": [],          # (N,)
        "env_local_idx": [],    # (N,)
        "time_idx": [],         # (N,)
        "cmd_vec": [],          # (N, 3)
        "rep_init": [],         # (N, 54)
    }

    for p_idx, preset in enumerate(ALL_DR_PRESETS):
        torch.manual_seed(seed + p_idx * 31)
        eval_cfg = Q1VelocityEnvCfg(
            num_envs=num_envs,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            episode_length_s=total_steps * env_cfg.step_dt + 2.0,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=preset),
        )
        env = Q1VelocityEnv(eval_cfg, device=device)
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
        enc_h = f0.unsqueeze(1).repeat(1, 64, 1)
        enc_m = torch.zeros((num_envs, 64), dtype=torch.bool, device=device)
        enc_m[:, -1] = True
        z_dyn = torch.zeros((num_envs, enc.output_dim), device=device)

        # Store full step logs for this preset
        step_states = []
        step_actions = []
        step_alive = []
        anchor_hist_bank: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        alive = torch.ones(num_envs, dtype=torch.bool, device=device)

        for s in range(total_steps):
            if s % 24 == 0:
                anchor_hist_bank[s] = (enc_h.clone(), enc_m.clone())
                z_dyn = enc(enc_h, enc_m)
            td = TensorDict({"history": hist, "command": cmd_t, "context": z_dyn}, batch_size=[num_envs], device=device)
            act = actor(td)
            step_states.append(obs["full_state"].clone())
            step_actions.append(act.clone())
            step_alive.append(alive.clone())

            next_obs, _, term, trunc, _ = env.step(act)
            alive = alive & (~term)
            done_b = (term | trunc).bool()
            hist = torch.where(done_b.view(-1, 1, 1), next_obs["actor"].unsqueeze(1), torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1))
            fn = torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], dim=-1)
            enc_h = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_h[:, 1:], fn.unsqueeze(1)], dim=1))
            rm = torch.zeros_like(enc_m)
            rm[:, -1] = True
            enc_m = torch.where(done_b.unsqueeze(-1), rm, torch.cat([enc_m[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))
            obs = next_obs

        states_all = torch.stack(step_states, dim=1)    # (E, T, 57)
        actions_all = torch.stack(step_actions, dim=1)  # (E, T, 22)
        alive_all = torch.stack(step_alive, dim=1)      # (E, T)

        for t0 in anchor_times:
            ok = alive_all[:, : t0 + 25].all(dim=1)
            idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
            if idx.numel() == 0:
                continue
            s25 = states_all[idx, t0 : t0 + 25]
            a24 = actions_all[idx, t0 : t0 + 24]
            eh0, em0 = anchor_hist_bank[t0]
            # Gather K past anchor histories (t0, t0-24, ..., t0-(K-1)*24)
            ah_list, am_list, ap_list = [], [], []
            for k in range(max_anchors_k):
                tk = t0 - k * 24
                if tk >= 0 and tk in anchor_hist_bank:
                    ahk, amk = anchor_hist_bank[tk]
                    ah_list.append(ahk[idx])
                    am_list.append(amk[idx])
                    ap_list.append(torch.ones(idx.numel(), dtype=torch.bool, device=device))
                else:
                    ah_list.append(eh0[idx])
                    am_list.append(em0[idx])
                    ap_list.append(torch.zeros(idx.numel(), dtype=torch.bool, device=device))
            all_records["states_25"].append(s25.cpu())
            all_records["actions_24"].append(a24.cpu())
            all_records["enc_hist"].append(eh0[idx].cpu())
            all_records["enc_mask"].append(em0[idx].cpu())
            all_records["anchor_hists"].append(torch.stack(ah_list, dim=1).cpu())
            all_records["anchor_masks"].append(torch.stack(am_list, dim=1).cpu())
            all_records["anchor_present"].append(torch.stack(ap_list, dim=1).cpu())
            all_records["preset_idx"].append(torch.full((idx.numel(),), p_idx, dtype=torch.long))
            all_records["cmd_idx"].append(cmd_ids[idx].cpu())
            all_records["env_local_idx"].append(idx.cpu())
            all_records["time_idx"].append(torch.full((idx.numel(),), t0, dtype=torch.long))
            all_records["cmd_vec"].append(cmd_t[idx].cpu())
            all_records["rep_init"].append(compute_gencoord_state(s25[:, 0]).cpu())

        env.close()

    ds = {k: torch.cat(v, dim=0) for k, v in all_records.items()}
    ds["presets"] = ALL_DR_PRESETS
    ds["regimes"] = regime_names
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ds, dataset_path)
    print(f"[P4.1] Saved {ds['states_25'].shape[0]} held-out trajectories to {dataset_path}", flush=True)
    return ds


def _build_matched_shuffle_indices(ds: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic state+cmd matched Same-Dynamics & Cross-Dynamics shuffle indices."""
    rep = ds["rep_init"].float()  # (N, 54)
    # Normalize each state dimension for balanced Euclidean matching distance
    std = rep.std(dim=0, keepdim=True).clamp(min=1e-4)
    rep_n = (rep - rep.mean(dim=0, keepdim=True)) / std
    N = rep.shape[0]
    p_idx = ds["preset_idx"]
    c_idx = ds["cmd_idx"]
    e_idx = ds["env_local_idx"]
    t_idx = ds["time_idx"]

    dist_mat = torch.cdist(rep_n, rep_n, p=2) / (rep.shape[1] ** 0.5)  # RMS normalized state distance

    same_idx = torch.zeros(N, dtype=torch.long)
    same_dist = torch.zeros(N)
    same_valid = torch.zeros(N, dtype=torch.bool)

    cross_idx = torch.zeros(N, dtype=torch.long)
    cross_dist = torch.zeros(N)
    cross_valid = torch.zeros(N, dtype=torch.bool)

    for i in range(N):
        # Same-Dynamics Shuffled: same preset, same cmd, strictly DIFFERENT time/gait phase (>=48 steps apart)
        mask_same = (p_idx == p_idx[i]) & (c_idx == c_idx[i]) & ((t_idx - t_idx[i]).abs() >= 48)
        if mask_same.any():
            d = torch.where(mask_same, dist_mat[i], torch.full_like(dist_mat[i], 1e9))
            j = int(d.argmin().item())
            same_idx[i] = j
            same_dist[i] = d[j]
            same_valid[i] = True
        else:
            same_idx[i] = i

        # Cross-Dynamics Shuffled: DIFFERENT preset, same cmd
        mask_cross = (p_idx != p_idx[i]) & (c_idx == c_idx[i])
        if mask_cross.any():
            d = torch.where(mask_cross, dist_mat[i], torch.full_like(dist_mat[i], 1e9))
            j = int(d.argmin().item())
            cross_idx[i] = j
            cross_dist[i] = d[j]
            cross_valid[i] = True
        else:
            cross_idx[i] = i

    return {
        "same_idx": same_idx,
        "cross_idx": cross_idx,
        "same_stats": {
            "n_samples": int(same_valid.sum().item()),
            "coverage": round(float(same_valid.float().mean().item()), 4),
            "mean_norm_state_dist": round(float(same_dist[same_valid].mean().item()), 4),
            "p95_norm_state_dist": round(float(torch.quantile(same_dist[same_valid], 0.95).item()), 4),
        },
        "cross_stats": {
            "n_samples": int(cross_valid.sum().item()),
            "coverage": round(float(cross_valid.float().mean().item()), 4),
            "mean_norm_state_dist": round(float(cross_dist[cross_valid].mean().item()), 4),
            "p95_norm_state_dist": round(float(torch.quantile(cross_dist[cross_valid], 0.95).item()), 4),
        },
    }


@torch.no_grad()
def eval_wm_on_shared_dataset(
    ckpt_path: Path,
    ds: dict[str, Any],
    match_info: dict[str, Any],
    device: str = "cuda:0",
) -> dict[str, Any]:
    """P4.1 WM 1/8/16/24-step open-loop evaluation + P4.4 Latent geometry on shared dataset."""
    _, dyn, ctx_prov, _, _, _, counters, enc = load_models_for_eval(ckpt_path, device=device)
    dyn.eval()
    if enc is not None:
        enc.eval()

    s25 = ds["states_25"].to(device)      # (N, 25, 57)
    a24 = ds["actions_24"].to(device)     # (N, 24, 22)
    N = s25.shape[0]
    gt_rep = compute_gencoord_state(s25)  # (N, 25, 54)
    gt_next = gt_rep[:, 1:25]
    p_idx = ds["preset_idx"].to(device)
    c_idx = ds["cmd_idx"].to(device)

    def _run_open_loop(ctx_vec: torch.Tensor) -> dict[str, Any]:
        aux = s25[:, 0, :7]
        rep = gt_rep[:, 0]
        preds = []
        for k in range(24):
            aux, rep = dyn(rep, a24[:, k], aux, ctx_vec)
            preds.append(rep)
        pred_seq = torch.stack(preds, dim=1)  # (N, 24, 54)

        overall_h = {}
        for h in (1, 8, 16, 24):
            pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[:, :h])
            gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[:, :h])
            overall_h[f"h{h}"] = {
                "height_m": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item()), 5),
                "ori_g": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
                "lin_vel": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                "ang_vel": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
                "joint_pos": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                "joint_vel": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
            }

        per_preset_h24 = {}
        for pi, pname in enumerate(ds["presets"]):
            m = p_idx == pi
            if not m.any():
                continue
            pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_seq[m, :24])
            gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_next[m, :24])
            per_preset_h24[pname] = {
                "height_m": round(float(torch.sqrt(((pz - gz) ** 2).mean()).item()), 5),
                "ori_g": round(float(torch.sqrt(((pg - gg) ** 2).mean()).item()), 5),
                "lin_vel": round(float(torch.sqrt(((pv - gv) ** 2).mean()).item()), 5),
                "ang_vel": round(float(torch.sqrt(((pw - gw) ** 2).mean()).item()), 5),
                "joint_pos": round(float(torch.sqrt(((pq - gq) ** 2).mean()).item()), 5),
                "joint_vel": round(float(torch.sqrt(((pvj - gvj) ** 2).mean()).item()), 5),
            }
        return {"overall": overall_h, "per_preset_h24": per_preset_h24}

    if enc is None:
        ctx_const = ctx_prov.get_context(N, device)
        return {
            "has_encoder": False,
            "counters": counters,
            "conditions": {"no_encoder": _run_open_loop(ctx_const)},
            "latent_diag": None,
        }

    # Compute exact effective context (raw for V1/V2a/Fleet-B, K-anchor smoothed for V2b!)
    eh = ds["enc_hist"].to(device)
    em = ds["enc_mask"].to(device)
    z_raw = enc(eh, em).float()

    use_smooth = bool(enc.cfg.context_smoothing_enabled and enc.cfg.context_smoothing_beta < 1.0 and enc.cfg.context_smoothing_num_anchors > 1)
    if use_smooth:
        K = min(int(enc.cfg.context_smoothing_num_anchors), ds["anchor_hists"].shape[1])
        ah = ds["anchor_hists"][:, :K].to(device)
        am = ds["anchor_masks"][:, :K].to(device)
        ap = ds["anchor_present"][:, :K].to(device)
        z_all = enc(ah.reshape(N * K, 64, 97), am.reshape(N * K, 64)).float().view(N, K, -1)
        w = compute_anchor_smoothing_weights(ap, enc.cfg.context_smoothing_beta)
        z_eff = (w.unsqueeze(-1) * z_all).sum(dim=1)
    else:
        z_eff = z_raw

    same_idx = match_info["same_idx"].to(device)
    cross_idx = match_info["cross_idx"].to(device)

    conditions = {
        "correct": _run_open_loop(z_eff),
        "same_dyn_shuffled": _run_open_loop(z_eff[same_idx]),
        "cross_dyn_shuffled": _run_open_loop(z_eff[cross_idx]),
        "zero": _run_open_loop(torch.zeros_like(z_eff)),
    }

    # P4.4 Latent geometry diagnostics on z_eff (and z_raw)
    def _latent_stats(z_mat: torch.Tensor) -> dict[str, Any]:
        per_dim_std = z_mat.std(dim=0)
        per_dim_var = z_mat.var(dim=0)
        # Participation ratio (effective dimensionality from covariance eigenvalues)
        zc = z_mat - z_mat.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(z_mat.shape[0] - 1, 1)
        eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        eff_rank = float((eigvals.sum() ** 2) / (eigvals.pow(2).sum().clamp(min=1e-12)))

        # Inter-dynamics std (fixed cmd, mean z per preset, std across presets)
        inter_list = []
        for ci in range(len(ds["regimes"])):
            means = []
            for pi in range(len(ds["presets"])):
                m = (p_idx == pi) & (c_idx == ci)
                if m.any():
                    means.append(z_mat[m].mean(dim=0))
            if len(means) >= 2:
                inter_list.append(float(torch.stack(means, dim=0).std(dim=0).norm().item()))

        # Intra-dynamics std (fixed preset, std across ALL cmds & gait phases within that preset)
        intra_all_list = []
        intra_cmd_mean_list = []
        for pi in range(len(ds["presets"])):
            mp = p_idx == pi
            if mp.any():
                intra_all_list.append(float(z_mat[mp].std(dim=0).norm().item()))
            c_means = []
            for ci in range(len(ds["regimes"])):
                m = (p_idx == pi) & (c_idx == ci)
                if m.any():
                    c_means.append(z_mat[m].mean(dim=0))
            if len(c_means) >= 2:
                intra_cmd_mean_list.append(float(torch.stack(c_means, dim=0).std(dim=0).norm().item()))

        inter_std = sum(inter_list) / max(len(inter_list), 1)
        intra_cmd_std = sum(intra_cmd_mean_list) / max(len(intra_cmd_mean_list), 1)
        intra_total_std = sum(intra_all_list) / max(len(intra_all_list), 1)

        # Temporal consistency across t_A=96 vs t_B=168 (Delta=72) for identical (preset, env)
        t_idx = ds["time_idx"].to(device)
        e_idx = ds["env_local_idx"].to(device)
        m_a = t_idx == 96
        m_b = t_idx == 168
        # Match by (preset, env_local_idx)
        key_a = p_idx[m_a] * 1000 + e_idx[m_a]
        key_b = p_idx[m_b] * 1000 + e_idx[m_b]
        za = z_mat[m_a]
        zb = z_mat[m_b]
        map_b = {int(k.item()): i for i, k in enumerate(key_b)}
        diffs = []
        for i, k in enumerate(key_a):
            bi = map_b.get(int(k.item()))
            if bi is not None:
                diffs.append(float((za[i] - zb[bi]).norm().item()))

        return {
            "active_dims_gt_005": int((per_dim_std > 0.05).sum().item()),
            "active_dims_gt_002": int((per_dim_std > 0.02).sum().item()),
            "effective_rank": round(eff_rank, 3),
            "mean_dim_std": round(float(per_dim_std.mean().item()), 5),
            "per_dim_std": [round(float(x), 5) for x in per_dim_std.cpu().tolist()],
            "per_dim_var": [round(float(x), 6) for x in per_dim_var.cpu().tolist()],
            "inter_dynamics_l2_std": round(inter_std, 4),
            "intra_dynamics_cmd_l2_std": round(intra_cmd_std, 4),
            "intra_dynamics_total_l2_std": round(intra_total_std, 4),
            "snr_inter_over_intra_cmd": round(inter_std / max(intra_cmd_std, 1e-8), 4),
            "snr_inter_over_intra_total": round(inter_std / max(intra_total_std, 1e-8), 4),
            "temporal_consistency_delta72_l2": round(sum(diffs) / max(len(diffs), 1), 4),
        }

    latent_diag = {
        "effective_z": _latent_stats(z_eff),
        "raw_z": _latent_stats(z_raw),
        "smoothing_enabled": use_smooth,
        "smoothing_beta": float(enc.cfg.context_smoothing_beta),
        "smoothing_num_anchors": int(enc.cfg.context_smoothing_num_anchors),
        "z_eff_cpu": z_eff.cpu().numpy(),
    }

    return {
        "has_encoder": True,
        "counters": counters,
        "conditions": conditions,
        "latent_diag": latent_diag,
    }


@torch.no_grad()
def eval_locomotion_and_naturalness(
    ckpt_path: Path,
    *,
    presets: list[str],
    dynamic_switch_presets: list[str],
    shared_amp_module=None,
    envs_per_regime: int = 8,
    eval_steps: int = 400,
    device: str = "cuda:0",
    seed: int = 2026,
) -> dict[str, Any]:
    """P4.2 Locomotion + P4.3 Motion Naturalness + Refresh/Hold + Isolated Ctx Swap + Cold-Start."""
    actor, dyn, ctx_prov, env_cfg, hist_len, _, counters, enc = load_models_for_eval(ckpt_path, device=device)
    actor.eval()
    dyn.eval()
    if enc is not None:
        enc.eval()
    if shared_amp_module is not None:
        shared_amp_module.eval()

    regime_names = list(EVAL_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime
    use_enc = enc is not None
    enc_len = enc.history_length if enc is not None else 64
    ctx_interval = max(1, enc.cfg.context_update_interval_steps) if enc is not None else 24

    def _run_preset(preset: str, dynamic_switch: bool = False) -> dict[str, Any]:
        torch.manual_seed(seed)
        eval_cfg = Q1VelocityEnvCfg(
            num_envs=num_envs,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            episode_length_s=eval_steps * env_cfg.step_dt + 2.0,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=preset),
        )
        env = Q1VelocityEnv(eval_cfg, device=device)
        cmd_t = torch.zeros((num_envs, 3), device=device)
        for r_i, rname in enumerate(regime_names):
            lo, hi = r_i * envs_per_regime, (r_i + 1) * envs_per_regime
            cmd_t[lo:hi] = torch.tensor(EVAL_REGIMES[rname], device=device)
        env.set_fixed_commands(cmd_t)
        obs = env.reset()

        # Calibrate standing foot ankle Z height directly from MuJoCo sim body positions
        m_mj = env.sim.mj_model
        foot_ids = [
            next(i for i in range(m_mj.nbody) if "left_ankle_roll_link" in (mujoco.mj_id2name(m_mj, mujoco.mjtObj.mjOBJ_BODY, i) or "")),
            next(i for i in range(m_mj.nbody) if "right_ankle_roll_link" in (mujoco.mj_id2name(m_mj, mujoco.mjtObj.mjOBJ_BODY, i) or "")),
        ]
        init_pos = env.sim.data.xpos[:, foot_ids, :]  # (E, 2, 3)
        foot_z_stand = float(init_pos[:, :, 2].mean().item())
        contact_z_thresh = foot_z_stand + 0.020  # 2 cm above standing ankle height

        hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
        enc_h, enc_m, z_dyn, smoother = None, None, None, None
        all_ids = torch.arange(num_envs, dtype=torch.long, device=device)
        if use_enc and enc is not None:
            f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
            enc_h = f0.unsqueeze(1).repeat(1, enc_len, 1)
            enc_m = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
            enc_m[:, -1] = True
            z_dyn = torch.zeros((num_envs, enc.output_dim), device=device)
            smoother = CausalContextSmoother(
                num_envs,
                enc.output_dim,
                enabled=enc.cfg.context_smoothing_enabled,
                beta=enc.cfg.context_smoothing_beta,
                num_anchors=enc.cfg.context_smoothing_num_anchors,
                device=device,
            )

        alive = torch.ones(num_envs, dtype=torch.bool, device=device)
        surv_steps = torch.zeros(num_envs, device=device)
        vx_sq = torch.zeros(num_envs, device=device)
        vy_sq = torch.zeros(num_envs, device=device)
        wz_sq = torch.zeros(num_envs, device=device)
        tau_sat_sum = torch.zeros(num_envs, device=device)
        jlim_sat_sum = torch.zeros(num_envs, device=device)
        task_rew_sum = torch.zeros(num_envs, device=device)
        shared_amp_sum = torch.zeros(num_envs, device=device)
        cnt_alive = torch.zeros(num_envs, device=device)

        # Detailed per-step tensors for naturalness & refresh diagnostics
        act_rate_steps = torch.zeros((eval_steps, num_envs), device=device)
        alive_steps = torch.zeros((eval_steps, num_envs), dtype=torch.bool, device=device)
        dq_steps = torch.zeros((eval_steps, num_envs, 22), device=device)
        g_b_steps = torch.zeros((eval_steps, num_envs, 3), device=device)
        foot_pos_steps = torch.zeros((eval_steps, num_envs, 2, 3), device=device)
        iso_swap_deltas: list[float] = []
        refresh_dz_list: list[float] = []
        cold_start_zs: dict[int, torch.Tensor] = {}

        # For imagination-real gap at step 96
        rec_s96, rec_prev_a96, rec_sw96, rec_z96, rec_alive96 = None, None, None, None, None
        sw_buf: list[torch.Tensor] = []

        prev_amp_feat = (
            extract_q1_amp_features_from_full_state(obs["full_state"], env.fk, env.default_joint_pos)
            if shared_amp_module is not None
            else None
        )
        lo_j, hi_j = env.hard_joint_pos_limits.unbind(-1)
        mid_j, half_j = 0.5 * (lo_j + hi_j), 0.5 * (hi_j - lo_j)

        for s in range(eval_steps):
            if dynamic_switch:
                for st, cv in DYN_SWITCH_SCHEDULE:
                    if s == st:
                        cmd_t[:] = torch.tensor(cv, device=device)
                        env.set_fixed_commands(cmd_t)

            prev_act = env.last_action.clone()
            z_old_before_refresh = z_dyn.clone() if z_dyn is not None else None

            is_refresh = (s % ctx_interval == 0)
            if use_enc and enc is not None and enc_h is not None and enc_m is not None and z_dyn is not None:
                if is_refresh:
                    z_raw = enc(enc_h, enc_m).float()
                    z_new = smoother.push_and_compute(all_ids, z_raw) if smoother is not None else z_raw
                    if s >= 48 and z_old_before_refresh is not None:
                        refresh_dz_list.append(float((z_new[alive] - z_old_before_refresh[alive]).norm(dim=-1).mean().item()) if alive.any() else 0.0)
                    z_dyn = z_new
                    if s in (0, 24, 48, 72, 96, 120, 144, 168, 192, 240):
                        cold_start_zs[s] = z_dyn.clone()

            td_f: dict[str, torch.Tensor] = {"history": hist, "command": cmd_t}
            if actor.phase_dim > 0:
                td_f["phase_clock"] = obs["phase_clock"]
            if actor.context_dim > 0 and z_dyn is not None:
                td_f["context"] = z_dyn
            actions = actor(TensorDict(td_f, batch_size=[num_envs], device=device))

            # Isolated old-vs-new latent swap action delta at identical (hist, cmd)!
            if is_refresh and s >= 48 and alive.any():
                if actor.context_dim > 0 and z_old_before_refresh is not None:
                    td_old = dict(td_f)
                    td_old["context"] = z_old_before_refresh
                    a_old_ctx = actor(TensorDict(td_old, batch_size=[num_envs], device=device))
                    iso_swap_deltas.append(float((actions[alive] - a_old_ctx[alive]).norm(dim=-1).mean().item()))
                else:
                    iso_swap_deltas.append(0.0)

            if 96 - hist_len + 1 <= s <= 96:
                sw_buf.append(obs["actor"].clone())
            if s == 96:
                rec_s96 = obs["full_state"].clone()
                rec_prev_a96 = prev_act.clone()
                rec_sw96 = torch.stack(sw_buf, dim=1) if len(sw_buf) == hist_len else obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
                rec_z96 = z_dyn.clone() if z_dyn is not None else ctx_prov.get_context(num_envs, device)
                rec_alive96 = alive.clone()

            next_obs, reward, term, trunc, extras = env.step(actions)
            post_rep = extras["post_step_rep_state"]
            post_full = extras["post_step_full_state"]
            max_tau = extras["max_substep_torque"]

            v_b = post_rep[:, 4:7]
            w_b = post_rep[:, 7:10]
            qj = post_rep[:, 10:32]
            dq = post_rep[:, 32:54]

            if prev_amp_feat is not None and shared_amp_module is not None:
                cur_af = extract_q1_amp_features_from_full_state(post_full, env.fk, env.default_joint_pos)
                amp_r = shared_amp_module.compute_reward(prev_amp_feat, cur_af, cmd_t, env.step_dt)
                prev_amp_feat = torch.where(
                    (term | trunc).unsqueeze(-1),
                    extract_q1_amp_features_from_full_state(next_obs["full_state"], env.fk, env.default_joint_pos),
                    cur_af,
                )
            else:
                amp_r = torch.zeros_like(reward)

            m = alive.float()
            surv_steps += m
            cnt_alive += m
            vx_sq += m * ((v_b[:, 0] - cmd_t[:, 0]) ** 2)
            vy_sq += m * ((v_b[:, 1] - cmd_t[:, 1]) ** 2)
            wz_sq += m * ((w_b[:, 2] - cmd_t[:, 2]) ** 2)
            tau_sat_sum += m * ((max_tau >= 0.95 * env.effort_limits).float().mean(dim=-1))
            jlim_sat_sum += m * ((torch.abs(qj - mid_j) > 0.95 * half_j).float().mean(dim=-1))
            task_rew_sum += m * reward
            shared_amp_sum += m * amp_r

            act_rate_steps[s] = torch.norm(actions - prev_act, dim=-1)
            alive_steps[s] = alive
            dq_steps[s] = dq
            g_b_steps[s] = post_rep[:, 1:4]
            foot_pos_steps[s] = env.sim.data.xpos[:, foot_ids, :]

            alive = alive & (~term)
            done_b = (term | trunc).bool()
            hist = torch.where(done_b.view(-1, 1, 1), next_obs["actor"].unsqueeze(1), torch.cat([hist[:, 1:], next_obs["actor"].unsqueeze(1)], dim=1))
            if use_enc and enc_h is not None and enc_m is not None:
                fn = torch.cat([next_obs["actor"], next_obs["motor_torque"], next_obs["imu_accel"]], dim=-1)
                enc_h = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_h[:, 1:], fn.unsqueeze(1)], dim=1))
                rm = torch.zeros_like(enc_m)
                rm[:, -1] = True
                enc_m = torch.where(done_b.unsqueeze(-1), rm, torch.cat([enc_m[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))
                if smoother is not None:
                    smoother.reset(done_b)
            obs = next_obs

        # Imagination-vs-real task reward gap at step 96
        img_gap = 0.0
        if rec_s96 is not None and rec_alive96 is not None and rec_alive96.any():
            rep_obj = make_q1_gencoord_representation(
                env.default_joint_pos, env.soft_joint_pos_limits, env.fk, env.step_dt, eval_cfg.decimation, device
            )
            wm_env = TaskWorldModelEnv(
                dynamics=dyn,
                representation=rep_obj,
                fk=env.fk,
                default_joint_pos=env.default_joint_pos,
                soft_joint_pos_limits=env.soft_joint_pos_limits,
                posture_weights=env.posture_weights,
                reward_cfg=eval_cfg.reward,
                history_length=hist_len,
                amp_module=None,
                use_phase_clock_obs=(actor.phase_dim > 0),
                actor_uses_context=(actor.context_dim > 0),
            )
            v_i = rec_alive96
            n_v = int(v_i.sum().item())
            sb = TensorDict(
                {
                    "state": rec_s96[v_i],
                    "prev_action": rec_prev_a96[v_i],
                    "command": cmd_t[v_i],
                    "sim_ctx": rec_z96[v_i],
                    "sensor_window": rec_sw96[v_i],
                    "pad_mask": torch.zeros((n_v, hist_len), dtype=torch.bool, device=device),
                },
                batch_size=[n_v],
                device=device,
            )
            oi = wm_env.reset(sb)
            it_sum = 0.0
            for _ in range(24):
                ai = actor(oi)
                oi, _, _, tr, _ = wm_env.step(ai)
                it_sum += float(tr.mean().item())
            img_rate = it_sum / (24 * env.step_dt)
            real_rate = float((task_rew_sum / cnt_alive.clamp(min=1.0)).mean().item() / env.step_dt)
            img_gap = round(img_rate - real_rate, 4)

        env.close()

        # Compute P4.3 Motion Naturalness metrics on steady-state window [48 .. eval_steps-1]
        dt = env_cfg.step_dt
        ss_alive = alive_steps[48:]  # (T_ss, E)
        ss_ar = act_rate_steps[48:]
        ar_vals = ss_ar[ss_alive]
        ar_mean = float(ar_vals.mean().item()) if ar_vals.numel() > 0 else 0.0
        ar_p95 = float(torch.quantile(ar_vals, 0.95).item()) if ar_vals.numel() > 0 else 0.0
        ar_p99 = float(torch.quantile(ar_vals, 0.99).item()) if ar_vals.numel() > 0 else 0.0

        # Refresh vs hold action rate + ±5 step curve around anchors (true or pseudo for No-Enc/Fleet-B!)
        t_indices = torch.arange(48, eval_steps, device=device)
        is_ref_step = (t_indices % ctx_interval) == 0
        ref_vals = ss_ar[is_ref_step][ss_alive[is_ref_step]]
        hold_vals = ss_ar[~is_ref_step][ss_alive[~is_ref_step]]
        ar_ref = float(ref_vals.mean().item()) if ref_vals.numel() > 0 else 0.0
        ar_hold = float(hold_vals.mean().item()) if hold_vals.numel() > 0 else 0.0
        ref_ratio = ar_ref / max(ar_hold, 1e-8)

        curve_pm5 = {}
        anchor_ts = [t for t in range(72, eval_steps - 6, ctx_interval)]
        for off in range(-5, 6):
            ts_off = [t + off for t in anchor_ts]
            vals = act_rate_steps[ts_off][alive_steps[ts_off]]
            curve_pm5[str(off)] = round(float(vals.mean().item()), 4) if vals.numel() > 0 else 0.0

        # Joint acceleration & jerk RMS
        ddq = (dq_steps[1:] - dq_steps[:-1]) / dt  # (T-1, E, 22)
        jerk = (ddq[1:] - ddq[:-1]) / dt          # (T-2, E, 22)
        m_ddq = alive_steps[48:-1]
        m_jerk = alive_steps[48:-2]
        joint_acc_rms = float(torch.sqrt(ddq[48:][m_ddq].pow(2).mean()).item()) if m_ddq.any() else 0.0
        joint_jerk_rms = float(torch.sqrt(jerk[48:][m_jerk].pow(2).mean()).item()) if m_jerk.any() else 0.0

        # Torso roll & pitch std (degrees) from projected gravity vector g_b = [gx, gy, gz] (upright = [0, 0, -1])
        gb_ss = g_b_steps[48:]  # (T_ss, E, 3)
        roll_deg = torch.rad2deg(torch.atan2(gb_ss[..., 1], -gb_ss[..., 2].clamp(max=-1e-4)))
        pitch_deg = torch.rad2deg(torch.atan2(-gb_ss[..., 0], -gb_ss[..., 2].clamp(max=-1e-4)))
        # Per-env temporal std averaged over alive envs
        valid_e = alive_steps[48:].all(dim=0)
        roll_std = float(roll_deg[:, valid_e].std(dim=0).mean().item()) if valid_e.any() else 0.0
        pitch_std = float(pitch_deg[:, valid_e].std(dim=0).mean().item()) if valid_e.any() else 0.0

        # Gait & foot kinematics (computed on moving envs: exclude 'stand' when not dynamic_switch)
        mov_e = torch.ones(num_envs, dtype=torch.bool, device=device)
        if not dynamic_switch:
            mov_e[:envs_per_regime] = False  # regime 0 is 'stand'
        mov_alive = alive_steps[48:] & mov_e[None, :]  # (T_ss, E)
        fp = foot_pos_steps[48:]  # (T_ss, E, 2, 3)
        f_vel_xy = (fp[1:, :, :, :2] - fp[:-1, :, :, :2]).norm(dim=-1) / dt  # (T_ss-1, E, 2)
        in_contact = fp[:, :, :, 2] < contact_z_thresh  # (T_ss, E, 2)
        contact_v = in_contact[:-1] & mov_alive[:-1, :, None]
        foot_slip = float(f_vel_xy[contact_v].mean().item()) if contact_v.any() else 0.0

        # Double-flight ratio (% of moving steps where BOTH feet airborne)
        both_air = (~in_contact[:, :, 0]) & (~in_contact[:, :, 1])
        double_flight_pct = float(both_air[mov_alive].float().mean().item() * 100.0) if mov_alive.any() else 0.0

        # Per-foot swing clearance, step frequency, stride length, swing velocity & L/R symmetry
        mov_valid_ids = torch.nonzero(valid_e & mov_e, as_tuple=False).squeeze(-1)
        clear_l_list, clear_r_list = [], []
        freq_l_list, freq_r_list = [], []
        stride_list = []
        duty_l_list, duty_r_list = [], []
        sw_v_l_list, sw_v_r_list = [], []
        T_ss = fp.shape[0]
        dur_ss = T_ss * dt
        for ei in mov_valid_ids.tolist():
            for fi, (cl_out, fr_out, du_out, sv_out) in enumerate(
                [
                    (clear_l_list, freq_l_list, duty_l_list, sw_v_l_list),
                    (clear_r_list, freq_r_list, duty_r_list, sw_v_r_list),
                ]
            ):
                c_seq = in_contact[:, ei, fi].cpu().numpy()
                z_seq = (fp[:, ei, fi, 2] - foot_z_stand).clamp(min=0.0).cpu().numpy()
                xy_seq = fp[:, ei, fi, :2].cpu().numpy()
                fv_seq = f_vel_xy[:, ei, fi].cpu().numpy()
                du_out.append(float(c_seq.mean()))
                sw_mask = ~c_seq[:-1]
                if sw_mask.any():
                    sv_out.append(float(np.percentile(fv_seq[sw_mask], 95)))
                # Touchdowns: False -> True transitions
                tds = np.where((~c_seq[:-1]) & c_seq[1:])[0] + 1
                fr_out.append(float(len(tds) / dur_ss))
                # Peak clearance in each swing segment
                swings = np.where(~c_seq)[0]
                if len(tds) >= 2:
                    for k in range(len(tds) - 1):
                        a_k, b_k = tds[k], tds[k + 1]
                        if b_k - a_k >= 3:
                            cl_out.append(float(z_seq[a_k:b_k].max()))
                            stride_list.append(float(np.linalg.norm(xy_seq[b_k] - xy_seq[a_k])))
                elif len(swings) > 0:
                    cl_out.append(float(z_seq[swings].max()))

        cl_l = float(np.mean(clear_l_list)) if clear_l_list else 0.0
        cl_r = float(np.mean(clear_r_list)) if clear_r_list else 0.0
        fr_l = float(np.mean(freq_l_list)) if freq_l_list else 0.0
        fr_r = float(np.mean(freq_r_list)) if freq_r_list else 0.0
        du_l = float(np.mean(duty_l_list)) if duty_l_list else 0.5
        du_r = float(np.mean(duty_r_list)) if duty_r_list else 0.5
        sv_l = float(np.mean(sw_v_l_list)) if sw_v_l_list else 0.0
        sv_r = float(np.mean(sw_v_r_list)) if sw_v_r_list else 0.0
        lr_duty_sym = 1.0 - abs(du_l - du_r) / max(du_l + du_r, 1e-6)
        lr_clear_diff = abs(cl_l - cl_r)
        lr_swing_vel_ratio = max(sv_l, sv_r) / max(min(sv_l, sv_r), 1e-4) if (sv_l > 0 and sv_r > 0) else 1.0

        # Cold-start latent convergence curve (distance to steady z at t=240)
        cold_curve = {}
        if 240 in cold_start_zs:
            z_ref = cold_start_zs[240]
            for st_k, z_k in sorted(cold_start_zs.items()):
                cold_curve[str(st_k)] = round(float((z_k - z_ref).norm(dim=-1).mean().item()), 4)

        denom = cnt_alive.clamp(min=1.0)
        return {
            "locomotion": {
                "fall_rate": round(float((~alive).float().mean().item()), 4),
                "survival_s": round(float(surv_steps.mean().item() * dt), 3),
                "vx_rmse": round(float(torch.sqrt(vx_sq.sum() / denom.sum()).item()), 4),
                "vy_rmse": round(float(torch.sqrt(vy_sq.sum() / denom.sum()).item()), 4),
                "wz_rmse": round(float(torch.sqrt(wz_sq.sum() / denom.sum()).item()), 4),
                "torque_sat_pct": round(float((tau_sat_sum / denom).mean().item() * 100.0), 3),
                "joint_limit_sat_pct": round(float((jlim_sat_sum / denom).mean().item() * 100.0), 3),
                "real_task_reward_rate": round(float((task_rew_sum / denom).mean().item() / dt), 4),
                "shared_amp_reward_rate": round(float((shared_amp_sum / denom).mean().item() / dt), 4),
                "imagination_minus_real_task_gap": img_gap,
            },
            "naturalness": {
                "action_rate_mean": round(ar_mean, 4),
                "action_rate_p95": round(ar_p95, 4),
                "action_rate_p99": round(ar_p99, 4),
                "action_rate_refresh": round(ar_ref, 4),
                "action_rate_hold": round(ar_hold, 4),
                "refresh_to_hold_ratio": round(ref_ratio, 4),
                "isolated_ctx_swap_action_delta_l2": round(float(np.mean(iso_swap_deltas)) if iso_swap_deltas else 0.0, 4),
                "refresh_delta_z_l2": round(float(np.mean(refresh_dz_list)) if refresh_dz_list else 0.0, 4),
                "refresh_window_pm5": curve_pm5,
                "joint_acc_rms": round(joint_acc_rms, 3),
                "joint_jerk_rms": round(joint_jerk_rms, 2),
                "torso_roll_std_deg": round(roll_std, 3),
                "torso_pitch_std_deg": round(pitch_std, 3),
                "foot_slip_mps": round(foot_slip, 4),
                "foot_clearance_m": round(0.5 * (cl_l + cl_r), 4),
                "step_freq_hz": round(fr_l + fr_r, 3),
                "stride_length_m": round(float(np.mean(stride_list)) if stride_list else 0.0, 4),
                "double_flight_pct": round(double_flight_pct, 3),
                "lr_duty_symmetry": round(lr_duty_sym, 4),
                "lr_clearance_diff_m": round(lr_clear_diff, 4),
                "lr_swing_p95_vel_ratio": round(lr_swing_vel_ratio, 4),
                "swing_p95_vel_l_mps": round(sv_l, 3),
                "swing_p95_vel_r_mps": round(sv_r, 3),
            },
            "cold_start_dist_to_t240": cold_curve,
        }

    fixed_res = {}
    for p in presets:
        fixed_res[p] = _run_preset(p, dynamic_switch=False)

    dyn_res = {}
    for p in dynamic_switch_presets:
        dyn_res[p] = _run_preset(p, dynamic_switch=True)

    return {
        "actor_context_dim": actor.context_dim,
        "has_encoder": enc is not None,
        "counters": counters,
        "fixed_cmd": fixed_res,
        "dynamic_cmd_switch": dyn_res,
    }


@torch.no_grad()
def render_synchronized_comparison_video(
    models: list[tuple[str, Path]],
    *,
    preset: str,
    cmd: tuple[float, float, float],
    output_mp4: Path,
    duration_s: float = 6.0,
    device: str = "cuda:0",
    seed: int = 777,
) -> None:
    """Render synchronized side-by-side comparison MP4 with identical init, camera, cmd & DR."""
    panels_frames: list[list[np.ndarray]] = []
    labels = [m[0] for m in models]

    for name, ckpt_p in models:
        torch.manual_seed(seed)
        actor, _, _, base_cfg, hist_len, _, _, enc = load_models_for_eval(ckpt_p, device=device)
        actor.eval()
        if enc is not None:
            enc.eval()

        env_cfg = Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=base_cfg.physics_dt,
            decimation=base_cfg.decimation,
            episode_length_s=duration_s + 2.0,
            use_ideal_pd=base_cfg.use_ideal_pd,
            include_visuals=True,
            action_scale=base_cfg.action_scale,
            action_bound=base_cfg.action_bound,
            init_pos_z=base_cfg.init_pos_z,
            reward=base_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=preset),
        )
        env = Q1VelocityEnv(env_cfg, device=device)
        cmd_t = torch.tensor([list(cmd)], device=device)
        env.set_fixed_commands(cmd_t)
        obs = env.reset()
        hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)

        use_enc = enc is not None
        enc_len = enc.history_length if enc is not None else 64
        ctx_int = max(1, enc.cfg.context_update_interval_steps) if enc is not None else 24
        enc_h, enc_m, z_dyn, smoother = None, None, None, None
        env0 = torch.zeros(1, dtype=torch.long, device=device)
        if use_enc and enc is not None:
            f0 = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
            enc_h = f0.unsqueeze(1).repeat(1, enc_len, 1)
            enc_m = torch.zeros((1, enc_len), dtype=torch.bool, device=device)
            enc_m[:, -1] = True
            z_dyn = torch.zeros((1, enc.output_dim), device=device)
            smoother = CausalContextSmoother(
                1, enc.output_dim,
                enabled=enc.cfg.context_smoothing_enabled,
                beta=enc.cfg.context_smoothing_beta,
                num_anchors=enc.cfg.context_smoothing_num_anchors,
                device=device,
            )

        renderer = mujoco.Renderer(env.sim.mj_model, height=360, width=480)
        mj_data = mujoco.MjData(env.sim.mj_model)
        frames: list[np.ndarray] = []
        steps = int(round(duration_s / env.step_dt))

        for s in range(steps):
            if use_enc and enc is not None and enc_h is not None and enc_m is not None:
                if s % ctx_int == 0:
                    zr = enc(enc_h, enc_m).float()
                    z_dyn = smoother.push_and_compute(env0, zr) if smoother is not None else zr
            td_f: dict[str, torch.Tensor] = {"history": hist, "command": cmd_t}
            if actor.context_dim > 0 and z_dyn is not None:
                td_f["context"] = z_dyn
            act = actor(TensorDict(td_f, batch_size=[1], device=device))
            obs, _, term, trunc, _ = env.step(act)
            done_b = (term | trunc).bool()
            hist = torch.where(done_b.view(-1, 1, 1), obs["actor"].unsqueeze(1), torch.cat([hist[:, 1:], obs["actor"].unsqueeze(1)], dim=1))
            if use_enc and enc_h is not None and enc_m is not None:
                fn = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
                enc_h = torch.where(done_b.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_h[:, 1:], fn.unsqueeze(1)], dim=1))
                rm = torch.zeros_like(enc_m)
                rm[:, -1] = True
                enc_m = torch.where(done_b.unsqueeze(-1), rm, torch.cat([enc_m[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1))
                if smoother is not None:
                    smoother.reset(done_b)
            if s % 2 == 0:
                mj_data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
                mj_data.qvel[:] = env.sim.data.qvel[0].cpu().numpy()
                mujoco.mj_forward(env.sim.mj_model, mj_data)
                renderer.update_scene(mj_data, camera="robot/track")
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle([(0, 0), (480, 28)], fill=(18, 22, 30))
                tag = f"{name} | {preset} | cmd=({cmd[0]:.2f},{cmd[1]:.2f},{cmd[2]:.2f}) | t={s*0.02:.2f}s"
                if s % ctx_int == 0:
                    tag += " [REF]"
                draw.text((8, 7), tag, fill=(240, 245, 255))
                frames.append(np.asarray(img))
        renderer.close()
        env.close()
        panels_frames.append(frames)

    # Tile panels horizontally (or 2x2 grid when 4 models)
    n_m = len(panels_frames)
    n_f = min(len(f) for f in panels_frames)
    out_frames = []
    for fi in range(n_f):
        imgs = [panels_frames[m][fi] for m in range(n_m)]
        if n_m == 4:
            top = np.concatenate([imgs[0], imgs[1]], axis=1)
            bot = np.concatenate([imgs[2], imgs[3]], axis=1)
            grid = np.concatenate([top, bot], axis=0)
        else:
            grid = np.concatenate(imgs, axis=1)
        out_frames.append(grid)

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(str(output_mp4), out_frames, fps=25)
    print(f"[VIDEO] Wrote synchronized comparison {output_mp4} ({len(out_frames)} frames, models={labels})", flush=True)


def plot_refresh_and_latent_diagnostics(
    results: dict[str, Any],
    z_mats: dict[str, np.ndarray],
    ds: dict[str, Any],
    out_dir: Path,
) -> None:
    """Generate publication-grade Context refresh action-rate curves + auxiliary PCA plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Context refresh ±5 step action rate curve (Nominal)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    xs = list(range(-5, 6))
    for name, mres in results["models"].items():
        curve = mres["locomotion_eval"]["fixed_cmd"]["nominal"]["naturalness"]["refresh_window_pm5"]
        ys = [curve[str(k)] for k in xs]
        ratio = mres["locomotion_eval"]["fixed_cmd"]["nominal"]["naturalness"]["refresh_to_hold_ratio"]
        axes[0].plot(xs, ys, marker="o", linewidth=2.0, label=f"{name} ({ratio:.2f}x)")
    axes[0].axvline(0, color="red", linestyle="--", alpha=0.5, label="Refresh anchor (t=0)")
    axes[0].set_title("Action Rate Around 24-Step Context Refresh (Nominal)")
    axes[0].set_xlabel("Control Step Offset From Anchor")
    axes[0].set_ylabel("Mean ||a_t - a_{t-1}||_2")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # 2. Refresh/Hold ratio & Isolated Context-Swap Action Delta bar comparison
    names = list(results["models"].keys())
    ratios = [results["models"][n]["locomotion_eval"]["fixed_cmd"]["nominal"]["naturalness"]["refresh_to_hold_ratio"] for n in names]
    swaps = [results["models"][n]["locomotion_eval"]["fixed_cmd"]["nominal"]["naturalness"]["isolated_ctx_swap_action_delta_l2"] for n in names]
    x_pos = np.arange(len(names))
    w = 0.38
    axes[1].bar(x_pos - w / 2, ratios, width=w, label="Refresh / Hold Ratio")
    axes[1].bar(x_pos + w / 2, swaps, width=w, label="Isolated Ctx-Swap Action Delta L2")
    axes[1].axhline(1.2, color="green", linestyle="--", alpha=0.6, label="Target Ratio (1.2x)")
    axes[1].axhline(1.0, color="gray", linestyle=":", alpha=0.6)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(names, rotation=22, ha="right", fontsize=8)
    axes[1].set_title("Context Refresh Jump Decomposition (Nominal)")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "context_refresh_action_diagnostics.png", dpi=160)
    plt.close(fig)

    # 3. Auxiliary PCA comparison (V1 vs V2a / top encoder models)
    if z_mats:
        n_enc = len(z_mats)
        fig, axes = plt.subplots(1, n_enc, figsize=(5.2 * n_enc, 4.4), squeeze=False)
        p_idx = ds["preset_idx"].numpy()
        presets = ds["presets"]
        cmap = plt.get_cmap("tab10")
        for idx_m, (mname, zm) in enumerate(z_mats.items()):
            ax = axes[0, idx_m]
            zc = zm - zm.mean(axis=0, keepdims=True)
            _, s_vals, vt = np.linalg.svd(zc, full_matrices=False)
            proj = zc @ vt[:2].T
            var_exp = (s_vals ** 2) / max((s_vals ** 2).sum(), 1e-12)
            for pi, pname in enumerate(presets):
                sel = p_idx == pi
                ax.scatter(proj[sel, 0], proj[sel, 1], s=10, alpha=0.65, color=cmap(pi), label=pname)
            ax.set_title(f"{mname} PCA (PC1 {var_exp[0]*100:.1f}%, PC2 {var_exp[1]*100:.1f}%)")
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(True, alpha=0.25)
            if idx_m == n_enc - 1:
                ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(out_dir / "latent_pca_comparison.png", dpi=160)
        plt.close(fig)


@dataclass
class EvalP4CliCfg:
    mode: str = "pilot"  # "pilot" or "full"
    models_spec: str = ""  # comma-separated "name=ckpt_path,name2=ckpt_path2"
    output_dir: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v2/eval_p4"
    video_models: str = ""  # optional subset of model names for synchronized side-by-side videos
    device: str = "cuda:0"


def main() -> None:
    cli = tyro.cli(EvalP4CliCfg)
    out_dir = Path(cli.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs: list[tuple[str, Path]] = []
    for item in cli.models_spec.split(","):
        item = item.strip()
        if not item:
            continue
        name, path_s = item.split("=", 1)
        pairs.append((name.strip(), Path(path_s.strip())))
    assert pairs, "Must provide --models-spec 'name=path,...'"

    ds = build_or_load_shared_wm_dataset(device=cli.device)
    match_info = _build_matched_shuffle_indices(ds)

    # Load ONE frozen V1 6k AMP discriminator for apples-to-apples AMP scoring across all models
    _, _, _, _, _, shared_amp, _, _ = load_models_for_eval(V1_FROZEN_CKPT, device=cli.device)

    presets = ["nominal", "torso_payload", "heldout_heavy_combined"] if cli.mode == "pilot" else ALL_DR_PRESETS
    dyn_presets = ["nominal", "heldout_heavy_combined"] if cli.mode == "pilot" else DYN_SWITCH_PRESETS
    envs_per_reg = 4 if cli.mode == "pilot" else 8

    full_report: dict[str, Any] = {
        "mode": cli.mode,
        "shared_wm_dataset_n": int(ds["states_25"].shape[0]),
        "match_stats": {
            "same_dyn_shuffled": match_info["same_stats"],
            "cross_dyn_shuffled": match_info["cross_stats"],
        },
        "models": {},
    }
    z_mats: dict[str, np.ndarray] = {}

    for name, ckpt_p in pairs:
        print(f"\n>>> Evaluating [{name}] ({ckpt_p}) ...", flush=True)
        wm_res = eval_wm_on_shared_dataset(ckpt_p, ds, match_info, device=cli.device)
        if wm_res["latent_diag"] is not None:
            z_mats[name] = wm_res["latent_diag"].pop("z_eff_cpu")
        loco_res = eval_locomotion_and_naturalness(
            ckpt_p,
            presets=presets,
            dynamic_switch_presets=dyn_presets,
            shared_amp_module=shared_amp,
            envs_per_regime=envs_per_reg,
            eval_steps=400,
            device=cli.device,
        )
        full_report["models"][name] = {
            "checkpoint": str(ckpt_p),
            "wm_eval": wm_res,
            "locomotion_eval": loco_res,
        }
        # Compact live summary
        nom_n = loco_res["fixed_cmd"]["nominal"]["naturalness"]
        nom_l = loco_res["fixed_cmd"]["nominal"]["locomotion"]
        if wm_res["has_encoder"]:
            c24 = wm_res["conditions"]["correct"]["overall"]["h24"]
            s24 = wm_res["conditions"]["same_dyn_shuffled"]["overall"]["h24"]
            x24 = wm_res["conditions"]["cross_dyn_shuffled"]["overall"]["h24"]
            ld = wm_res["latent_diag"]["effective_z"]
            print(
                f"  [{name}] WM24(v={c24['lin_vel']:.4f} | same={s24['lin_vel']:.4f} | cross={x24['lin_vel']:.4f}, "
                f"h={c24['height_m']*1000:.2f}mm, qj={c24['joint_pos']:.4f}) | "
                f"Latent(act={ld['active_dims_gt_005']}/16, rank={ld['effective_rank']:.2f}, "
                f"inter={ld['inter_dynamics_l2_std']:.3f}, intra={ld['intra_dynamics_cmd_l2_std']:.3f}, "
                f"SNR={ld['snr_inter_over_intra_cmd']:.3f}, d72={ld['temporal_consistency_delta72_l2']:.3f}) | "
                f"Nom(vx={nom_l['vx_rmse']:.4f}, act={nom_n['action_rate_mean']:.3f}, "
                f"ref/hold={nom_n['refresh_to_hold_ratio']:.2f}x, swap={nom_n['isolated_ctx_swap_action_delta_l2']:.3f}, "
                f"dz={nom_n['refresh_delta_z_l2']:.3f})",
                flush=True,
            )
        else:
            c24 = wm_res["conditions"]["no_encoder"]["overall"]["h24"]
            print(
                f"  [{name}] NoEnc WM24(v={c24['lin_vel']:.4f}, h={c24['height_m']*1000:.2f}mm, qj={c24['joint_pos']:.4f}) | "
                f"Nom(vx={nom_l['vx_rmse']:.4f}, act={nom_n['action_rate_mean']:.3f}, "
                f"pseudo_ref/hold={nom_n['refresh_to_hold_ratio']:.2f}x)",
                flush=True,
            )

    out_json = out_dir / f"p4_{cli.mode}_report.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(f"\n[OK] Saved P4 report to {out_json}", flush=True)

    plot_refresh_and_latent_diagnostics(full_report, z_mats, ds, out_dir)

    if cli.mode == "full" and cli.video_models.strip():
        vnames = [x.strip() for x in cli.video_models.split(",") if x.strip()]
        v_models = [(n, p) for n, p in pairs if n in vnames]
        vid_scenarios = [
            ("nominal", (0.60, 0.0, 0.0), "cmp_nominal_forward.mp4"),
            ("nominal", (0.0, 0.30, 0.0), "cmp_nominal_lateral.mp4"),
            ("nominal", (-0.35, 0.0, 0.0), "cmp_nominal_backward.mp4"),
            ("nominal", (0.20, 0.0, 0.60), "cmp_nominal_turning.mp4"),
            ("torso_payload", (0.60, 0.0, 0.0), "cmp_torso_payload_forward.mp4"),
            ("heldout_heavy_combined", (0.60, 0.0, 0.0), "cmp_heldout_heavy_forward.mp4"),
        ]
        vid_dir = out_dir / "videos"
        for preset, cmd, fname in vid_scenarios:
            render_synchronized_comparison_video(
                v_models, preset=preset, cmd=cmd, output_mp4=vid_dir / fname, duration_s=6.0, device=cli.device
            )


if __name__ == "__main__":
    main()
