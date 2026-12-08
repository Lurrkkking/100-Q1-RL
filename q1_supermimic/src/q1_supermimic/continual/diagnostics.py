"""WM->BPTT Admission Gate & Diagnostics Suite (P0-4).

Uses the EXACT SAME single-source transition builders (`extract_wm_windows`, `extract_bptt_starts`)
and rollout function (`rollout_wm_slow_fast`) as continual training.

Includes:
  1. H=1/8/24 open-loop WM prediction RMSE (train, independent sim val, new/real holdout)
     + Fast Latent Dynamics 1-step & recursive H=8/24 error vs persistence baseline.
  2. Action time index & causal lag test (`da in {-2, -1, 0, +1, +2}`).
  3. Multi-state nominal Action Jacobians (`d(dvx)/da`, `d(dw)/da`, `d(dwz)/da`, and primary
     propulsion joints `[0, 3, 4, 6, 9, 10]`) compared against BOTH frozen 10500 baseline AND
     live MuJoCo central finite-difference reference (cosine similarity + magnitude ratio!).
  4. BPTT Actor gradient magnitude decomposition (`task`, `AMP`, `critic_bootstrap`, `anchor`, `total`).
  5. Hard admission gate that blocks BPTT whenever WM integrity or Jacobian checks fail.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from supermimic.utils.gencoord_helpers import compute_gencoord_state, decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import add_encoder_sensor_noise
from q1_supermimic.algo.q1_models import build_q1_critic
from q1_supermimic.continual.pool import (
    ExperiencePool,
    extract_wm_windows,
    sample_bptt_starts,
)
from q1_supermimic.continual.trainer import ContinualBPTTCfg, rollout_wm_slow_fast
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv

# Primary sagittal propulsion joints: L/R hip_pitch, knee, ankle_pitch
PROPULSION_JOINT_INDICES: tuple[int, ...] = (0, 3, 4, 6, 9, 10)
PROPULSION_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
)


@dataclass
class WMGateCfg:
    min_cos_j_dvx: float = 0.92
    min_cos_j_dw: float = 0.90
    min_cos_j_prop: float = 0.92
    min_mag_ratio: float = 0.70
    max_mag_ratio: float = 1.40
    max_old_sim_h8_vxy_ratio: float = 1.50
    max_old_sim_h8_vxy_abs: float = 0.025
    max_zfast_h8_ratio: float = 2.00
    require_sim_lag0_optimal: bool = True
    require_finite_bptt_grads: bool = True


@torch.no_grad()
def eval_wm_horizons(
    bundle,
    rep,
    pool: ExperiencePool,
    *,
    horizons: tuple[int, ...] = (1, 8, 24),
    max_windows: int = 512,
    min_age: int = 16,
    align_slow_anchor: bool = False,
    seed: int = 777,
) -> dict[str, Any]:
    """Evaluate WM physical state + Fast Latent Dynamics open-loop RMSE across H=1/8/24."""
    max_h = max(horizons)
    device = pool.device
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    bb, tt = pool.valid_wm_starts(max_h, min_age, respect_valid=True)
    n_avail = int(bb.numel())
    if n_avail == 0:
        return {"n_windows_avail": 0, "n_windows_eval": 0}
    if n_avail > max_windows:
        gen = torch.Generator(device=device).manual_seed(seed)
        perm = torch.randperm(n_avail, generator=gen, device=device)[:max_windows]
        bb, tt = bb[perm], tt[perm]
    n_eval = int(bb.numel())

    # Accumulate squared errors per horizon
    sq: dict[int, dict[str, float]] = {h: {} for h in horizons}
    cnt: dict[int, dict[str, int]] = {h: {} for h in horizons}

    for i0 in range(0, n_eval, 256):
        b = bb[i0 : i0 + 256]
        t0 = tt[i0 : i0 + 256]
        w = extract_wm_windows(
            pool, b, t0, max_h, L_s, L_f, align_slow_anchor=align_slow_anchor, include_pair=False
        )
        all_rep = rep.represent(w["seq_s"])
        all_aux = rep.extract_aux_state(w["seq_s"])
        z_slow = slow_enc(w["swin"], w["smask"]).float()

        fwins = w["fseq_raw"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()  # (B, max_h+1, L_f, 97)
        fmsks = w["fseq_mask"].unfold(1, L_f, 1).contiguous()
        B_c = fwins.shape[0]
        zf_all = (
            fast_enc(fwins.reshape(B_c * (max_h + 1), L_f, 97), fmsks.reshape(B_c * (max_h + 1), L_f))
            .float()
            .view(B_c, max_h + 1, -1)
        )
        zf_0 = zf_all[:, 0]
        zf_tgt = zf_all[:, 1 : 1 + max_h]

        pred_rep, pred_aux, pred_zf = rollout_wm_slow_fast(
            dyn, ldyn, all_rep[:, 0], all_aux[:, 0], w["seq_a"], z_slow, zf_0
        )
        gt_rep, gt_aux = all_rep[:, 1 : 1 + max_h], all_aux[:, 1 : 1 + max_h]
        pb = dict(rep.loss_blocks(pred_rep, pred_aux))
        gb = dict(rep.loss_blocks(gt_rep, gt_aux))
        _, pg, pv, pw, pq, pvj = decompose_rep_state(pred_rep)
        _, gg, gv, gw, gq, gvj = decompose_rep_state(gt_rep)
        pb["lin_vel"], gb["lin_vel"] = pv, gv
        pb["vxy"], gb["vxy"] = pv[..., :2], gv[..., :2]
        pb["ang_vel"], gb["ang_vel"] = pw, gw
        pb["ori_g"], gb["ori_g"] = pg, gg

        zf_persist = zf_0.unsqueeze(1).expand_as(zf_tgt)

        for h in horizons:
            for k in ("vxy", "lin_vel", "ang_vel", "joint_pos", "joint_vel", "root_pos", "root_ori", "ori_g"):
                d2 = (pb[k][:, :h] - gb[k][:, :h]).pow(2)
                sq[h][k] = sq[h].get(k, 0.0) + float(d2.sum().item())
                cnt[h][k] = cnt[h].get(k, 0) + int(d2.numel())
            # Fast latent dynamics recursive error vs FastEncoder target & persistence baseline
            zf_d2 = (pred_zf[:, :h] - zf_tgt[:, :h]).pow(2)
            zp_d2 = (zf_persist[:, :h] - zf_tgt[:, :h]).pow(2)
            sq[h]["z_fast"] = sq[h].get("z_fast", 0.0) + float(zf_d2.sum().item())
            cnt[h]["z_fast"] = cnt[h].get("z_fast", 0) + int(zf_d2.numel())
            sq[h]["z_fast_persist"] = sq[h].get("z_fast_persist", 0.0) + float(zp_d2.sum().item())
            cnt[h]["z_fast_persist"] = cnt[h].get("z_fast_persist", 0) + int(zp_d2.numel())

    out: dict[str, Any] = {
        "provenance": pool.provenance,
        "step_convention": pool.step_convention,
        "n_windows_avail": n_avail,
        "n_windows_eval": n_eval,
    }
    for h in horizons:
        h_res: dict[str, float] = {}
        for k in ("vxy", "lin_vel", "ang_vel", "joint_pos", "joint_vel", "root_pos", "root_ori", "ori_g", "z_fast", "z_fast_persist"):
            h_res[k] = round(float(np.sqrt(sq[h][k] / max(cnt[h][k], 1))), 5)
        h_res["z_fast_rel_to_persist"] = round(
            float(h_res["z_fast"] / max(h_res["z_fast_persist"], 1e-8)), 4
        )
        out[f"h{h}"] = h_res
    return out


@torch.no_grad()
def eval_action_lag_causality(
    bundle,
    rep,
    pool: ExperiencePool,
    *,
    lags: tuple[int, ...] = (-2, -1, 0, 1, 2),
    max_windows: int = 512,
    min_age: int = 18,
    seed: int = 888,
) -> dict[str, Any]:
    """Causal action-index lag test: evaluates 1-step WM error for action offset `da` in `lags`."""
    device = pool.device
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    max_abs_lag = max(abs(x) for x in lags)
    # Require enough margin so shifted actions remain inside the same contiguous episode
    bb, tt = pool.valid_wm_starts(1 + max_abs_lag, max(min_age, max_abs_lag + 2), respect_valid=True)
    n_avail = int(bb.numel())
    if n_avail == 0:
        return {"n_windows": 0, "per_lag": {}, "best_lag": None}
    if n_avail > max_windows:
        gen = torch.Generator(device=device).manual_seed(seed)
        perm = torch.randperm(n_avail, generator=gen, device=device)[:max_windows]
        bb, tt = bb[perm], tt[perm]

    per_lag: dict[str, dict[str, float]] = {}
    for da in lags:
        w = extract_wm_windows(pool, bb, tt, 1, L_s, L_f, include_pair=False, action_lag=da)
        all_rep = rep.represent(w["seq_s"])
        all_aux = rep.extract_aux_state(w["seq_s"])
        z_s = slow_enc(w["swin"], w["smask"]).float()
        fw0 = w["fseq_raw"][:, :L_f]
        fm0 = w["fseq_mask"][:, :L_f]
        z_f0 = fast_enc(fw0, fm0).float()

        pred_rep, _, _ = rollout_wm_slow_fast(dyn, ldyn, all_rep[:, 0], all_aux[:, 0], w["seq_a"], z_s, z_f0)
        _, _, pv, pw, pq, pvj = decompose_rep_state(pred_rep[:, 0])
        _, _, gv, gw, gq, gvj = decompose_rep_state(all_rep[:, 1])

        v_rmse = float(torch.sqrt((pv - gv).pow(2).mean()).item())
        w_rmse = float(torch.sqrt((pw - gw).pow(2).mean()).item())
        q_rmse = float(torch.sqrt((pq - gq).pow(2).mean()).item())
        vj_rmse = float(torch.sqrt((pvj - gvj).pow(2).mean()).item())
        # Bryson-scaled 1-step combined error
        comb = float(
            np.sqrt(
                (v_rmse / 0.25) ** 2 + (w_rmse / 0.5) ** 2 + (q_rmse / 0.1) ** 2 + (vj_rmse / 3.14) ** 2
            )
        )
        per_lag[str(da)] = {
            "lin_vel": round(v_rmse, 5),
            "ang_vel": round(w_rmse, 5),
            "joint_pos": round(q_rmse, 5),
            "joint_vel": round(vj_rmse, 5),
            "bryson_score": round(comb, 5),
        }

    best_lag_str = min(per_lag.keys(), key=lambda k: per_lag[k]["bryson_score"])
    s0 = per_lag["0"]["bryson_score"]
    sm1 = per_lag.get("-1", {}).get("bryson_score", float("nan"))
    sp1 = per_lag.get("1", {}).get("bryson_score", float("nan"))
    return {
        "provenance": pool.provenance,
        "step_convention": pool.step_convention,
        "n_windows": int(bb.numel()),
        "per_lag": per_lag,
        "best_lag": int(best_lag_str),
        "da0_vs_dam1_ratio": round(float(s0 / max(sm1, 1e-8)), 4),
        "da0_vs_dap1_ratio": round(float(s0 / max(sp1, 1e-8)), 4),
    }


def select_nominal_probe_states(
    val_pool: ExperiencePool,
    *,
    nominal_traj_count: int = 8,
    n_probes: int = 16,
    min_age: int = 64,
    seed: int = 314,
) -> dict[str, torch.Tensor]:
    """Select diverse nominal gait states (stand, forward, backward, lateral, turn) from val_pool."""
    device = val_pool.device
    bb, tt = val_pool.valid_wm_starts(1, min_age, respect_valid=True)
    # Restrict to nominal preset trajectories (first `nominal_traj_count` trajs if available)
    nom_mask = bb < min(nominal_traj_count, val_pool.shape[0])
    if nom_mask.any():
        bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(bb.numel(), generator=gen, device=device)[: min(n_probes, int(bb.numel()))]
    b, t0 = bb[perm], tt[perm]
    return {
        "b": b,
        "t0": t0,
        "state_57": val_pool.state_57[b, t0].clone(),
        "action": val_pool.action[b, t0].clone(),
        "command": val_pool.command[b, t0].clone(),
    }


def compute_wm_action_jacobians(
    bundle,
    rep,
    val_pool: ExperiencePool,
    probes: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute exact autograd 1-step WM Action Jacobians across nominal probe states.

    Returns tensors of shape:
      - ``J_dvx``      : ``(N, 22)``     d(next_vx - curr_vx) / da
      - ``J_dw``       : ``(N, 3, 22)``  d(next_w - curr_w) / da
      - ``J_dwz``      : ``(N, 22)``     d(next_wz - curr_wz) / da
      - ``J_dqj_prop`` : ``(N, 6, 22)``  d(next_q_prop - curr_q_prop) / da
      - ``J_dvj_prop`` : ``(N, 6, 22)``  d(next_vj_prop - curr_vj_prop) / da
    """
    device = val_pool.device
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    b, t0 = probes["b"], probes["t0"]
    N = int(b.shape[0])
    prop_idx = list(PROPULSION_JOINT_INDICES)

    with torch.no_grad():
        swin, smask = val_pool.gather_causal_window(val_pool.enc97, b, t0, L_s)
        fwin, fmask = val_pool.gather_causal_window(val_pool.enc97, b, t0, L_f)
        z_s = slow_enc(swin, smask).float()
        z_f = fast_enc(fwin, fmask).float()
        ctx = torch.cat([z_s, z_f], dim=-1)
        rep0 = rep.represent(probes["state_57"])
        aux0 = rep.extract_aux_state(probes["state_57"])

    J_dvx = torch.zeros((N, 22), device=device)
    J_dw = torch.zeros((N, 3, 22), device=device)
    J_dwz = torch.zeros((N, 22), device=device)
    J_dqj_prop = torch.zeros((N, len(prop_idx), 22), device=device)
    J_dvj_prop = torch.zeros((N, len(prop_idx), 22), device=device)

    for i in range(N):
        r_i = rep0[i : i + 1].detach()
        au_i = aux0[i : i + 1].detach()
        c_i = ctx[i : i + 1].detach()
        a_i = probes["action"][i : i + 1].detach().clone().requires_grad_(True)

        _, next_r = dyn(r_i, a_i, au_i, c_i)
        _, _, pv, pw, pq, pvj = decompose_rep_state(next_r)
        _, _, cv, cw, cq, cvj = decompose_rep_state(r_i)

        dvx = (pv[0, 0] - cv[0, 0])
        dw = (pw[0] - cw[0])
        dq_p = (pq[0, prop_idx] - cq[0, prop_idx])
        dvj_p = (pvj[0, prop_idx] - cvj[0, prop_idx])

        J_dvx[i] = torch.autograd.grad(dvx, a_i, retain_graph=True)[0][0].detach()
        for c in range(3):
            J_dw[i, c] = torch.autograd.grad(dw[c], a_i, retain_graph=True)[0][0].detach()
        J_dwz[i] = J_dw[i, 2]
        for j_i in range(len(prop_idx)):
            J_dqj_prop[i, j_i] = torch.autograd.grad(dq_p[j_i], a_i, retain_graph=True)[0][0].detach()
            retain = j_i < len(prop_idx) - 1
            J_dvj_prop[i, j_i] = torch.autograd.grad(dvj_p[j_i], a_i, retain_graph=retain)[0][0].detach()

    return {
        "J_dvx": J_dvx,
        "J_dw": J_dw,
        "J_dwz": J_dwz,
        "J_dqj_prop": J_dqj_prop,
        "J_dvj_prop": J_dvj_prop,
    }


@torch.no_grad()
def compute_mujoco_fd_jacobians(
    env_cfg: Q1VelocityEnvCfg,
    probes: dict[str, torch.Tensor],
    *,
    eps: float = 1e-3,
    device: str = "cuda:0",
) -> dict[str, torch.Tensor]:
    """Compute central finite-difference 1-step MuJoCo reference Action Jacobians (batched 44 envs)."""
    N = int(probes["state_57"].shape[0])
    A_dim = 22
    prop_idx = list(PROPULSION_JOINT_INDICES)

    env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=2 * A_dim,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            episode_length_s=20.0,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset="nominal"),
        ),
        device=device,
    )
    env.reset()

    eye = torch.eye(A_dim, device=device, dtype=torch.float32) * float(eps)
    deltas = torch.cat([eye, -eye], dim=0)  # (44, 22)

    J_dvx = torch.zeros((N, A_dim), device=device)
    J_dw = torch.zeros((N, 3, A_dim), device=device)
    J_dwz = torch.zeros((N, A_dim), device=device)
    J_dqj_prop = torch.zeros((N, len(prop_idx), A_dim), device=device)
    J_dvj_prop = torch.zeros((N, len(prop_idx), A_dim), device=device)

    for i in range(N):
        s_i = probes["state_57"][i].to(device)
        a_i = probes["action"][i].to(device)
        root_pos = s_i[:3].unsqueeze(0).expand(2 * A_dim, -1) + env.scene.env_origins
        root_quat = s_i[3:7].unsqueeze(0).expand(2 * A_dim, -1)
        root_pose = torch.cat([root_pos, root_quat], dim=-1)
        root_vel = torch.cat([s_i[29:32], s_i[32:35]]).unsqueeze(0).expand(2 * A_dim, -1)
        qj = s_i[7:29].unsqueeze(0).expand(2 * A_dim, -1)
        vj = s_i[35:57].unsqueeze(0).expand(2 * A_dim, -1)

        env.robot.write_root_link_pose_to_sim(root_pose)
        env.robot.write_root_link_velocity_to_sim(root_vel)
        env.robot.write_joint_state_to_sim(qj, vj)
        env.scene.write_data_to_sim()
        if hasattr(env.sim.data, "qacc_warmstart"):
            env.sim.data.qacc_warmstart.zero_()
        env.sim.forward()
        env.scene.update(0.0)

        acts = a_i.unsqueeze(0) + deltas
        _, _, _, _, extras = env.step(acts)
        post_rep = compute_gencoord_state(extras["post_step_full_state"])  # (44, rep_dim)
        _, _, pv, pw, pq, pvj = decompose_rep_state(post_rep)

        inv_2eps = 1.0 / (2.0 * float(eps))
        J_dvx[i] = (pv[:A_dim, 0] - pv[A_dim:, 0]) * inv_2eps
        J_dw[i] = (pw[:A_dim] - pw[A_dim:]).transpose(0, 1) * inv_2eps
        J_dwz[i] = J_dw[i, 2]
        J_dqj_prop[i] = (pq[:A_dim, prop_idx] - pq[A_dim:, prop_idx]).transpose(0, 1) * inv_2eps
        J_dvj_prop[i] = (pvj[:A_dim, prop_idx] - pvj[A_dim:, prop_idx]).transpose(0, 1) * inv_2eps

    env.close()
    return {
        "J_dvx": J_dvx,
        "J_dw": J_dw,
        "J_dwz": J_dwz,
        "J_dqj_prop": J_dqj_prop,
        "J_dvj_prop": J_dvj_prop,
    }


def _compare_jacobians(J_a: torch.Tensor, J_b: torch.Tensor) -> dict[str, float]:
    """Compare Jacobian tensors of shape ``(N, ...)`` via cosine similarity + magnitude ratio + sign agreement + rel L2."""
    fa = J_a.reshape(J_a.shape[0], -1).float()
    fb = J_b.reshape(J_b.shape[0], -1).float()
    na = fa.norm(dim=-1).clamp(min=1e-8)
    nb = fb.norm(dim=-1).clamp(min=1e-8)
    cos = (fa * fb).sum(dim=-1) / (na * nb)
    mag_ratio = na / nb
    rel_l2 = (fa - fb).norm(dim=-1) / nb
    # Sign consistency on non-trivial entries (|ref| > 5% of row max)
    thr = 0.05 * fb.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    sig_mask = fb.abs() > thr
    sign_match = ((torch.sign(fa) == torch.sign(fb)) & sig_mask).float().sum(dim=-1) / sig_mask.float().sum(dim=-1).clamp(min=1.0)
    return {
        "cos_mean": round(float(cos.mean().item()), 4),
        "cos_min": round(float(cos.min().item()), 4),
        "mag_ratio_mean": round(float(mag_ratio.mean().item()), 4),
        "mag_ratio_min": round(float(mag_ratio.min().item()), 4),
        "mag_ratio_max": round(float(mag_ratio.max().item()), 4),
        "sign_agree_mean": round(float(sign_match.mean().item()), 4),
        "norm_cand_mean": round(float(na.mean().item()), 4),
        "norm_ref_mean": round(float(nb.mean().item()), 4),
        "rel_l2_mean": round(float(rel_l2.mean().item()), 4),
    }


def eval_action_jacobians_suite(
    cand_bundle,
    base_bundle,
    rep,
    val_pool: ExperiencePool,
    *,
    probes: dict[str, torch.Tensor] | None = None,
    fd_jacs: dict[str, torch.Tensor] | None = None,
    base_jacs: dict[str, torch.Tensor] | None = None,
    n_probes: int = 16,
    seed: int = 314,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Compute & compare Action Jacobians: candidate vs 10500 baseline AND vs MuJoCo FD reference."""
    if probes is None:
        probes = select_nominal_probe_states(val_pool, n_probes=n_probes, seed=seed)
    if base_jacs is None:
        base_jacs = compute_wm_action_jacobians(base_bundle, rep, val_pool, probes)
    if fd_jacs is None:
        fd_jacs = compute_mujoco_fd_jacobians(base_bundle.env_cfg, probes, device=val_pool.device)
    cand_jacs = compute_wm_action_jacobians(cand_bundle, rep, val_pool, probes)

    report: dict[str, Any] = {
        "n_nominal_probes": int(probes["b"].shape[0]),
        "propulsion_joints": list(PROPULSION_JOINT_NAMES),
        "cand_vs_10500_base": {},
        "cand_vs_mujoco_fd": {},
        "base_10500_vs_mujoco_fd": {},
    }
    for k in ("J_dvx", "J_dw", "J_dwz", "J_dqj_prop", "J_dvj_prop"):
        report["cand_vs_10500_base"][k] = _compare_jacobians(cand_jacs[k], base_jacs[k])
        report["cand_vs_mujoco_fd"][k] = _compare_jacobians(cand_jacs[k], fd_jacs[k])
        report["base_10500_vs_mujoco_fd"][k] = _compare_jacobians(base_jacs[k], fd_jacs[k])
    return report, probes, base_jacs, fd_jacs


def eval_bptt_gradient_magnitudes(
    bundle,
    ref_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    new_pool: ExperiencePool,
    bptt_cfg: ContinualBPTTCfg,
    *,
    diag_batch: int = 128,
) -> dict[str, Any]:
    """Measure Actor parameter gradient L2 norms for task, AMP, critic bootstrap, and anchor terms.

    Pure diagnostic: NEVER mutates Actor/Critic/WM weights!
    """
    device = hist_pool.device
    cfg_d = payload["config"]
    eff_ctx = bundle.history_encoder.output_dim + bundle.fast_encoder.output_dim
    critic = build_q1_critic(
        rep_state_dim=rep.rep_state_dim,
        cmd_dim=3,
        phase_dim=0,
        context_dim=eff_ctx,
        hidden_dims=tuple(cfg_d["critic_hidden_dims"]),
    ).to(device)
    critic.load_state_dict(payload["critic"])
    critic.eval()
    critic.requires_grad_(False)

    wm_env = TaskWorldModelEnv(
        dynamics=bundle.dynamics,
        representation=rep,
        fk=tmp_env.fk,
        default_joint_pos=tmp_env.default_joint_pos,
        soft_joint_pos_limits=tmp_env.soft_joint_pos_limits,
        posture_weights=tmp_env.posture_weights,
        reward_cfg=bundle.env_cfg.reward,
        history_length=bundle.history_length,
        amp_module=bundle.amp_module,
        use_phase_clock_obs=False,
        actor_uses_context=True,
        latent_dynamics=bundle.latent_dynamics,
        use_torch_compile=False,
    )

    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    for mod in (bundle.dynamics, bundle.latent_dynamics, slow_enc, fast_enc, rep):
        mod.eval()
        mod.requires_grad_(False)
    if bundle.amp_module is not None:
        bundle.amp_module.discriminator.eval()
        bundle.amp_module.discriminator.requires_grad_(False)

    actor_params = list(actor.parameters())
    for p in actor_params:
        p.requires_grad_(True)

    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)
    H_a = int(bundle.history_length)
    b_new = int(round(diag_batch * bptt_cfg.new_start_fraction))
    b_old = diag_batch - b_new
    gen = torch.Generator(device=device).manual_seed(bptt_cfg.seed + 999)
    use_amp = str(device).startswith("cuda")

    parts = []
    if b_old > 0:
        parts.append(sample_bptt_starts(hist_pool, b_old, L_s, L_f, H_a, bptt_cfg.min_age, True, gen))
    if b_new > 0:
        parts.append(sample_bptt_starts(new_pool, b_new, L_s, L_f, H_a, bptt_cfg.min_age, True, gen))
    st_dict = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}

    with torch.no_grad():
        eh = add_encoder_sensor_noise(st_dict["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        fh = add_encoder_sensor_noise(st_dict["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
        z_s = slow_enc(eh, st_dict["enc_valid_mask"]).float()
        z_f = fast_enc(fh, st_dict["fast_enc_valid_mask"]).float()

    td_start = TensorDict(
        {
            "state": st_dict["state"],
            "prev_action": st_dict["prev_action"],
            "command": st_dict["command"],
            "sensor_window": st_dict["sensor_window"],
            "pad_mask": st_dict["pad_mask"],
            "z_slow": z_s,
            "z_fast": z_f,
            "sim_ctx": torch.cat([z_s, z_f], dim=-1),
        },
        batch_size=[diag_batch],
        device=device,
    )

    v_max = wm_env.max_step_reward / (1.0 - bptt_cfg.gamma)
    obs = wm_env.reset(td_start)
    ret_task = torch.zeros(diag_batch, device=device)
    ret_amp = torch.zeros(diag_batch, device=device)
    survival = torch.ones(diag_batch, device=device)
    for t in range(bptt_cfg.bptt_horizon):
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            actions = actor(obs).float()
        next_obs, _, term_prob, task_r, amp_r = wm_env.step(actions)
        disc = bptt_cfg.gamma ** t
        ret_task = ret_task + disc * survival * task_r
        ret_amp = ret_amp + disc * survival * amp_r
        survival = survival * (1.0 - term_prob)
        obs = next_obs

    last_val = critic(obs["critic"]).clamp(max=v_max).squeeze(-1)
    ret_boot = (bptt_cfg.gamma ** bptt_cfg.bptt_horizon) * last_val * survival

    loss_task = (-ret_task).mean()
    loss_amp = (-ret_amp).mean()
    loss_boot = (-ret_boot).mean()

    # Anchor loss on matched batch
    anc_new = int(round(diag_batch * bptt_cfg.anchor_new_fraction))
    anc_old = diag_batch - anc_new
    anc_parts = []
    if anc_old > 0:
        anc_parts.append(sample_bptt_starts(hist_pool, anc_old, L_s, L_f, H_a, bptt_cfg.min_age, True, gen))
    if anc_new > 0:
        anc_parts.append(sample_bptt_starts(new_pool, anc_new, L_s, L_f, H_a, bptt_cfg.min_age, True, gen))
    anc = {k: torch.cat([p[k] for p in anc_parts], dim=0) for k in anc_parts[0]}
    with torch.no_grad():
        sw_n = rep.add_proprio_noise(anc["sensor_window"])
        eh_n = add_encoder_sensor_noise(anc["enc_history"], rep, slow_enc.cfg.torque_noise_std, slow_enc.cfg.imu_acc_noise_std)
        fh_n = add_encoder_sensor_noise(anc["fast_enc_history"], rep, fast_enc.cfg.torque_noise_std, fast_enc.cfg.imu_acc_noise_std)
        zs_ref = ref_bundle.history_encoder.eval()(eh_n, anc["enc_valid_mask"]).float()
        zf_ref = ref_bundle.fast_encoder.eval()(fh_n, anc["fast_enc_valid_mask"]).float()
        zs_cur = slow_enc(eh_n, anc["enc_valid_mask"]).float()
        zf_cur = fast_enc(fh_n, anc["fast_enc_valid_mask"]).float()
        a_ref = ref_bundle.actor.eval()(
            TensorDict({"history": sw_n, "command": anc["command"], "context": torch.cat([zs_ref, zf_ref], dim=-1)}, batch_size=[diag_batch], device=device)
        ).float().detach()
    a_cur = actor(
        TensorDict({"history": sw_n, "command": anc["command"], "context": torch.cat([zs_cur, zf_cur], dim=-1)}, batch_size=[diag_batch], device=device)
    ).float()
    loss_anc = bptt_cfg.anchor_weight * F.mse_loss(a_cur, a_ref)

    def _grad_vec(loss: torch.Tensor, retain: bool) -> torch.Tensor:
        if not loss.requires_grad:
            return torch.zeros(sum(p.numel() for p in actor_params), device=device)
        gs = torch.autograd.grad(loss, actor_params, retain_graph=retain, allow_unused=True)
        return torch.cat([
            (g.detach().float().reshape(-1) if g is not None else torch.zeros(p.numel(), device=device))
            for g, p in zip(gs, actor_params, strict=True)
        ])

    g_task = _grad_vec(loss_task, retain=True)
    g_amp = _grad_vec(loss_amp, retain=True)
    g_boot = _grad_vec(loss_boot, retain=False)
    g_anc = _grad_vec(loss_anc, retain=False)
    g_tot = g_task + g_amp + g_boot + g_anc

    def _norm(v: torch.Tensor) -> float:
        return round(float(v.norm().item()), 5)

    def _cos(u: torch.Tensor, v: torch.Tensor) -> float:
        nu, nv = float(u.norm().item()), float(v.norm().item())
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        return round(float(torch.dot(u, v).item() / (nu * nv)), 4)

    all_finite = bool(
        torch.isfinite(g_task).all()
        and torch.isfinite(g_amp).all()
        and torch.isfinite(g_boot).all()
        and torch.isfinite(g_anc).all()
    )

    return {
        "diag_batch": int(diag_batch),
        "all_finite": all_finite,
        "loss_task": round(float(loss_task.detach()), 4),
        "loss_amp": round(float(loss_amp.detach()), 4),
        "loss_critic_bootstrap": round(float(loss_boot.detach()), 4),
        "loss_anchor_weighted": round(float(loss_anc.detach()), 5),
        "survival_end": round(float(survival.detach().mean()), 4),
        "grad_norm_task": _norm(g_task),
        "grad_norm_amp": _norm(g_amp),
        "grad_norm_critic_bootstrap": _norm(g_boot),
        "grad_norm_anchor_weighted": _norm(g_anc),
        "grad_norm_total": _norm(g_tot),
        "cos_task_amp": _cos(g_task, g_amp),
        "cos_task_boot": _cos(g_task, g_boot),
        "cos_rl_anchor": _cos(g_task + g_amp + g_boot, g_anc),
    }


def run_wm_to_bptt_admission_gate(
    *,
    cand_bundle,
    base_bundle,
    rep,
    tmp_env,
    payload: dict[str, Any],
    hist_pool: ExperiencePool,
    sim_val_pool: ExperiencePool,
    new_train_pool: ExperiencePool,
    new_val_pool: ExperiencePool | None,
    bptt_cfg: ContinualBPTTCfg,
    gate_cfg: WMGateCfg = WMGateCfg(),
    real_holdout_pool: ExperiencePool | None = None,
    cached_base_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete P0-4 WM->BPTT admission check and return structured gate decision."""
    # 1. Multi-horizon WM & Fast Latent Dynamics evaluation
    evals: dict[str, Any] = {
        "sim_train_sample": eval_wm_horizons(cand_bundle, rep, hist_pool, max_windows=512, seed=701),
        "sim_val_heldout": eval_wm_horizons(cand_bundle, rep, sim_val_pool, max_windows=512, seed=702),
        "new_train_sample": eval_wm_horizons(cand_bundle, rep, new_train_pool, max_windows=512, seed=703),
    }
    if new_val_pool is not None:
        evals["new_val_heldout"] = eval_wm_horizons(cand_bundle, rep, new_val_pool, max_windows=512, seed=704)
    if real_holdout_pool is not None:
        evals["real_holdout"] = eval_wm_horizons(cand_bundle, rep, real_holdout_pool, max_windows=512, seed=705)

    if cached_base_eval is None:
        base_sim_val = eval_wm_horizons(base_bundle, rep, sim_val_pool, max_windows=512, seed=702)
    else:
        base_sim_val = cached_base_eval["sim_val_heldout"]

    # 2. Causal action-index lag check
    lag_checks: dict[str, Any] = {
        "sim_val_heldout": eval_action_lag_causality(cand_bundle, rep, sim_val_pool, max_windows=512, seed=801),
        "new_train_sample": eval_action_lag_causality(cand_bundle, rep, new_train_pool, max_windows=512, seed=802),
    }
    if real_holdout_pool is not None:
        lag_checks["real_holdout"] = eval_action_lag_causality(cand_bundle, rep, real_holdout_pool, max_windows=512, seed=803)

    # 3. Action Jacobians (vs 10500 base AND vs MuJoCo FD reference)
    jac_report, _, _, _ = eval_action_jacobians_suite(
        cand_bundle,
        base_bundle,
        rep,
        sim_val_pool,
        probes=None if cached_base_eval is None else cached_base_eval.get("probes"),
        base_jacs=None if cached_base_eval is None else cached_base_eval.get("base_jacs"),
        fd_jacs=None if cached_base_eval is None else cached_base_eval.get("fd_jacs"),
        n_probes=16,
        seed=314,
    )

    # 4. BPTT gradient magnitude breakdown
    grad_diag = eval_bptt_gradient_magnitudes(
        cand_bundle, base_bundle, rep, tmp_env, payload, hist_pool, new_train_pool, bptt_cfg
    )

    # 5. Enforce Admission Gate checks
    reasons: list[str] = []
    vs_base = jac_report["cand_vs_10500_base"]

    cos_dvx = vs_base["J_dvx"]["cos_mean"]
    mag_dvx = vs_base["J_dvx"]["mag_ratio_mean"]
    if cos_dvx < gate_cfg.min_cos_j_dvx:
        reasons.append(f"cos(J_dvx)={cos_dvx:.4f} < {gate_cfg.min_cos_j_dvx}")
    if not (gate_cfg.min_mag_ratio <= mag_dvx <= gate_cfg.max_mag_ratio):
        reasons.append(f"mag_ratio(J_dvx)={mag_dvx:.4f} outside [{gate_cfg.min_mag_ratio}, {gate_cfg.max_mag_ratio}]")

    cos_dw = vs_base["J_dw"]["cos_mean"]
    mag_dw = vs_base["J_dw"]["mag_ratio_mean"]
    if cos_dw < gate_cfg.min_cos_j_dw:
        reasons.append(f"cos(J_dw)={cos_dw:.4f} < {gate_cfg.min_cos_j_dw}")
    if not (gate_cfg.min_mag_ratio <= mag_dw <= gate_cfg.max_mag_ratio):
        reasons.append(f"mag_ratio(J_dw)={mag_dw:.4f} outside [{gate_cfg.min_mag_ratio}, {gate_cfg.max_mag_ratio}]")

    cos_prop = vs_base["J_dvj_prop"]["cos_mean"]
    mag_prop = vs_base["J_dvj_prop"]["mag_ratio_mean"]
    if cos_prop < gate_cfg.min_cos_j_prop:
        reasons.append(f"cos(J_dvj_prop)={cos_prop:.4f} < {gate_cfg.min_cos_j_prop}")
    if not (gate_cfg.min_mag_ratio <= mag_prop <= gate_cfg.max_mag_ratio):
        reasons.append(f"mag_ratio(J_dvj_prop)={mag_prop:.4f} outside [{gate_cfg.min_mag_ratio}, {gate_cfg.max_mag_ratio}]")

    cand_h8_vxy = evals["sim_val_heldout"]["h8"]["vxy"]
    base_h8_vxy = base_sim_val["h8"]["vxy"]
    if cand_h8_vxy > max(base_h8_vxy * gate_cfg.max_old_sim_h8_vxy_ratio, gate_cfg.max_old_sim_h8_vxy_abs):
        reasons.append(f"old_sim_val h8 vxy regressed: {cand_h8_vxy:.5f} vs base {base_h8_vxy:.5f}")

    cand_zf8 = evals["sim_val_heldout"]["h8"]["z_fast"]
    base_zf8 = base_sim_val["h8"]["z_fast"]
    if cand_zf8 > base_zf8 * gate_cfg.max_zfast_h8_ratio:
        reasons.append(f"old_sim_val h8 z_fast regressed: {cand_zf8:.5f} vs base {base_zf8:.5f}")

    if gate_cfg.require_sim_lag0_optimal and lag_checks["sim_val_heldout"]["best_lag"] != 0:
        reasons.append(f"sim_val_heldout best_lag={lag_checks['sim_val_heldout']['best_lag']} != 0")

    if gate_cfg.require_finite_bptt_grads and not grad_diag["all_finite"]:
        reasons.append("non-finite BPTT Actor gradients detected")

    return {
        "passed": len(reasons) == 0,
        "fail_reasons": reasons,
        "gate_thresholds": vars(gate_cfg),
        "wm_horizons": evals,
        "base_10500_sim_val": base_sim_val,
        "action_lag_causality": lag_checks,
        "action_jacobians": jac_report,
        "bptt_gradient_magnitudes": grad_diag,
    }
