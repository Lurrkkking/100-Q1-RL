"""Mandatory evaluation metrics for mocap-free state estimators (Section 8 of track spec).

Evaluates strictly against Simulator GT on identical held-out trajectories:
  - vx / vy / vz RMSE, MAE, bias, P95 error
  - Velocity direction error (deg, when GT speed > 0.12 m/s)
  - Contact-switching error (within +-2 control steps of any GT contact transition)
  - Low-friction / severe-slip error (GT stance foot slip > 0.15 m/s)
  - Standing velocity drift (cmd==0 and GT speed < 0.03 m/s)
  - 0.16 s (8 ctrl steps) and 0.48 s (24 ctrl steps) local horizontal & 3D displacement error
  - Root height RMSE & orientation error (roll/pitch deg)
  - Confidence / uncertainty correlation with actual velocity error (Spearman & Pearson)
  - Command-shortcut audit: when robot moves significantly slower than command
    (||v_gt_xy|| < 0.7 * ||cmd_xy|| and ||cmd_xy|| > 0.25), measure whether estimator
    falsely pulls toward cmd_xy (pull ratio & error toward cmd vs GT).
  - Task reward fidelity via exact ``compute_q1_task_reward``:
    velocity-tracking reward error, Pearson/Spearman correlation, episode-level ranking
    consistency (Kendall tau & Spearman), and total reward / slip reward bias.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.stats import kendalltau, pearsonr, spearmanr

from q1_supermimic.env.task_reward import Q1TaskRewardCfg, compute_q1_task_reward
from supermimic.utils.gencoord_helpers import compute_gencoord_state

from .adapter import EstimatedStateBundle
from .e1_ekf import quat_wxyz_to_R


def _safe_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan"), float("nan")
    return float(pearsonr(x, y)[0]), float(spearmanr(x, y)[0])


def _valid_step_mask(reset_ctrl: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
    """Exclude step 0 after reset (transient) and steps after termination."""
    B, T = reset_ctrl.shape
    m = ~reset_ctrl
    m[:, 0] = False
    if terminated is not None:
        m = m & (~terminated)
    return m


def contact_switch_mask(gt_contact_ctrl: torch.Tensor, half_win: int = 2) -> torch.Tensor:
    """(B, T, 2) bool -> (B, T) bool within +-half_win steps of any foot contact transition."""
    B, T, _ = gt_contact_ctrl.shape
    chg = torch.zeros(B, T, dtype=torch.bool)
    chg[:, 1:] = (gt_contact_ctrl[:, 1:] != gt_contact_ctrl[:, :-1]).any(-1)
    out = chg.clone()
    for d in range(1, half_win + 1):
        out[:, d:] |= chg[:, :-d]
        out[:, :-d] |= chg[:, d:]
    return out


def local_displacement_error(
    p_est: torch.Tensor,
    R_est: torch.Tensor,
    p_gt: torch.Tensor,
    R_gt: torch.Tensor,
    reset_ctrl: torch.Tensor,
    horizon_steps: int,
) -> dict[str, float]:
    """Local displacement error over ``horizon_steps`` expressed in the start-step body frame
    (eliminating arbitrary episode-local global xy/yaw offsets)."""
    B, T = p_est.shape[:2]
    ep = reset_ctrl.long().cumsum(dim=1)
    same_ep = (ep[:, horizon_steps:] == ep[:, :-horizon_steps])
    dp_est_w = p_est[:, horizon_steps:] - p_est[:, :-horizon_steps]
    dp_gt_w = p_gt[:, horizon_steps:] - p_gt[:, :-horizon_steps]
    # Express each displacement in its own start body frame (yaw-invariant local odometry check)
    dp_est_b = (R_est[:, :-horizon_steps].transpose(-1, -2) @ dp_est_w.unsqueeze(-1)).squeeze(-1)
    dp_gt_b = (R_gt[:, :-horizon_steps].transpose(-1, -2) @ dp_gt_w.unsqueeze(-1)).squeeze(-1)
    err = (dp_est_b - dp_gt_b)[same_ep]
    if err.numel() == 0:
        return {"xy_rmse_m": float("nan"), "xyz_rmse_m": float("nan"), "xy_p95_m": float("nan")}
    xy_norm = err[:, :2].norm(dim=-1)
    xyz_norm = err.norm(dim=-1)
    return {
        "xy_rmse_m": float(xy_norm.pow(2).mean().sqrt()),
        "xyz_rmse_m": float(xyz_norm.pow(2).mean().sqrt()),
        "xy_p95_m": float(torch.quantile(xy_norm, 0.95)),
    }


def compute_estimation_metrics(
    bundle: EstimatedStateBundle,
    gt_ctrl: dict[str, torch.Tensor],
    cmd_ctrl: torch.Tensor,
    reset_ctrl: torch.Tensor,
) -> dict[str, Any]:
    """Compute all kinematic/pose/uncertainty/command-shortcut metrics on control-rate arrays."""
    mask = _valid_step_mask(reset_ctrl, gt_ctrl.get("terminated"))
    v_est = bundle.v_b.to(torch.float64)
    v_gt = gt_ctrl["v_b"].to(torch.float64)
    err = v_est - v_gt                                  # (B, T, 3)
    em = err[mask]                                      # (N, 3)
    norm_xy = em[:, :2].norm(dim=-1)
    norm_3d = em.norm(dim=-1)

    res: dict[str, Any] = {
        "n_frames": int(mask.sum()),
        "vx_rmse": float(em[:, 0].pow(2).mean().sqrt()),
        "vy_rmse": float(em[:, 1].pow(2).mean().sqrt()),
        "vz_rmse": float(em[:, 2].pow(2).mean().sqrt()),
        "vxy_rmse": float(norm_xy.pow(2).mean().sqrt()),
        "v3d_rmse": float(norm_3d.pow(2).mean().sqrt()),
        "vx_mae": float(em[:, 0].abs().mean()),
        "vy_mae": float(em[:, 1].abs().mean()),
        "vz_mae": float(em[:, 2].abs().mean()),
        "vx_bias": float(em[:, 0].mean()),
        "vy_bias": float(em[:, 1].mean()),
        "vz_bias": float(em[:, 2].mean()),
        "vx_p95": float(torch.quantile(em[:, 0].abs(), 0.95)),
        "vy_p95": float(torch.quantile(em[:, 1].abs(), 0.95)),
        "vz_p95": float(torch.quantile(em[:, 2].abs(), 0.95)),
        "vxy_p95": float(torch.quantile(norm_xy, 0.95)),
    }

    # Velocity direction error (deg) when moving > 0.12 m/s
    gt_spd = v_gt[..., :2].norm(dim=-1)
    est_spd = v_est[..., :2].norm(dim=-1)
    mov = mask & (gt_spd > 0.12)
    if mov.sum() > 0:
        dot = (v_est[mov, :2] * v_gt[mov, :2]).sum(-1)
        denom = (est_spd[mov] * gt_spd[mov]).clamp(min=1e-6)
        cos = (dot / denom).clamp(-1.0, 1.0)
        ang_deg = torch.rad2deg(torch.acos(cos))
        res["vel_dir_mae_deg"] = float(ang_deg.mean())
        res["vel_dir_p95_deg"] = float(torch.quantile(ang_deg, 0.95))
    else:
        res["vel_dir_mae_deg"] = float("nan")
        res["vel_dir_p95_deg"] = float("nan")

    # Contact-switching error
    sw = mask & contact_switch_mask(gt_ctrl["foot_contact"], half_win=2)
    res["contact_switch_n"] = int(sw.sum())
    if sw.sum() > 0:
        esw = err[sw]
        res["contact_switch_vxy_rmse"] = float(esw[:, :2].norm(dim=-1).pow(2).mean().sqrt())
        res["contact_switch_vz_rmse"] = float(esw[:, 2].pow(2).mean().sqrt())
    else:
        res["contact_switch_vxy_rmse"] = float("nan")
        res["contact_switch_vz_rmse"] = float("nan")

    # Severe slip error (any stance foot slipping > 0.15 m/s)
    max_slip = gt_ctrl["foot_slip"].amax(-1)
    sl_mask = mask & (max_slip > 0.15)
    res["severe_slip_n"] = int(sl_mask.sum())
    if sl_mask.sum() > 0:
        esl = err[sl_mask]
        res["severe_slip_vxy_rmse"] = float(esl[:, :2].norm(dim=-1).pow(2).mean().sqrt())
        res["severe_slip_vx_bias"] = float(esl[:, 0].mean())
    else:
        res["severe_slip_vxy_rmse"] = float("nan")
        res["severe_slip_vx_bias"] = float("nan")

    # Standing velocity drift (cmd == 0 and gt speed < 0.03 m/s)
    cmd_spd = cmd_ctrl[..., :2].norm(dim=-1) + 0.5 * cmd_ctrl[..., 2].abs()
    st_mask = mask & (cmd_spd < 0.02) & (gt_spd < 0.03)
    res["standing_n"] = int(st_mask.sum())
    if st_mask.sum() > 0:
        est_st = v_est[st_mask, :2].norm(dim=-1)
        res["standing_vel_drift_rmse"] = float(est_st.pow(2).mean().sqrt())
        res["standing_vel_drift_p95"] = float(torch.quantile(est_st, 0.95))
    else:
        res["standing_vel_drift_rmse"] = float("nan")
        res["standing_vel_drift_p95"] = float("nan")

    # Local displacement error over 0.16 s (8 steps) and 0.48 s (24 steps)
    p_est = bundle.full_state_57[..., :3].to(torch.float64)
    q_est = bundle.full_state_57[..., 3:7].to(torch.float64)
    R_est = quat_wxyz_to_R(q_est)
    p_gt = gt_ctrl["root_pos"].to(torch.float64)
    R_gt = gt_ctrl["R"].to(torch.float64)
    res["disp_0p16s"] = local_displacement_error(p_est, R_est, p_gt, R_gt, reset_ctrl, 8)
    res["disp_0p48s"] = local_displacement_error(p_est, R_est, p_gt, R_gt, reset_ctrl, 24)

    # Root height & roll/pitch orientation error
    hz_err = (p_est[..., 2] - p_gt[..., 2])[mask]
    res["height_rmse_m"] = float(hz_err.pow(2).mean().sqrt())
    res["height_bias_m"] = float(hz_err.mean())
    res["height_p95_m"] = float(torch.quantile(hz_err.abs(), 0.95))

    down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
    g_est = (R_est.transpose(-1, -2) @ down).squeeze(-1)
    g_gt = (R_gt.transpose(-1, -2) @ down).squeeze(-1)
    cos_g = (g_est[mask] * g_gt[mask]).sum(-1).clamp(-1.0, 1.0)
    ori_deg = torch.rad2deg(torch.acos(cos_g))
    res["ori_rp_rmse_deg"] = float(ori_deg.pow(2).mean().sqrt())
    res["ori_rp_p95_deg"] = float(torch.quantile(ori_deg, 0.95))

    # Confidence / uncertainty vs actual error correlation
    pred_std_xy = bundle.v_b_std[..., :2].norm(dim=-1)[mask].numpy()
    conf_m = bundle.confidence[mask].numpy()
    err_xy_np = norm_xy.numpy()
    p_std, s_std = _safe_corr(pred_std_xy, err_xy_np)
    p_cnf, s_cnf = _safe_corr(conf_m, err_xy_np)
    res["std_err_pearson"] = p_std
    res["std_err_spearman"] = s_std
    res["conf_err_pearson"] = p_cnf     # should be negative (higher conf -> lower error)
    res["conf_err_spearman"] = s_cnf
    # Calibration check: fraction of frames where |e_xy| <= 2 * pred_std_xy
    res["within_2sigma_frac"] = float(np.mean(err_xy_np <= 2.0 * np.maximum(pred_std_xy, 1e-9)))
    if sl_mask.sum() > 0:
        sl_std = bundle.v_b_std[..., :2].norm(dim=-1)[sl_mask].numpy()
        sl_err = err[sl_mask, :2].norm(dim=-1).numpy()
        res["slip_within_2sigma_frac"] = float(np.mean(sl_err <= 2.0 * np.maximum(sl_std, 1e-9)))
        res["slip_mean_pred_std"] = float(np.mean(sl_std))
        res["slip_mean_actual_err"] = float(np.mean(sl_err))
    else:
        res["slip_within_2sigma_frac"] = float("nan")

    # Command-shortcut audit: robot underperforming command (||v_gt_xy|| < 0.7 * ||cmd_xy||, ||cmd_xy|| > 0.25)
    cmd_xy = cmd_ctrl[..., :2].to(torch.float64)
    cmd_xy_norm = cmd_xy.norm(dim=-1)
    under = mask & (cmd_xy_norm > 0.25) & (gt_spd < 0.70 * cmd_xy_norm)
    res["cmd_underperform_n"] = int(under.sum())
    if under.sum() > 20:
        d_cmd = cmd_xy[under] - v_gt[under, :2]         # vector from GT to command
        d_est = v_est[under, :2] - v_gt[under, :2]      # estimation error vector
        # Projection of estimation error onto (cmd - v_gt): 0 = unbiased, 1 = predicts command!
        d_cmd_sq = (d_cmd ** 2).sum(-1).clamp(min=1e-6)
        pull = (d_est * d_cmd).sum(-1) / d_cmd_sq
        res["cmd_shortcut_pull_mean"] = float(pull.mean())
        res["cmd_shortcut_pull_median"] = float(pull.median())
        res["cmd_underperform_vxy_rmse"] = float(d_est.norm(dim=-1).pow(2).mean().sqrt())
        res["cmd_underperform_closer_to_cmd_frac"] = float(
            ((v_est[under, :2] - cmd_xy[under]).norm(dim=-1) < d_est.norm(dim=-1)).float().mean()
        )
    else:
        res["cmd_shortcut_pull_mean"] = float("nan")
        res["cmd_shortcut_pull_median"] = float("nan")
        res["cmd_underperform_vxy_rmse"] = float("nan")
        res["cmd_underperform_closer_to_cmd_frac"] = float("nan")

    return res


@torch.no_grad()
def compute_reward_fidelity(
    full_state_est_57: torch.Tensor,
    full_state_gt_57: torch.Tensor,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    cmd: torch.Tensor,
    reset_ctrl: torch.Tensor,
    terminated: torch.Tensor,
    fk,
    default_joint_pos: torch.Tensor,
    soft_joint_pos_limits: torch.Tensor,
    posture_weights: torch.Tensor,
    reward_cfg: Q1TaskRewardCfg,
    dt: float = 0.02,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Evaluate exact ``compute_q1_task_reward`` on GT 57D vs Estimated 57D states."""
    B, T = full_state_gt_57.shape[:2]
    mask = _valid_step_mask(reset_ctrl, terminated)

    def _eval(fs: torch.Tensor):
        fs_d = fs.reshape(B * T, 57).to(device=device, dtype=torch.float32)
        aux = fs_d[:, :7]
        rep = compute_gencoord_state(fs_d)
        act = action.reshape(B * T, 22).to(device=device, dtype=torch.float32)
        pact = prev_action.reshape(B * T, 22).to(device=device, dtype=torch.float32)
        c = cmd.reshape(B * T, 3).to(device=device, dtype=torch.float32)
        rew, terms = compute_q1_task_reward(
            aux_state=aux, rep_state=rep, action=act, last_action=pact, cmd=c,
            fk=fk, default_joint_pos=default_joint_pos, soft_joint_pos_limits=soft_joint_pos_limits,
            posture_weights=posture_weights, cfg=reward_cfg, dt=dt,
        )
        return rew.view(B, T).cpu(), {k: v.view(B, T).cpu() for k, v in terms.items()}

    r_gt, t_gt = _eval(full_state_gt_57)
    r_est, t_est = _eval(full_state_est_57)

    out: dict[str, Any] = {}
    for key, g, e in [
        ("track_lin_vel", t_gt["track_lin_vel"], t_est["track_lin_vel"]),
        ("total_reward", r_gt, r_est),
        ("feet_slip_soft", t_gt["feet_slip_soft"], t_est["feet_slip_soft"]),
        ("base_height", t_gt["base_height"], t_est["base_height"]),
        ("double_flight", t_gt["double_flight"], t_est["double_flight"]),
    ]:
        gm = g[mask].numpy()
        em = e[mask].numpy()
        diff = em - gm
        pr, sr = _safe_corr(gm, em)
        # Episode-level mean reward ranking across trajectories (motion quality ordering!)
        ep_g, ep_e = [], []
        for b in range(B):
            mb = mask[b]
            if mb.sum() >= 20:
                ep_g.append(float(g[b, mb].mean()))
                ep_e.append(float(e[b, mb].mean()))
        if len(ep_g) >= 5:
            ep_sr = float(spearmanr(ep_g, ep_e)[0])
            ep_kt = float(kendalltau(ep_g, ep_e)[0])
        else:
            ep_sr, ep_kt = float("nan"), float("nan")
        out[key] = {
            "mae": float(np.mean(np.abs(diff))),
            "rmse": float(np.sqrt(np.mean(diff ** 2))),
            "bias": float(np.mean(diff)),
            "gt_mean": float(np.mean(gm)),
            "est_mean": float(np.mean(em)),
            "step_pearson": pr,
            "step_spearman": sr,
            "traj_spearman": ep_sr,
            "traj_kendall_tau": ep_kt,
        }
    return out
