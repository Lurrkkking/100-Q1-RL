"""Comprehensive Gait Quality & Left/Right Symmetry Evaluator for Q1 Fleet Policies (Section 3.3).

Measures:
  1. Signed foot lateral spacing distribution (mean, p05, p10, p50, p90, min) & frac < d0 / < 0.12 m.
  2. Left/right step length, stance duration, swing duration, peak foot swing height & L/R asymmetry %.
  3. Left/right arm swing amplitude (shoulder pitch + elbow ROM) & leg joint ROM (L/R asymmetry %).
  4. Lateral velocity tracking symmetry (+vy vs -vy RMSE & speed ratio).
  5. Forward and backward yaw drift (deg/s and rad/m).
  6. Positive vs negative turning (+wz vs -wz) tracking RMSE & symmetry.
  7. Cross-axis velocity crosstalk (uncommanded |vy|, |wz| on pure vx; |vx|, |wz| on pure vy).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import Q1_FOOT_SOLE_Z_OFFSET
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, compute_q1_fk_bodies
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
from supermimic.utils.gencoord_helpers import compute_gencoord_state

GAIT_SYMMETRY_REGIMES: dict[str, tuple[float, float, float]] = {
    "stand": (0.0, 0.0, 0.0),
    "fwd_05": (0.5, 0.0, 0.0),
    "fwd_08": (0.8, 0.0, 0.0),
    "bwd_04": (-0.4, 0.0, 0.0),
    "lat_pos": (0.0, 0.35, 0.0),
    "lat_neg": (0.0, -0.35, 0.0),
    "turn_pos": (0.0, 0.0, 0.6),
    "turn_neg": (0.0, 0.0, -0.6),
}


def _asym_pct(left_v: float, right_v: float) -> float:
    denom = 0.5 * (abs(left_v) + abs(right_v))
    if denom < 1e-6:
        return 0.0
    return float(100.0 * abs(left_v - right_v) / denom)


def _extract_contact_episodes(contact_1d: np.ndarray, dt: float) -> tuple[list[float], list[float]]:
    """Return (stance_durations_s, swing_durations_s) from interior complete contact/swing bouts."""
    c = contact_1d.astype(bool)
    if len(c) < 10:
        return [], []
    changes = np.flatnonzero(c[1:] != c[:-1]) + 1
    bounds = np.concatenate([[0], changes, [len(c)]])
    # Drop first and last truncated bouts
    stance_durs, swing_durs = [], []
    for i in range(1, len(bounds) - 2):
        dur = (bounds[i + 1] - bounds[i]) * dt
        if dur < 0.06 or dur > 2.0:
            continue
        if c[bounds[i]]:
            stance_durs.append(float(dur))
        else:
            swing_durs.append(float(dur))
    return stance_durs, swing_durs


def _extract_swing_peaks_and_steps(
    sole_z: np.ndarray,
    foot_pos_w: np.ndarray,
    contact_1d: np.ndarray,
) -> tuple[list[float], list[float]]:
    """Return (peak_swing_heights_m, step_lengths_m) per complete swing bout."""
    c = contact_1d.astype(bool)
    changes = np.flatnonzero(c[1:] != c[:-1]) + 1
    bounds = np.concatenate([[0], changes, [len(c)]])
    peaks, steps = [], []
    for i in range(1, len(bounds) - 2):
        if not c[bounds[i]]:
            s0, s1 = int(bounds[i]), int(bounds[i + 1])
            if s1 - s0 < 3:
                continue
            peaks.append(float(np.max(sole_z[s0:s1])))
            dp = foot_pos_w[min(s1, len(sole_z) - 1), :2] - foot_pos_w[max(s0 - 1, 0), :2]
            steps.append(float(np.linalg.norm(dp)))
    return peaks, steps


@torch.no_grad()
def evaluate_gait_and_symmetry(
    ckpt_path: Path | str | Any,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    eval_steps: int = 300,
    settle_steps: int = 50,
    d0: float = Q1_ZERO_JOINT_FOOT_WIDTH_M,
    dr_preset: str | None = None,
) -> dict[str, Any]:
    bundle = ckpt_path if hasattr(ckpt_path, "actor") else load_checkpoint_bundle(Path(ckpt_path), device=device)
    ckpt_label = "<in-memory-bundle>" if hasattr(ckpt_path, "actor") else str(ckpt_path)
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval() if bundle.history_encoder is not None else None
    fast_enc = bundle.fast_encoder.eval() if bundle.fast_encoder is not None else None
    env_cfg = bundle.env_cfg

    regime_names = list(GAIT_SYMMETRY_REGIMES.keys())
    n_reg = len(regime_names)
    num_envs = n_reg * envs_per_regime

    cfg = Q1VelocityEnvCfg(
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
        dr=Q1DRCfg(enabled=False, eval_preset=dr_preset),
    )
    env = Q1VelocityEnv(cfg, device=device)
    cmds = torch.zeros((num_envs, 3), device=device)
    for r_i, r_name in enumerate(regime_names):
        lo, hi = r_i * envs_per_regime, (r_i + 1) * envs_per_regime
        cmds[lo:hi] = torch.tensor(GAIT_SYMMETRY_REGIMES[r_name], device=device)
    env.set_fixed_commands(cmds)
    obs = env.reset()

    hist_len = int(bundle.history_length)
    hist = obs["actor"].unsqueeze(1).repeat(1, hist_len, 1)
    enc_len = int(slow_enc.history_length) if slow_enc is not None else 64
    fast_len = int(fast_enc.history_length) if fast_enc is not None else 16
    ctx_int = max(1, int(slow_enc.cfg.context_update_interval_steps)) if slow_enc is not None else 24

    def _oe(o: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([o["actor"], o["motor_torque"], o["imu_accel"]], dim=-1)

    enc_hist = _oe(obs).unsqueeze(1).repeat(1, enc_len, 1)
    enc_mask = torch.zeros((num_envs, enc_len), dtype=torch.bool, device=device)
    enc_mask[:, -1] = True
    z_slow = torch.zeros((num_envs, slow_enc.output_dim), device=device) if slow_enc is not None else None
    smoother = (
        CausalContextSmoother(
            num_envs,
            slow_enc.output_dim,
            enabled=slow_enc.cfg.context_smoothing_enabled,
            beta=slow_enc.cfg.context_smoothing_beta,
            num_anchors=slow_enc.cfg.context_smoothing_num_anchors,
            device=device,
        )
        if slow_enc is not None
        else None
    )
    ctx_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
    ctx_need = torch.ones(num_envs, dtype=torch.bool, device=device)

    T = eval_steps
    dt = float(env.step_dt)
    v_b_log = np.zeros((num_envs, T, 3), dtype=np.float32)
    w_b_log = np.zeros((num_envs, T, 3), dtype=np.float32)
    q_log = np.zeros((num_envs, T, 22), dtype=np.float32)
    lat_sep_log = np.zeros((num_envs, T), dtype=np.float32)
    sole_z_log = np.zeros((num_envs, T, 2), dtype=np.float32)
    feet_pos_w_log = np.zeros((num_envs, T, 2, 3), dtype=np.float32)
    alive_log = np.ones((num_envs, T), dtype=bool)
    fallen_ever = torch.zeros(num_envs, dtype=torch.bool, device=device)

    for t in range(T):
        actor_fields: dict[str, torch.Tensor] = {"history": hist, "command": obs["command"]}
        if slow_enc is not None and z_slow is not None:
            ref_m = ctx_need | (ctx_steps >= ctx_int)
            if ref_m.any():
                idx = torch.nonzero(ref_m, as_tuple=False).squeeze(-1)
                z_raw = slow_enc(enc_hist[idx], enc_mask[idx]).float()
                z_slow[idx] = smoother.push_and_compute(idx, z_raw) if smoother is not None else z_raw
                ctx_steps[idx] = 0
                ctx_need[idx] = False
            if fast_enc is not None:
                z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
                ctx = torch.cat([z_slow, z_fast], dim=-1)
            else:
                ctx = z_slow
            if getattr(actor, "context_dim", 0) > 0:
                actor_fields["context"] = ctx
        actions = actor(TensorDict(actor_fields, batch_size=[num_envs], device=device)).float()
        next_obs, _, term, trunc, extras = env.step(actions)
        fallen_ever |= term
        alive_log[:, t] = (~fallen_ever).cpu().numpy()

        post_fs = extras["post_step_full_state"]
        post_aux = post_fs[:, :7]
        post_rep = compute_gencoord_state(post_fs)
        body_pos_w, _, _, _ = compute_q1_fk_bodies(post_aux, post_rep, env.fk)
        feet_w = body_pos_w[:, :2, :]
        hq = yaw_quat(post_aux[:, 3:7]).unsqueeze(1).expand(num_envs, 2, 4)
        feet_rel_h = quat_apply_inverse(hq, feet_w - post_aux[:, :3].unsqueeze(1))
        lat_sep = feet_rel_h[:, 0, 1] - feet_rel_h[:, 1, 1]
        sole_z = feet_w[:, :, 2] - Q1_FOOT_SOLE_Z_OFFSET

        v_b_log[:, t] = post_rep[:, 4:7].cpu().numpy()
        w_b_log[:, t] = post_rep[:, 7:10].cpu().numpy()
        q_log[:, t] = post_fs[:, 7:29].cpu().numpy()
        lat_sep_log[:, t] = lat_sep.cpu().numpy()
        sole_z_log[:, t] = sole_z.cpu().numpy()
        feet_pos_w_log[:, t] = feet_w.cpu().numpy()

        done = (term | trunc).bool()
        na = next_obs["actor"]
        hist = torch.where(done.view(-1, 1, 1), na.unsqueeze(1), torch.cat([hist[:, 1:], na.unsqueeze(1)], dim=1))
        fn = _oe(next_obs)
        enc_hist = torch.where(done.view(-1, 1, 1), fn.unsqueeze(1), torch.cat([enc_hist[:, 1:], fn.unsqueeze(1)], dim=1))
        rm = torch.zeros_like(enc_mask)
        rm[:, -1] = True
        enc_mask = torch.where(done.unsqueeze(-1), rm, torch.cat([enc_mask[:, 1:], torch.ones((num_envs, 1), dtype=torch.bool, device=device)], dim=1))
        ctx_steps = torch.where(done, torch.zeros_like(ctx_steps), ctx_steps + 1)
        ctx_need = ctx_need | done
        if smoother is not None:
            smoother.reset(done)
        obs = next_obs

    env.close()

    per_regime: dict[str, Any] = {}
    all_lat_sep: list[np.ndarray] = []
    for r_i, r_name in enumerate(regime_names):
        lo, hi = r_i * envs_per_regime, (r_i + 1) * envs_per_regime
        cmd_v = GAIT_SYMMETRY_REGIMES[r_name]
        sl_t = slice(settle_steps, T)
        al = alive_log[lo:hi, sl_t]
        fall_rate = float(fallen_ever[lo:hi].float().mean().item())
        if not al.any():
            per_regime[r_name] = {"fall_rate": fall_rate, "valid_steps": 0}
            continue

        vb = v_b_log[lo:hi, sl_t][al]
        wb = w_b_log[lo:hi, sl_t][al]
        ls = lat_sep_log[lo:hi, sl_t][al]
        all_lat_sep.append(ls)

        vx_rmse = float(np.sqrt(np.mean((vb[:, 0] - cmd_v[0]) ** 2)))
        vy_rmse = float(np.sqrt(np.mean((vb[:, 1] - cmd_v[1]) ** 2)))
        wz_rmse = float(np.sqrt(np.mean((wb[:, 2] - cmd_v[2]) ** 2)))

        # Per-env gait cycle metrics (stance/swing duration, step length, swing clearance, L/R ROM)
        l_stance, r_stance, l_swing, r_swing = [], [], [], []
        l_peak, r_peak, l_step, r_step = [], [], [], []
        l_arm_rom, r_arm_rom, l_leg_rom, r_leg_rom = [], [], [], []
        for e in range(lo, hi):
            if fallen_ever[e]:
                continue
            sz = sole_z_log[e, sl_t]
            fw = feet_pos_w_log[e, sl_t]
            qe = q_log[e, sl_t]
            lc = sz[:, 0] < 0.015
            rc = sz[:, 1] < 0.015
            st_l, sw_l = _extract_contact_episodes(lc, dt)
            st_r, sw_r = _extract_contact_episodes(rc, dt)
            pk_l, sp_l = _extract_swing_peaks_and_steps(sz[:, 0], fw[:, 0], lc)
            pk_r, sp_r = _extract_swing_peaks_and_steps(sz[:, 1], fw[:, 1], rc)
            l_stance.extend(st_l); r_stance.extend(st_r)
            l_swing.extend(sw_l); r_swing.extend(sw_r)
            l_peak.extend(pk_l); r_peak.extend(pk_r)
            l_step.extend(sp_l); r_step.extend(sp_r)
            # Arm ROM: shoulder_pitch (14/18) + elbow (17/21)
            l_arm_rom.append(float(np.ptp(qe[:, 14]) + np.ptp(qe[:, 17])))
            r_arm_rom.append(float(np.ptp(qe[:, 18]) + np.ptp(qe[:, 21])))
            # Leg ROM: hip_pitch (0/6) + knee (3/9)
            l_leg_rom.append(float(np.ptp(qe[:, 0]) + np.ptp(qe[:, 3])))
            r_leg_rom.append(float(np.ptp(qe[:, 6]) + np.ptp(qe[:, 9])))

        def _m(arr: list[float]) -> float:
            return float(np.mean(arr)) if arr else 0.0

        yaw_drift_deg_s = float(np.degrees(np.mean(wb[:, 2]))) if abs(cmd_v[2]) < 1e-6 else 0.0
        mean_spd = float(np.mean(np.abs(vb[:, 0])))
        yaw_drift_rad_m = float(abs(np.mean(wb[:, 2])) / max(mean_spd, 0.05)) if (abs(cmd_v[0]) > 0.1 and abs(cmd_v[2]) < 1e-6) else 0.0

        per_regime[r_name] = {
            "fall_rate": round(fall_rate, 4),
            "vx_mean": round(float(np.mean(vb[:, 0])), 4),
            "vy_mean": round(float(np.mean(vb[:, 1])), 4),
            "wz_mean": round(float(np.mean(wb[:, 2])), 4),
            "vx_rmse": round(vx_rmse, 4),
            "vy_rmse": round(vy_rmse, 4),
            "wz_rmse": round(wz_rmse, 4),
            "yaw_drift_deg_s": round(yaw_drift_deg_s, 3),
            "yaw_drift_rad_m": round(yaw_drift_rad_m, 4),
            "crosstalk_vy_abs": round(float(np.mean(np.abs(vb[:, 1]))), 4) if abs(cmd_v[1]) < 1e-6 else 0.0,
            "crosstalk_vx_abs": round(float(np.mean(np.abs(vb[:, 0]))), 4) if abs(cmd_v[0]) < 1e-6 else 0.0,
            "crosstalk_wz_abs": round(float(np.mean(np.abs(wb[:, 2]))), 4) if abs(cmd_v[2]) < 1e-6 else 0.0,
            "foot_width_mean_m": round(float(np.mean(ls)), 4),
            "foot_width_p05_m": round(float(np.percentile(ls, 5)), 4),
            "foot_width_p50_m": round(float(np.percentile(ls, 50)), 4),
            "foot_width_min_m": round(float(np.min(ls)), 4),
            "foot_width_below_d0_pct": round(float(100.0 * np.mean(ls < d0)), 2),
            "foot_width_below_12cm_pct": round(float(100.0 * np.mean(ls < 0.12)), 2),
            "step_len_L_m": round(_m(l_step), 4),
            "step_len_R_m": round(_m(r_step), 4),
            "step_len_asym_pct": round(_asym_pct(_m(l_step), _m(r_step)), 2),
            "stance_L_s": round(_m(l_stance), 4),
            "stance_R_s": round(_m(r_stance), 4),
            "stance_asym_pct": round(_asym_pct(_m(l_stance), _m(r_stance)), 2),
            "swing_L_s": round(_m(l_swing), 4),
            "swing_R_s": round(_m(r_swing), 4),
            "swing_asym_pct": round(_asym_pct(_m(l_swing), _m(r_swing)), 2),
            "swing_peak_L_m": round(_m(l_peak), 4),
            "swing_peak_R_m": round(_m(r_peak), 4),
            "swing_peak_asym_pct": round(_asym_pct(_m(l_peak), _m(r_peak)), 2),
            "arm_rom_L_rad": round(_m(l_arm_rom), 4),
            "arm_rom_R_rad": round(_m(r_arm_rom), 4),
            "arm_rom_asym_pct": round(_asym_pct(_m(l_arm_rom), _m(r_arm_rom)), 2),
            "leg_rom_L_rad": round(_m(l_leg_rom), 4),
            "leg_rom_R_rad": round(_m(r_leg_rom), 4),
            "leg_rom_asym_pct": round(_asym_pct(_m(l_leg_rom), _m(r_leg_rom)), 2),
        }

    cat_ls = np.concatenate(all_lat_sep) if all_lat_sep else np.array([0.0])
    lp = per_regime.get("lat_pos", {})
    ln = per_regime.get("lat_neg", {})
    tp = per_regime.get("turn_pos", {})
    tn = per_regime.get("turn_neg", {})
    f5 = per_regime.get("fwd_05", {})
    f8 = per_regime.get("fwd_08", {})
    b4 = per_regime.get("bwd_04", {})

    summary = {
        "d0_m": round(float(d0), 6),
        "overall_fall_rate": round(float(fallen_ever.float().mean().item()), 4),
        "foot_width_mean_m": round(float(np.mean(cat_ls)), 4),
        "foot_width_p05_m": round(float(np.percentile(cat_ls, 5)), 4),
        "foot_width_p10_m": round(float(np.percentile(cat_ls, 10)), 4),
        "foot_width_p50_m": round(float(np.percentile(cat_ls, 50)), 4),
        "foot_width_p90_m": round(float(np.percentile(cat_ls, 90)), 4),
        "foot_width_below_d0_pct": round(float(100.0 * np.mean(cat_ls < d0)), 2),
        "foot_width_below_12cm_pct": round(float(100.0 * np.mean(cat_ls < 0.12)), 2),
        "lateral_vy_asym_pct": round(_asym_pct(abs(lp.get("vy_mean", 0.0)), abs(ln.get("vy_mean", 0.0))), 2),
        "lateral_vy_rmse_mean": round(0.5 * (lp.get("vy_rmse", 0.0) + ln.get("vy_rmse", 0.0)), 4),
        "turn_wz_asym_pct": round(_asym_pct(abs(tp.get("wz_mean", 0.0)), abs(tn.get("wz_mean", 0.0))), 2),
        "turn_wz_rmse_mean": round(0.5 * (tp.get("wz_rmse", 0.0) + tn.get("wz_rmse", 0.0)), 4),
        "fwd05_yaw_drift_deg_s": f5.get("yaw_drift_deg_s", 0.0),
        "fwd08_yaw_drift_deg_s": f8.get("yaw_drift_deg_s", 0.0),
        "bwd04_yaw_drift_deg_s": b4.get("yaw_drift_deg_s", 0.0),
        "fwd08_step_len_asym_pct": f8.get("step_len_asym_pct", 0.0),
        "fwd08_stance_asym_pct": f8.get("stance_asym_pct", 0.0),
        "fwd08_swing_asym_pct": f8.get("swing_asym_pct", 0.0),
        "fwd08_swing_peak_asym_pct": f8.get("swing_peak_asym_pct", 0.0),
        "fwd08_arm_rom_asym_pct": f8.get("arm_rom_asym_pct", 0.0),
        "fwd08_leg_rom_asym_pct": f8.get("leg_rom_asym_pct", 0.0),
    }
    return {"ckpt": ckpt_label, "dr_preset": dr_preset, "summary": summary, "per_regime": per_regime}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--envs-per-regime", type=int, default=4)
    ap.add_argument("--eval-steps", type=int, default=300)
    ap.add_argument("--dr-preset", default=None)
    args = ap.parse_args()
    res = evaluate_gait_and_symmetry(
        args.ckpt,
        device=args.device,
        envs_per_regime=args.envs_per_regime,
        eval_steps=args.eval_steps,
        dr_preset=args.dr_preset,
    )
    print(json.dumps(res["summary"], indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
