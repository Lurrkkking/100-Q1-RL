#!/usr/bin/env python3
"""Quantitative Phase-by-Phase Trajectory Audit & Time-Series Plotting (No New Training).

Audits identical 200 Hz MuJoCo closed-loop trajectories for:
  - BASE_10500
  - D_group_10500
  - D-Joint s40
  - D-JVP s40
across unloaded, rear_rigid (2.5kg), rear_pendulum (2.5kg), and front_pendulum_coll (2.5kg)
under both video regime `fwd_05` (0..6s) and 4-phase switching regime `start_stop_fwd` (0..8s).

Computes per-phase metrics (startup, steady, stop, re-switch):
  - vx RMSE, steady bias, tracking lag (rise time to 80% target / xcorr lag), overshoot,
    oscillation (std & peak-to-peak), lateral crosstalk (|vy| mean/max), yaw drift (deg/s & cum deg),
    and pitch/roll mean, std, and peaks.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import torch
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import Q1_CANONICAL_JOINT_NAMES, Q1_INIT_POS_Z
from q1_supermimic.continual.payload_eval import (
    EFFORT_LIM_CANON,
    KD_CANON,
    KP_CANON,
    Q_DEF_CANON,
    _quat_pitch_roll_yaw,
    _quat_to_rotmat,
    build_payload_mjmodel,
    make_command_schedule,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

OUT_DIR = Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation/trajectory_audit")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODELS: dict[str, Path] = {
    "BASE_10500": Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"),
    "D_group_10500": Path("/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"),
    "D-Joint_s40": Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation/checkpoints/D-Joint/ckpt_step040.pt"),
    "D-JVP_s40": Path("/root/autodl-tmp/fleet_v4_real_aware/final_round_validation/checkpoints/D-JVP/ckpt_step040.pt"),
}

STYLES = {
    "BASE_10500": ("#7f7f7f", "--", 1.5),
    "D_group_10500": ("#ff7f0e", "-.", 1.8),
    "D-Joint_s40": ("#1f77b4", "-", 2.0),
    "D-JVP_s40": ("#2ca02c", "-", 2.0),
}

MODES = ("unloaded", "rear_rigid", "rear_pendulum", "front_pendulum_coll")


@torch.no_grad()
def rollout_full_trace(
    model: mujoco.MjModel,
    bundle: Any,
    regime: str,
    eval_steps: int,
    *,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    qpos_idx = np.array(
        [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    dof_idx = np.array(
        [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in Q1_CANONICAL_JOINT_NAMES],
        dtype=np.int32,
    )
    payload_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "payload_geom")

    def _s_slice(name: str) -> slice:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        return slice(int(model.sensor_adr[sid]), int(model.sensor_adr[sid]) + int(model.sensor_dim[sid]))

    sl_gyro = _s_slice("imu_ang_vel")
    sl_acc = _s_slice("imu_lin_acc")

    data.qpos[0:3] = (0.0, 0.0, Q1_INIT_POS_Z)
    data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
    data.qpos[qpos_idx] = Q_DEF_CANON
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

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

    last_action = np.zeros(22, dtype=np.float32)
    last_tau = np.zeros(22, dtype=np.float32)

    def _get_obs() -> tuple[np.ndarray, np.ndarray]:
        R = _quat_to_rotmat(data.qpos[3:7])
        g_b = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = data.sensordata[sl_gyro].copy()
        q_rel = data.qpos[qpos_idx] - Q_DEF_CANON
        dq = data.qvel[dof_idx]
        obs72 = np.concatenate([g_b, w_b, q_rel, dq, last_action]).astype(np.float32)
        acc = data.sensordata[sl_acc].copy().astype(np.float32)
        enc97 = np.concatenate([obs72, last_tau, acc]).astype(np.float32)
        return obs72, enc97

    o0, e0 = _get_obs()
    hist = torch.from_numpy(o0).to(device).view(1, 1, 72).repeat(1, h_len, 1)
    enc_hist = torch.from_numpy(e0).to(device).view(1, 1, 97).repeat(1, enc_len, 1)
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
    idx0 = torch.zeros(1, dtype=torch.long, device=device)

    cmds = make_command_schedule(regime, eval_steps)
    t_arr = np.arange(eval_steps, dtype=np.float64) * 0.02
    vx = np.zeros(eval_steps)
    vy = np.zeros(eval_steps)
    wz = np.zeros(eval_steps)
    pitch = np.zeros(eval_steps)
    roll = np.zeros(eval_steps)
    yaw_rad = np.zeros(eval_steps)
    contacts = np.zeros(eval_steps, dtype=np.int32)

    for t in range(eval_steps):
        if t % ctx_int == 0:
            z_raw = slow_enc(enc_hist, enc_mask).float()
            z_slow = smoother.push_and_compute(idx0, z_raw)
        z_fast = fast_enc(enc_hist[:, -fast_len:], enc_mask[:, -fast_len:]).float()
        cmd_t = torch.from_numpy(cmds[t]).to(device).view(1, 3)
        td = TensorDict({"history": hist, "command": cmd_t}, batch_size=[1], device=device)
        if actor_uses_ctx:
            td["context"] = torch.cat([z_slow, z_fast], dim=-1)
        act = torch.clamp(actor(td).float(), -bound, bound)[0].cpu().numpy()

        q_tgt = Q_DEF_CANON + act_scale * act
        tau_acc = np.zeros(22, dtype=np.float64)
        step_con = 0
        for _ in range(4):
            tau = np.clip(KP_CANON * (q_tgt - data.qpos[qpos_idx]) - KD_CANON * data.qvel[dof_idx], -EFFORT_LIM_CANON, EFFORT_LIM_CANON)
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[dof_idx] = tau
            mujoco.mj_step(model, data)
            tau_acc += tau
            if payload_geom_id >= 0 and data.ncon > 0:
                for ci in range(int(data.ncon)):
                    c = data.contact[ci]
                    if c.geom1 == payload_geom_id or c.geom2 == payload_geom_id:
                        step_con += 1

        last_action = act.astype(np.float32)
        last_tau = (tau_acc / 4.0).astype(np.float32)

        R = _quat_to_rotmat(data.qpos[3:7])
        v_b = R.T @ data.qvel[0:3]
        w_b = data.qvel[3:6]
        p_deg, r_deg, y_rad = _quat_pitch_roll_yaw(data.qpos[3:7])

        vx[t], vy[t], wz[t] = float(v_b[0]), float(v_b[1]), float(w_b[2])
        pitch[t], roll[t], yaw_rad[t] = p_deg, r_deg, y_rad
        contacts[t] = step_con

        o_n, e_n = _get_obs()
        hist = torch.cat([hist[:, 1:], torch.from_numpy(o_n).to(device).view(1, 1, 72)], dim=1)
        enc_hist = torch.cat([enc_hist[:, 1:], torch.from_numpy(e_n).to(device).view(1, 1, 97)], dim=1)
        enc_mask = torch.cat([enc_mask[:, 1:], torch.ones((1, 1), dtype=torch.bool, device=device)], dim=1)

    yaw_deg = np.degrees(np.unwrap(yaw_rad))
    return {
        "t": t_arr,
        "cmd_vx": cmds[:, 0].astype(np.float64),
        "cmd_vy": cmds[:, 1].astype(np.float64),
        "cmd_wz": cmds[:, 2].astype(np.float64),
        "vx": vx,
        "vy": vy,
        "wz": wz,
        "pitch": pitch,
        "roll": roll,
        "yaw_deg": yaw_deg,
        "contacts": contacts,
    }


def _rise_time_s(sig: np.ndarray, target: float, frac: float = 0.80, dt: float = 0.02) -> float:
    hits = np.flatnonzero(sig >= target * frac)
    return round(float(hits[0] * dt), 3) if len(hits) > 0 else float("nan")


def _settle_stop_s(sig: np.ndarray, thresh: float = 0.10, hold: int = 5, dt: float = 0.02) -> float:
    ok = np.abs(sig) <= thresh
    for i in range(len(ok) - hold + 1):
        if ok[i : i + hold].all():
            return round(float(i * dt), 3)
    return float("nan")


def _xcorr_lag_ms(cmd: np.ndarray, act: np.ndarray, max_lag: int = 35, dt: float = 0.02) -> int:
    c = cmd - cmd.mean()
    a = act - act.mean()
    best_lag, best_val = 0, -1e18
    for lag in range(0, max_lag + 1):
        if lag == 0:
            v = float(np.dot(c, a))
        else:
            v = float(np.dot(c[:-lag], a[lag:]))
        if v > best_val:
            best_val = v
            best_lag = lag
    return int(round(best_lag * dt * 1000))


def _phase_stats(tr: dict[str, np.ndarray], i0: int, i1: int, target_vx: float | None = None) -> dict[str, Any]:
    vx = tr["vx"][i0:i1]
    vy = tr["vy"][i0:i1]
    wz = tr["wz"][i0:i1]
    cvx = tr["cmd_vx"][i0:i1]
    pitch = tr["pitch"][i0:i1]
    roll = tr["roll"][i0:i1]
    yaw = tr["yaw_deg"][i0:i1]
    dur_s = max((i1 - i0) * 0.02, 1e-6)
    err = vx - cvx
    out: dict[str, Any] = {
        "vx_rmse": round(float(np.sqrt(np.mean(err**2))), 4),
        "vx_bias": round(float(np.mean(err)), 4),
        "vx_std_osc": round(float(np.std(vx)), 4),
        "vx_p2p_osc": round(float(np.max(vx) - np.min(vx)), 4),
        "vx_overshoot_max": round(float(np.max(err)), 4),
        "vx_undershoot_min": round(float(np.min(err)), 4),
        "vy_abs_mean": round(float(np.mean(np.abs(vy))), 4),
        "vy_abs_max": round(float(np.max(np.abs(vy))), 4),
        "wz_rmse": round(float(np.sqrt(np.mean((wz - tr["cmd_wz"][i0:i1]) ** 2))), 4),
        "yaw_drift_deg_s": round(float((yaw[-1] - yaw[0]) / dur_s), 2),
        "yaw_delta_deg": round(float(yaw[-1] - yaw[0]), 2),
        "pitch_mean_deg": round(float(np.mean(pitch)), 2),
        "pitch_p2p_deg": round(float(np.max(pitch) - np.min(pitch)), 2),
        "pitch_abs_max_deg": round(float(np.max(np.abs(pitch))), 2),
        "roll_p2p_deg": round(float(np.max(roll) - np.min(roll)), 2),
        "roll_abs_max_deg": round(float(np.max(np.abs(roll))), 2),
        "contacts": int(np.sum(tr["contacts"][i0:i1])),
    }
    if target_vx is not None and target_vx > 0.0:
        out["rise_t80_s"] = _rise_time_s(vx, target_vx, 0.80)
        out["rise_t90_s"] = _rise_time_s(vx, target_vx, 0.90)
    elif target_vx == 0.0:
        out["stop_settle_0p10_s"] = _settle_stop_s(vx, 0.10)
    return out


def plot_traces(mode: str, regime: str, traces: dict[str, dict[str, np.ndarray]], out_png: Path) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(13.5, 11.5), sharex=True, dpi=150)
    ref_t = next(iter(traces.values()))["t"]
    ref_cmd_vx = next(iter(traces.values()))["cmd_vx"]
    ref_cmd_vy = next(iter(traces.values()))["cmd_vy"]
    ref_cmd_wz = next(iter(traces.values()))["cmd_wz"]

    # Shade phases
    phase_spans = (
        [(0.0, 1.5, "#eef6ff", "Startup"), (1.5, 6.0, "#f7fff2", "Steady")]
        if regime == "fwd_05"
        else [
            (0.0, 1.5, "#f5f5f5", "Init Stand"),
            (1.5, 2.5, "#eef6ff", "Startup (0->0.6)"),
            (2.5, 4.5, "#f7fff2", "Steady (0.6)"),
            (4.5, 6.0, "#fff4ee", "Stop (0.6->0)"),
            (6.0, 8.0, "#f5eeff", "Re-Switch (0->0.6)"),
        ]
    )
    for ax in axes:
        for x0, x1, col, _ in phase_spans:
            ax.axvspan(x0, x1, color=col, alpha=0.65, zorder=0)
        ax.grid(alpha=0.3)

    # Top labels on axes[0]
    for x0, x1, _, lbl in phase_spans:
        axes[0].text(0.5 * (x0 + x1), 0.96, lbl, transform=axes[0].get_xaxis_transform(), ha="center", va="top", fontsize=8.5, fontweight="bold", color="#333333")

    axes[0].plot(ref_t, ref_cmd_vx, "k--", lw=1.6, label="command", zorder=5)
    axes[1].plot(ref_t, ref_cmd_vy, "k--", lw=1.2, label="command", zorder=5)
    axes[2].plot(ref_t, ref_cmd_wz, "k--", lw=1.2, label="command", zorder=5)

    for mname, tr in traces.items():
        col, ls, lw = STYLES[mname]
        axes[0].plot(tr["t"], tr["vx"], color=col, ls=ls, lw=lw, label=mname)
        axes[1].plot(tr["t"], tr["vy"], color=col, ls=ls, lw=lw, label=mname)
        axes[2].plot(tr["t"], tr["wz"], color=col, ls=ls, lw=lw, label=mname)
        axes[3].plot(tr["t"], tr["pitch"], color=col, ls=ls, lw=lw, label=mname)
        axes[4].plot(tr["t"], tr["roll"], color=col, ls=ls, lw=lw, label=mname)

    axes[0].set_ylabel("vx (m/s)")
    axes[1].set_ylabel("vy (m/s)")
    axes[2].set_ylabel("wz (rad/s)")
    axes[3].set_ylabel("Pitch (deg)")
    axes[4].set_ylabel("Roll (deg)")
    axes[4].set_xlabel("Time (s)")
    axes[0].legend(loc="lower right", ncol=5, fontsize=8.5)
    fig.suptitle(f"Trajectory Quantitative Audit: {mode} (2.5kg payload) | regime={regime}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    print("Loading 4 models on CPU...", flush=True)
    bundles = {k: load_checkpoint_bundle(p, device="cpu") for k, p in MODELS.items()}
    mj_models = {m: build_payload_mjmodel(m, mass_kg=2.5, include_visuals=False) for m in MODES}

    report: dict[str, Any] = {}
    for mode in MODES:
        report[mode] = {}
        for regime, n_steps in (("fwd_05", 300), ("start_stop_fwd", 400)):
            traces = {
                mname: rollout_full_trace(mj_models[mode], b, regime, n_steps, device="cpu")
                for mname, b in bundles.items()
            }
            png_p = OUT_DIR / f"traj_{mode}_{regime}.png"
            plot_traces(mode, regime, traces, png_p)

            per_model = {}
            for mname, tr in traces.items():
                overall_vx = round(float(np.sqrt(np.mean((tr["vx"] - tr["cmd_vx"]) ** 2))), 4)
                if regime == "fwd_05":
                    per_model[mname] = {
                        "overall_vx_rmse": overall_vx,
                        "startup_0_1p5s": _phase_stats(tr, 0, 75, target_vx=0.50),
                        "steady_1p5_6p0s": _phase_stats(tr, 75, 300),
                    }
                else:
                    per_model[mname] = {
                        "overall_vx_rmse": overall_vx,
                        "global_xcorr_lag_ms": _xcorr_lag_ms(tr["cmd_vx"], tr["vx"]),
                        "init_stand_0_1p5s": _phase_stats(tr, 0, 75),
                        "startup_1p5_2p5s": _phase_stats(tr, 75, 125, target_vx=0.60),
                        "steady_2p5_4p5s": _phase_stats(tr, 125, 225),
                        "stop_4p5_6p0s": _phase_stats(tr, 225, 300, target_vx=0.0),
                        "stop_tail_5p2_6p0s": _phase_stats(tr, 260, 300),
                        "reswitch_6p0_7p0s": _phase_stats(tr, 300, 350, target_vx=0.60),
                        "reswitch_steady_7p0_8p0s": _phase_stats(tr, 350, 400),
                    }
            report[mode][regime] = {"figure": str(png_p), "models": per_model}

    json_p = OUT_DIR / "trajectory_audit_report.json"
    json_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {json_p}\n")

    # Compact phase-by-phase summary printout
    for mode in MODES:
        print(f"\n================ {mode} : fwd_05 (Video Regime, 0..6s) ================")
        for mname, st in report[mode]["fwd_05"]["models"].items():
            su, ss = st["startup_0_1p5s"], st["steady_1p5_6p0s"]
            print(
                f"  {mname:14s} | all_rmse={st['overall_vx_rmse']:.4f} | "
                f"START(rmse={su['vx_rmse']:.3f}, t80={su['rise_t80_s']}s, ov={su['vx_overshoot_max']:+.3f}) | "
                f"STEADY(rmse={ss['vx_rmse']:.3f}, bias={ss['vx_bias']:+.3f}, osc_std/p2p={ss['vx_std_osc']:.3f}/{ss['vx_p2p_osc']:.3f}, "
                f"vy_mean/max={ss['vy_abs_mean']:.3f}/{ss['vy_abs_max']:.3f}, yaw={ss['yaw_drift_deg_s']:+.2f}d/s, "
                f"pitch_m/p2p/max={ss['pitch_mean_deg']:+.1f}/{ss['pitch_p2p_deg']:.1f}/{ss['pitch_abs_max_deg']:.1f}, roll_max={ss['roll_abs_max_deg']:.1f}, con={ss['contacts']})"
            )

        print(f"\n================ {mode} : start_stop_fwd (4-Phase Switch, 0..8s) ================")
        for mname, st in report[mode]["start_stop_fwd"]["models"].items():
            su = st["startup_1p5_2p5s"]
            ss = st["steady_2p5_4p5s"]
            sp = st["stop_4p5_6p0s"]
            stail = st["stop_tail_5p2_6p0s"]
            sw = st["reswitch_6p0_7p0s"]
            print(
                f"  {mname:14s} | all={st['overall_vx_rmse']:.3f} lag={st['global_xcorr_lag_ms']:3d}ms | "
                f"START(rmse={su['vx_rmse']:.3f},t80={su['rise_t80_s']}s,ov={su['vx_overshoot_max']:+.3f}) | "
                f"STDY(rmse={ss['vx_rmse']:.3f},bias={ss['vx_bias']:+.3f},osc={ss['vx_std_osc']:.3f}/{ss['vx_p2p_osc']:.3f},vy={ss['vy_abs_mean']:.3f},yaw={ss['yaw_drift_deg_s']:+.1f}) | "
                f"STOP(rmse={sp['vx_rmse']:.3f},settle={sp['stop_settle_0p10_s']}s,under={sp['vx_undershoot_min']:+.3f},tailOsc={stail['vx_std_osc']:.3f}) | "
                f"RESW(rmse={sw['vx_rmse']:.3f},t80={sw['rise_t80_s']}s,ov={sw['vx_overshoot_max']:+.3f},pMax={sw['pitch_abs_max_deg']:.1f})"
            )


if __name__ == "__main__":
    main()
