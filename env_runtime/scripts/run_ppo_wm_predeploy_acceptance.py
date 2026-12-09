#!/usr/bin/env python3
"""Independent Pre-Deployment Comprehensive Acceptance Suite for PPO-WM vs Baseline / BPTT.

Strictly isolated under `/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance/`.
Reuses existing checkpoints, physical configurations, and evaluation mechanics verbatim:
  - Zero retraining, zero reward changes, zero edits to training/onboard code, zero auto-deploy.
  - All 15 checkpoints across 7 candidate groups (NO cherry-picking of training seeds!):
      * D_group_10500 (Baseline, 1 ckpt)
      * WM0-PPO@it60 (1 ckpt, s142)
      * Joint-RTS-PPO@it30 (3 ckpts: s142, s1142, s2142)
      * Joint-RTS-PPO@it60 (3 ckpts: s142, s1142, s2142)
      * Joint-RTS-PPO@it120 (3 ckpts: s142, s1142, s2142)
      * Joint-Comp-JVP-PPO@it120 (3 ckpts: s142, s1142, s2142)
      * Joint-Comp-JVP-BPTT@s40 (1 ckpt, s142)
  - 8 physical conditions under unified 200 Hz Real-Style MuJoCo (RealStyleSimCfg(enabled=True)):
      * unloaded (16.344 kg nominal + calibrated indoor floor 0.62)
      * old6_nominal, old6_friction_low, old6_friction_high,
        old6_torso_payload, old6_arm_payload, old6_leg_payload (exact Q1_DR_EVAL_PRESETS)
      * rear_pendulum_2p5kg (+2.5 kg 2-DoF rear swinging pendulum)
    PLUS GPU Q1VelocityEnv ideal-SIM Old-6 DR & Gait-Symmetry cross-check.
  - 5 evaluation suites (ZERO periodic resets on long-horizon runs!):
      * omni6    : original 11 omnidirectional regimes x 6 s (all 8 physical conditions)
      * steady30 : 30 s steady-state locomotion (fwd05, bwd04, lat_l, lat_r on unloaded/target;
                   fwd05, bwd04 on all 6 old6 presets)
      * rep30_ss : 30 s repeated start-stop (5 cycles fwd, 5 cycles bwd; all 8 physical conditions)
      * omni60   : 60 s continuous omnidirectional switching (12 x 5 s segments; all 8 conditions)
      * long120  : 120 s continuous stability (mixed omni + bwd stress; unloaded & target 2.5 kg)
  - Stage 1: 5 paired eval seeds [9001, 9101, 9201, 9301, 9401] across all 15 checkpoints.
  - Stage 2: Expanded +15 paired eval seeds [9501..10901] -> 20 paired eval seeds total on finalists.
  - Explicit dual RMSE convention (alive-frame AND penalized full-episode), full attitude/height
    percentiles, foot width, lateral asymmetry, backward yaw, action rate, peak torque & saturation,
    and strict separation of train-seed variance vs eval-seed stochasticity.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import (
    CausalContextSmoother,
    FastContextEncoder,
    FastEncoderCfg,
    HistoryContextEncoder,
    HistoryEncoderCfg,
)
from q1_supermimic.algo.q1_models import Q1TaskActor
from q1_supermimic.continual.realstyle_sim import (
    EFFORT_LIM_CANON,
    Q1_ACTION_SCALE,
    REALSTYLE_EVAL_REGIMES,
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_pitch_roll_yaw,
    _quat_to_rotmat,
    build_realstyle_mjmodel,
    make_realstyle_eval_schedule,
)
from q1_supermimic.env.q1_dr import Q1_DR_EVAL_PRESETS, Q1DRCfg, compose_rigid_body_payload
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M

# ---------------------------------------------------------------------------
# Paths & Candidate Inventory (Strict Reuse — Zero Cherry-Picking)
# ---------------------------------------------------------------------------
DGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
PPO_CKPT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_vs_bptt_scale_b/checkpoints")
BPTT_CKPT_ROOT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/realstyle_sim_comp_fewshot/experiments/rear_pendulum_2p5kg_scale_b/checkpoints"
)

OUT_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/ppo_wm_predeploy_acceptance")
RAW_DIR = OUT_ROOT / "raw_results"
TRACE_DIR = OUT_ROOT / "traces"
TABLE_DIR = OUT_ROOT / "tables"

STAGE1_SEEDS: tuple[int, ...] = (9001, 9101, 9201, 9301, 9401)
STAGE2_EXTRA_SEEDS: tuple[int, ...] = tuple(9501 + 100 * i for i in range(15))  # 9501..10901 -> 20 seeds total

OLD6_CONDITIONS: tuple[str, ...] = (
    "old6_nominal",
    "old6_friction_low",
    "old6_friction_high",
    "old6_torso_payload",
    "old6_arm_payload",
    "old6_leg_payload",
)
ALL_CONDITIONS: tuple[str, ...] = ("unloaded",) + OLD6_CONDITIONS + ("rear_pendulum_2p5kg",)

CANDIDATE_ORDER: tuple[str, ...] = (
    "D_group_10500",
    "WM0-PPO@it60",
    "Joint-RTS-PPO@it30",
    "Joint-RTS-PPO@it60",
    "Joint-RTS-PPO@it120",
    "Joint-Comp-JVP-PPO@it120",
    "Joint-Comp-JVP-BPTT@s40",
)


@dataclass(frozen=True)
class CheckpointSpec:
    ckpt_id: str
    group: str
    train_seed: int
    path: Path


def build_checkpoint_specs() -> list[CheckpointSpec]:
    specs = [
        CheckpointSpec("D_group_10500", "D_group_10500", 0, DGROUP_10500_CKPT),
        CheckpointSpec("WM0-PPO@it60_s142", "WM0-PPO@it60", 142, PPO_CKPT_ROOT / "WM0-PPO" / "ckpt_iter060.pt"),
    ]
    for it in (30, 60, 120):
        for s, folder in ((142, "Joint-RTS-PPO"), (1142, "Joint-RTS-PPO-s1142"), (2142, "Joint-RTS-PPO-s2142")):
            specs.append(
                CheckpointSpec(
                    f"Joint-RTS-PPO@it{it}_s{s}",
                    f"Joint-RTS-PPO@it{it}",
                    s,
                    PPO_CKPT_ROOT / folder / f"ckpt_iter{it:03d}.pt",
                )
            )
    for s, folder in (
        (142, "Joint-Comp-JVP-PPO"),
        (1142, "Joint-Comp-JVP-PPO-s1142"),
        (2142, "Joint-Comp-JVP-PPO-s2142"),
    ):
        specs.append(
            CheckpointSpec(
                f"Joint-Comp-JVP-PPO@it120_s{s}",
                "Joint-Comp-JVP-PPO@it120",
                s,
                PPO_CKPT_ROOT / folder / "ckpt_iter120.pt",
            )
        )
    specs.append(
        CheckpointSpec(
            "Joint-Comp-JVP-BPTT@s40_s142",
            "Joint-Comp-JVP-BPTT@s40",
            142,
            BPTT_CKPT_ROOT / "REALSTYLE-Joint-Comp-JVP" / "ckpt_step040.pt",
        )
    )
    return specs


# ---------------------------------------------------------------------------
# Exact Unified MuJoCo Model Builder (Real-Style + Exact Q1_DR_EVAL_PRESETS)
# ---------------------------------------------------------------------------
def build_acceptance_mjmodel(
    condition: str,
    cfg: RealStyleSimCfg = RealStyleSimCfg(enabled=True),
    *,
    include_visuals: bool = False,
) -> mujoco.MjModel:
    """Build 200 Hz MuJoCo model for unloaded, rear_pendulum_2p5kg, or any of the 6 OLD_DR_PRESETS."""
    if condition in ("unloaded", "rear_pendulum_2p5kg"):
        return build_realstyle_mjmodel(condition, cfg=cfg, include_visuals=include_visuals)
    if not condition.startswith("old6_"):
        raise ValueError(f"Unsupported acceptance condition={condition!r}")

    preset_name = condition[len("old6_") :]
    if preset_name not in Q1_DR_EVAL_PRESETS:
        raise ValueError(f"Unknown Q1_DR_EVAL_PRESETS preset={preset_name!r}")
    p = Q1_DR_EVAL_PRESETS[preset_name]
    dr_cfg = Q1DRCfg()

    m = build_realstyle_mjmodel("unloaded", cfg=cfg, include_visuals=include_visuals)

    # 1. Exact foot + ground tangential friction matching Q1_DR_EVAL_PRESETS
    fric = float(p["friction"])
    g_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
    if g_gid >= 0:
        m.geom_friction[g_gid, 0] = fric
    lfoot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    rfoot_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) in (lfoot_bid, rfoot_bid):
            m.geom_friction[gid, 0] = fric

    # 2. Exact pelvis base CoM offset
    com_off = np.asarray(p["base_com_offset"], dtype=np.float64)
    if np.linalg.norm(com_off) > 0.0:
        pel_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        m.body_ipos[pel_bid] += com_off

    # 3. Exact rigid-body payload composition via parallel-axis theorem (q1_dr.compose_rigid_body_payload)
    def _apply_box_payload(body_name: str, mass_kg: float, pos_xyz: tuple[float, float, float], box_dims: tuple[float, float, float]) -> None:
        if mass_kg <= 1e-8:
            return
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        m0 = torch.tensor([float(m.body_mass[bid])], dtype=torch.float32)
        c0 = torch.tensor(m.body_ipos[bid], dtype=torch.float32).unsqueeze(0)
        I0 = torch.tensor(m.body_inertia[bid], dtype=torch.float32).unsqueeze(0)
        q0 = torch.tensor(m.body_iquat[bid], dtype=torch.float32).unsqueeze(0)
        mp_t = torch.tensor([float(mass_kg)], dtype=torch.float32)
        rp_t = torch.tensor(pos_xyz, dtype=torch.float32).unsqueeze(0)
        m_new, c_new, I_new, q_new = compose_rigid_body_payload(m0, c0, I0, q0, mp_t, rp_t, box_dims)
        m.body_mass[bid] = float(m_new[0].item())
        m.body_ipos[bid] = c_new[0].numpy().astype(np.float64)
        m.body_inertia[bid] = I_new[0].numpy().astype(np.float64)
        m.body_iquat[bid] = q_new[0].numpy().astype(np.float64)

    _apply_box_payload("torso_link", float(p["torso_mass"]), p["torso_pos"], dr_cfg.torso_payload_box_dims)
    _apply_box_payload("left_elbow_link", float(p["l_arm_mass"]), p["l_arm_pos"], dr_cfg.arm_payload_box_dims)
    _apply_box_payload("right_elbow_link", float(p["r_arm_mass"]), p["r_arm_pos"], dr_cfg.arm_payload_box_dims)
    _apply_box_payload("left_knee_link", float(p["l_leg_mass"]), p["l_leg_pos"], dr_cfg.leg_payload_box_dims)
    _apply_box_payload("right_knee_link", float(p["r_leg_mass"]), p["r_leg_pos"], dr_cfg.leg_payload_box_dims)

    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m


# ---------------------------------------------------------------------------
# Lightweight CPU Policy Bundle (Zero mujoco_warp Import Overhead, Bit-Exact)
# ---------------------------------------------------------------------------
@dataclass
class LightweightPolicyBundle:
    actor: Q1TaskActor
    slow_enc: HistoryContextEncoder
    fast_enc: FastContextEncoder
    history_length: int
    action_bound: float
    action_scale: float
    actor_uses_ctx: bool


def load_lightweight_policy(ckpt_path: Path, device: str = "cpu") -> LightweightPolicyBundle:
    pl = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_d = pl["config"]

    enc_d = cfg_d["encoder"]
    enc_kw = {
        k: (tuple(v) if k == "dilations" else v)
        for k, v in enc_d.items()
        if k in HistoryEncoderCfg.__dataclass_fields__
    }
    slow_enc = HistoryContextEncoder(HistoryEncoderCfg(**enc_kw)).to(device).eval()
    slow_enc.load_state_dict(pl["history_encoder"])

    fenc_d = cfg_d["fast_encoder"]
    fenc_kw = {
        k: (tuple(v) if k == "dilations" else v)
        for k, v in fenc_d.items()
        if k in FastEncoderCfg.__dataclass_fields__
    }
    fast_enc = FastContextEncoder(FastEncoderCfg(**fenc_kw)).to(device).eval()
    fast_enc.load_state_dict(pl["fast_encoder"])

    hist_len = int(cfg_d["history_length"])
    actor_mlp_in = int(pl["actor"]["mlp.0.weight"].shape[1])
    inferred_ctx = max(0, actor_mlp_in - (hist_len * 72 + 64))
    eff_ctx = slow_enc.output_dim + fast_enc.output_dim
    actor_ctx = eff_ctx if (bool(cfg_d.get("actor_uses_context", True)) and inferred_ctx > 0) else inferred_ctx
    use_phase = bool(cfg_d.get("use_phase_clock_obs", int(pl["actor"]["cmd_encoder.0.weight"].shape[1]) > 3))

    env_d = cfg_d["env"]
    action_bound = float(env_d["action_bound"])
    action_scale = float(env_d.get("action_scale", Q1_ACTION_SCALE))

    actor = Q1TaskActor(
        obs_dim=72,
        cmd_dim=3,
        action_dim=22,
        history_length=hist_len,
        hidden_dims=tuple(cfg_d["actor_hidden_dims"]),
        action_bound=action_bound,
        phase_dim=2 if use_phase else 0,
        context_dim=actor_ctx,
    ).to(device).eval()
    actor.load_state_dict(pl["actor"])

    return LightweightPolicyBundle(
        actor=actor,
        slow_enc=slow_enc,
        fast_enc=fast_enc,
        history_length=hist_len,
        action_bound=action_bound,
        action_scale=action_scale,
        actor_uses_ctx=(actor_ctx > 0),
    )


# ---------------------------------------------------------------------------
# Deterministic Acceptance Command Schedules (All Suites, ZERO Reset)
# ---------------------------------------------------------------------------
def make_acceptance_schedule(suite: str, regime: str) -> tuple[np.ndarray, int]:
    """Return `(cmds [T, 3] float32, eval_steps)` at 50 Hz (dt = 0.02 s)."""
    if suite == "omni6":
        n = 300  # 6.0 s
        return make_realstyle_eval_schedule(regime, n), n

    if suite == "steady30":
        n = 1500  # 30.0 s
        cmds = np.zeros((n, 3), dtype=np.float32)
        if regime == "steady30_fwd05":
            cmds[:, 0] = 0.50
        elif regime == "steady30_bwd04":
            cmds[:, 0] = -0.40
        elif regime == "steady30_lat_l":
            cmds[:, 1] = 0.35
        elif regime == "steady30_lat_r":
            cmds[:, 1] = -0.35
        else:
            raise ValueError(f"Unknown steady30 regime={regime!r}")
        return cmds, n

    if suite == "rep30_ss":
        n = 1500  # 30.0 s = 5 repeated 6.0 s cycles: [1.5s stand, 3.0s move, 1.5s stand]
        cmds = np.zeros((n, 3), dtype=np.float32)
        v_tgt = 0.60 if regime == "rep30_ss_fwd" else (-0.40 if regime == "rep30_ss_bwd" else None)
        if v_tgt is None:
            raise ValueError(f"Unknown rep30_ss regime={regime!r}")
        for cyc in range(5):
            base = cyc * 300
            cmds[base + 75 : base + 225, 0] = v_tgt
        return cmds, n

    if suite == "omni60":
        n = 3000  # 60.0 s = 12 continuous 5.0 s (250-step) segments, ZERO reset
        cmds = np.zeros((n, 3), dtype=np.float32)
        segs = [
            (0.00, 0.00, 0.00),   # 0-5s   stand
            (0.50, 0.00, 0.00),   # 5-10s  fwd 0.5
            (0.80, 0.00, 0.00),   # 10-15s fwd 0.8
            (0.00, 0.00, 0.00),   # 15-20s stop
            (-0.40, 0.00, 0.00),  # 20-25s bwd -0.4
            (0.00, 0.35, 0.00),   # 25-30s lat +0.35
            (0.00, -0.35, 0.00),  # 30-35s lat -0.35
            (0.00, 0.00, 0.60),   # 35-40s yaw +0.6
            (0.00, 0.00, -0.60),  # 40-45s yaw -0.6
            (0.50, 0.00, 0.40),   # 45-50s fwd + turn
            (-0.40, 0.00, 0.00),  # 50-55s sharp reverse bwd -0.4
            (0.00, 0.00, 0.00),   # 55-60s stop & hold
        ]
        for i, c in enumerate(segs):
            cmds[i * 250 : (i + 1) * 250] = c
        return cmds, n

    if suite == "long120":
        n = 6000  # 120.0 s continuous closed-loop, ZERO reset
        cmds = np.zeros((n, 3), dtype=np.float32)
        if regime == "long120_mixed":
            # 2 continuous 60 s blocks combining steady cruises, omnidirectional turns, and sharp start-stop
            c60, _ = make_acceptance_schedule("omni60", "omni60_switch")
            cmds[:3000] = c60
            # Second 60 s reverses lateral/yaw order & ends with repeated fwd/bwd reversal
            segs2 = [
                (0.50, 0.00, 0.00),   # 60-65s
                (0.50, 0.00, -0.40),  # 65-70s
                (0.00, -0.35, 0.00),  # 70-75s
                (0.00, 0.35, 0.00),   # 75-80s
                (-0.40, 0.00, 0.00),  # 80-85s
                (0.00, 0.00, 0.00),   # 85-90s
                (0.60, 0.00, 0.00),   # 90-95s
                (-0.40, 0.00, 0.00),  # 95-100s
                (0.00, 0.00, 0.60),   # 100-105s
                (0.80, 0.00, 0.00),   # 105-110s
                (-0.40, 0.00, 0.00),  # 110-115s
                (0.00, 0.00, 0.00),   # 115-120s
            ]
            for i, c in enumerate(segs2):
                cmds[3000 + i * 250 : 3000 + (i + 1) * 250] = c
        elif regime == "long120_bwd_stress":
            # 120 s continuous backward & start-stop endurance stress test (2 x 60 s blocks)
            for blk in range(2):
                b0 = blk * 3000
                # 0-15s: steady bwd -0.40
                cmds[b0 : b0 + 750, 0] = -0.40
                # 15-33s: 3 repeated bwd start-stop cycles (1.5s stand, 3.0s bwd, 1.5s stand)
                for cyc in range(3):
                    cb = b0 + 750 + cyc * 300
                    cmds[cb + 75 : cb + 225, 0] = -0.40
                # 33-45s: sharp fwd/bwd reversal (4s fwd 0.6, 4s bwd -0.4, 4s stand)
                cmds[b0 + 1650 : b0 + 1850, 0] = 0.60
                cmds[b0 + 1850 : b0 + 2050, 0] = -0.40
                # 45-55s: lateral + yaw perturbation (5s lat +0.35/-0.35, 5s yaw +0.6/-0.6)
                cmds[b0 + 2250 : b0 + 2375, 1] = 0.35
                cmds[b0 + 2375 : b0 + 2500, 1] = -0.35
                cmds[b0 + 2500 : b0 + 2625, 2] = 0.60
                cmds[b0 + 2625 : b0 + 2750, 2] = -0.60
                # 55-60s: final bwd -0.40 -> stop
                cmds[b0 + 2750 : b0 + 2900, 0] = -0.40
        else:
            raise ValueError(f"Unknown long120 regime={regime!r}")
        return cmds, n

    raise ValueError(f"Unknown suite={suite!r}")


# Deterministic regime index offset for paired seed derivation (identical across ALL methods!)
REGIME_SEED_OFFSET: dict[str, int] = {
    **{r: i * 131 for i, r in enumerate(REALSTYLE_EVAL_REGIMES)},
    "steady30_fwd05": 2003,
    "steady30_bwd04": 2137,
    "steady30_lat_l": 2269,
    "steady30_lat_r": 2411,
    "rep30_ss_fwd": 3001,
    "rep30_ss_bwd": 3137,
    "omni60_switch": 4001,
    "long120_mixed": 5003,
    "long120_bwd_stress": 5147,
}

CONDITION_SEED_OFFSET: dict[str, int] = {
    "unloaded": 0,
    "rear_pendulum_2p5kg": 0,  # Preserves exact historical seed=9001+ri*131 pairing on omni6!
    "old6_nominal": 10007,
    "old6_friction_low": 20011,
    "old6_friction_high": 30013,
    "old6_torso_payload": 40009,
    "old6_arm_payload": 50021,
    "old6_leg_payload": 60013,
}


def paired_episode_seed(condition: str, regime: str, eval_seed: int) -> int:
    return int(eval_seed) + int(CONDITION_SEED_OFFSET[condition]) + int(REGIME_SEED_OFFSET[regime])


# ---------------------------------------------------------------------------
# Response Time & Episode Metrics Computation
# ---------------------------------------------------------------------------
def compute_start_stop_response_times(
    vx: np.ndarray,
    cmd_vx: np.ndarray,
    dt: float = 0.02,
) -> tuple[float | None, float | None, float, float]:
    """Measure rise time (0 -> 80% |v_cmd|) and stop settle time (v_cmd -> |vx|<=0.08 held 0.2s)."""
    n = len(vx)
    if n < 5:
        return None, None, 0.0, 0.0
    c = cmd_vx[:n]
    dc = np.diff(c, prepend=c[0])
    start_times: list[float] = []
    stop_times: list[float] = []
    n_starts = 0
    n_stops = 0

    for t in range(1, n):
        prev_c, cur_c = float(c[t - 1]), float(c[t])
        if abs(prev_c) < 0.05 and abs(cur_c) >= 0.20:
            # Start transition: find segment end (until next cmd change)
            t_end = t + 1
            while t_end < n and abs(float(c[t_end]) - cur_c) < 0.05:
                t_end += 1
            if t_end - t < 15:  # need >= 0.3 s window
                continue
            n_starts += 1
            sgn = 1.0 if cur_c > 0.0 else -1.0
            thresh = 0.80 * abs(cur_c)
            seg_v = sgn * vx[t:t_end]
            hits = np.flatnonzero(seg_v >= thresh)
            if len(hits) > 0:
                start_times.append(float(hits[0]) * dt)
        elif abs(prev_c) >= 0.20 and abs(cur_c) < 0.05:
            # Stop transition: find segment end
            t_end = t + 1
            while t_end < n and abs(float(c[t_end])) < 0.05:
                t_end += 1
            if t_end - t < 15:
                continue
            n_stops += 1
            seg_abs = np.abs(vx[t:t_end])
            hold_steps = 10  # 0.20 s
            found = None
            for k in range(0, max(0, len(seg_abs) - hold_steps + 1)):
                if seg_abs[k] <= 0.08 and np.all(seg_abs[k : k + hold_steps] <= 0.10):
                    found = float(k) * dt
                    break
            if found is not None:
                stop_times.append(found)

    mean_rise = float(np.mean(start_times)) if start_times else None
    mean_stop = float(np.mean(stop_times)) if stop_times else None
    rise_pct = (100.0 * len(start_times) / n_starts) if n_starts > 0 else float("nan")
    stop_pct = (100.0 * len(stop_times) / n_stops) if n_stops > 0 else float("nan")
    return mean_rise, mean_stop, rise_pct, stop_pct


@torch.inference_mode()
def run_batched_episodes(
    policy: LightweightPolicyBundle,
    model: mujoco.MjModel,
    cfg: RealStyleSimCfg,
    condition: str,
    suite: str,
    regime: str,
    eval_seeds: list[int],
    *,
    record_trace_seeds: set[int] | None = None,
    trace_stride: int = 5,  # 10 Hz
) -> tuple[list[dict[str, Any]], dict[int, dict[str, np.ndarray]]]:
    """Run B=len(eval_seeds) paired Real-Style 200 Hz MuJoCo episodes in lockstep (ZERO resets!)."""
    cmds, eval_steps = make_acceptance_schedule(suite, regime)
    B = len(eval_seeds)
    steppers = [
        RealStyleQ1Stepper(model, cfg=cfg, seed=paired_episode_seed(condition, regime, s))
        for s in eval_seeds
    ]
    for st in steppers:
        st.reset()

    h_len = policy.history_length
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
    bound = policy.action_bound
    act_scale = policy.action_scale

    obs0 = [st.get_onboard_obs(allow_stale=False) for st in steppers]
    hist_np = np.stack([np.repeat(o[0][None, :], h_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    enc_np = np.stack([np.repeat(o[1][None, :], enc_len, axis=0) for o in obs0], axis=0).astype(np.float32)
    mask_np = np.zeros((B, enc_len), dtype=bool)
    mask_np[:, -1] = True

    smoother = CausalContextSmoother(
        B,
        policy.slow_enc.output_dim,
        enabled=policy.slow_enc.cfg.context_smoothing_enabled,
        beta=policy.slow_enc.cfg.context_smoothing_beta,
        num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
        device="cpu",
    )
    z_slow = torch.zeros((B, policy.slow_enc.output_dim), dtype=torch.float32)
    all_idx = torch.arange(B, dtype=torch.long)

    # Pre-allocate per-episode arrays (indexed up to steps_done[i])
    vx_buf = np.zeros((B, eval_steps), dtype=np.float32)
    vy_buf = np.zeros((B, eval_steps), dtype=np.float32)
    wz_buf = np.zeros((B, eval_steps), dtype=np.float32)
    pitch_buf = np.zeros((B, eval_steps), dtype=np.float32)
    roll_buf = np.zeros((B, eval_steps), dtype=np.float32)
    z_buf = np.zeros((B, eval_steps), dtype=np.float32)
    fw_buf = np.zeros((B, eval_steps), dtype=np.float32)
    act_rate_l2_buf = np.zeros((B, eval_steps), dtype=np.float32)
    act_rate_sq_buf = np.zeros((B, eval_steps), dtype=np.float32)
    max_tau_buf = np.zeros((B, eval_steps), dtype=np.float32)
    max_tau_ratio_buf = np.zeros((B, eval_steps), dtype=np.float32)
    tau_sat_frac_buf = np.zeros((B, eval_steps), dtype=np.float32)
    tau_sat_any_buf = np.zeros((B, eval_steps), dtype=np.float32)

    alive = [True] * B
    fell = [False] * B
    steps_done = [0] * B
    term_reason = ["none"] * B
    prev_act = np.zeros((B, 22), dtype=np.float64)
    effort_lim = np.asarray(EFFORT_LIM_CANON, dtype=np.float64)
    effort_sat_thresh = 0.95 * effort_lim
    tau_peak_step_track = np.zeros(22, dtype=np.float64)

    for t in range(eval_steps):
        if not any(alive):
            break
        if t > 0:
            hist_np[:, :-1] = hist_np[:, 1:]
            enc_np[:, :-1] = enc_np[:, 1:]
            mask_np[:, :-1] = mask_np[:, 1:]
            mask_np[:, -1] = True

        for i in range(B):
            if not alive[i]:
                continue
            o72, e97, _, _ = steppers[i].get_onboard_obs(allow_stale=(t > 0))
            if t > 0:
                hist_np[i, -1] = o72
                enc_np[i, -1] = e97

        ht = torch.from_numpy(hist_np)
        et = torch.from_numpy(enc_np)
        mt = torch.from_numpy(mask_np)
        if t == 0 or (t % ctx_int == 0):
            z_raw = policy.slow_enc(et, mt).float()
            z_slow = smoother.push_and_compute(all_idx, z_raw)
        z_fast = policy.fast_enc(et[:, -fast_len:], mt[:, -fast_len:]).float()

        cmd_t = torch.from_numpy(np.broadcast_to(cmds[t], (B, 3)).copy())
        obs_dict: dict[str, torch.Tensor] = {"history": ht, "command": cmd_t}
        if policy.actor_uses_ctx:
            obs_dict["context"] = torch.cat([z_slow, z_fast], dim=-1)
        acts = policy.actor(obs_dict).float().numpy()
        acts = np.clip(acts, -bound, bound)

        for i in range(B):
            if not alive[i]:
                continue
            a_i = acts[i].astype(np.float64)
            da = a_i - prev_act[i]
            act_rate_l2_buf[i, t] = float(np.linalg.norm(da))
            act_rate_sq_buf[i, t] = float(np.mean(da * da))
            prev_act[i] = a_i

            st = steppers[i]
            # Capture exact 200 Hz substep applied torque inside step_50hz (sub_tau has tiny readout noise;
            # step_50hz updates st.tau_act at each substep; we read sub_tau AND true st.tau_act)
            res = st.step_50hz(a_i, action_scale=act_scale, action_bound=bound)
            # Use true physical torque estimate: clip sub_tau to [-effort_lim, effort_lim]
            # (or exact max(|sub_tau|, |st.tau_act|)) -> note readout noise std is 0.18 Nm on 22-36 Nm limits.
            # Even cleaner: compute peak over 4 substeps from sub_tau clipped to effort_lim (exact actuator cap)
            abs_sub_tau = np.minimum(np.abs(res["sub_tau"]), effort_lim[None, :])
            tau_peak_step_track = np.maximum(abs_sub_tau.max(axis=0), np.abs(st.tau_act))
            max_tau_buf[i, t] = float(np.max(tau_peak_step_track))
            max_tau_ratio_buf[i, t] = float(np.max(tau_peak_step_track / effort_lim))
            sat_joints = tau_peak_step_track >= effort_sat_thresh
            tau_sat_frac_buf[i, t] = float(np.mean(sat_joints))
            tau_sat_any_buf[i, t] = 1.0 if np.any(sat_joints) else 0.0

            R_gt = _quat_to_rotmat(st.data.qpos[3:7])
            v_b = R_gt.T @ st.data.qvel[0:3]
            w_b = R_gt.T @ st.data.qvel[3:6]
            pitch, roll, _ = _quat_pitch_roll_yaw(st.data.qpos[3:7])
            z_now = float(st.data.qpos[2])

            vx_buf[i, t] = float(v_b[0])
            vy_buf[i, t] = float(v_b[1])
            wz_buf[i, t] = float(w_b[2])
            pitch_buf[i, t] = float(pitch)
            roll_buf[i, t] = float(roll)
            z_buf[i, t] = z_now

            p_lf = st.data.xpos[st.lfoot_id]
            p_rf = st.data.xpos[st.rfoot_id]
            fw_buf[i, t] = abs(float(np.dot(p_lf - p_rf, R_gt[:, 1])))

            steps_done[i] = t + 1
            if res["terminated"]:
                fell[i] = True
                alive[i] = False
                g_b_z = float((R_gt.T @ np.array([0.0, 0.0, -1.0]))[2])
                low_z = z_now < 0.25
                bad_tilt = g_b_z > -0.35
                term_reason[i] = "both" if (low_z and bad_tilt) else ("low_pelvis_z" if low_z else "excessive_tilt")

    # Aggregate per-episode metrics + optional downsampled traces
    cmd_vx = cmds[:, 0].astype(np.float64)
    cmd_vy = cmds[:, 1].astype(np.float64)
    cmd_wz = cmds[:, 2].astype(np.float64)
    total_s = eval_steps * 0.02

    episodes: list[dict[str, Any]] = []
    traces: dict[int, dict[str, np.ndarray]] = {}

    for i, ev_seed in enumerate(eval_seeds):
        n = max(1, steps_done[i])
        vx = vx_buf[i, :n].astype(np.float64)
        vy = vy_buf[i, :n].astype(np.float64)
        wz = wz_buf[i, :n].astype(np.float64)
        ex = vx - cmd_vx[:n]
        ey = vy - cmd_vy[:n]
        ew = wz - cmd_wz[:n]

        # Alive-frame RMSE
        vx_rmse_alive = float(np.sqrt(np.mean(ex * ex)))
        vy_rmse_alive = float(np.sqrt(np.mean(ey * ey)))
        wz_rmse_alive = float(np.sqrt(np.mean(ew * ew)))

        # Penalized full-episode RMSE (explicit transparent failure penalty on unlived frames)
        if n < eval_steps:
            pen_x = np.maximum(np.abs(cmd_vx[n:]), 0.50)
            pen_y = np.maximum(np.abs(cmd_vy[n:]), 0.50)
            pen_w = np.maximum(np.abs(cmd_wz[n:]), 0.60)
            vx_rmse_pen = float(np.sqrt((np.sum(ex * ex) + np.sum(pen_x * pen_x)) / eval_steps))
            vy_rmse_pen = float(np.sqrt((np.sum(ey * ey) + np.sum(pen_y * pen_y)) / eval_steps))
            wz_rmse_pen = float(np.sqrt((np.sum(ew * ew) + np.sum(pen_w * pen_w)) / eval_steps))
        else:
            vx_rmse_pen, vy_rmse_pen, wz_rmse_pen = vx_rmse_alive, vy_rmse_alive, wz_rmse_alive

        # Tail RMSE (last 25% of alive frames, min 1 step; on 6s=300 steps -> last 75 steps = 1.5s)
        tail_n = max(1, min(n, max(75, eval_steps // 4))) if eval_steps >= 300 else max(1, n // 4)
        tail_sl = slice(max(0, n - tail_n), n)
        tail_vx_rmse = float(np.sqrt(np.mean(ex[tail_sl] ** 2)))

        # Directional overshoots (forward & backward explicitly separated)
        fwd_m = cmd_vx[:n] > 0.05
        bwd_m = cmd_vx[:n] < -0.05
        fwd_ov = float(np.max(np.maximum(0.0, vx[fwd_m] - cmd_vx[:n][fwd_m]))) if np.any(fwd_m) else 0.0
        bwd_ov = float(np.max(np.maximum(0.0, (-vx[bwd_m]) - (-cmd_vx[:n][bwd_m])))) if np.any(bwd_m) else 0.0
        max_cmd_ov = max(fwd_ov, bwd_ov)

        # Start / Stop response times
        rise_s, stop_s, rise_pct, stop_pct = compute_start_stop_response_times(vx, cmd_vx)

        # Attitude & height distributions
        ap = np.abs(pitch_buf[i, :n].astype(np.float64))
        ar = np.abs(roll_buf[i, :n].astype(np.float64))
        zs = z_buf[i, :n].astype(np.float64)
        fws = fw_buf[i, :n].astype(np.float64)

        # Settled means (after 1.0 s = 50 steps)
        s0 = 50 if n > 60 else 0
        mean_vx_ach = float(np.mean(vx[s0:]))
        mean_vy_ach = float(np.mean(vy[s0:]))
        mean_wz_ach = float(np.mean(wz[s0:]))
        # Backward yaw drift (deg/s) for backward regimes
        is_bwd_steady = regime in ("bwd_04", "steady30_bwd04")
        bwd_yaw_deg_s = float(math.degrees(mean_wz_ach)) if is_bwd_steady else None

        # Action rate (ignore t=0 initial jump from 0 -> standing action? No: match evaluate.py which includes all steps;
        # also exclude t=0? Wait: evaluate.py starts prev_act=0 at step 0, let's compute over t>=1 for steady action smoothness
        # so initial step 0 doesn't bias short vs long episodes!)
        ar_sl = slice(1, n) if n > 1 else slice(0, n)
        act_rate_l2 = float(np.mean(act_rate_l2_buf[i, ar_sl]))
        act_rate_rms = float(np.sqrt(np.mean(act_rate_sq_buf[i, ar_sl])))

        episodes.append(
            {
                "condition": condition,
                "suite": suite,
                "regime": regime,
                "eval_seed": int(ev_seed),
                "total_s": round(total_s, 2),
                "surv_s": round(steps_done[i] * 0.02, 2),
                "surv_ratio": round((steps_done[i] * 0.02) / total_s, 4),
                "fell": bool(fell[i]),
                "term_reason": term_reason[i],
                "vx_rmse_alive": round(vx_rmse_alive, 5),
                "vy_rmse_alive": round(vy_rmse_alive, 5),
                "wz_rmse_alive": round(wz_rmse_alive, 5),
                "vx_rmse_pen": round(vx_rmse_pen, 5),
                "vy_rmse_pen": round(vy_rmse_pen, 5),
                "wz_rmse_pen": round(wz_rmse_pen, 5),
                "tail_vx_rmse": round(tail_vx_rmse, 5),
                "mean_vx_achieved": round(mean_vx_ach, 5),
                "mean_vy_achieved": round(mean_vy_ach, 5),
                "mean_wz_achieved": round(mean_wz_ach, 5),
                "fwd_overshoot": round(fwd_ov, 5),
                "bwd_overshoot": round(bwd_ov, 5),
                "max_cmd_overshoot": round(max_cmd_ov, 5),
                "start_rise_time_s": None if rise_s is None else round(rise_s, 4),
                "stop_settle_time_s": None if stop_s is None else round(stop_s, 4),
                "start_reach_pct": None if math.isnan(rise_pct) else round(rise_pct, 2),
                "stop_settle_pct": None if math.isnan(stop_pct) else round(stop_pct, 2),
                "max_abs_pitch_deg": round(float(np.max(ap)), 3),
                "p95_abs_pitch_deg": round(float(np.percentile(ap, 95)), 3),
                "p99_abs_pitch_deg": round(float(np.percentile(ap, 99)), 3),
                "max_abs_roll_deg": round(float(np.max(ar)), 3),
                "p95_abs_roll_deg": round(float(np.percentile(ar, 95)), 3),
                "p99_abs_roll_deg": round(float(np.percentile(ar, 99)), 3),
                "min_z_m": round(float(np.min(zs)), 4),
                "p05_z_m": round(float(np.percentile(zs, 5)), 4),
                "foot_width_mean_m": round(float(np.mean(fws)), 4),
                "foot_width_p05_m": round(float(np.percentile(fws, 5)), 4),
                "foot_width_below_d0_pct": round(float(np.mean(fws < Q1_ZERO_JOINT_FOOT_WIDTH_M) * 100.0), 2),
                "bwd_yaw_deg_s": None if bwd_yaw_deg_s is None else round(bwd_yaw_deg_s, 3),
                "action_rate_l2_mean": round(act_rate_l2, 4),
                "action_rate_rms": round(act_rate_rms, 4),
                "peak_torque_nm": round(float(np.max(max_tau_buf[i, :n])), 3),
                "peak_torque_ratio": round(float(np.max(max_tau_ratio_buf[i, :n])), 4),
                "torque_sat_rate_pct": round(float(np.mean(tau_sat_frac_buf[i, :n]) * 100.0), 4),
                "torque_sat_any_step_pct": round(float(np.mean(tau_sat_any_buf[i, :n]) * 100.0), 3),
            }
        )

        if record_trace_seeds and ev_seed in record_trace_seeds:
            idx = np.arange(0, n, trace_stride, dtype=np.int32)
            traces[int(ev_seed)] = {
                "t": (idx * 0.02).astype(np.float32),
                "cmd_vx": cmds[idx, 0].astype(np.float32),
                "cmd_vy": cmds[idx, 1].astype(np.float32),
                "cmd_wz": cmds[idx, 2].astype(np.float32),
                "vx": vx_buf[i, idx].astype(np.float32),
                "vy": vy_buf[i, idx].astype(np.float32),
                "wz": wz_buf[i, idx].astype(np.float32),
                "pitch_deg": pitch_buf[i, idx].astype(np.float32),
                "roll_deg": roll_buf[i, idx].astype(np.float32),
                "z_m": z_buf[i, idx].astype(np.float32),
                "fw_m": fw_buf[i, idx].astype(np.float32),
                "max_tau_nm": max_tau_buf[i, idx].astype(np.float32),
                "tau_sat_pct": (tau_sat_frac_buf[i, idx] * 100.0).astype(np.float32),
                "fell": np.array([1 if fell[i] else 0], dtype=np.int8),
                "surv_s": np.array([steps_done[i] * 0.02], dtype=np.float32),
            }

    return episodes, traces


# ---------------------------------------------------------------------------
# Stage 1 & Stage 2 Task Definitions + Parallel Worker Execution
# ---------------------------------------------------------------------------
def build_stage1_task_list() -> list[tuple[str, str, str]]:
    """Return all (condition, suite, regime) pairs for Stage 1 (5 paired seeds)."""
    tasks: list[tuple[str, str, str]] = []
    # Suite 1: Original 11-regime omnidirectional suite (6 s) across ALL 8 conditions
    for cond in ALL_CONDITIONS:
        for reg in REALSTYLE_EVAL_REGIMES:
            tasks.append((cond, "omni6", reg))
    # Suite 2: 30 s steady-state motion
    for cond in ("unloaded", "rear_pendulum_2p5kg"):
        for reg in ("steady30_fwd05", "steady30_bwd04", "steady30_lat_l", "steady30_lat_r"):
            tasks.append((cond, "steady30", reg))
    for cond in OLD6_CONDITIONS:
        for reg in ("steady30_fwd05", "steady30_bwd04"):
            tasks.append((cond, "steady30", reg))
    # Suite 3: 30 s repeated fwd/bwd start-stop across ALL 8 conditions
    for cond in ALL_CONDITIONS:
        for reg in ("rep30_ss_fwd", "rep30_ss_bwd"):
            tasks.append((cond, "rep30_ss", reg))
    # Suite 4: 60 s continuous omnidirectional switching across ALL 8 conditions
    for cond in ALL_CONDITIONS:
        tasks.append((cond, "omni60", "omni60_switch"))
    # Suite 5: 120 s long-horizon stability on unloaded & target 2.5 kg
    for cond in ("unloaded", "rear_pendulum_2p5kg"):
        for reg in ("long120_mixed", "long120_bwd_stress"):
            tasks.append((cond, "long120", reg))
    return tasks


def build_stage2_task_list() -> list[tuple[str, str, str]]:
    """Critical deployment tasks for expanded 20-seed stress evaluation (informed by Stage 1)."""
    tasks: list[tuple[str, str, str]] = []
    for cond in ("unloaded", "rear_pendulum_2p5kg"):
        tasks.append((cond, "steady30", "steady30_bwd04"))
        tasks.append((cond, "rep30_ss", "rep30_ss_bwd"))
        tasks.append((cond, "rep30_ss", "rep30_ss_fwd"))
        tasks.append((cond, "omni60", "omni60_switch"))
        tasks.append((cond, "long120", "long120_mixed"))
        tasks.append((cond, "long120", "long120_bwd_stress"))
    # Actual hardest old6 dynamics identified in Stage 1
    for cond in ("old6_torso_payload", "old6_friction_high", "old6_arm_payload"):
        tasks.append((cond, "omni60", "omni60_switch"))
    return tasks


def _should_record_traces(condition: str, suite: str, regime: str) -> set[int]:
    if condition in ("unloaded", "rear_pendulum_2p5kg"):
        if suite == "rep30_ss" and regime == "rep30_ss_bwd":
            return set(STAGE1_SEEDS)  # All 5 seeds for backward start-stop velocity envelope!
        if suite in ("omni60", "long120"):
            return {STAGE1_SEEDS[0]}  # Seed 9001 for 60s/120s attitude & pelvis height curves
        if suite == "steady30" and regime == "steady30_bwd04":
            return {STAGE1_SEEDS[0]}
    return set()


def _cpu_ckpt_worker(args: tuple[dict[str, Any], list[tuple[str, str, str]], list[int], str, bool]) -> dict[str, Any]:
    """Run all tasks for ONE checkpoint sequentially on 1 dedicated CPU core (batched over eval_seeds)."""
    spec_d, tasks, eval_seeds, out_prefix, save_traces = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    ckpt_id = spec_d["ckpt_id"]
    group = spec_d["group"]
    train_seed = int(spec_d["train_seed"])
    ckpt_path = Path(spec_d["path"])
    out_json = RAW_DIR / f"{out_prefix}_{ckpt_id}.json"

    t0 = time.perf_counter()
    policy = load_lightweight_policy(ckpt_path, device="cpu")
    cfg = RealStyleSimCfg(enabled=True)

    # Cache compiled MjModels per condition inside this worker
    needed_conds = sorted({c for c, _, _ in tasks})
    model_cache = {c: build_acceptance_mjmodel(c, cfg=cfg, include_visuals=False) for c in needed_conds}

    all_episodes: list[dict[str, Any]] = []
    trace_bundle: dict[str, np.ndarray] = {}

    # Chunk eval_seeds into batches of 5 for optimal CPU cache/SIMD efficiency
    seed_chunks = [eval_seeds[k : k + 5] for k in range(0, len(eval_seeds), 5)]

    for idx, (cond, suite, reg) in enumerate(tasks, 1):
        rec_seeds = _should_record_traces(cond, suite, reg) if save_traces else set()
        for chunk in seed_chunks:
            eps, tr = run_batched_episodes(
                policy,
                model_cache[cond],
                cfg,
                cond,
                suite,
                reg,
                chunk,
                record_trace_seeds=rec_seeds,
            )
            for ep in eps:
                ep["ckpt_id"] = ckpt_id
                ep["group"] = group
                ep["train_seed"] = train_seed
                all_episodes.append(ep)
            for s_k, tdict in tr.items():
                for fk, arr in tdict.items():
                    trace_bundle[f"{cond}__{suite}__{reg}__s{s_k}__{fk}"] = arr

        if idx % 25 == 0 or idx == len(tasks):
            dt = time.perf_counter() - t0
            print(f"  [{out_prefix} | {ckpt_id}] {idx}/{len(tasks)} tasks done ({dt:.1f}s)", flush=True)

    payload = {
        "ckpt_id": ckpt_id,
        "group": group,
        "train_seed": train_seed,
        "ckpt_path": str(ckpt_path),
        "eval_seeds": list(eval_seeds),
        "wall_s": round(time.perf_counter() - t0, 2),
        "n_episodes": len(all_episodes),
        "episodes": all_episodes,
    }
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")

    if trace_bundle:
        TRACE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(TRACE_DIR / f"traces_{ckpt_id}.npz", **trace_bundle)

    return {"ckpt_id": ckpt_id, "n_episodes": len(all_episodes), "wall_s": payload["wall_s"]}


# ---------------------------------------------------------------------------
# Phase 0: Pre-Flight Audit (SHA256, Bit-Equivalence, Old-6 Physics Verification)
# ---------------------------------------------------------------------------
def run_preflight(specs: list[CheckpointSpec]) -> dict[str, Any]:
    print("=== Phase 0: Pre-Flight Checkpoint, Physics & Bit-Equivalence Audit ===", flush=True)
    from q1_supermimic.continual.realstyle_sim import eval_policy_realstyle_closed_loop
    from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {"checkpoints": [], "physics_old6": {}, "bit_equiv": {}}

    for sp in specs:
        assert sp.path.exists(), f"Missing checkpoint: {sp.path}"
        h = hashlib.sha256()
        with sp.path.open("rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        audit["checkpoints"].append(
            {"ckpt_id": sp.ckpt_id, "group": sp.group, "train_seed": sp.train_seed, "path": str(sp.path), "sha256": h.hexdigest()[:16]}
        )
    print(f"  [OK] All {len(specs)} checkpoints verified on disk.", flush=True)

    # Verify old6 physical models match Q1_DR_EVAL_PRESETS mass & friction
    cfg = RealStyleSimCfg(enabled=True)
    m_unl = build_acceptance_mjmodel("unloaded", cfg=cfg)
    base_mass = float(np.sum(m_unl.body_mass))
    for cond in OLD6_CONDITIONS:
        m = build_acceptance_mjmodel(cond, cfg=cfg)
        p = Q1_DR_EVAL_PRESETS[cond[len("old6_") :]]
        expected_add = float(p["torso_mass"]) + float(p["l_arm_mass"]) + float(p["r_arm_mass"]) + float(p["l_leg_mass"]) + float(p["r_leg_mass"])
        actual_add = float(np.sum(m.body_mass)) - base_mass
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground_plane")
        actual_fric = float(m.geom_friction[gid, 0])
        assert abs(actual_add - expected_add) < 1e-4, f"{cond}: mass diff {actual_add} vs {expected_add}"
        assert abs(actual_fric - float(p["friction"])) < 1e-6, f"{cond}: fric diff {actual_fric} vs {p['friction']}"
        audit["physics_old6"][cond] = {
            "total_mass_kg": round(float(np.sum(m.body_mass)), 4),
            "added_mass_kg": round(actual_add, 4),
            "floor_friction": actual_fric,
        }
    print(f"  [OK] All 6 old6 DR physical models verified against Q1_DR_EVAL_PRESETS.", flush=True)

    # Verify bit-equivalence vs eval_policy_realstyle_closed_loop on D_group_10500 (unloaded + rear_pendulum_2p5kg)
    ref_b = load_checkpoint_bundle(DGROUP_10500_CKPT, device="cpu")
    lt_b = load_lightweight_policy(DGROUP_10500_CKPT, device="cpu")
    for cond in ("unloaded", "rear_pendulum_2p5kg"):
        m = build_acceptance_mjmodel(cond, cfg=cfg)
        ref_res = eval_policy_realstyle_closed_loop(
            ref_b, cond, cfg=cfg, regimes=("fwd_05", "bwd_04"), eval_steps=300, seed=9001, device="cpu", cached_model=m
        )
        # Note: eval_policy_realstyle_closed_loop uses seed + ri*131 where ri=0 for fwd_05, ri=1 for bwd_04,
        # while REALSTYLE_EVAL_REGIMES has ri=1 for fwd_05, ri=3 for bwd_04. Compare fwd_05 with seed matching ri=0 -> 9001 - 131
        ep_fwd, _ = run_batched_episodes(lt_b, m, cfg, cond, "omni6", "fwd_05", [9001 - 131])
        ref_f = ref_res["per_regime"]["fwd_05"]
        got_f = ep_fwd[0]
        diff_vx = abs(got_f["vx_rmse_alive"] - ref_f["vx_rmse"])
        diff_surv = abs(got_f["surv_s"] - ref_f["surv_s"])
        assert diff_surv < 1e-6 and diff_vx < 5e-4, f"Mismatch on {cond}: surv {diff_surv}, vx {diff_vx}"
        audit["bit_equiv"][cond] = {
            "ref_surv_s": ref_f["surv_s"],
            "got_surv_s": got_f["surv_s"],
            "ref_vx_rmse": ref_f["vx_rmse"],
            "got_vx_rmse": got_f["vx_rmse_alive"],
            "abs_vx_diff": round(diff_vx, 6),
        }
    print(f"  [OK] Lightweight batched runner matches reference Real-Style evaluator: {audit['bit_equiv']}", flush=True)
    (OUT_ROOT / "preflight_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


# ---------------------------------------------------------------------------
# Phase 2: Ideal GPU Q1VelocityEnv Old-6 DR & Gait-Symmetry Cross-Check
# ---------------------------------------------------------------------------
def run_ideal_old6_gpu(specs: list[CheckpointSpec]) -> dict[str, Any]:
    print("=== Phase 2: Ideal GPU Q1VelocityEnv Old-6 DR & Gait-Symmetry Cross-Check ===", flush=True)
    from finish_phase4_and_rts_seeds import evaluate_gait_and_symmetry_cached
    from run_final_mechanism_validation import _eval_old6
    from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
    from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
    from q1_supermimic.scripts.eval_gait_symmetry import GAIT_SYMMETRY_REGIMES
    from q1_supermimic.scripts.evaluate import load_checkpoint_bundle

    t0 = time.perf_counter()
    device = "cuda:0"
    b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    env_cache = {p: build_shift_eval_env(b_ev.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    regime_names = list(GAIT_SYMMETRY_REGIMES.keys())
    gait_num_envs = len(regime_names) * 4
    gait_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=gait_num_envs,
            physics_dt=b_ev.env_cfg.physics_dt,
            decimation=b_ev.env_cfg.decimation,
            episode_length_s=300 * b_ev.env_cfg.step_dt + 2.0,
            use_ideal_pd=b_ev.env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=b_ev.env_cfg.action_scale,
            action_bound=b_ev.env_cfg.action_bound,
            init_pos_z=b_ev.env_cfg.init_pos_z,
            reward=b_ev.env_cfg.reward,
            dr=Q1DRCfg(enabled=False, eval_preset=None),
        ),
        device=device,
    )
    gait_cmds = torch.zeros((gait_num_envs, 3), device=device)
    for r_i, r_name in enumerate(regime_names):
        gait_cmds[r_i * 4 : (r_i + 1) * 4] = torch.tensor(GAIT_SYMMETRY_REGIMES[r_name], device=device)

    out: dict[str, Any] = {}
    for idx, sp in enumerate(specs, 1):
        pl = torch.load(sp.path, map_location=device, weights_only=False)
        b_ev.actor.load_state_dict(pl["actor"])
        b_ev.dynamics.load_state_dict(pl["dynamics"])
        b_ev.latent_dynamics.load_state_dict(pl["latent_dynamics"])
        b_ev.history_encoder.load_state_dict(pl["history_encoder"])
        b_ev.fast_encoder.load_state_dict(pl["fast_encoder"])
        b_ev.actor.eval(); b_ev.dynamics.eval(); b_ev.latent_dynamics.eval()
        b_ev.history_encoder.eval(); b_ev.fast_encoder.eval()

        old6 = _eval_old6(b_ev, env_cache, device)
        gait = evaluate_gait_and_symmetry_cached(b_ev, gait_env, gait_cmds, device=device, envs_per_regime=4, eval_steps=300)
        out[sp.ckpt_id] = {
            "group": sp.group,
            "train_seed": sp.train_seed,
            "old6_retention": old6,
            "gait_symmetry_unloaded": gait,
        }
        print(
            f"  [Ideal GPU {idx:2d}/{len(specs)}] {sp.ckpt_id:30s} "
            f"old6_vx={old6['old6_mean_vx_rmse']:.4f} old6_fall={old6['old6_mean_fall_pct']:.2f}% "
            f"bwd_yaw={gait['summary']['bwd04_yaw_drift_deg_s']:+.2f}d/s lat_asym={gait['summary']['lateral_vy_asym_pct']:.1f}%",
            flush=True,
        )

    gait_env.close()
    for item in env_cache.values():
        item[0].close()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "ideal_gpu_old6_and_gait.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"=== Ideal GPU Cross-Check Done in {time.perf_counter() - t0:.1f}s ===", flush=True)
    return out


# ---------------------------------------------------------------------------
# Phase 4: Statistical Aggregation, Variance Decomposition & CSV/JSON Export
# ---------------------------------------------------------------------------
def _safe_mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return float(np.mean(clean)) if clean else None


def _safe_std(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return float(np.std(clean, ddof=0)) if clean else None


def _compute_sym_pairs(eps: list[dict[str, Any]], cond: str, suite: str, l_reg: str, r_reg: str) -> list[float]:
    by_seed_l = {e["eval_seed"]: e for e in eps if e["condition"] == cond and e["suite"] == suite and e["regime"] == l_reg}
    by_seed_r = {e["eval_seed"]: e for e in eps if e["condition"] == cond and e["suite"] == suite and e["regime"] == r_reg}
    key = "mean_vy_achieved" if "lat" in l_reg else "mean_wz_achieved"
    out = []
    for s in sorted(set(by_seed_l) & set(by_seed_r)):
        vl = abs(float(by_seed_l[s][key]))
        vr = abs(float(by_seed_r[s][key]))
        out.append(abs(vl - vr) / max(0.5 * (vl + vr), 1e-3) * 100.0)
    return out


def summarize_episodes_block(eps: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize a homogeneous list of episodes (same ckpt, or condition/suite slice)."""
    if not eps:
        return {}
    surv_only = [e for e in eps if not e["fell"]]
    bwd_yaws = [e["bwd_yaw_deg_s"] for e in eps if e["bwd_yaw_deg_s"] is not None]
    bwd_abs_yaws = [abs(v) for v in bwd_yaws]
    return {
        "n_episodes": len(eps),
        "n_fell": sum(1 for e in eps if e["fell"]),
        "fall_rate_pct": round(100.0 * sum(1 for e in eps if e["fell"]) / len(eps), 3),
        "surv_s_mean": round(float(np.mean([e["surv_s"] for e in eps])), 3),
        "surv_ratio_mean": round(float(np.mean([e["surv_ratio"] for e in eps])), 4),
        "vx_rmse_alive": round(float(np.mean([e["vx_rmse_alive"] for e in eps])), 5),
        "vy_rmse_alive": round(float(np.mean([e["vy_rmse_alive"] for e in eps])), 5),
        "wz_rmse_alive": round(float(np.mean([e["wz_rmse_alive"] for e in eps])), 5),
        "vx_rmse_survived_only": round(float(np.mean([e["vx_rmse_alive"] for e in surv_only])), 5) if surv_only else None,
        "vx_rmse_pen": round(float(np.mean([e["vx_rmse_pen"] for e in eps])), 5),
        "vy_rmse_pen": round(float(np.mean([e["vy_rmse_pen"] for e in eps])), 5),
        "wz_rmse_pen": round(float(np.mean([e["wz_rmse_pen"] for e in eps])), 5),
        "tail_vx_rmse": round(float(np.mean([e["tail_vx_rmse"] for e in eps])), 5),
        "fwd_overshoot_max": round(float(np.max([e["fwd_overshoot"] for e in eps])), 5),
        "bwd_overshoot_max": round(float(np.max([e["bwd_overshoot"] for e in eps])), 5),
        "max_cmd_overshoot_mean": round(float(np.mean([e["max_cmd_overshoot"] for e in eps])), 5),
        "start_rise_time_s": (None if _safe_mean([e["start_rise_time_s"] for e in eps]) is None else round(_safe_mean([e["start_rise_time_s"] for e in eps]), 4)),
        "stop_settle_time_s": (None if _safe_mean([e["stop_settle_time_s"] for e in eps]) is None else round(_safe_mean([e["stop_settle_time_s"] for e in eps]), 4)),
        "max_abs_pitch_deg": round(float(np.max([e["max_abs_pitch_deg"] for e in eps])), 2),
        "mean_max_pitch_deg": round(float(np.mean([e["max_abs_pitch_deg"] for e in eps])), 2),
        "p95_abs_pitch_deg": round(float(np.mean([e["p95_abs_pitch_deg"] for e in eps])), 2),
        "p99_abs_pitch_deg": round(float(np.mean([e["p99_abs_pitch_deg"] for e in eps])), 2),
        "max_abs_roll_deg": round(float(np.max([e["max_abs_roll_deg"] for e in eps])), 2),
        "p95_abs_roll_deg": round(float(np.mean([e["p95_abs_roll_deg"] for e in eps])), 2),
        "p99_abs_roll_deg": round(float(np.mean([e["p99_abs_roll_deg"] for e in eps])), 2),
        "min_z_m": round(float(np.min([e["min_z_m"] for e in eps])), 4),
        "p05_z_m": round(float(np.mean([e["p05_z_m"] for e in eps])), 4),
        "foot_width_mean_m": round(float(np.mean([e["foot_width_mean_m"] for e in eps])), 4),
        "foot_width_p05_m": round(float(np.mean([e["foot_width_p05_m"] for e in eps])), 4),
        "foot_width_below_d0_pct": round(float(np.mean([e["foot_width_below_d0_pct"] for e in eps])), 2),
        "bwd_yaw_deg_s": (None if not bwd_yaws else round(float(np.mean(bwd_yaws)), 3)),
        "bwd_abs_yaw_deg_s": (None if not bwd_abs_yaws else round(float(np.mean(bwd_abs_yaws)), 3)),
        "action_rate_l2_mean": round(float(np.mean([e["action_rate_l2_mean"] for e in eps])), 4),
        "action_rate_rms": round(float(np.mean([e["action_rate_rms"] for e in eps])), 4),
        "peak_torque_nm": round(float(np.max([e["peak_torque_nm"] for e in eps])), 3),
        "peak_torque_ratio": round(float(np.max([e["peak_torque_ratio"] for e in eps])), 4),
        "torque_sat_rate_pct": round(float(np.mean([e["torque_sat_rate_pct"] for e in eps])), 4),
        "torque_sat_any_step_pct": round(float(np.mean([e["torque_sat_any_step_pct"] for e in eps])), 3),
    }


def decompose_train_vs_eval_variance(
    eps_by_train_seed: dict[int, list[dict[str, Any]]],
    metric_key: str,
) -> dict[str, Any]:
    """Strictly separate training-seed variance from paired evaluation-seed stochasticity."""
    seed_means: dict[int, float] = {}
    within_eval_vars: list[float] = []
    for ts, eps in sorted(eps_by_train_seed.items()):
        # Aggregate per eval_seed first so each eval_seed is one paired sample
        by_es: dict[int, list[float]] = defaultdict(list)
        for e in eps:
            v = e.get(metric_key)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                by_es[int(e["eval_seed"])].append(float(v))
        es_vals = [float(np.mean(vs)) for _, vs in sorted(by_es.items()) if vs]
        if es_vals:
            seed_means[ts] = float(np.mean(es_vals))
            if len(es_vals) > 1:
                within_eval_vars.append(float(np.var(es_vals, ddof=1)))
    if not seed_means:
        return {"mean": None, "std_train": None, "std_eval": None, "per_train_seed": {}}
    sm_vals = list(seed_means.values())
    return {
        "mean": round(float(np.mean(sm_vals)), 5),
        "std_train": round(float(np.std(sm_vals, ddof=0)), 5) if len(sm_vals) > 1 else 0.0,
        "std_eval": round(float(math.sqrt(np.mean(within_eval_vars))), 5) if within_eval_vars else 0.0,
        "min_train_seed": round(float(np.min(sm_vals)), 5),
        "max_train_seed": round(float(np.max(sm_vals)), 5),
        "per_train_seed": {str(k): round(v, 5) for k, v in seed_means.items()},
    }


def aggregate_all_results(specs: list[CheckpointSpec]) -> dict[str, Any]:
    print("=== Aggregating Full Acceptance Results, Variance Decomposition & CSV Tables ===", flush=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    stage1_eps: list[dict[str, Any]] = []
    stage2_extra_eps: list[dict[str, Any]] = []
    for sp in specs:
        p1 = RAW_DIR / f"stage1_{sp.ckpt_id}.json"
        if p1.exists():
            stage1_eps.extend(json.loads(p1.read_text(encoding="utf-8"))["episodes"])
        p2 = RAW_DIR / f"stage2_{sp.ckpt_id}.json"
        if p2.exists():
            stage2_extra_eps.extend(json.loads(p2.read_text(encoding="utf-8"))["episodes"])

    ideal_gpu_path = RAW_DIR / "ideal_gpu_old6_and_gait.json"
    ideal_gpu = json.loads(ideal_gpu_path.read_text(encoding="utf-8")) if ideal_gpu_path.exists() else {}

    # 1. Write full episode_level.csv (Stage 1 + Stage 2 tagged with `stage`)
    ep_fields = [
        "stage", "group", "ckpt_id", "train_seed", "condition", "suite", "regime", "eval_seed",
        "total_s", "surv_s", "surv_ratio", "fell", "term_reason",
        "vx_rmse_alive", "vy_rmse_alive", "wz_rmse_alive",
        "vx_rmse_pen", "vy_rmse_pen", "wz_rmse_pen", "tail_vx_rmse",
        "mean_vx_achieved", "mean_vy_achieved", "mean_wz_achieved",
        "fwd_overshoot", "bwd_overshoot", "max_cmd_overshoot",
        "start_rise_time_s", "stop_settle_time_s", "start_reach_pct", "stop_settle_pct",
        "max_abs_pitch_deg", "p95_abs_pitch_deg", "p99_abs_pitch_deg",
        "max_abs_roll_deg", "p95_abs_roll_deg", "p99_abs_roll_deg",
        "min_z_m", "p05_z_m", "foot_width_mean_m", "foot_width_p05_m", "foot_width_below_d0_pct",
        "bwd_yaw_deg_s", "action_rate_l2_mean", "action_rate_rms",
        "peak_torque_nm", "peak_torque_ratio", "torque_sat_rate_pct", "torque_sat_any_step_pct",
    ]
    with (TABLE_DIR / "episode_level.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=ep_fields)
        w.writeheader()
        for e in stage1_eps:
            row = {"stage": "stage1_5seed", **{k: e.get(k) for k in ep_fields if k != "stage"}}
            w.writerow(row)
        for e in stage2_extra_eps:
            row = {"stage": "stage2_extra15seed", **{k: e.get(k) for k in ep_fields if k != "stage"}}
            w.writerow(row)

    # 2. Index Stage 1 by (group, train_seed, condition, suite, regime)
    by_ckpt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_group_ts: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in stage1_eps:
        by_ckpt[e["ckpt_id"]].append(e)
        by_group_ts[e["group"]][int(e["train_seed"])].append(e)

    # Add synthetic fell_pct field (0.0 or 100.0) for variance decomposition
    for e in stage1_eps:
        e["fell_pct"] = 100.0 if e["fell"] else 0.0
    for e in stage2_extra_eps:
        e["fell_pct"] = 100.0 if e["fell"] else 0.0

    # 3. Per-seed summary table (per ckpt x condition x suite)
    per_seed_rows: list[dict[str, Any]] = []
    suites_all = ("omni6", "steady30", "rep30_ss", "omni60", "long120")
    for sp in specs:
        ceps = by_ckpt.get(sp.ckpt_id, [])
        for cond in ALL_CONDITIONS:
            for suite in suites_all:
                sub = [e for e in ceps if e["condition"] == cond and e["suite"] == suite]
                if not sub:
                    continue
                s = summarize_episodes_block(sub)
                lat_asym = _compute_sym_pairs(sub, cond, suite, "lat_l" if suite == "omni6" else "steady30_lat_l", "lat_r" if suite == "omni6" else "steady30_lat_r")
                yaw_asym = _compute_sym_pairs(sub, cond, suite, "yaw_p", "yaw_m") if suite == "omni6" else []
                row = {
                    "group": sp.group,
                    "ckpt_id": sp.ckpt_id,
                    "train_seed": sp.train_seed,
                    "condition": cond,
                    "suite": suite,
                    "lat_lr_asym_pct": round(float(np.mean(lat_asym)), 2) if lat_asym else None,
                    "yaw_lr_asym_pct": round(float(np.mean(yaw_asym)), 2) if yaw_asym else None,
                    **s,
                }
                per_seed_rows.append(row)

    if per_seed_rows:
        ps_fields = list(per_seed_rows[0].keys())
        with (TABLE_DIR / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ps_fields)
            w.writeheader()
            w.writerows(per_seed_rows)

    # 4. Per-regime table (group mean + std_train + std_eval for every (group, condition, suite, regime))
    all_csr = sorted({(e["condition"], e["suite"], e["regime"]) for e in stage1_eps})
    per_regime_rows: list[dict[str, Any]] = []
    key_metrics_reg = ("fell_pct", "surv_s", "vx_rmse_alive", "vx_rmse_pen", "vy_rmse_alive", "wz_rmse_alive", "tail_vx_rmse", "max_abs_pitch_deg", "p99_abs_pitch_deg", "min_z_m", "foot_width_mean_m", "bwd_yaw_deg_s", "action_rate_l2_mean", "peak_torque_nm", "torque_sat_rate_pct", "start_rise_time_s", "stop_settle_time_s")
    for grp in CANDIDATE_ORDER:
        if grp not in by_group_ts:
            continue
        for cond, suite, reg in all_csr:
            sub_ts = {
                ts: [e for e in eps if e["condition"] == cond and e["suite"] == suite and e["regime"] == reg]
                for ts, eps in by_group_ts[grp].items()
            }
            if not any(sub_ts.values()):
                continue
            row: dict[str, Any] = {"group": grp, "condition": cond, "suite": suite, "regime": reg, "n_train_seeds": len(sub_ts)}
            for mk in key_metrics_reg:
                vd = decompose_train_vs_eval_variance(sub_ts, mk)
                row[f"{mk}_mean"] = vd["mean"]
                row[f"{mk}_std_train"] = vd["std_train"]
                row[f"{mk}_std_eval"] = vd["std_eval"]
            per_regime_rows.append(row)

    if per_regime_rows:
        pr_fields = list(per_regime_rows[0].keys())
        with (TABLE_DIR / "per_regime.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=pr_fields)
            w.writeheader()
            w.writerows(per_regime_rows)

    # 5. Candidate high-level summary across domains + variance decomposition + Old-6 delta vs Baseline
    domains = {
        "unloaded_all": lambda e: e["condition"] == "unloaded",
        "unloaded_omni6": lambda e: e["condition"] == "unloaded" and e["suite"] == "omni6",
        "unloaded_steady30": lambda e: e["condition"] == "unloaded" and e["suite"] == "steady30",
        "unloaded_rep30_bwd": lambda e: e["condition"] == "unloaded" and e["suite"] == "rep30_ss" and e["regime"] == "rep30_ss_bwd",
        "unloaded_rep30_fwd": lambda e: e["condition"] == "unloaded" and e["suite"] == "rep30_ss" and e["regime"] == "rep30_ss_fwd",
        "unloaded_omni60": lambda e: e["condition"] == "unloaded" and e["suite"] == "omni60",
        "unloaded_long120": lambda e: e["condition"] == "unloaded" and e["suite"] == "long120",
        "unloaded_bwd30": lambda e: e["condition"] == "unloaded" and e["suite"] == "steady30" and e["regime"] == "steady30_bwd04",
        "old6_all": lambda e: e["condition"] in OLD6_CONDITIONS,
        "old6_omni6": lambda e: e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni6",
        "old6_steady30": lambda e: e["condition"] in OLD6_CONDITIONS and e["suite"] == "steady30",
        "old6_rep30_ss": lambda e: e["condition"] in OLD6_CONDITIONS and e["suite"] == "rep30_ss",
        "old6_omni60": lambda e: e["condition"] in OLD6_CONDITIONS and e["suite"] == "omni60",
        "target_all": lambda e: e["condition"] == "rear_pendulum_2p5kg",
        "target_omni6": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "omni6",
        "target_steady30": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "steady30",
        "target_rep30_bwd": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "rep30_ss" and e["regime"] == "rep30_ss_bwd",
        "target_rep30_fwd": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "rep30_ss" and e["regime"] == "rep30_ss_fwd",
        "target_omni60": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "omni60",
        "target_long120": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "long120",
        "target_bwd30": lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["suite"] == "steady30" and e["regime"] == "steady30_bwd04",
        **{f"cond_{c}": (lambda e, cc=c: e["condition"] == cc) for c in ALL_CONDITIONS},
    }

    domain_metrics = (
        "fell_pct", "surv_s", "surv_ratio",
        "vx_rmse_alive", "vx_rmse_pen", "vy_rmse_alive", "wz_rmse_alive", "tail_vx_rmse",
        "fwd_overshoot", "bwd_overshoot", "max_cmd_overshoot",
        "start_rise_time_s", "stop_settle_time_s",
        "max_abs_pitch_deg", "p95_abs_pitch_deg", "p99_abs_pitch_deg",
        "max_abs_roll_deg", "p95_abs_roll_deg", "p99_abs_roll_deg",
        "min_z_m", "p05_z_m",
        "foot_width_mean_m", "foot_width_p05_m", "foot_width_below_d0_pct",
        "bwd_yaw_deg_s",
        "action_rate_l2_mean", "peak_torque_nm", "peak_torque_ratio", "torque_sat_rate_pct", "torque_sat_any_step_pct",
    )

    candidate_summary: dict[str, Any] = {}
    cand_csv_rows: list[dict[str, Any]] = []
    for grp in CANDIDATE_ORDER:
        if grp not in by_group_ts:
            continue
        candidate_summary[grp] = {"n_train_seeds": len(by_group_ts[grp]), "domains": {}, "symmetry": {}}
        for dname, pred in domains.items():
            sub_ts = {ts: [e for e in eps if pred(e)] for ts, eps in by_group_ts[grp].items()}
            dres: dict[str, Any] = {}
            for mk in domain_metrics:
                dres[mk] = decompose_train_vs_eval_variance(sub_ts, mk)
            candidate_summary[grp]["domains"][dname] = dres
            cand_csv_rows.append(
                {
                    "group": grp,
                    "domain": dname,
                    "n_train_seeds": len(sub_ts),
                    **{f"{mk}_mean": dres[mk]["mean"] for mk in ("fell_pct", "surv_ratio", "vx_rmse_alive", "vx_rmse_pen", "vy_rmse_alive", "wz_rmse_alive", "tail_vx_rmse", "bwd_overshoot", "start_rise_time_s", "stop_settle_time_s", "p99_abs_pitch_deg", "max_abs_pitch_deg", "min_z_m", "foot_width_mean_m", "bwd_yaw_deg_s", "action_rate_l2_mean", "peak_torque_nm", "torque_sat_rate_pct")},
                    **{f"{mk}_std_train": dres[mk]["std_train"] for mk in ("fell_pct", "vx_rmse_alive", "vx_rmse_pen", "p99_abs_pitch_deg", "bwd_yaw_deg_s")},
                    **{f"{mk}_std_eval": dres[mk]["std_eval"] for mk in ("fell_pct", "vx_rmse_alive", "vx_rmse_pen", "p99_abs_pitch_deg", "bwd_yaw_deg_s")},
                }
            )
        # Symmetry summary (unloaded & target 6s + 30s)
        for cond in ("unloaded", "rear_pendulum_2p5kg"):
            for suite, lr_pair in (("omni6", ("lat_l", "lat_r")), ("steady30", ("steady30_lat_l", "steady30_lat_r"))):
                per_ts = {}
                for ts, eps in sorted(by_group_ts[grp].items()):
                    vals = _compute_sym_pairs(eps, cond, suite, lr_pair[0], lr_pair[1])
                    if vals:
                        per_ts[str(ts)] = round(float(np.mean(vals)), 2)
                if per_ts:
                    arr = list(per_ts.values())
                    candidate_summary[grp]["symmetry"][f"{cond}_{suite}_lat_asym_pct"] = {
                        "mean": round(float(np.mean(arr)), 2),
                        "std_train": round(float(np.std(arr)), 2) if len(arr) > 1 else 0.0,
                        "per_train_seed": per_ts,
                    }

    if cand_csv_rows:
        with (TABLE_DIR / "candidate_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(cand_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(cand_csv_rows)

    # 6. Exact per-condition Delta vs D_group_10500 Baseline (all 8 conditions!)
    delta_rows: list[dict[str, Any]] = []
    if "D_group_10500" in candidate_summary:
        base_d = candidate_summary["D_group_10500"]["domains"]
        for grp in CANDIDATE_ORDER:
            if grp == "D_group_10500" or grp not in candidate_summary:
                continue
            gd = candidate_summary[grp]["domains"]
            for cond in ALL_CONDITIONS:
                dk = f"cond_{cond}"
                b = base_d[dk]
                g = gd[dk]
                row = {
                    "group": grp,
                    "condition": cond,
                    "delta_fall_pct": round(g["fell_pct"]["mean"] - b["fell_pct"]["mean"], 3),
                    "delta_surv_ratio": round(g["surv_ratio"]["mean"] - b["surv_ratio"]["mean"], 4),
                    "delta_vx_rmse_alive": round(g["vx_rmse_alive"]["mean"] - b["vx_rmse_alive"]["mean"], 5),
                    "delta_vx_rmse_pen": round(g["vx_rmse_pen"]["mean"] - b["vx_rmse_pen"]["mean"], 5),
                    "rel_vx_rmse_pen_pct": round(100.0 * (g["vx_rmse_pen"]["mean"] - b["vx_rmse_pen"]["mean"]) / max(b["vx_rmse_pen"]["mean"], 1e-6), 2),
                    "delta_vy_rmse_alive": round(g["vy_rmse_alive"]["mean"] - b["vy_rmse_alive"]["mean"], 5),
                    "delta_wz_rmse_alive": round(g["wz_rmse_alive"]["mean"] - b["wz_rmse_alive"]["mean"], 5),
                    "delta_p99_pitch_deg": round(g["p99_abs_pitch_deg"]["mean"] - b["p99_abs_pitch_deg"]["mean"], 2),
                    "delta_max_pitch_deg": round(g["max_abs_pitch_deg"]["mean"] - b["max_abs_pitch_deg"]["mean"], 2),
                    "delta_min_z_m": round(g["min_z_m"]["mean"] - b["min_z_m"]["mean"], 4),
                    "delta_foot_width_m": round(g["foot_width_mean_m"]["mean"] - b["foot_width_mean_m"]["mean"], 4),
                    "delta_action_rate_l2": round(g["action_rate_l2_mean"]["mean"] - b["action_rate_l2_mean"]["mean"], 4),
                    "delta_torque_sat_pct": round(g["torque_sat_rate_pct"]["mean"] - b["torque_sat_rate_pct"]["mean"], 4),
                }
                delta_rows.append(row)
        with (TABLE_DIR / "old6_delta_vs_baseline.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(delta_rows[0].keys()))
            w.writeheader()
            w.writerows(delta_rows)

    # 7. Stage 2 Expanded 20-Seed Combined Summary (merge Stage 1 matching tasks + Stage 2 extra 15 seeds)
    stage2_summary: dict[str, Any] = {}
    if stage2_extra_eps:
        s2_tasks_set = set(build_stage2_task_list())
        s2_groups = sorted({e["group"] for e in stage2_extra_eps}, key=lambda x: CANDIDATE_ORDER.index(x))
        combined_s2: list[dict[str, Any]] = []
        for e in stage1_eps:
            if e["group"] in s2_groups and (e["condition"], e["suite"], e["regime"]) in s2_tasks_set:
                combined_s2.append(e)
        combined_s2.extend(stage2_extra_eps)

        s2_by_gts: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for e in combined_s2:
            s2_by_gts[e["group"]][int(e["train_seed"])].append(e)

        s2_csv_rows: list[dict[str, Any]] = []
        for grp in s2_groups:
            stage2_summary[grp] = {"n_train_seeds": len(s2_by_gts[grp]), "n_eval_seeds": 20, "slices": {}}
            slice_defs = [
                ("unloaded_bwd30", lambda e: e["condition"] == "unloaded" and e["regime"] == "steady30_bwd04"),
                ("unloaded_rep30_bwd", lambda e: e["condition"] == "unloaded" and e["regime"] == "rep30_ss_bwd"),
                ("unloaded_rep30_fwd", lambda e: e["condition"] == "unloaded" and e["regime"] == "rep30_ss_fwd"),
                ("unloaded_omni60", lambda e: e["condition"] == "unloaded" and e["regime"] == "omni60_switch"),
                ("unloaded_long120_mixed", lambda e: e["condition"] == "unloaded" and e["regime"] == "long120_mixed"),
                ("unloaded_long120_bwd", lambda e: e["condition"] == "unloaded" and e["regime"] == "long120_bwd_stress"),
                ("target_bwd30", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "steady30_bwd04"),
                ("target_rep30_bwd", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "rep30_ss_bwd"),
                ("target_rep30_fwd", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "rep30_ss_fwd"),
                ("target_omni60", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "omni60_switch"),
                ("target_long120_mixed", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "long120_mixed"),
                ("target_long120_bwd", lambda e: e["condition"] == "rear_pendulum_2p5kg" and e["regime"] == "long120_bwd_stress"),
                ("old6_stress_all", lambda e: e["condition"] in ("old6_torso_payload", "old6_friction_high", "old6_arm_payload")),
                ("old6_torso_omni60", lambda e: e["condition"] == "old6_torso_payload" and e["regime"] == "omni60_switch"),
                ("old6_frichigh_omni60", lambda e: e["condition"] == "old6_friction_high" and e["regime"] == "omni60_switch"),
                ("old6_arm_omni60", lambda e: e["condition"] == "old6_arm_payload" and e["regime"] == "omni60_switch"),
            ]
            for sname, spred in slice_defs:
                sub_ts = {ts: [e for e in eps if spred(e)] for ts, eps in s2_by_gts[grp].items()}
                sres = {
                    mk: decompose_train_vs_eval_variance(sub_ts, mk)
                    for mk in ("fell_pct", "surv_s", "surv_ratio", "vx_rmse_alive", "vx_rmse_pen", "tail_vx_rmse", "bwd_overshoot", "p99_abs_pitch_deg", "max_abs_pitch_deg", "min_z_m", "foot_width_mean_m", "bwd_yaw_deg_s", "action_rate_l2_mean", "peak_torque_nm", "torque_sat_rate_pct")
                }
                stage2_summary[grp]["slices"][sname] = sres
                s2_csv_rows.append(
                    {
                        "group": grp,
                        "slice": sname,
                        "n_train_seeds": len(sub_ts),
                        "n_eval_seeds": 20,
                        **{f"{mk}_mean": sres[mk]["mean"] for mk in ("fell_pct", "surv_s", "vx_rmse_alive", "vx_rmse_pen", "p99_abs_pitch_deg", "min_z_m", "bwd_yaw_deg_s", "torque_sat_rate_pct")},
                        **{f"{mk}_std_train": sres[mk]["std_train"] for mk in ("fell_pct", "vx_rmse_pen", "bwd_yaw_deg_s")},
                        **{f"{mk}_std_eval": sres[mk]["std_eval"] for mk in ("fell_pct", "vx_rmse_pen", "bwd_yaw_deg_s")},
                    }
                )
        with (TABLE_DIR / "expanded_20seed_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(s2_csv_rows[0].keys()))
            w.writeheader()
            w.writerows(s2_csv_rows)

    master = {
        "meta": {
            "stage1_seeds": list(STAGE1_SEEDS),
            "stage2_extra_seeds": list(STAGE2_EXTRA_SEEDS),
            "all_conditions": list(ALL_CONDITIONS),
            "old6_conditions": list(OLD6_CONDITIONS),
            "n_stage1_episodes": len(stage1_eps),
            "n_stage2_extra_episodes": len(stage2_extra_eps),
            "penalized_rmse_formula": "unlived steps filled with e_fall = max(|cmd|, 0.50 m/s) for vx/vy and max(|cmd_wz|, 0.60 rad/s) for wz",
            "torque_saturation_threshold": "max_substep |tau_act_j| >= 0.95 * EFFORT_LIM_CANON_j",
            "termination_rule": "z < 0.25 m OR g_b_z > -0.35 (ZERO periodic resets)",
        },
        "candidate_summary_stage1": candidate_summary,
        "delta_vs_baseline_stage1": delta_rows,
        "expanded_20seed_stage2": stage2_summary,
        "ideal_gpu_old6_and_gait": ideal_gpu,
    }
    (TABLE_DIR / "acceptance_results.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"=== Aggregation complete: {TABLE_DIR / 'acceptance_results.json'} ===", flush=True)
    return master


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="PPO-WM Pre-Deployment Comprehensive Acceptance Suite")
    parser.add_argument(
        "--phase",
        choices=("preflight", "stage1", "ideal_old6", "stage2", "aggregate"),
        required=True,
    )
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument(
        "--stage2-groups",
        nargs="+",
        default=[
            "D_group_10500",
            "WM0-PPO@it60",
            "Joint-RTS-PPO@it60",
            "Joint-RTS-PPO@it120",
            "Joint-Comp-JVP-PPO@it120",
            "Joint-Comp-JVP-BPTT@s40",
        ],
    )
    args = parser.parse_args()

    specs = build_checkpoint_specs()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "preflight":
        run_preflight(specs)
        return

    if args.phase == "ideal_old6":
        run_ideal_old6_gpu(specs)
        return

    if args.phase == "stage1":
        tasks = build_stage1_task_list()
        print(
            f"=== Phase 1 (Stage 1): {len(specs)} ckpts x {len(tasks)} cond-regimes x {len(STAGE1_SEEDS)} paired seeds "
            f"= {len(specs) * len(tasks) * len(STAGE1_SEEDS)} episodes using {args.workers} CPU workers ===",
            flush=True,
        )
        t0 = time.perf_counter()
        job_args = []
        for sp in specs:
            p_out = RAW_DIR / f"stage1_{sp.ckpt_id}.json"
            if p_out.exists():
                print(f"  [RESUME] Skipping already-completed {sp.ckpt_id}", flush=True)
                continue
            job_args.append(
                (
                    {"ckpt_id": sp.ckpt_id, "group": sp.group, "train_seed": sp.train_seed, "path": str(sp.path)},
                    tasks,
                    list(STAGE1_SEEDS),
                    "stage1",
                    True,
                )
            )
        if job_args:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(args.workers, len(job_args))) as pool:
                res = pool.map(_cpu_ckpt_worker, job_args)
            print(f"=== Stage 1 finished in {time.perf_counter() - t0:.1f}s: {res} ===", flush=True)
        return

    if args.phase == "stage2":
        sel_groups = set(args.stage2_groups)
        sel_specs = [sp for sp in specs if sp.group in sel_groups]
        tasks = build_stage2_task_list()
        print(
            f"=== Phase 3 (Stage 2 Expanded +15 Seeds -> 20 Total): {len(sel_specs)} ckpts x {len(tasks)} tasks "
            f"x {len(STAGE2_EXTRA_SEEDS)} extra seeds = {len(sel_specs) * len(tasks) * len(STAGE2_EXTRA_SEEDS)} episodes ===",
            flush=True,
        )
        t0 = time.perf_counter()
        job_args = []
        for sp in sel_specs:
            p_out = RAW_DIR / f"stage2_{sp.ckpt_id}.json"
            if p_out.exists():
                print(f"  [RESUME] Skipping already-completed stage2 {sp.ckpt_id}", flush=True)
                continue
            job_args.append(
                (
                    {"ckpt_id": sp.ckpt_id, "group": sp.group, "train_seed": sp.train_seed, "path": str(sp.path)},
                    tasks,
                    list(STAGE2_EXTRA_SEEDS),
                    "stage2",
                    False,
                )
            )
        if job_args:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=min(args.workers, len(job_args))) as pool:
                res = pool.map(_cpu_ckpt_worker, job_args)
            print(f"=== Stage 2 finished in {time.perf_counter() - t0:.1f}s: {res} ===", flush=True)
        return

    if args.phase == "aggregate":
        aggregate_all_results(specs)
        return


if __name__ == "__main__":
    main()
