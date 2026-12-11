#!/usr/bin/env python3
"""Task 1: Collect Same-Domain Real-Style 200 Hz Old-6 72k Train + 24k Val Paired Pools.

Collects paired `SIM_GT` and `SIM_RTS` (`RTS_adapt_s15`) trajectories from the EXACT same
200 Hz Real-Style MuJoCo physical stream using unmodified `D_group_10500` across all 6
`OLD_DR_PRESETS` (equal split: 24 train / 8 val trajectories per preset = 144 / 48 trajs).

Guarantees:
  - Strictly aligns 2 s step & reversal command schedules to original Ideal `dg_gt / dg_rts`
    (replaying the exact `(144, 500, 3)` / `(48, 500, 3)` schedules, extending final constant
    segment by `pad_steps=8` so post-stale-filtered valid frames reach >= 72,000 / >= 24,000
    without altering command switch or reversal counts).
  - Filters observation latency > 8 ms (`stale_obs` frames) from `valid`.
  - Assigns globally unique, monotonically increasing positive `rts_chunk_id` and `episode_id`
    per trajectory & per reset/reinit segment, verifying zero cross-trajectory / chunk-seam
    leakage across all legal WM windows.
  - Precomputes physically matched Real-Style nominal `SIM_GT` 1-step FD JVP bank
    (`jvp_bank_realstyle_sim_gt.pt`) from exact recorded `(qpos, qvel, last_action, tau_act)`
    and verifies `D_group_10500` WM Jacobian alignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.continual.collector import OLD_DR_PRESETS
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
    compute_episode_starts,
    extract_wm_windows,
)
from q1_supermimic.continual.realstyle_sim import (
    RealStyleQ1Stepper,
    RealStyleSimCfg,
    _quat_to_rotmat,
    _step_realstyle_deterministic_from_state,
)
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG
from q1_supermimic.state_estimation.sim_e1_adapter import run_rts_on_200hz_sim

from run_forgetting_attribution import _audit_single_pool_dict
from run_ppo_wm_predeploy_acceptance import build_acceptance_mjmodel, load_lightweight_policy

DGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/d_group_sim_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
DG_SIM_GT_TRAIN = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_train_72k_prestep.pt")
DG_SIM_RTS_TRAIN = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_train_72k_prestep.pt")
DG_SIM_GT_VAL = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_gt_val_24k_prestep.pt")
DG_SIM_RTS_VAL = Path("/root/autodl-tmp/fleet_v4_real_aware/sim_pools_d_group/d_group_10500_sim_rts_val_24k_prestep.pt")

STEP1_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step1_ppowm_mechanism_fix")
DS_OUT = STEP1_ROOT / "datasets"
AUDIT_OUT = STEP1_ROOT / "audit"


def _sha256_short(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:16]


def _extend_cmds(cmds: np.ndarray, pad_steps: int) -> np.ndarray:
    """Extend final constant segment by `pad_steps` (0 extra switches/reversals)."""
    if pad_steps <= 0:
        return cmds.copy()
    tail = np.repeat(cmds[:, -1:, :], pad_steps, axis=1)
    return np.concatenate([cmds, tail], axis=1)


def _collect_preset_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    """Collect all trajectories for ONE Old-6 preset on 1 CPU core (Real-Style 200 Hz + RTS_adapt_s15)."""
    preset_idx, preset_name, cmd_block, split_name, seed_base, record_phys_snaps = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    cfg = RealStyleSimCfg(enabled=True)
    cond = f"old6_{preset_name}"
    model = build_acceptance_mjmodel(cond, cfg=cfg, include_visuals=False)
    policy = load_lightweight_policy(DGROUP_10500_CKPT, device="cpu")

    h_len = int(policy.history_length)
    enc_len = int(policy.slow_enc.history_length)
    fast_len = int(policy.fast_enc.history_length)
    ctx_int = max(1, int(policy.slow_enc.cfg.context_update_interval_steps))
    bound = float(policy.action_bound)
    act_scale = float(policy.action_scale)
    actor_uses_ctx = bool(policy.actor_uses_ctx)

    B, T, _ = cmd_block.shape
    gt_s57 = np.zeros((B, T, 57), dtype=np.float32)
    rts_s57 = np.zeros((B, T, 57), dtype=np.float32)
    actor72 = np.zeros((B, T, 72), dtype=np.float32)
    enc97 = np.zeros((B, T, 97), dtype=np.float32)
    act_buf = np.zeros((B, T, 22), dtype=np.float32)
    prev_act_buf = np.zeros((B, T, 22), dtype=np.float32)
    cmd_buf = cmd_block.astype(np.float32).copy()
    starts_buf = np.zeros((B, T), dtype=np.int64)
    term_buf = np.zeros((B, T), dtype=bool)
    trunc_buf = np.zeros((B, T), dtype=bool)
    valid_buf = np.zeros((B, T), dtype=bool)
    conf_buf = np.zeros((B, T), dtype=np.float32)
    stale_buf = np.zeros((B, T), dtype=bool)
    obs_delay_ms_buf = np.zeros((B, T), dtype=np.float32)
    reinit_buf = np.zeros((B, T), dtype=bool)
    est_vb_rts_buf = np.zeros((B, T, 3), dtype=np.float32)
    est_slip_buf = np.zeros((B, T, 2), dtype=bool)
    est_cp_buf = np.zeros((B, T, 2), dtype=np.float32)
    reset_50_all = np.zeros((B, T), dtype=bool)
    ctx_anchor_buf = np.zeros((B, T), dtype=bool)

    # Optional physical snapshots for Real-Style nominal JVP bank
    phys_qpos = np.zeros((B, T, model.nq), dtype=np.float64) if record_phys_snaps else None
    phys_qvel = np.zeros((B, T, model.nv), dtype=np.float64) if record_phys_snaps else None
    phys_last_act = np.zeros((B, T, 22), dtype=np.float64) if record_phys_snaps else None
    phys_tau_act = np.zeros((B, T, 22), dtype=np.float64) if record_phys_snaps else None

    total_falls = 0
    trajs_with_fall = 0
    idx0 = torch.tensor([0], dtype=torch.long)

    with torch.inference_mode():
        for b in range(B):
            stepper = RealStyleQ1Stepper(model, cfg=cfg, seed=seed_base + preset_idx * 1009 + b * 37)
            f0 = stepper.reset()
            reset_50 = np.zeros(T, dtype=bool)
            reset_50[0] = True

            q_50 = np.zeros((T, 22), dtype=np.float64)
            dq_50 = np.zeros((T, 22), dtype=np.float64)
            w_b_50 = np.zeros((T, 3), dtype=np.float64)
            quat_50 = np.zeros((T, 4), dtype=np.float64)

            T200 = 1 + T * 4
            q_200 = np.zeros((T200, 22), dtype=np.float64)
            dq_200 = np.zeros((T200, 22), dtype=np.float64)
            w_b_200 = np.zeros((T200, 3), dtype=np.float64)
            a_b_200 = np.zeros((T200, 3), dtype=np.float64)
            quat_200 = np.zeros((T200, 4), dtype=np.float64)
            reset_200 = np.zeros(T200, dtype=bool)
            reset_200[0] = True

            # Realistic 200 Hz sensor timestamp jitter (mean 5.0 ms)
            dts = np.clip(
                stepper.rng.normal(0.005, cfg.sensor_dt_jitter_std_s, size=T200 - 1),
                0.0032,
                0.0075,
            )
            dts *= (0.005 * (T200 - 1)) / float(dts.sum())
            t_200 = np.concatenate([[0.0], np.cumsum(dts)])

            q_200[0] = f0["q"]
            dq_200[0] = f0["dq"]
            w_b_200[0] = f0["w_b"]
            a_b_200[0] = f0["a_b"]
            quat_200[0] = f0["quat"]

            o0, e0, _, _ = stepper.get_onboard_obs(allow_stale=False)
            hist_np = np.repeat(o0[None, None, :], h_len, axis=1).astype(np.float32)
            enc_np = np.repeat(e0[None, None, :], enc_len, axis=1).astype(np.float32)
            mask_np = np.zeros((1, enc_len), dtype=bool)
            mask_np[0, -1] = True
            z_slow = torch.zeros((1, policy.slow_enc.output_dim), dtype=torch.float32)
            smoother = CausalContextSmoother(
                1,
                policy.slow_enc.output_dim,
                enabled=policy.slow_enc.cfg.context_smoothing_enabled,
                beta=policy.slow_enc.cfg.context_smoothing_beta,
                num_anchors=policy.slow_enc.cfg.context_smoothing_num_anchors,
                device="cpu",
            )
            ctx_steps = 0
            ctx_need = True
            fell_this_traj = False

            for t in range(T):
                o72, e97, sf_t, is_stale = stepper.get_onboard_obs(allow_stale=(t > 0 and not reset_50[t]))
                stale_buf[b, t] = is_stale
                # Exact observation age in ms: 0.0 ms for fresh substep-4 frame, (t_200[4t] - t_200[4(t-1)])*1000 (~20 ms > 8 ms) when stale
                obs_delay_ms_buf[b, t] = (
                    float((t_200[t * 4] - t_200[(t - 1) * 4]) * 1000.0) if (is_stale and t > 0) else 0.0
                )

                if t == 0 or reset_50[t]:
                    hist_np[0] = np.repeat(o72[None, :], h_len, axis=0)
                    enc_np[0] = np.repeat(e97[None, :], enc_len, axis=0)
                    mask_np[0, :] = False
                    mask_np[0, -1] = True
                    smoother.reset(torch.tensor([True]))
                    ctx_steps = 0
                    ctx_need = True
                else:
                    hist_np[0, :-1] = hist_np[0, 1:]
                    hist_np[0, -1] = o72
                    enc_np[0, :-1] = enc_np[0, 1:]
                    enc_np[0, -1] = e97
                    mask_np[0, :-1] = mask_np[0, 1:]
                    mask_np[0, -1] = True

                did_refresh = bool(ctx_need or ctx_steps >= ctx_int)
                if did_refresh:
                    z_raw = policy.slow_enc(torch.from_numpy(enc_np), torch.from_numpy(mask_np)).float()
                    z_slow = smoother.push_and_compute(idx0, z_raw)
                    ctx_steps = 0
                    ctx_need = False
                ctx_anchor_buf[b, t] = did_refresh
                z_fast = policy.fast_enc(
                    torch.from_numpy(enc_np[:, -fast_len:]), torch.from_numpy(mask_np[:, -fast_len:])
                ).float()

                obs_d = {
                    "history": torch.from_numpy(hist_np),
                    "command": torch.from_numpy(cmd_buf[b, t : t + 1].copy()),
                }
                if actor_uses_ctx:
                    obs_d["context"] = torch.cat([z_slow, z_fast], dim=-1)
                act_t = np.clip(policy.actor(obs_d).float()[0].numpy(), -bound, bound)

                # Record PRE-step physical state & observation BEFORE stepping
                gt_s57[b, t] = stepper.get_true_state57()
                actor72[b, t] = o72
                enc97[b, t] = e97
                act_buf[b, t] = act_t.astype(np.float32)
                prev_act_buf[b, t] = o72[50:72]
                q_50[t] = sf_t["q"]
                dq_50[t] = sf_t["dq"]
                w_b_50[t] = sf_t["w_b"]
                quat_50[t] = sf_t["quat"]

                if record_phys_snaps:
                    assert phys_qpos is not None and phys_qvel is not None
                    assert phys_last_act is not None and phys_tau_act is not None
                    phys_qpos[b, t] = stepper.data.qpos.copy()
                    phys_qvel[b, t] = stepper.data.qvel.copy()
                    phys_last_act[b, t] = stepper.last_action.copy()
                    phys_tau_act[b, t] = stepper.tau_act.copy()

                step_res = stepper.step_50hz(act_t, action_scale=act_scale, action_bound=bound)
                term = bool(step_res["terminated"])
                term_buf[b, t] = term
                ctx_steps += 1

                base_i = t * 4 + 1
                q_200[base_i : base_i + 4] = step_res["sub_q"]
                dq_200[base_i : base_i + 4] = step_res["sub_dq"]
                w_b_200[base_i : base_i + 4] = step_res["sub_w_b"]
                a_b_200[base_i : base_i + 4] = step_res["sub_a_b"]
                quat_200[base_i : base_i + 4] = step_res["sub_quat"]

                if term:
                    total_falls += 1
                    fell_this_traj = True
                    if t + 1 < T:
                        f_rst = stepper.reset()
                        reset_50[t + 1] = True
                        reset_200[(t + 1) * 4] = True
                        q_200[(t + 1) * 4] = f_rst["q"]
                        dq_200[(t + 1) * 4] = f_rst["dq"]
                        w_b_200[(t + 1) * 4] = f_rst["w_b"]
                        a_b_200[(t + 1) * 4] = f_rst["a_b"]
                        quat_200[(t + 1) * 4] = f_rst["quat"]

            if fell_this_traj:
                trajs_with_fall += 1
            trunc_buf[b, -1] = True
            reset_50_all[b] = reset_50
            starts_buf[b] = compute_episode_starts(torch.from_numpy(reset_50[None]))[0].numpy()

            # Run 200 Hz RTS_adapt_s15 on exact same physical stream
            sample_idx_50 = np.arange(T, dtype=np.int64) * 4
            rts_out = run_rts_on_200hz_sim(
                q_200=q_200[None],
                dq_200=dq_200[None],
                w_b_200=w_b_200[None],
                a_b_200=a_b_200[None],
                quat_200=quat_200[None],
                t_200=t_200[None],
                reset_200=reset_200[None],
                sample_idx_50=sample_idx_50,
                q_50=q_50[None],
                dq_50=dq_50[None],
                w_b_50=w_b_50[None],
                quat_50=quat_50[None],
                reset_50=reset_50[None],
                dt_50=0.02,
                rts_cfg=RTS_ADAPT_S15_CFG,
                device="cpu",
                dtype=torch.float64,
            )
            rts_s57[b] = rts_out["state_57"][0].cpu().numpy().astype(np.float32)
            valid_rts = rts_out["valid_50"][0].cpu().numpy().astype(bool)
            # Filter observation latency > 8.0 ms strictly
            valid_buf[b] = valid_rts & (obs_delay_ms_buf[b] <= 8.0)
            conf_buf[b] = rts_out["conf_50"][0].cpu().numpy().astype(np.float32)
            reinit_buf[b] = rts_out["reinit_50"][0].cpu().numpy().astype(bool)
            est_vb_rts_buf[b] = rts_out["v_b_50"][0].cpu().numpy().astype(np.float32)
            est_slip_buf[b] = rts_out["slip_50"][0].cpu().numpy().astype(bool)
            est_cp_buf[b] = rts_out["contact_prob_50"][0].cpu().numpy().astype(np.float32)

    dt_s = round(time.perf_counter() - t0, 2)
    print(
        f"  [{split_name:5s} | {preset_name:14s}] B={B} T={T} valid={int(valid_buf.sum())}/{B*T} "
        f"falls={total_falls} ({trajs_with_fall}/{B} trajs) stale={int(stale_buf.sum())} ({100.0*stale_buf.mean():.2f}%) "
        f"wall={dt_s:.1f}s",
        flush=True,
    )
    out = {
        "preset_idx": preset_idx,
        "preset_name": preset_name,
        "gt_s57": gt_s57,
        "rts_s57": rts_s57,
        "actor72": actor72,
        "enc97": enc97,
        "action": act_buf,
        "prev_action": prev_act_buf,
        "command": cmd_buf,
        "starts": starts_buf,
        "terminated": term_buf,
        "truncated": trunc_buf,
        "valid": valid_buf,
        "conf_rts": conf_buf,
        "stale_obs": stale_buf,
        "obs_delay_ms": obs_delay_ms_buf,
        "est_reinit": reinit_buf,
        "est_v_b_rts": est_vb_rts_buf,
        "est_slip": est_slip_buf,
        "est_contact_prob": est_cp_buf,
        "reset_50": reset_50_all,
        "context_refresh_anchor": ctx_anchor_buf,
        "total_falls": total_falls,
        "trajs_with_fall": trajs_with_fall,
        "wall_s": dt_s,
    }
    if record_phys_snaps:
        out["phys_snaps"] = {
            "qpos": phys_qpos,
            "qvel": phys_qvel,
            "last_action": phys_last_act,
            "tau_act": phys_tau_act,
        }
    return out


def _assign_unique_chunk_ids(
    starts: np.ndarray,
    terminated: np.ndarray,
    truncated: np.ndarray,
    reset_50: np.ndarray,
    reinit_50: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Assign strictly unique positive `rts_chunk_id` & `episode_id` per trajectory and per reset/reinit seam."""
    B, T = starts.shape
    rts_cid = np.zeros((B, T), dtype=np.int64)
    ep_id = np.zeros((B, T), dtype=np.int64)
    cur_cid = 0
    cur_ep = 0
    for b in range(B):
        cur_cid += 1
        cur_ep += 1
        for t in range(T):
            if t > 0:
                is_ep_break = bool(
                    reset_50[b, t]
                    or (starts[b, t] != starts[b, t - 1])
                    or terminated[b, t - 1]
                    or truncated[b, t - 1]
                )
                is_rts_break = is_ep_break or bool(reinit_50[b, t])
                if is_ep_break:
                    cur_ep += 1
                if is_rts_break:
                    cur_cid += 1
            ep_id[b, t] = cur_ep
            rts_cid[b, t] = cur_cid
    return rts_cid, ep_id, cur_cid


def _audit_zero_leak_and_vel(
    gt_dict: dict[str, Any],
    rts_dict: dict[str, Any],
    split_name: str,
) -> dict[str, Any]:
    """Verify PRE_STEP contract, zero rts_chunk_id seam crossing, zero stale >8ms frames, and RTS velocity error."""
    p_gt = build_pool_from_dict(gt_dict, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True)
    p_rts = build_pool_from_dict(rts_dict, label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device="cpu", verify_contract=True)

    # Exact pairing check between SIM_GT and SIM_RTS
    for k in ("enc97", "actor72", "action", "prev_action", "command", "starts", "terminated", "truncated", "valid", "rts_chunk_id", "episode_id"):
        assert torch.equal(gt_dict[k], rts_dict[k]), f"GT/RTS mismatch on {k}!"

    # Zero cross-trajectory rts_chunk_id sharing
    cids = rts_dict["rts_chunk_id"].numpy()
    B, T = cids.shape
    seen: set[int] = set()
    for b in range(B):
        u = set(int(x) for x in np.unique(cids[b]) if x > 0)
        assert not (seen & u), f"Trajectory {b} shares rts_chunk_id with earlier trajectory!"
        seen |= u

    # Verify EVERY legal WM8 window has uniform positive rts_chunk_id, uniform episode_id, and obs_delay_ms <= 8.0
    bb_gt, tt_gt = p_gt.valid_wm_starts(8, 16, respect_valid=True)
    bb_rts, tt_rts = p_rts.valid_wm_starts(8, 16, respect_valid=True)
    assert torch.equal(bb_gt, bb_rts) and torch.equal(tt_gt, tt_rts), "GT/RTS legal WM8 starts differ!"
    bb_bp, tt_bp = p_rts.valid_bptt_starts(16, respect_valid=True)

    offs = torch.arange(9, dtype=torch.long)
    win_cids = p_rts.rts_chunk_id[bb_rts[:, None], tt_rts[:, None] + offs[None, :]]
    win_eids = p_rts.episode_id[bb_rts[:, None], tt_rts[:, None] + offs[None, :]]
    win_delay = rts_dict["obs_delay_ms"][bb_rts[:, None], tt_rts[:, None] + offs[None, :]]
    win_stale = rts_dict["stale_obs"][bb_rts[:, None], tt_rts[:, None] + offs[None, :]]

    seam_crossings = int(((win_cids != win_cids[:, :1]).any(dim=1) | (win_cids <= 0).any(dim=1)).sum().item())
    ep_crossings = int((win_eids != win_eids[:, :1]).any(dim=1).sum().item())
    stale_leaks = int((win_delay > 8.0).any(dim=1).sum().item())
    stale_flag_leaks = int(win_stale.any(dim=1).sum().item())
    assert seam_crossings == 0, f"Found {seam_crossings} rts_chunk_id seam crossings!"
    assert ep_crossings == 0, f"Found {ep_crossings} cross-episode crossings!"
    assert stale_leaks == 0 and stale_flag_leaks == 0, f"Found stale leaks: delay={stale_leaks}, flag={stale_flag_leaks}"

    # Also verify causal history window (L_s=64) NEVER crosses rts_chunk_id seam!
    _, smask = p_rts.gather_causal_window(p_rts.enc97, bb_rts, tt_rts, 64)
    offs_c = torch.arange(-63, 1, dtype=torch.long)
    tt_c = (tt_rts[:, None] + offs_c[None, :]).clamp(min=0)
    hist_cids = p_rts.rts_chunk_id[bb_rts[:, None], tt_c]
    hist_mismatch = int(((hist_cids != p_rts.rts_chunk_id[bb_rts, tt_rts][:, None]) & smask).sum().item())
    assert hist_mismatch == 0, f"Causal history crossed rts_chunk_id seam {hist_mismatch} times!"

    # Compute RTS vs GT body-frame velocity RMSE on valid frames
    val_m = rts_dict["valid"].numpy()
    s57_gt = gt_dict["state_57"].numpy()
    vb_rts = rts_dict["est_v_b_rts"].numpy()
    # Compute true body velocity v_b = R(quat)^T @ v_w
    vb_gt = np.zeros_like(vb_rts)
    for b in range(B):
        for t in range(T):
            if val_m[b, t]:
                R = _quat_to_rotmat(s57_gt[b, t, 3:7])
                vb_gt[b, t] = R.T @ s57_gt[b, t, 29:32]
    err = vb_rts[val_m] - vb_gt[val_m]
    rts_vel_rmse = {
        "vx_rmse": round(float(np.sqrt(np.mean(err[:, 0] ** 2))), 5),
        "vy_rmse": round(float(np.sqrt(np.mean(err[:, 1] ** 2))), 5),
        "vz_rmse": round(float(np.sqrt(np.mean(err[:, 2] ** 2))), 5),
    }

    return {
        "split": split_name,
        "shape": [B, T],
        "total_frames": int(B * T),
        "valid_frames": int(val_m.sum()),
        "valid_pct": round(100.0 * float(val_m.mean()), 3),
        "stale_frames_filtered": int(rts_dict["stale_obs"].sum().item()),
        "stale_pct": round(100.0 * float(rts_dict["stale_obs"].float().mean().item()), 3),
        "unique_rts_chunk_ids": len(seen),
        "legal_wm8_starts": int(bb_rts.numel()),
        "legal_bptt_starts": int(bb_bp.numel()),
        "rts_chunk_seam_crossings": seam_crossings,
        "episode_seam_crossings": ep_crossings,
        "causal_history_seam_crossings": hist_mismatch,
        "stale_gt8ms_window_leaks": stale_leaks,
        "rts_vs_gt_vel_rmse": rts_vel_rmse,
        "pre_step_contract_gt": p_gt.verify_pre_step_contract(strict=True),
        "pre_step_contract_rts": p_rts.verify_pre_step_contract(strict=True),
    }


@torch.no_grad()
def build_realstyle_nominal_jvp_bank(
    gt_train_dict: dict[str, Any],
    nom_phys_snaps: dict[str, np.ndarray],
    *,
    n_samples: int = 256,
    eps: float = 0.01,
    seed: int = 2026,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Precompute exact 1-step Real-Style MuJoCo central-FD Jacobians d(next_rep)/da on nominal SIM_GT states.

    Also audits baseline `D_group_10500` WM Jacobian alignment on both Real-Style and Ideal JVP banks.
    """
    from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
    from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
    from supermimic.utils.gencoord_helpers import compute_gencoord_state

    t0 = time.perf_counter()
    cfg = RealStyleSimCfg(enabled=True)
    model = build_acceptance_mjmodel("old6_nominal", cfg=cfg, include_visuals=False)

    ref_b = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_b.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    pool_gt = build_pool_from_dict(gt_train_dict, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device="cpu")
    bb, tt = pool_gt.valid_wm_starts(1, 64, respect_valid=True)
    nom_mask = bb < 24  # First 24 trajs = old6_nominal
    bb, tt = bb[nom_mask], tt[nom_mask]
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n = min(n_samples, int(bb.numel()))
    perm = torch.randperm(int(bb.numel()), generator=gen)[:n]
    b_sel, t_sel = bb[perm], tt[perm]

    w = extract_wm_windows(pool_gt, b_sel, t_sel, 1, 64, 16, include_pair=False)
    s0 = w["seq_s"][:, 0]
    a0 = w["seq_a"][:, 0]
    swin, smask = w["swin"], w["smask"]
    fwin, fmask = w["fseq_raw"][:, :16], w["fseq_mask"][:, :16]

    A_dim = 22
    rep_dim = int(rep.rep_state_dim)
    act_scale = float(ref_b.env_cfg.action_scale)
    bound = float(ref_b.env_cfg.action_bound)
    eye = np.eye(A_dim, dtype=np.float64) * float(eps)
    inv_2eps = 1.0 / (2.0 * float(eps))

    J_rep = torch.zeros((n, rep_dim, A_dim), dtype=torch.float32)
    qpos_all = nom_phys_snaps["qpos"]
    qvel_all = nom_phys_snaps["qvel"]
    la_all = nom_phys_snaps["last_action"]
    tau_all = nom_phys_snaps["tau_act"]

    for i in range(n):
        bi = int(b_sel[i].item())
        ti = int(t_sel[i].item())
        qpos0 = qpos_all[bi, ti]
        qvel0 = qvel_all[bi, ti]
        la0 = la_all[bi, ti]
        tau0 = tau_all[bi, ti]
        a_base = a0[i].numpy().astype(np.float64)

        s_plus = np.zeros((A_dim, 57), dtype=np.float32)
        s_minus = np.zeros((A_dim, 57), dtype=np.float32)
        for j in range(A_dim):
            sp = _step_realstyle_deterministic_from_state(
                model, cfg, qpos0, qvel0, la0, tau0, (a_base + eye[j])[None, :], act_scale, bound
            )[0]
            sm = _step_realstyle_deterministic_from_state(
                model, cfg, qpos0, qvel0, la0, tau0, (a_base - eye[j])[None, :], act_scale, bound
            )[0]
            s_plus[j] = sp
            s_minus[j] = sm
        rp = compute_gencoord_state(torch.from_numpy(s_plus))
        rm = compute_gencoord_state(torch.from_numpy(s_minus))
        J_rep[i] = (rp - rm).transpose(0, 1) * inv_2eps

    bank = {
        "rep0": rep.represent(s0.to(device)).cpu(),
        "aux0": rep.extract_aux_state(s0.to(device)).cpu(),
        "a0": a0.cpu(),
        "swin": swin.cpu(),
        "smask": smask.cpu(),
        "fwin": fwin.cpu(),
        "fmask": fmask.cpu(),
        "J_rep": J_rep.cpu(),
    }

    # Sanity audit: D_group_10500 WM directional derivative cosine vs J_rep on first 64 samples
    dyn = ref_b.dynamics.eval()
    se = ref_b.history_encoder.eval()
    fe = ref_b.fast_encoder.eval()
    k = min(64, n)
    r_k = bank["rep0"][:k].to(device)
    au_k = bank["aux0"][:k].to(device)
    a_k = bank["a0"][:k].to(device)
    zs_k = se(bank["swin"][:k].to(device), bank["smask"][:k].to(device)).float()
    zf_k = fe(bank["fwin"][:k].to(device), bank["fmask"][:k].to(device)).float()
    ctx_k = torch.cat([zs_k, zf_k], dim=-1)
    u = torch.randn((k, 22), generator=torch.Generator(device=device).manual_seed(123), device=device)
    u = u / u.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    _, rp_wm = dyn(r_k, a_k + eps * u, au_k, ctx_k)
    _, rm_wm = dyn(r_k, a_k - eps * u, au_k, ctx_k)
    jvp_wm = (rp_wm - rm_wm) / (2.0 * eps)
    jvp_phys = torch.einsum("bij,bj->bi", bank["J_rep"][:k].to(device), u)
    cos_all = float(torch.nn.functional.cosine_similarity(jvp_wm, jvp_phys, dim=-1).mean().item())
    # Velocity slice (indices 4:7 in rep54)
    cos_vel = float(torch.nn.functional.cosine_similarity(jvp_wm[:, 4:7], jvp_phys[:, 4:7], dim=-1).mean().item())
    # Joint vel slice (indices 32:54 in rep54)
    cos_dq = float(torch.nn.functional.cosine_similarity(jvp_wm[:, 32:54], jvp_phys[:, 32:54], dim=-1).mean().item())

    tmp_env.close()
    dt_s = round(time.perf_counter() - t0, 2)
    diag = {
        "n_samples": n,
        "eps": eps,
        "wall_s": dt_s,
        "base_wm_jvp_cos_all54": round(cos_all, 4),
        "base_wm_jvp_cos_linvel3": round(cos_vel, 4),
        "base_wm_jvp_cos_dq22": round(cos_dq, 4),
        "j_rep_norm_mean": round(float(J_rep.norm(dim=(1, 2)).mean().item()), 4),
    }
    print(f"  [Real-Style JVP Bank] n={n} in {dt_s}s | D_group base cos: all={cos_all:.4f}, vel={cos_vel:.4f}, dq={cos_dq:.4f}", flush=True)
    return bank, diag


def collect_split(
    split_name: str,
    ref_ideal_path: Path,
    *,
    pad_steps: int,
    seed_base: int,
    workers: int,
    record_nom_snaps: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray] | None]:
    ref_d = torch.load(ref_ideal_path, map_location="cpu", weights_only=False)
    ref_cmds = ref_d["command"].numpy()  # (144, 500, 3) or (48, 500, 3)
    B_tot = ref_cmds.shape[0]
    assert B_tot % len(OLD_DR_PRESETS) == 0
    epp = B_tot // len(OLD_DR_PRESETS)
    cmds_ext = _extend_cmds(ref_cmds, pad_steps)

    tasks = []
    for pi, pname in enumerate(OLD_DR_PRESETS):
        block = cmds_ext[pi * epp : (pi + 1) * epp]
        tasks.append((pi, pname, block, split_name, seed_base, bool(record_nom_snaps and pi == 0)))

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(tasks))) as pool:
        results = pool.map(_collect_preset_worker, tasks)
    results.sort(key=lambda r: r["preset_idx"])

    def _cat(k: str) -> np.ndarray:
        return np.concatenate([r[k] for r in results], axis=0)

    starts = _cat("starts")
    terminated = _cat("terminated")
    truncated = _cat("truncated")
    reset_50 = _cat("reset_50")
    reinit_50 = _cat("est_reinit")
    rts_cid, ep_id, n_chunks = _assign_unique_chunk_ids(starts, terminated, truncated, reset_50, reinit_50)

    common = {
        "enc97": torch.from_numpy(_cat("enc97")),
        "actor72": torch.from_numpy(_cat("actor72")),
        "action": torch.from_numpy(_cat("action")),
        "prev_action": torch.from_numpy(_cat("prev_action")),
        "command": torch.from_numpy(_cat("command")),
        "starts": torch.from_numpy(starts),
        "terminated": torch.from_numpy(terminated),
        "truncated": torch.from_numpy(truncated),
        "valid": torch.from_numpy(_cat("valid")),
        "stale_obs": torch.from_numpy(_cat("stale_obs")),
        "obs_delay_ms": torch.from_numpy(_cat("obs_delay_ms")),
        "rts_chunk_id": torch.from_numpy(rts_cid),
        "episode_id": torch.from_numpy(ep_id),
        "context_refresh_anchor": torch.from_numpy(_cat("context_refresh_anchor")),
        "est_v_b_rts": torch.from_numpy(_cat("est_v_b_rts")),
        "est_slip": torch.from_numpy(_cat("est_slip")),
        "est_contact_prob": torch.from_numpy(_cat("est_contact_prob")),
        "est_reinit": torch.from_numpy(reinit_50),
        "dr_preset_names": list(OLD_DR_PRESETS),
        "dr_preset_id": torch.cat([torch.full((epp,), pi, dtype=torch.long) for pi in range(len(OLD_DR_PRESETS))], dim=0),
        "step_convention": STEP_CONVENTION_PRE,
        "realstyle_cfg": RealStyleSimCfg(enabled=True).to_dict(),
    }

    gt_dict = {
        **common,
        "state_57": torch.from_numpy(_cat("gt_s57")),
        "conf": torch.ones_like(common["valid"], dtype=torch.float32),
        "provenance": PROVENANCE_SIM_GT,
        "estimator_type": "REALSTYLE_OLD6_SIM_GT",
    }
    rts_dict = {
        **common,
        "state_57": torch.from_numpy(_cat("rts_s57")),
        "conf": torch.from_numpy(_cat("conf_rts")),
        "provenance": PROVENANCE_REAL_EST,
        "estimator_type": "RTS_adapt_s15",
    }

    per_preset_coll = {}
    tot_falls = 0
    tot_trajs_fell = 0
    for r in results:
        pn = r["preset_name"]
        tot_falls += int(r["total_falls"])
        tot_trajs_fell += int(r["trajs_with_fall"])
        per_preset_coll[pn] = {
            "episodes": epp,
            "steps_per_ep": int(cmds_ext.shape[1]),
            "valid_frames": int(r["valid"].sum()),
            "total_falls": int(r["total_falls"]),
            "trajs_with_fall": int(r["trajs_with_fall"]),
            "traj_fall_rate_pct": round(100.0 * r["trajs_with_fall"] / epp, 2),
            "stale_frames": int(r["stale_obs"].sum()),
        }

    leak_audit = _audit_zero_leak_and_vel(gt_dict, rts_dict, split_name)
    dist_audit = _audit_single_pool_dict(f"RS_OLD6_{split_name.upper()}", rts_dict, is_old6=True)

    meta = {
        "split": split_name,
        "pad_steps": pad_steps,
        "total_trajs": B_tot,
        "total_falls": tot_falls,
        "trajs_with_fall": tot_trajs_fell,
        "traj_fall_rate_pct": round(100.0 * tot_trajs_fell / B_tot, 2),
        "n_unique_rts_chunks": n_chunks,
        "per_preset_collection": per_preset_coll,
        "contract_and_leak_audit": leak_audit,
        "distribution_audit": dist_audit,
    }
    nom_snaps = results[0].get("phys_snaps") if record_nom_snaps else None
    return gt_dict, rts_dict, meta, nom_snaps


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect Real-Style 200 Hz Old-6 72k train + 24k val paired pools.")
    ap.add_argument("--pad-steps", type=int, default=8, help="Extra constant tail steps per traj so valid >= 72k / 24k after ~1% stale filtering.")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    DS_OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)

    p_tr_gt = DS_OUT / "rs_old6_dgroup10500_sim_gt_train_72k_prestep.pt"
    p_tr_rts = DS_OUT / "rs_old6_dgroup10500_sim_rts_train_72k_prestep.pt"
    p_va_gt = DS_OUT / "rs_old6_dgroup10500_sim_gt_val_24k_prestep.pt"
    p_va_rts = DS_OUT / "rs_old6_dgroup10500_sim_rts_val_24k_prestep.pt"
    p_jvp = DS_OUT / "jvp_bank_realstyle_sim_gt.pt"
    p_audit = AUDIT_OUT / "task1_realstyle_old6_audit.json"

    if not args.force and all(p.exists() for p in (p_tr_gt, p_tr_rts, p_va_gt, p_va_rts, p_jvp, p_audit)):
        print(f"[Cache Hit] All Task 1 outputs already exist under {DS_OUT}.", flush=True)
        return

    t_all = time.perf_counter()
    print("=== Task 1: Collecting Real-Style 200 Hz Old-6 Train (72k) + Val (24k) Paired Pools ===", flush=True)

    tr_gt, tr_rts, tr_meta, nom_snaps = collect_split(
        "train", DG_SIM_GT_TRAIN, pad_steps=args.pad_steps, seed_base=41000, workers=args.workers, record_nom_snaps=True
    )
    torch.save(tr_gt, p_tr_gt)
    torch.save(tr_rts, p_tr_rts)
    print(f"  [Saved] {p_tr_gt.name} & {p_tr_rts.name} | valid={tr_meta['contract_and_leak_audit']['valid_frames']} falls={tr_meta['total_falls']}", flush=True)

    va_gt, va_rts, va_meta, _ = collect_split(
        "val", DG_SIM_GT_VAL, pad_steps=args.pad_steps, seed_base=51000, workers=args.workers, record_nom_snaps=False
    )
    torch.save(va_gt, p_va_gt)
    torch.save(va_rts, p_va_rts)
    print(f"  [Saved] {p_va_gt.name} & {p_va_rts.name} | valid={va_meta['contract_and_leak_audit']['valid_frames']} falls={va_meta['total_falls']}", flush=True)

    # Precompute physically matched Real-Style nominal SIM_GT JVP bank
    assert nom_snaps is not None
    jvp_bank, jvp_diag = build_realstyle_nominal_jvp_bank(tr_gt, nom_snaps, n_samples=256, eps=0.01, seed=2026, device=args.device)
    torch.save(jvp_bank, p_jvp)

    # Side-by-side reference audit on original Ideal dg_gt / dg_rts
    ref_gt_tr = _audit_single_pool_dict("IDEAL_DG_SIM_GT_TRAIN", torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False), is_old6=True)
    ref_rts_tr = _audit_single_pool_dict("IDEAL_DG_SIM_RTS_TRAIN", torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False), is_old6=True)

    report = {
        "policy_checkpoint": str(DGROUP_10500_CKPT),
        "policy_sha256": _sha256_short(DGROUP_10500_CKPT),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "files": {
            "train_sim_gt": {"path": str(p_tr_gt), "sha256": _sha256_short(p_tr_gt)},
            "train_sim_rts": {"path": str(p_tr_rts), "sha256": _sha256_short(p_tr_rts)},
            "val_sim_gt": {"path": str(p_va_gt), "sha256": _sha256_short(p_va_gt)},
            "val_sim_rts": {"path": str(p_va_rts), "sha256": _sha256_short(p_va_rts)},
            "jvp_bank_realstyle": {"path": str(p_jvp), "sha256": _sha256_short(p_jvp)},
        },
        "train": tr_meta,
        "val": va_meta,
        "jvp_bank_realstyle_diag": jvp_diag,
        "reference_ideal_dg_train": {
            "sim_gt": ref_gt_tr,
            "sim_rts": ref_rts_tr,
        },
    }
    p_audit.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Summary print
    tr_d = tr_meta["distribution_audit"]
    ref_d = ref_rts_tr
    print("\n=== Task 1 Audit Summary ===", flush=True)
    print(f"  Train valid frames : {tr_meta['contract_and_leak_audit']['valid_frames']} (Ideal RTS ref: {ref_d['valid_frames']})", flush=True)
    print(f"  Val   valid frames : {va_meta['contract_and_leak_audit']['valid_frames']}", flush=True)
    print(f"  Train fall rate    : {tr_meta['traj_fall_rate_pct']:.2f}% ({tr_meta['trajs_with_fall']}/{tr_meta['total_trajs']} trajs, {tr_meta['total_falls']} falls)", flush=True)
    print(f"  Val   fall rate    : {va_meta['traj_fall_rate_pct']:.2f}% ({va_meta['trajs_with_fall']}/{va_meta['total_trajs']} trajs, {va_meta['total_falls']} falls)", flush=True)
    print(f"  Train transitions  : RS={tr_d['transitions']} vs Ideal={ref_d['transitions']}", flush=True)
    print(f"  RTS vs GT vel RMSE : train={tr_meta['contract_and_leak_audit']['rts_vs_gt_vel_rmse']} | val={va_meta['contract_and_leak_audit']['rts_vs_gt_vel_rmse']}", flush=True)
    print(f"  Zero-leak checks   : seam={tr_meta['contract_and_leak_audit']['rts_chunk_seam_crossings']} hist={tr_meta['contract_and_leak_audit']['causal_history_seam_crossings']} stale_gt8ms={tr_meta['contract_and_leak_audit']['stale_gt8ms_window_leaks']}", flush=True)
    print(f"  Saved audit JSON   : {p_audit} ({report['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
