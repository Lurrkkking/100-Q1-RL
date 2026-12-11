#!/usr/bin/env python3
"""Step 2 Task 4.3: Collect Paired Real-Style 200 Hz Old-6 72k Train + 24k Val Pools & JVP Bank for E_group_10500.

Exports to `/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/datasets/`:
  - `e_group_10500_realstyle_sim_gt_train_72k_prestep.pt`
  - `e_group_10500_realstyle_sim_rts_train_72k_prestep.pt`
  - `e_group_10500_realstyle_sim_gt_val_24k_prestep.pt`
  - `e_group_10500_realstyle_sim_rts_val_24k_prestep.pt`
  - `e_group_10500_jvp_bank_realstyle_sim_gt.pt`
And audit JSON:
  - `/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/audit/task4_e_group_72k_pool_audit.json`

Strictly aligns 2 s step & reversal command schedules to original `dg_gt / dg_rts`,
filters `> 8 ms` stale observation frames, enforces zero `rts_chunk_id` / episode / causal-history
seam leakage, and audits `E_group_10500` base WM Jacobian cosine on the Real-Style JVP bank.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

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
    _step_realstyle_deterministic_from_state,
)
from q1_supermimic.state_estimation.rts_smoother import RTS_ADAPT_S15_CFG
from q1_supermimic.state_estimation.sim_e1_adapter import run_rts_on_200hz_sim

from collect_realstyle_old6_pool import (
    DG_SIM_GT_TRAIN,
    DG_SIM_GT_VAL,
    DG_SIM_RTS_TRAIN,
    _audit_zero_leak_and_vel,
    _extend_cmds,
    _sha256_short,
)
from run_forgetting_attribution import _audit_single_pool_dict
from run_ppo_wm_predeploy_acceptance import build_acceptance_mjmodel, load_lightweight_policy

EGROUP_10500_CKPT = Path(
    "/root/autodl-tmp/fleet_v4_real_aware/runs/e_group_realstyle_rts50_fw_mir_10500/checkpoints/checkpoint_it10500.pt"
)
STEP2_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain")
DS_OUT = STEP2_ROOT / "datasets"
AUDIT_OUT = STEP2_ROOT / "audit"


def _collect_preset_worker(args: tuple[Any, ...]) -> dict[str, Any]:
    ckpt_path_str, preset_idx, preset_name, cmd_block, split_name, seed_base, record_phys_snaps = args
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    t0 = time.perf_counter()
    cfg = RealStyleSimCfg(enabled=True)
    cond = f"old6_{preset_name}"
    model = build_acceptance_mjmodel(cond, cfg=cfg, include_visuals=False)
    policy = load_lightweight_policy(Path(ckpt_path_str), device="cpu")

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

                gt_s57[b, t] = stepper.get_true_state57()
                actor72[b, t] = o72
                enc97[b, t] = e97
                prev_act_buf[b, t] = stepper.last_action.astype(np.float32)
                q_50[t] = sf_t["q"]
                dq_50[t] = sf_t["dq"]
                w_b_50[t] = sf_t["w_b"]
                quat_50[t] = sf_t["quat"]

                if record_phys_snaps:
                    assert phys_qpos is not None and phys_qvel is not None and phys_last_act is not None and phys_tau_act is not None
                    phys_qpos[b, t] = stepper.data.qpos
                    phys_qvel[b, t] = stepper.data.qvel
                    phys_last_act[b, t] = stepper.last_action
                    phys_tau_act[b, t] = stepper.tau_act

                et = torch.from_numpy(enc_np)
                mt = torch.from_numpy(mask_np)
                if ctx_need or (ctx_steps >= ctx_int):
                    z_raw = policy.slow_enc(et, mt).float()
                    z_slow = smoother.push_and_compute(idx0, z_raw)
                    ctx_steps = 0
                    ctx_need = False
                    ctx_anchor_buf[b, t] = True
                z_fast = policy.fast_enc(et[:, -fast_len:], mt[:, -fast_len:]).float()
                obs_dict: dict[str, torch.Tensor] = {
                    "history": torch.from_numpy(hist_np),
                    "command": torch.from_numpy(cmd_buf[b, t : t + 1].copy()),
                }
                if actor_uses_ctx:
                    obs_dict["context"] = torch.cat([z_slow, z_fast], dim=-1)
                act = np.clip(policy.actor(obs_dict).float().numpy()[0], -bound, bound).astype(np.float32)
                act_buf[b, t] = act

                step_out = stepper.step_50hz(act, action_scale=act_scale, action_bound=bound)
                base_200 = 1 + t * 4
                q_200[base_200 : base_200 + 4] = step_out["sub_q"]
                dq_200[base_200 : base_200 + 4] = step_out["sub_dq"]
                w_b_200[base_200 : base_200 + 4] = step_out["sub_w_b"]
                a_b_200[base_200 : base_200 + 4] = step_out["sub_a_b"]
                quat_200[base_200 : base_200 + 4] = step_out["sub_quat"]
                ctx_steps += 1

                if bool(step_out["terminated"]):
                    term_buf[b, t] = True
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
                elif t == T - 1:
                    trunc_buf[b, t] = True

            if fell_this_traj:
                trajs_with_fall += 1
            reset_50_all[b] = reset_50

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
            est_vb_rts_buf[b] = rts_out["v_b_50"][0].cpu().numpy().astype(np.float32)
            est_slip_buf[b] = rts_out["slip_50"][0].cpu().numpy().astype(bool)
            est_cp_buf[b] = rts_out["contact_prob_50"][0].cpu().numpy().astype(np.float32)
            reinit_b = rts_out["reinit_50"][0].cpu().numpy().astype(bool)
            reinit_buf[b] = reinit_b
            conf_buf[b] = rts_out["conf_50"][0].cpu().numpy().astype(np.float32)
            valid_buf[b] = (
                rts_out["valid_50"][0].cpu().numpy().astype(bool)
                & (~stale_buf[b])
                & (obs_delay_ms_buf[b] <= 8.0)
                & (~reinit_b)
            )

    out: dict[str, Any] = {
        "preset_idx": preset_idx,
        "preset_name": preset_name,
        "gt_s57": gt_s57,
        "rts_s57": rts_s57,
        "actor72": actor72,
        "enc97": enc97,
        "action": act_buf,
        "prev_action": prev_act_buf,
        "command": cmd_buf,
        "terminated": term_buf,
        "truncated": trunc_buf,
        "valid": valid_buf,
        "conf_rts": conf_buf,
        "stale_obs": stale_buf,
        "obs_delay_ms": obs_delay_ms_buf,
        "reinit_50": reinit_buf,
        "reset_50": reset_50_all,
        "est_v_b_rts": est_vb_rts_buf,
        "est_slip": est_slip_buf,
        "est_contact_prob": est_cp_buf,
        "context_refresh_anchor": ctx_anchor_buf,
        "total_falls": total_falls,
        "trajs_with_fall": trajs_with_fall,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if record_phys_snaps:
        out["phys_snaps"] = {
            "qpos": phys_qpos,
            "qvel": phys_qvel,
            "last_action": phys_last_act,
            "tau_act": phys_tau_act,
        }
    return out


def collect_split(
    ckpt_path: Path,
    split_name: str,
    ref_ideal_pt: Path,
    *,
    pad_steps: int = 8,
    seed_base: int = 61000,
    workers: int = 6,
    record_nom_snaps: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray] | None]:
    ref_d = torch.load(ref_ideal_pt, map_location="cpu", weights_only=False)
    ref_cmds = ref_d["command"].numpy()
    B_tot = int(ref_cmds.shape[0])
    assert B_tot % len(OLD_DR_PRESETS) == 0
    epp = B_tot // len(OLD_DR_PRESETS)
    cmds_ext = _extend_cmds(ref_cmds, pad_steps)

    work = [
        (
            str(ckpt_path),
            pi,
            pname,
            cmds_ext[pi * epp : (pi + 1) * epp],
            split_name,
            seed_base,
            bool(record_nom_snaps and pi == 0),
        )
        for pi, pname in enumerate(OLD_DR_PRESETS)
    ]

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(workers, len(work))) as pool:
        results = pool.map(_collect_preset_worker, work)
    results.sort(key=lambda r: r["preset_idx"])

    def _cat(k: str) -> np.ndarray:
        return np.concatenate([r[k] for r in results], axis=0)

    reset_50 = _cat("reset_50")
    reinit_50 = _cat("reinit_50")
    terminated = _cat("terminated")
    truncated = _cat("truncated")
    B, T = reset_50.shape

    starts = compute_episode_starts(torch.from_numpy(reset_50))
    ep_id = np.zeros((B, T), dtype=np.int32)
    rts_cid = np.zeros((B, T), dtype=np.int32)
    next_ep = 1
    next_cid = 1
    for b in range(B):
        cur_ep = next_ep
        next_ep += 1
        cur_cid = next_cid
        next_cid += 1
        for t in range(T):
            if t > 0 and reset_50[b, t]:
                cur_ep = next_ep
                next_ep += 1
                cur_cid = next_cid
                next_cid += 1
            elif t > 0 and reinit_50[b, t]:
                cur_cid = next_cid
                next_cid += 1
            ep_id[b, t] = cur_ep
            rts_cid[b, t] = cur_cid

    common: dict[str, Any] = {
        "enc97": torch.from_numpy(_cat("enc97")),
        "actor72": torch.from_numpy(_cat("actor72")),
        "action": torch.from_numpy(_cat("action")),
        "prev_action": torch.from_numpy(_cat("prev_action")),
        "command": torch.from_numpy(_cat("command")),
        "starts": starts,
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
        "estimator_type": "EGROUP_REALSTYLE_OLD6_SIM_GT",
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
    # Verify canonical world-frame ang_vel in gt_dict["state_57"][..., 32:35]: R^T @ w_w == gyro w_b
    _s57 = gt_dict["state_57"].float()
    _q = _s57[..., 3:7]
    _w, _x, _y, _z = _q.unbind(-1)
    _R = torch.stack([
        torch.stack([1 - 2 * (_y * _y + _z * _z), 2 * (_x * _y - _w * _z), 2 * (_x * _z + _w * _y)], dim=-1),
        torch.stack([2 * (_x * _y + _w * _z), 1 - 2 * (_x * _x + _z * _z), 2 * (_y * _z - _w * _x)], dim=-1),
        torch.stack([2 * (_x * _z - _w * _y), 2 * (_y * _z + _w * _x), 1 - 2 * (_x * _x + _y * _y)], dim=-1),
    ], dim=-2)
    _w_b_rec = torch.einsum("...ji,...j->...i", _R, _s57[..., 32:35])
    _w_gyro = gt_dict["enc97"].float()[..., 3:6]
    _v_m = gt_dict["valid"].bool()
    gt_w_world_rmse = float((_w_b_rec[_v_m] - _w_gyro[_v_m]).pow(2).mean().sqrt().item())
    assert gt_w_world_rmse < 0.08, f"GT state_57[32:35] world-frame ang_vel mismatch: {gt_w_world_rmse:.4f}"
    leak_audit["gt_ang_vel_world_frame_vs_gyro_rmse"] = round(gt_w_world_rmse, 5)
    dist_audit = _audit_single_pool_dict(f"EGROUP_RS_OLD6_{split_name.upper()}", rts_dict, is_old6=True)

    meta = {
        "split": split_name,
        "pad_steps": pad_steps,
        "total_trajs": B_tot,
        "total_falls": tot_falls,
        "trajs_with_fall": tot_trajs_fell,
        "traj_fall_rate_pct": round(100.0 * tot_trajs_fell / B_tot, 2),
        "n_unique_rts_chunks": int(next_cid - 1),
        "per_preset_collection": per_preset_coll,
        "contract_and_leak_audit": leak_audit,
        "distribution_audit": dist_audit,
    }
    nom_snaps = results[0].get("phys_snaps") if record_nom_snaps else None
    return gt_dict, rts_dict, meta, nom_snaps


@torch.no_grad()
def build_e_group_jvp_bank(
    ckpt_path: Path,
    gt_train_dict: dict[str, Any],
    nom_phys_snaps: dict[str, np.ndarray],
    *,
    n_samples: int = 256,
    eps: float = 0.01,
    seed: int = 2026,
    device: str = "cuda:0",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
    from q1_supermimic.scripts.evaluate import load_checkpoint_bundle
    from supermimic.utils.gencoord_helpers import compute_gencoord_state

    t0 = time.perf_counter()
    cfg = RealStyleSimCfg(enabled=True)
    model = build_acceptance_mjmodel("old6_nominal", cfg=cfg, include_visuals=False)

    ref_b = load_checkpoint_bundle(ckpt_path, device=device)
    tmp_env = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_b.env_cfg.reward), device=device)
    rep = make_q1_gencoord_representation(tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device)

    pool_gt = build_pool_from_dict(gt_train_dict, label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device="cpu")
    bb, tt = pool_gt.valid_wm_starts(1, 64, respect_valid=True)
    nom_mask = bb < 24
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
            s_plus[j] = _step_realstyle_deterministic_from_state(
                model, cfg, qpos0, qvel0, la0, tau0, (a_base + eye[j])[None, :], act_scale, bound
            )[0]
            s_minus[j] = _step_realstyle_deterministic_from_state(
                model, cfg, qpos0, qvel0, la0, tau0, (a_base - eye[j])[None, :], act_scale, bound
            )[0]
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
    diag = {
        "n_samples": n,
        "eps": eps,
        "wall_s": round(time.perf_counter() - t0, 2),
        "e_group_base_wm_jvp_cos_all54": round(float(torch.nn.functional.cosine_similarity(jvp_wm, jvp_phys, dim=-1).mean().item()), 5),
        "e_group_base_wm_jvp_cos_linvel3": round(float(torch.nn.functional.cosine_similarity(jvp_wm[:, 4:7], jvp_phys[:, 4:7], dim=-1).mean().item()), 5),
        "e_group_base_wm_jvp_cos_dq22": round(float(torch.nn.functional.cosine_similarity(jvp_wm[:, 32:54], jvp_phys[:, 32:54], dim=-1).mean().item()), 5),
    }
    tmp_env.close()
    return bank, diag


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=EGROUP_10500_CKPT)
    ap.add_argument("--pad-steps", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    DS_OUT.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.mkdir(parents=True, exist_ok=True)

    p_tr_gt = DS_OUT / "e_group_10500_realstyle_sim_gt_train_72k_prestep.pt"
    p_tr_rts = DS_OUT / "e_group_10500_realstyle_sim_rts_train_72k_prestep.pt"
    p_va_gt = DS_OUT / "e_group_10500_realstyle_sim_gt_val_24k_prestep.pt"
    p_va_rts = DS_OUT / "e_group_10500_realstyle_sim_rts_val_24k_prestep.pt"
    p_jvp = DS_OUT / "e_group_10500_jvp_bank_realstyle_sim_gt.pt"
    p_audit = AUDIT_OUT / "task4_e_group_72k_pool_audit.json"

    if not args.force and all(p.exists() for p in (p_tr_gt, p_tr_rts, p_va_gt, p_va_rts, p_jvp, p_audit)):
        print(f"[Cache Hit] All E_group 72k pools already exist under {DS_OUT}.", flush=True)
        return

    t_all = time.perf_counter()
    print(f"=== Step 2 Task 4.3: Collecting E_group_10500 Real-Style Old-6 72k/24k Pools ===", flush=True)
    tr_gt, tr_rts, tr_meta, nom_snaps = collect_split(
        args.ckpt, "train", DG_SIM_GT_TRAIN, pad_steps=args.pad_steps, seed_base=61000, workers=args.workers, record_nom_snaps=True
    )
    torch.save(tr_gt, p_tr_gt)
    torch.save(tr_rts, p_tr_rts)
    print(f"  [Saved Train] valid={tr_meta['contract_and_leak_audit']['valid_frames']} falls={tr_meta['total_falls']} ({tr_meta['traj_fall_rate_pct']}%)", flush=True)

    va_gt, va_rts, va_meta, _ = collect_split(
        args.ckpt, "val", DG_SIM_GT_VAL, pad_steps=args.pad_steps, seed_base=71000, workers=args.workers, record_nom_snaps=False
    )
    torch.save(va_gt, p_va_gt)
    torch.save(va_rts, p_va_rts)
    print(f"  [Saved Val]   valid={va_meta['contract_and_leak_audit']['valid_frames']} falls={va_meta['total_falls']} ({va_meta['traj_fall_rate_pct']}%)", flush=True)

    assert nom_snaps is not None
    jvp_bank, jvp_diag = build_e_group_jvp_bank(args.ckpt, tr_gt, nom_snaps, n_samples=256, eps=0.01, seed=2026, device=args.device)
    torch.save(jvp_bank, p_jvp)

    report = {
        "policy_checkpoint": str(args.ckpt),
        "policy_sha256": _sha256_short(args.ckpt),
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
    }
    p_audit.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[DONE in {report['wall_s']}s] E_group JVP cos={jvp_diag} | RTS vel RMSE={tr_meta['contract_and_leak_audit']['rts_vs_gt_vel_rmse']} -> {p_audit}",
        flush=True,
    )


if __name__ == "__main__":
    main()
