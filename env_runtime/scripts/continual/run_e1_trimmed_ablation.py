#!/usr/bin/env python3
"""Independent Trimmed Pure-E1 Continual Learning Control Experiment (P0/P1/P2/P3).

Strictly isolates head/tail static trimming as the sole experimental variable:
  - P0: Preserves full original sessions (1228 + 683 = 1911) and separates
        `context_valid` (full causal history incl. [27..89] / [51..113]) from
        `sample_valid` (ep1 [90, 663], ep2 [114, 586], inclusive).
        Verifies exact 912 WM H=8 windows, 1024 BPTT starts, 823 active motion frames.
  - P1: Re-runs 300-step WM Update strictly from original 10500 (same batch=256, H=8,
        lr=1e-4, 50/50 SIM+REAL, root_pos=0.05m, amin confidence weighting).
        Reports exact motion supervision weight share and window repeat-sampling counts.
  - P2: Runs P0-4 WM->BPTT Admission Gate + 3-way comparison (base_10500 vs untrimmed_e1_wm
        vs trimmed_e1_wm) on identical trimmed real motion windows (overall + startup /
        steady_walk / stopping), Nominal & Real-Motion Action Jacobians, Fast Latent Dynamics,
        and sim_val_24k. Also runs an independent contiguous motion 80/20 holdout WM experiment
        with a 24-frame purge gap (ZERO train/val supervision overlap).
  - P3: If P0-4 Gate passes, runs 60-step BPTT (identical recipe + guard), saves
        step0/5/15/30/45/60 complete checkpoints, and runs side-by-side MuJoCo closed-loop
        + trimmed real-motion-start comparison against Untrimmed E1 checkpoints.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from supermimic.utils.gencoord_helpers import decompose_rep_state

import q1_supermimic
from q1_supermimic.continual.collector import OLD_DR_PRESETS
from q1_supermimic.continual.diagnostics import (
    WMGateCfg,
    _compare_jacobians,
    compute_mujoco_fd_jacobians,
    compute_wm_action_jacobians,
    eval_wm_horizons,
    run_wm_to_bptt_admission_gate,
    select_nominal_probe_states,
)
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    ExperiencePool,
    build_pool_from_dict,
    build_pool_from_npz_sessions,
    extract_wm_windows,
)
from q1_supermimic.continual.trainer import (
    ContinualBPTTCfg,
    ContinualWMCfg,
    compute_provenance_weights,
    rollout_wm_slow_fast,
    save_continual_checkpoint,
    train_anchored_bptt,
    train_continual_wm,
)
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.scripts.evaluate import EVAL_REGIMES, load_checkpoint_bundle

# Reuse exact MuJoCo evaluation helpers from run_e1_bptt60_and_eval.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from run_e1_bptt60_and_eval import (  # noqa: E402
    BPTTInstabilityAbort,
    DR_EVAL_PRESETS,
    NOMINAL_EXTENDED_REGIMES,
    _build_eval_env,
    _discover_e1_sessions,
    _sd_hash,
    _sha256_file,
    eval_policy_detailed,
    eval_real_starts_and_imagination,
)

DEFAULT_BASE_CKPT = (
    "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/"
    "q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500/checkpoints/checkpoint_it10500.pt"
)
DEFAULT_UNTRIMMED_WM_CKPT = "/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_wm_only_full/post_wm_ckpt.pt"
DEFAULT_UNTRIMMED_BPTT_DIR = "/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_bptt60_20261206"
DEFAULT_SIM_TRAIN = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_train_72k_prestep.pt"
DEFAULT_SIM_VAL = "/root/autodl-tmp/fleet_v3_continual_r2/sim_gt_10500/sim_gt_10500_val_24k_prestep.pt"
DEFAULT_REAL_E1 = "/root/autodl-tmp/fleet_v3_continual_r2/real_est_e1"
DEFAULT_OUT_DIR = "/root/autodl-tmp/fleet_v3_continual_r2/runs/real_est_e1_trimmed_20261206"

# Approved inclusive supervision-active ranges on original session frames
EP1_ACTIVE_RANGE = (90, 663)
EP2_ACTIVE_RANGE = (114, 586)

# Contiguous motion 80/20 holdout ranges with explicit 24-frame purge gap (ZERO supervision overlap!)
# ep1: train [90..505], purge [506..529] (24f), val [530..663] (78f steady fwd2 + 56f stop)
# ep2: train [114..450], purge [451..474] (24f), val [475..586] (64f steady payload walk + 48f stop)
HO_TRAIN_RANGES = [(90, 505), (114, 450)]
HO_VAL_ALL_RANGES = [(530, 663), (475, 586)]
HO_VAL_WALK_RANGES = [(530, 607), (475, 538)]
HO_VAL_STOP_RANGES = [(608, 663), (539, 586)]


def _make_phase_pool(
    npzs: list[Path],
    ep1_spans: list[tuple[int, int]],
    ep2_spans: list[tuple[int, int]],
    device: str,
) -> ExperiencePool:
    """Build full-session pool with arbitrary multi-span sample_valid mask (preserves 100% causal history!)."""
    pool = build_pool_from_npz_sessions(
        npzs, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    T1 = int(np.load(npzs[0])["starts"].shape[1])
    T2 = int(np.load(npzs[1])["starts"].shape[1])
    sv = torch.zeros((1, T1 + T2), dtype=torch.bool, device=device)
    for lo, hi in ep1_spans:
        sv[0, lo : hi + 1] = True
    for lo, hi in ep2_spans:
        sv[0, T1 + lo : T1 + hi + 1] = True
    pool.sample_valid = pool.valid & sv
    bad_s = (~pool.sample_valid).long()
    pool.sample_invalid_csum = torch.cat([bad_s.new_zeros((1, 1)), bad_s.cumsum(dim=1)], dim=1)
    pool._wm_index_cache.clear()
    pool._bptt_index_cache.clear()
    return pool


@torch.no_grad()
def eval_wm_detailed_horizons(
    bundle,
    rep,
    pool: ExperiencePool,
    *,
    horizons: tuple[int, ...] = (1, 8, 24),
    min_age: int = 16,
    max_windows: int = 1024,
    seed: int = 777,
) -> dict[str, Any]:
    """Evaluate H=1/8/24 independently on each horizon's full valid set, reporting vxy/vz/vz_bias/qj/z_fast."""
    device = pool.device
    dyn = bundle.dynamics.eval()
    slow_enc = bundle.history_encoder.eval()
    fast_enc = bundle.fast_encoder.eval()
    ldyn = bundle.latent_dynamics.eval()
    L_s = int(slow_enc.history_length)
    L_f = int(fast_enc.history_length)

    out: dict[str, Any] = {}
    for H in horizons:
        bb, tt = pool.valid_wm_starts(H, min_age, respect_valid=True)
        n_avail = int(bb.numel())
        if n_avail == 0:
            out[f"h{H}"] = {"n_windows": 0}
            continue
        if n_avail > max_windows:
            gen = torch.Generator(device=device).manual_seed(seed + H)
            perm = torch.randperm(n_avail, generator=gen, device=device)[:max_windows]
            bb, tt = bb[perm], tt[perm]
        n_eval = int(bb.numel())

        sq_vxy = sq_vz = sum_vz_err = sq_qj = sq_zf = sq_zf_pers = 0.0
        cnt_f = 0
        for i0 in range(0, n_eval, 256):
            b, t0 = bb[i0 : i0 + 256], tt[i0 : i0 + 256]
            w = extract_wm_windows(pool, b, t0, H, L_s, L_f, align_slow_anchor=False, include_pair=False)
            all_rep = rep.represent(w["seq_s"])
            all_aux = rep.extract_aux_state(w["seq_s"])
            z_slow = slow_enc(w["swin"], w["smask"]).float()
            fwins = w["fseq_raw"].unfold(1, L_f, 1).transpose(-1, -2).contiguous()
            fmsks = w["fseq_mask"].unfold(1, L_f, 1).contiguous()
            Bc = fwins.shape[0]
            zf_all = (
                fast_enc(fwins.reshape(Bc * (H + 1), L_f, 97), fmsks.reshape(Bc * (H + 1), L_f))
                .float()
                .view(Bc, H + 1, -1)
            )
            pred_rep, _, pred_zf = rollout_wm_slow_fast(
                dyn, ldyn, all_rep[:, 0], all_aux[:, 0], w["seq_a"], z_slow, zf_all[:, 0]
            )
            gt_rep = all_rep[:, 1 : 1 + H]
            zf_tgt = zf_all[:, 1 : 1 + H]
            _, _, pv, _, pq, _ = decompose_rep_state(pred_rep)
            _, _, gv, _, gq, _ = decompose_rep_state(gt_rep)

            dv = pv - gv  # (Bc, H, 3)
            dq = pq - gq  # (Bc, H, 22)
            dzf = pred_zf - zf_tgt
            dzf_p = zf_all[:, 0:1].expand_as(zf_tgt) - zf_tgt

            sq_vxy += float(dv[..., :2].pow(2).sum().item())
            sq_vz += float(dv[..., 2].pow(2).sum().item())
            sum_vz_err += float(dv[..., 2].sum().item())
            sq_qj += float(dq.pow(2).sum().item())
            sq_zf += float(dzf.pow(2).sum().item())
            sq_zf_pers += float(dzf_p.pow(2).sum().item())
            cnt_f += Bc * H

        out[f"h{H}"] = {
            "n_windows": n_eval,
            "n_avail": n_avail,
            "vxy_rmse": round(float((sq_vxy / (cnt_f * 2)) ** 0.5), 5),
            "vz_rmse": round(float((sq_vz / cnt_f) ** 0.5), 5),
            "vz_bias": round(float(sum_vz_err / cnt_f), 5),
            "qj_rmse": round(float((sq_qj / (cnt_f * 22)) ** 0.5), 5),
            "z_fast_rmse": round(float((sq_zf / (cnt_f * zf_all.shape[-1])) ** 0.5), 5),
            "z_fast_persist": round(float((sq_zf_pers / (cnt_f * zf_all.shape[-1])) ** 0.5), 5),
        }
    return out


def _compute_wm_sampling_and_weight_stats(
    pool: ExperiencePool,
    npzs: list[Path],
    *,
    wm_steps: int = 300,
    wm_batch: int = 256,
    new_fraction: float = 0.5,
    wm_horizon: int = 8,
    min_age: int = 16,
    seed: int = 42,
    label: str = "trimmed",
) -> dict[str, Any]:
    """Exact WM loss supervision weight breakdown (using real compute_provenance_weights) + repeat draw stats."""
    device = pool.device
    bb, tt = pool.valid_wm_starts(wm_horizon, min_age, respect_valid=True)
    n_wm = int(bb.numel())
    bb_bp, tt_bp = pool.valid_bptt_starts(min_age, respect_valid=True)
    n_bp = int(bb_bp.numel())

    # Concatenate est_v_b_e1 for strict static classification
    vb_all = np.concatenate([np.load(p)["est_v_b_e1"].reshape(-1, 3) for p in npzs], axis=0)
    cmd_all = pool.command[0].detach().cpu().numpy()
    is_cz = np.linalg.norm(cmd_all, axis=1) < 0.05
    is_ss = is_cz & (np.linalg.norm(vb_all[:, :2], axis=1) < 0.05)

    w_dict = extract_wm_windows(pool, bb, tt, wm_horizon, 64, 16, include_pair=False)
    w_conf = w_dict["conf"].detach().cpu().numpy()
    tt_np = tt.detach().cpu().numpy()

    pure_cz = np.array([is_cz[t : t + wm_horizon + 1].all() for t in tt_np])
    pure_ss = np.array([is_ss[t : t + wm_horizon + 1].all() for t in tt_np])
    has_motion = ~pure_cz
    non_strict_static = ~pure_ss

    # Exact compute_provenance_weights normalization: in a 50/50 batch (128 SIM + 128 REAL_EST),
    # REAL_EST active weights are normalized to mean 1.0 -> REAL_EST half = 50.0% of total w_sample!
    w_sum = float(w_conf.sum())
    e1_w_pure_cz = float(w_conf[pure_cz].sum() / w_sum)
    e1_w_pure_ss = float(w_conf[pure_ss].sum() / w_sum)
    e1_w_motion = float(w_conf[has_motion].sum() / w_sum)
    e1_w_non_ss = float(w_conf[non_strict_static].sum() / w_sum)

    # Simulate exact 300-step WM sampling draws to verify exact repeat count and empirical batch weight share
    b_new = int(round(wm_batch * new_fraction))
    b_old = wm_batch - b_new
    gen = torch.Generator(device="cpu").manual_seed(seed)
    counts = np.zeros(n_wm, dtype=np.int64)
    cfg = ContinualWMCfg(wm_steps=wm_steps, wm_batch=wm_batch, wm_horizon=wm_horizon, new_fraction=new_fraction)
    emp_tot_motion_w = 0.0
    emp_tot_non_ss_w = 0.0
    emp_tot_e1_w = 0.0
    emp_tot_all_w = 0.0
    prov_id = torch.cat([
        torch.full((b_old,), 0, dtype=torch.long),
        torch.full((b_new,), 2, dtype=torch.long),
    ])
    valid_vec = torch.ones(wm_batch, dtype=torch.bool)
    for _ in range(wm_steps):
        idx = torch.randint(0, n_wm, (b_new,), generator=gen).numpy()
        np.add.at(counts, idx, 1)
        conf_vec = torch.cat([torch.ones(b_old), torch.from_numpy(w_conf[idx]).float()])
        w_s, _ = compute_provenance_weights(prov_id, conf_vec, valid_vec, cfg, w_gt_root_pos=10000.0)
        w_real = w_s[b_old:].numpy()
        emp_tot_all_w += float(w_s.sum().item())
        emp_tot_e1_w += float(w_real.sum())
        emp_tot_motion_w += float(w_real[has_motion[idx]].sum())
        emp_tot_non_ss_w += float(w_real[non_strict_static[idx]].sum())

    bp_np = tt_bp.detach().cpu().numpy()
    bp_cz = is_cz[bp_np]
    bp_ss = is_ss[bp_np]

    return {
        "label": label,
        "n_wm_h8_windows": n_wm,
        "n_bptt_starts": n_bp,
        "total_real_draws_300steps": int(wm_steps * b_new),
        "repeat_sampling_per_window": {
            "theoretical_mean": round(float(wm_steps * b_new / n_wm), 2),
            "empirical_min": int(counts.min()),
            "empirical_median": float(np.median(counts)),
            "empirical_max": int(counts.max()),
        },
        "wm_h8_unweighted_pct": {
            "motion_or_transition_any_cmd_ge_0p05": round(float(has_motion.mean() * 100.0), 2),
            "non_strict_static": round(float(non_strict_static.mean() * 100.0), 2),
            "pure_zero_cmd_all9": round(float(pure_cz.mean() * 100.0), 2),
            "pure_strict_static_all9": round(float(pure_ss.mean() * 100.0), 2),
        },
        "wm_h8_conf_mean": {
            "all_windows": round(float(w_conf.mean()), 4),
            "motion_or_transition": round(float(w_conf[has_motion].mean()), 4),
            "pure_zero_cmd": round(float(w_conf[pure_cz].mean()), 4) if pure_cz.any() else None,
            "pure_strict_static": round(float(w_conf[pure_ss].mean()), 4) if pure_ss.any() else None,
        },
        "wm_loss_weight_share_within_e1_pct": {
            "motion_or_transition": round(e1_w_motion * 100.0, 2),
            "non_strict_static": round(e1_w_non_ss * 100.0, 2),
            "pure_zero_cmd": round(e1_w_pure_cz * 100.0, 2),
            "pure_strict_static": round(e1_w_pure_ss * 100.0, 2),
        },
        "wm_loss_weight_share_of_total_50_50_batch_pct": {
            "e1_total_actual_normalized": round(100.0 * emp_tot_e1_w / emp_tot_all_w, 2),
            "e1_motion_or_transition_actual": round(100.0 * emp_tot_motion_w / emp_tot_all_w, 2),
            "e1_non_strict_static_actual": round(100.0 * emp_tot_non_ss_w / emp_tot_all_w, 2),
            "e1_pure_zero_cmd_actual": round(100.0 * (emp_tot_e1_w - emp_tot_motion_w) / emp_tot_all_w, 2),
        },
        "bptt_starts_within_e1_pct": {
            "active_cmd_ge_0p05": round(float((~bp_cz).mean() * 100.0), 2),
            "zero_cmd": round(float(bp_cz.mean() * 100.0), 2),
            "strict_static": round(float(bp_ss.mean() * 100.0), 2),
        },
    }


def _select_real_motion_probes(pool: ExperiencePool, n_probes: int = 16, seed: int = 414) -> dict[str, torch.Tensor]:
    """Select steady-walking real motion probe states (cmd_norm >= 0.30, full 64-frame history) from E1 pool."""
    device = pool.device
    bb, tt = pool.valid_wm_starts(1, 64, respect_valid=True)
    cmd_n = pool.command[bb, tt].norm(dim=-1)
    walk_m = cmd_n >= 0.30
    bb_w, tt_w = bb[walk_m], tt[walk_m]
    gen = torch.Generator(device=device).manual_seed(seed)
    perm = torch.randperm(bb_w.numel(), generator=gen, device=device)[: min(n_probes, int(bb_w.numel()))]
    b, t0 = bb_w[perm], tt_w[perm]
    return {
        "b": b,
        "t0": t0,
        "state_57": pool.state_57[b, t0].clone(),
        "action": pool.action[b, t0].clone(),
        "command": pool.command[b, t0].clone(),
    }


def _summarize_real_jacobian_vs_base(j_cur: dict[str, torch.Tensor], j_base: dict[str, torch.Tensor]) -> dict[str, Any]:
    out = {}
    for k in ("J_dvx", "J_dw", "J_dwz", "J_dqj_prop", "J_dvj_prop"):
        cmp = _compare_jacobians(j_cur[k], j_base[k])
        cmp["cur_norm_mean"] = round(float(j_cur[k].reshape(j_cur[k].shape[0], -1).norm(dim=-1).mean().item()), 5)
        cmp["base_norm_mean"] = round(float(j_base[k].reshape(j_base[k].shape[0], -1).norm(dim=-1).mean().item()), 5)
        out[k] = cmp
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Independent Trimmed E1 Continual Learning Control Experiment (P0-P3)")
    p.add_argument("--base-ckpt", default=DEFAULT_BASE_CKPT)
    p.add_argument("--untrimmed-wm-ckpt", default=DEFAULT_UNTRIMMED_WM_CKPT)
    p.add_argument("--untrimmed-bptt-dir", default=DEFAULT_UNTRIMMED_BPTT_DIR)
    p.add_argument("--hist-sim-train", default=DEFAULT_SIM_TRAIN)
    p.add_argument("--hist-sim-val", default=DEFAULT_SIM_VAL)
    p.add_argument("--real-e1-root", default=DEFAULT_REAL_E1)
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args(argv)

    pkg_path = str(Path(q1_supermimic.__file__).resolve())
    assert "supermimic_state_est" not in pkg_path, f"Refusing legacy import: {pkg_path}"

    t0_all = time.perf_counter()
    device = args.device
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    base_ckpt = Path(args.base_ckpt)
    untrimmed_wm_ckpt = Path(args.untrimmed_wm_ckpt)
    untrimmed_bptt_dir = Path(args.untrimmed_bptt_dir)
    e1_npzs = _discover_e1_sessions(Path(args.real_e1_root))

    print(f"[init] q1_supermimic={pkg_path}", flush=True)
    print(f"[init] out_dir={out_dir}", flush=True)

    # Load frozen 10500 reference & untrimmed post-WM reference
    ref_bundle = load_checkpoint_bundle(base_ckpt, device=device)
    untrimmed_wm_bundle = load_checkpoint_bundle(untrimmed_wm_ckpt, device=device)
    payload_base = torch.load(base_ckpt, map_location=device, weights_only=False)
    env_cfg = ref_bundle.env_cfg

    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(
            num_envs=1,
            physics_dt=env_cfg.physics_dt,
            decimation=env_cfg.decimation,
            use_ideal_pd=env_cfg.use_ideal_pd,
            include_visuals=False,
            action_scale=env_cfg.action_scale,
            action_bound=env_cfg.action_bound,
            init_pos_z=env_cfg.init_pos_z,
            reward=env_cfg.reward,
        ),
        device=device,
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos,
        tmp_env.soft_joint_pos_limits,
        tmp_env.fk,
        tmp_env.step_dt,
        env_cfg.decimation,
        device,
    )

    hist_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_train), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )
    sim_val_pool = build_pool_from_dict(
        torch.load(Path(args.hist_sim_val), map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT,
        device=device,
        verify_contract=True,
    )

    # =========================================================================
    # P0: Build Untrimmed & Trimmed E1 Pools with strict context_valid/sample_valid separation
    # =========================================================================
    untrimmed_e1_pool = build_pool_from_npz_sessions(
        e1_npzs, provenance=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device, verify_contract=True
    )
    trimmed_e1_pool = build_pool_from_npz_sessions(
        e1_npzs,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=[EP1_ACTIVE_RANGE, EP2_ACTIVE_RANGE],
        verify_contract=True,
    )
    ep1_trimmed_pool = build_pool_from_npz_sessions(
        [e1_npzs[0]],
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=[EP1_ACTIVE_RANGE],
        verify_contract=True,
    )
    ep2_trimmed_pool = build_pool_from_npz_sessions(
        [e1_npzs[1]],
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=[EP2_ACTIVE_RANGE],
        verify_contract=True,
    )

    # Assert exact P0 counts and invariants
    assert trimmed_e1_pool.shape == untrimmed_e1_pool.shape == (1, 1911)
    assert torch.equal(trimmed_e1_pool.starts, untrimmed_e1_pool.starts)
    assert torch.equal(trimmed_e1_pool.context_refresh_anchor, untrimmed_e1_pool.context_refresh_anchor)
    _, tt_w16 = trimmed_e1_pool.valid_wm_starts(8, 16, respect_valid=True)
    _, tt_w64 = trimmed_e1_pool.valid_wm_starts(8, 64, respect_valid=True)
    _, tt_b16 = trimmed_e1_pool.valid_bptt_starts(16, respect_valid=True)
    _, tt_b64 = trimmed_e1_pool.valid_bptt_starts(64, respect_valid=True)
    active_cmd_n = int((trimmed_e1_pool.sample_valid[0] & (trimmed_e1_pool.command[0].norm(dim=-1) >= 0.05)).sum().item())
    assert len(tt_w16) == 912 and len(tt_w64) == 912, f"Expected 912 WM windows, got {len(tt_w16)}/{len(tt_w64)}"
    assert len(tt_b16) == 1024 and len(tt_b64) == 1024, f"Expected 1024 BPTT starts, got {len(tt_b16)}/{len(tt_b64)}"
    assert active_cmd_n == 823, f"Expected 823 active motion frames, got {active_cmd_n}"

    p0_stats = {
        "ep1_active_range_inclusive": list(EP1_ACTIVE_RANGE),
        "ep1_context_prefix_inclusive": [27, 89],
        "ep2_active_range_inclusive": list(EP2_ACTIVE_RANGE),
        "ep2_context_prefix_inclusive": [51, 113],
        "full_buffer_frames": int(trimmed_e1_pool.shape[1]),
        "starts_preserved_exact": True,
        "slow_refresh_phase_preserved_exact": True,
        "active_motion_frames_retained": active_cmd_n,
        "wm_h8_windows_age16": len(tt_w16),
        "wm_h8_windows_age64": len(tt_w64),
        "bptt_starts_age16": len(tt_b16),
        "bptt_starts_age64": len(tt_b64),
        "untrimmed_sampling_and_weights": _compute_wm_sampling_and_weight_stats(
            untrimmed_e1_pool, e1_npzs, seed=args.seed, label="untrimmed_e1"
        ),
        "trimmed_sampling_and_weights": _compute_wm_sampling_and_weight_stats(
            trimmed_e1_pool, e1_npzs, seed=args.seed, label="trimmed_e1"
        ),
    }
    tsw = p0_stats["trimmed_sampling_and_weights"]
    usw = p0_stats["untrimmed_sampling_and_weights"]
    print(
        f"[P0] Verified 912 WM H=8 windows, 1024 BPTT starts, 823 active motion frames.\n"
        f"[P0] Motion WM loss weight share (of total 50/50 batch): "
        f"untrimmed={usw['wm_loss_weight_share_of_total_50_50_batch_pct']['e1_motion_or_transition_actual']:.2f}% -> "
        f"trimmed={tsw['wm_loss_weight_share_of_total_50_50_batch_pct']['e1_motion_or_transition_actual']:.2f}% "
        f"(within E1: {usw['wm_loss_weight_share_within_e1_pct']['motion_or_transition']:.2f}% -> "
        f"{tsw['wm_loss_weight_share_within_e1_pct']['motion_or_transition']:.2f}%), "
        f"mean repeat={tsw['repeat_sampling_per_window']['theoretical_mean']}x (vs {usw['repeat_sampling_per_window']['theoretical_mean']}x).",
        flush=True,
    )

    # =========================================================================
    # P1: 300-Step WM Update strictly from original 10500 (identical recipe!)
    # =========================================================================
    trimmed_wm_bundle = load_checkpoint_bundle(base_ckpt, device=device)
    assert _sd_hash(trimmed_wm_bundle.actor.state_dict()) == _sd_hash(ref_bundle.actor.state_dict())
    assert _sd_hash(trimmed_wm_bundle.dynamics.state_dict()) == _sd_hash(ref_bundle.dynamics.state_dict())

    wm_cfg = ContinualWMCfg(
        wm_steps=300,
        wm_batch=256,
        wm_horizon=8,
        wm_lr=1e-4,
        new_fraction=0.5,
        sim_gt_root_pos_nominal_error=0.01,
        real_mocap_root_pos_nominal_error=0.05,
        real_est_root_pos_nominal_error=0.05,
        use_confidence_weight=True,
        use_validity_mask=True,
        min_age=16,
        seed=args.seed,
    )
    print("\n[P1] Running 300-step WM Update on Trimmed E1 (from original 10500)...", flush=True)
    wm_info = train_continual_wm(
        trimmed_wm_bundle, rep, payload_base["config"]["wm"], hist_pool, trimmed_e1_pool, wm_cfg
    )
    # Verify Actor untouched during WM update
    assert _sd_hash(trimmed_wm_bundle.actor.state_dict()) == _sd_hash(ref_bundle.actor.state_dict())
    post_wm_ckpt = out_dir / "post_wm_ckpt.pt"
    save_continual_checkpoint(
        payload_base,
        trimmed_wm_bundle,
        critic=None,
        out_path=post_wm_ckpt,
        counters_update={
            "continual_stage": "real_est_e1_trimmed_post_wm",
            "wm_steps": 300,
            "ep1_active_range": list(EP1_ACTIVE_RANGE),
            "ep2_active_range": list(EP2_ACTIVE_RANGE),
        },
    )
    print(f"[P1] Done in {wm_info['wm_time_s']}s. Saved {post_wm_ckpt} | loss_hist={wm_info['loss_hist']}", flush=True)

    # =========================================================================
    # P2: P0-4 WM->BPTT Admission Gate + 3-Way Comparison + Contiguous Motion 80/20 Holdout
    # =========================================================================
    print("\n[P2] Running P0-4 WM->BPTT Admission Gate & 3-way WM comparison...", flush=True)
    nom_probes = select_nominal_probe_states(sim_val_pool, nominal_traj_count=8, n_probes=16, min_age=64, seed=314)
    base_nom_jacs = compute_wm_action_jacobians(ref_bundle, rep, sim_val_pool, nom_probes)
    untrim_nom_jacs = compute_wm_action_jacobians(untrimmed_wm_bundle, rep, sim_val_pool, nom_probes)
    trim_nom_jacs = compute_wm_action_jacobians(trimmed_wm_bundle, rep, sim_val_pool, nom_probes)
    fd_nom_jacs = compute_mujoco_fd_jacobians(env_cfg, nom_probes, device=device)

    base_sim_val_wm_gate = eval_wm_horizons(ref_bundle, rep, sim_val_pool, max_windows=512, seed=702)
    cached_base_eval = {
        "sim_val_heldout": base_sim_val_wm_gate,
        "probes": nom_probes,
        "base_jacs": base_nom_jacs,
        "fd_jacs": fd_nom_jacs,
    }
    bptt_cfg_probe = ContinualBPTTCfg(
        bptt_steps=60,
        bptt_batch=512,
        bptt_horizon=24,
        actor_lr=1e-4,
        critic_lr=2e-4,
        new_start_fraction=0.5,
        anchor_weight=2.0,
        anchor_batch=512,
        anchor_new_fraction=0.5,
        seed=args.seed + 100,
    )
    gate_report = run_wm_to_bptt_admission_gate(
        cand_bundle=trimmed_wm_bundle,
        base_bundle=ref_bundle,
        rep=rep,
        tmp_env=tmp_env,
        payload=payload_base,
        hist_pool=hist_pool,
        sim_val_pool=sim_val_pool,
        new_train_pool=trimmed_e1_pool,
        new_val_pool=None,
        bptt_cfg=bptt_cfg_probe,
        gate_cfg=WMGateCfg(),
        cached_base_eval=cached_base_eval,
    )
    vs_b = gate_report["action_jacobians"]["cand_vs_10500_base"]
    print(
        f"[P2 Gate] passed={gate_report['passed']} | fail_reasons={gate_report['fail_reasons']} | "
        f"cos_dvx={vs_b['J_dvx']['cos_mean']:.4f} (mag={vs_b['J_dvx']['mag_ratio_mean']:.4f}) | "
        f"cos_dw={vs_b['J_dw']['cos_mean']:.4f} (mag={vs_b['J_dw']['mag_ratio_mean']:.4f}) | "
        f"bptt_grad_tot={gate_report['bptt_gradient_magnitudes']['grad_norm_total']:.3f}",
        flush=True,
    )

    # Phase pools (all preserve full causal history!)
    phase_pools = {
        "trimmed_all_in_sample": trimmed_e1_pool,
        "phase_startup": _make_phase_pool(e1_npzs, [(90, 135)], [(114, 159)], device),
        "phase_steady_walk": _make_phase_pool(e1_npzs, [(136, 272), (309, 426), (463, 607)], [(160, 538)], device),
        "phase_stopping": _make_phase_pool(e1_npzs, [(608, 663)], [(539, 586)], device),
        "sim_val_24k": sim_val_pool,
    }
    three_way_wm: dict[str, Any] = {}
    for pname, pl in phase_pools.items():
        three_way_wm[pname] = {
            "base_10500": eval_wm_detailed_horizons(ref_bundle, rep, pl, horizons=(1, 8, 24), min_age=16, max_windows=1024, seed=777),
            "untrimmed_e1_wm": eval_wm_detailed_horizons(untrimmed_wm_bundle, rep, pl, horizons=(1, 8, 24), min_age=16, max_windows=1024, seed=777),
            "trimmed_e1_wm": eval_wm_detailed_horizons(trimmed_wm_bundle, rep, pl, horizons=(1, 8, 24), min_age=16, max_windows=1024, seed=777),
        }

    # Nominal Jacobian 3-way summary + Real Motion State Action Jacobian Diagnostics
    real_probes = _select_real_motion_probes(trimmed_e1_pool, n_probes=16, seed=414)
    base_real_jacs = compute_wm_action_jacobians(ref_bundle, rep, trimmed_e1_pool, real_probes)
    untrim_real_jacs = compute_wm_action_jacobians(untrimmed_wm_bundle, rep, trimmed_e1_pool, real_probes)
    trim_real_jacs = compute_wm_action_jacobians(trimmed_wm_bundle, rep, trimmed_e1_pool, real_probes)

    jac_3way = {
        "nominal_vs_base_10500": {
            "untrimmed_e1_wm": _summarize_real_jacobian_vs_base(untrim_nom_jacs, base_nom_jacs),
            "trimmed_e1_wm": _summarize_real_jacobian_vs_base(trim_nom_jacs, base_nom_jacs),
        },
        "nominal_vs_mujoco_fd": {
            "base_10500": _summarize_real_jacobian_vs_base(base_nom_jacs, fd_nom_jacs),
            "untrimmed_e1_wm": _summarize_real_jacobian_vs_base(untrim_nom_jacs, fd_nom_jacs),
            "trimmed_e1_wm": _summarize_real_jacobian_vs_base(trim_nom_jacs, fd_nom_jacs),
        },
        "real_motion_states_vs_base_10500": {
            "n_probes": int(real_probes["b"].numel()),
            "probe_cmd_vx_mean": round(float(real_probes["command"][:, 0].mean().item()), 4),
            "untrimmed_e1_wm": _summarize_real_jacobian_vs_base(untrim_real_jacs, base_real_jacs),
            "trimmed_e1_wm": _summarize_real_jacobian_vs_base(trim_real_jacs, base_real_jacs),
            "trimmed_vs_untrimmed": _summarize_real_jacobian_vs_base(trim_real_jacs, untrim_real_jacs),
        },
    }

    # Contiguous Motion 80/20 Holdout Experiment (ZERO train/val overlap via 24-frame purge gap!)
    print("\n[P2 Holdout] Running independent contiguous motion 80/20 WM holdout (24-frame purge gap)...", flush=True)
    ho_train_pool = build_pool_from_npz_sessions(
        e1_npzs,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=HO_TRAIN_RANGES,
        verify_contract=True,
    )
    ho_val_all_pool = build_pool_from_npz_sessions(
        e1_npzs,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=HO_VAL_ALL_RANGES,
        verify_contract=True,
    )
    ho_val_walk_pool = build_pool_from_npz_sessions(
        e1_npzs,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=HO_VAL_WALK_RANGES,
        verify_contract=True,
    )
    ho_val_stop_pool = build_pool_from_npz_sessions(
        e1_npzs,
        provenance=PROVENANCE_REAL_EST,
        step_convention=STEP_CONVENTION_PRE,
        device=device,
        sample_valid_ranges=HO_VAL_STOP_RANGES,
        verify_contract=True,
    )
    # Assert STRICT ZERO overlap between train supervised frames and val supervised frames!
    assert not bool((ho_train_pool.sample_valid & ho_val_all_pool.sample_valid).any().item())
    _, tt_ho_tr = ho_train_pool.valid_wm_starts(8, 16, respect_valid=True)
    _, tt_ho_va = ho_val_all_pool.valid_wm_starts(8, 16, respect_valid=True)
    tr_frames = set()
    for t0 in tt_ho_tr.tolist():
        tr_frames.update(range(t0, t0 + 9))
    va_frames = set()
    for t0 in tt_ho_va.tolist():
        va_frames.update(range(t0, t0 + 9))
    assert len(tr_frames & va_frames) == 0, f"Overlap detected between train and val WM windows!"

    ho_bundle = load_checkpoint_bundle(base_ckpt, device=device)
    ho_wm_info = train_continual_wm(ho_bundle, rep, payload_base["config"]["wm"], hist_pool, ho_train_pool, wm_cfg)
    ho_eval = {
        "split_spec": {
            "ep1_train": list(HO_TRAIN_RANGES[0]),
            "ep1_purge_gap": [506, 529],
            "ep1_val_all": list(HO_VAL_ALL_RANGES[0]),
            "ep1_val_walk": list(HO_VAL_WALK_RANGES[0]),
            "ep1_val_stop": list(HO_VAL_STOP_RANGES[0]),
            "ep2_train": list(HO_TRAIN_RANGES[1]),
            "ep2_purge_gap": [451, 474],
            "ep2_val_all": list(HO_VAL_ALL_RANGES[1]),
            "ep2_val_walk": list(HO_VAL_WALK_RANGES[1]),
            "ep2_val_stop": list(HO_VAL_STOP_RANGES[1]),
            "train_wm_h8_windows": int(tt_ho_tr.numel()),
            "val_all_wm_h8_windows": int(tt_ho_va.numel()),
            "zero_frame_overlap_verified": True,
        },
        "wm_train_info": ho_wm_info,
        "unseen_val_all": {
            "base_10500": eval_wm_detailed_horizons(ref_bundle, rep, ho_val_all_pool, horizons=(1, 8, 24), min_age=16, seed=781),
            "trimmed_ho80_wm": eval_wm_detailed_horizons(ho_bundle, rep, ho_val_all_pool, horizons=(1, 8, 24), min_age=16, seed=781),
        },
        "unseen_val_walking_only": {
            "base_10500": eval_wm_detailed_horizons(ref_bundle, rep, ho_val_walk_pool, horizons=(1, 8, 24), min_age=16, seed=782),
            "trimmed_ho80_wm": eval_wm_detailed_horizons(ho_bundle, rep, ho_val_walk_pool, horizons=(1, 8, 24), min_age=16, seed=782),
        },
        "unseen_val_stopping_only": {
            "base_10500": eval_wm_detailed_horizons(ref_bundle, rep, ho_val_stop_pool, horizons=(1, 8, 24), min_age=16, seed=783),
            "trimmed_ho80_wm": eval_wm_detailed_horizons(ho_bundle, rep, ho_val_stop_pool, horizons=(1, 8, 24), min_age=16, seed=783),
        },
        "sim_val_24k": {
            "base_10500": three_way_wm["sim_val_24k"]["base_10500"],
            "trimmed_ho80_wm": eval_wm_detailed_horizons(ho_bundle, rep, sim_val_pool, horizons=(1, 8, 24), min_age=16, seed=777),
        },
    }
    hw_b = ho_eval["unseen_val_walking_only"]["base_10500"]["h8"]
    hw_u = ho_eval["unseen_val_walking_only"]["trimmed_ho80_wm"]["h8"]
    print(
        f"[P2 Holdout] Unseen Walking-Only H=8 (N={hw_u['n_windows']}): "
        f"vxy {hw_b['vxy_rmse']:.5f} -> {hw_u['vxy_rmse']:.5f}, "
        f"vz {hw_b['vz_rmse']:.5f} -> {hw_u['vz_rmse']:.5f}, "
        f"qj {hw_b['qj_rmse']:.5f} -> {hw_u['qj_rmse']:.5f}, "
        f"z_fast {hw_b['z_fast_rmse']:.5f} -> {hw_u['z_fast_rmse']:.5f}",
        flush=True,
    )

    wm_report = {
        "q1_supermimic_path": pkg_path,
        "post_wm_ckpt": str(post_wm_ckpt),
        "post_wm_ckpt_sha256": _sha256_file(post_wm_ckpt),
        "p0_trim_and_sampling": p0_stats,
        "p1_wm_train": wm_info,
        "p2_admission_gate": gate_report,
        "p2_three_way_wm_eval": three_way_wm,
        "p2_jacobians_3way": jac_3way,
        "p2_contiguous_motion_holdout": ho_eval,
    }
    wm_report_path = out_dir / "wm_p1_p2_report.json"
    wm_report_path.write_text(json.dumps(wm_report, indent=2), encoding="utf-8")
    print(f"[P2] Saved {wm_report_path}", flush=True)

    if not gate_report["passed"]:
        print(f"[STOP] P0-4 WM->BPTT Admission Gate FAILED: {gate_report['fail_reasons']}. Refusing BPTT.", flush=True)
        return 2

    # =========================================================================
    # P3: 60-Step BPTT (identical recipe + instability guard) & Side-by-Side Eval
    # =========================================================================
    print("\n[P3] WM Gate PASSED! Starting 60-step BPTT on Trimmed E1...", flush=True)
    payload_post_wm = torch.load(post_wm_ckpt, map_location=device, weights_only=False)
    pre_bptt_hashes = {
        k: _sd_hash(getattr(trimmed_wm_bundle, attr).state_dict())
        for k, attr in (
            ("dynamics", "dynamics"),
            ("latent_dynamics", "latent_dynamics"),
            ("history_encoder", "history_encoder"),
            ("fast_encoder", "fast_encoder"),
            ("actor", "actor"),
        )
    }

    save_steps = (0, 5, 15, 30, 45, 60)
    saved_ckpts: dict[str, Path] = {}
    aborted_info: dict[str, Any] | None = None
    guard_env = _build_eval_env(env_cfg, "nominal", EVAL_REGIMES, envs_per_regime=4, eval_steps=300, device=device)

    def _on_save_step(step: int, bnd, critic_mod):
        tag = f"step{step}"
        ckpt_p = ckpt_dir / f"ckpt_step{step:03d}.pt"
        save_continual_checkpoint(
            payload_post_wm,
            bnd,
            critic_mod,
            ckpt_p,
            counters_update={
                "continual_stage": "real_est_e1_trimmed_bptt60",
                "bptt_step": int(step),
                "wm_steps": 300,
                "source_post_wm_ckpt": str(post_wm_ckpt),
                "ep1_active_range": list(EP1_ACTIVE_RANGE),
                "ep2_active_range": list(EP2_ACTIVE_RANGE),
            },
        )
        saved_ckpts[tag] = ckpt_p
        g = eval_policy_detailed(bnd, guard_env, envs_per_regime=4, eval_steps=300, noisy_obs=True, seed=2026)
        ov, fw = g["overall"], g["per_regime"]["forward"]
        print(
            f"  [guard {tag:6s}] NOM fall={ov['fall_pct']:5.1f}% rew={ov['rew_rate']:.3f} "
            f"vx_rmse={ov['vx_rmse']:.4f} | FWD vx_rmse={fw['vx_rmse']:.4f} vx_bias={fw['vx_bias']:+.4f} "
            f"vx_peak={fw['vx_peak_max']:.3f} pitch_fwd={fw['pitch_fwd_max_deg']:.1f}deg -> saved {ckpt_p.name}",
            flush=True,
        )
        if step > 0:
            reasons = []
            if ov["fall_pct"] > 5.0:
                reasons.append(f"nominal_fall_pct={ov['fall_pct']:.1f}% > 5%")
            if fw["vx_bias"] > 0.18:
                reasons.append(f"fwd_vx_bias={fw['vx_bias']:+.4f} > +0.18")
            if fw["vx_rmse"] > 0.18:
                reasons.append(f"fwd_vx_rmse={fw['vx_rmse']:.4f} > 0.18")
            if ov["pitch_fwd_max_deg"] > 28.0:
                reasons.append(f"pitch_fwd_max_deg={ov['pitch_fwd_max_deg']:.1f} > 28deg")
            if reasons:
                raise BPTTInstabilityAbort(step, "; ".join(reasons), {"overall": ov, "forward": fw})
        return {"ckpt_path": str(ckpt_p), "guard_overall": ov, "guard_forward": fw}

    bptt_summary: dict[str, Any] = {}
    try:
        bptt_res = train_anchored_bptt(
            trimmed_wm_bundle,
            ref_bundle,
            rep,
            tmp_env,
            payload_post_wm,
            hist_pool,
            trimmed_e1_pool,
            bptt_cfg_probe,
            save_actor_steps=save_steps,
            save_actor_callback=_on_save_step,
        )
        bptt_summary = {
            "completed": True,
            "bptt_time_s": bptt_res["bptt_time_s"],
            "bptt_log": bptt_res["bptt_log"],
            "saved_callbacks": bptt_res["saved_callbacks"],
        }
        for k in ("dynamics", "latent_dynamics", "history_encoder", "fast_encoder"):
            assert _sd_hash(getattr(trimmed_wm_bundle, k).state_dict()) == pre_bptt_hashes[k]
        print(f"[P3] Completed all 60 BPTT steps in {bptt_res['bptt_time_s']}s!", flush=True)
    except BPTTInstabilityAbort as exc:
        aborted_info = {"step": exc.step, "reason": exc.reason, "metrics": exc.metrics}
        bptt_summary = {"completed": False, "aborted": aborted_info}
        print(f"[P3] ABORTED by instability guard at step{exc.step}: {exc.reason}", flush=True)

    # Full closed-loop MuJoCo + IDENTICAL trimmed real-motion-start evaluation
    print("\n[P3 Eval] Running full closed-loop MuJoCo + trimmed real-motion-start evaluation...", flush=True)
    nom_env = _build_eval_env(env_cfg, "nominal", NOMINAL_EXTENDED_REGIMES, envs_per_regime=8, eval_steps=400, device=device)
    dr_envs = {
        pr: _build_eval_env(env_cfg, pr, EVAL_REGIMES, envs_per_regime=4, eval_steps=300, device=device)
        for pr in DR_EVAL_PRESETS
    }

    # Load previous untrimmed eval report (MuJoCo metrics already run with exact same protocol/seed=2026)
    untrim_prev = json.loads((untrimmed_bptt_dir / "eval_all_checkpoints.json").read_text(encoding="utf-8"))

    eval_trimmed: dict[str, Any] = {}
    targets = [("base_10500", base_ckpt)] + [
        (f"step{s}", saved_ckpts[f"step{s}"]) for s in save_steps if f"step{s}" in saved_ckpts
    ]
    for tag, ckpt_p in targets:
        t_e = time.perf_counter()
        bnd = ref_bundle if tag == "base_10500" else load_checkpoint_bundle(ckpt_p, device=device)
        nom_res = eval_policy_detailed(bnd, nom_env, envs_per_regime=8, eval_steps=400, noisy_obs=True, seed=2026, include_per_regime=True)
        dr_res = {
            pr: eval_policy_detailed(bnd, dr_envs[pr], envs_per_regime=4, eval_steps=300, noisy_obs=True, seed=2026, include_per_regime=False)["overall"]
            for pr in DR_EVAL_PRESETS
        }
        old6_rew = sum(dr_res[pr]["rew_rate"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)
        old6_fall = sum(dr_res[pr]["fall_pct"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)
        old6_vx = sum(dr_res[pr]["vx_rmse"] for pr in OLD_DR_PRESETS) / len(OLD_DR_PRESETS)

        real_ep1_trim = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, ep1_trimmed_pool, horizon=24, min_age=16, max_starts=512, seed=901)
        real_ep2_trim = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, ep2_trimmed_pool, horizon=24, min_age=16, max_starts=512, seed=902)
        sim_val_img = eval_real_starts_and_imagination(bnd, ref_bundle, rep, tmp_env, sim_val_pool, horizon=24, min_age=16, max_starts=512, seed=903)

        eval_trimmed[tag] = {
            "ckpt_path": str(ckpt_p),
            "ckpt_sha256": _sha256_file(ckpt_p),
            "nominal_9regimes_8s": nom_res,
            "dr_presets_6s": dr_res,
            "old6_dr_mean": {"rew_rate": round(old6_rew, 3), "fall_pct": round(old6_fall, 2), "vx_rmse": round(old6_vx, 4)},
            "real_motion_starts_ep1": real_ep1_trim,
            "real_motion_starts_ep2": real_ep2_trim,
            "sim_val_starts": sim_val_img,
            "eval_wall_s": round(time.perf_counter() - t_e, 2),
        }
        ov, fw, fw8 = nom_res["overall"], nom_res["per_regime"]["forward"], nom_res["per_regime"]["fwd08"]
        ood = dr_res["ood_heavy_torso_3p5kg"]
        print(
            f"  [TRIM {tag:10s}] NOM9 fall={ov['fall_pct']:4.1f}% rew={ov['rew_rate']:.3f} vx={ov['vx_rmse']:.4f} "
            f"pitch={ov['pitch_fwd_max_deg']:4.1f}deg | FWD06 bias={fw['vx_bias']:+.4f} peak={fw['vx_peak_max']:.3f} | "
            f"OLD6 fall={old6_fall:4.1f}% rew={old6_rew:.3f} | OOD3.5kg fall={ood['fall_pct']:4.1f}% rew={ood['rew_rate']:.3f} | "
            f"EP2_trim_img bias={real_ep2_trim['imagined_h24']['vx_bias']:+.4f} rmse={real_ep2_trim['imagined_h24']['vx_rmse']:.4f} "
            f"act_mae={real_ep2_trim['action_diff_vs_10500_full']['mae']:.4f}",
            flush=True,
        )

    base_old6_rew = eval_trimmed["base_10500"]["old6_dr_mean"]["rew_rate"]
    base_nom_rew = eval_trimmed["base_10500"]["nominal_9regimes_8s"]["overall"]["rew_rate"]
    for res in eval_trimmed.values():
        res["old6_retention_pct"] = round(100.0 * res["old6_dr_mean"]["rew_rate"] / max(base_old6_rew, 1e-6), 2)
        res["nom9_retention_pct"] = round(100.0 * res["nominal_9regimes_8s"]["overall"]["rew_rate"] / max(base_nom_rew, 1e-6), 2)

    # Also evaluate Untrimmed checkpoints on the EXACT SAME trimmed real motion starts (apples-to-apples!)
    print("\n[P3 Eval] Evaluating Untrimmed checkpoints on identical trimmed real motion starts...", flush=True)
    untrimmed_on_trimmed_starts: dict[str, Any] = {}
    for s in (0, 5, 15, 30, 45):
        p_u = untrimmed_bptt_dir / "checkpoints" / f"ckpt_step{s:03d}.pt"
        if not p_u.exists():
            continue
        bnd_u = load_checkpoint_bundle(p_u, device=device)
        e1_u = eval_real_starts_and_imagination(bnd_u, ref_bundle, rep, tmp_env, ep1_trimmed_pool, horizon=24, min_age=16, max_starts=512, seed=901)
        e2_u = eval_real_starts_and_imagination(bnd_u, ref_bundle, rep, tmp_env, ep2_trimmed_pool, horizon=24, min_age=16, max_starts=512, seed=902)
        untrimmed_on_trimmed_starts[f"step{s}"] = {
            "real_motion_starts_ep1": e1_u,
            "real_motion_starts_ep2": e2_u,
            "mujoco_summary_from_untrimmed_run": {
                "nom9_overall": untrim_prev["evaluation"][f"step{s}"]["nominal_9regimes_8s"]["overall"],
                "nom9_retention_pct": untrim_prev["evaluation"][f"step{s}"]["nom9_retention_pct"],
                "old6_dr_mean": untrim_prev["evaluation"][f"step{s}"]["old6_dr_mean"],
                "old6_retention_pct": untrim_prev["evaluation"][f"step{s}"]["old6_retention_pct"],
                "ood_3p5kg": untrim_prev["evaluation"][f"step{s}"]["dr_presets_6s"]["ood_heavy_torso_3p5kg"],
            },
        }
        print(
            f"  [UNTR step{s:<6d}] EP2_trim_img bias={e2_u['imagined_h24']['vx_bias']:+.4f} "
            f"rmse={e2_u['imagined_h24']['vx_rmse']:.4f} ret={e2_u['imagined_h24']['return_no_bootstrap']:.3f} "
            f"act_mae={e2_u['action_diff_vs_10500_full']['mae']:.4f}",
            flush=True,
        )

    final_report = {
        "ok": aborted_info is None,
        "aborted": aborted_info,
        "total_wall_s": round(time.perf_counter() - t0_all, 2),
        "bptt": bptt_summary,
        "trimmed_evaluation": eval_trimmed,
        "untrimmed_on_identical_trimmed_starts": untrimmed_on_trimmed_starts,
    }
    final_path = out_dir / "eval_trimmed_vs_untrimmed.json"
    final_path.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
    print(f"\n[done] Saved full P3 comparison -> {final_path} (total wall={final_report['total_wall_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
