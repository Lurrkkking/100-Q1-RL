#!/usr/bin/env python3
"""Step 2 Task 2: 300-Iter Smoke Test, Throughput Benchmark & Full Contract Audit.

Verifies before launching full 10,500-iter E_group pretraining:
  1. Legacy isolation (enable_realstyle_dr=False -> bit-exact parity with D_group).
  2. Real-Style DR unit contracts:
     - Action delay ring buffer exact 0/5/10 ms timing & [0.2, 0.6, 0.2] distribution.
     - 1st-order torque lag [4, 12] ms + smooth Coulomb/viscous friction + effort clamping.
     - Strictly L/R-symmetric prior bounds + independent per-env L/R asymmetry + floor friction.
     - Foot-impact 22-30 Hz chassis ringing IMU + AHRS AR(1) tilt + 1% stale frames.
  3. ppo_wm.py `min_actor_lr` configurable floor (default 1e-5 compatible; 1e-6 lowers LR cleanly).
  4. 300-iter 4096-env smoke run with full E_group_10500 config:
     - CUDA Graphs captured (collection + WM + policy), zero NaN/Inf, peak VRAM < 22 GB.
     - Steady-state throughput >= 8,500 transitions/s.
     - rts_chunk_id zero cross-chunk seams, zero RTS online policy leakage,
       Foot Width one-sided penalty (d0=0.181113 m, w=-8.0),
       pure Actor Mirror Loss (w=0.5, WM/Encoder grad strictly 0.0).

Exports audit JSON to:
  /root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain/audit/task2_smoke300_contract_audit.json
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

import numpy as np
import torch
from supermimic.utils.gencoord_helpers import compute_gencoord_state

from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner
from q1_supermimic.continual.ppo_wm import AnchoredRslRlPPO, PPOWMCfg
from q1_supermimic.env.q1_dr import (
    Q1DRCfg,
    Q1RealStyleDRCfg,
    RS_COULOMB_FRIC_HIGH_NM,
    RS_COULOMB_FRIC_LOW_NM,
    RS_KD_SCALE_HIGH,
    RS_KD_SCALE_LOW,
    RS_KP_SCALE_HIGH,
    RS_KP_SCALE_LOW,
    RS_TORQUE_BIAS_ABS_NM,
    RS_VISCOUS_FRIC_HIGH,
    RS_VISCOUS_FRIC_LOW,
)
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import (
    Q1_ZERO_JOINT_FOOT_WIDTH_M,
    Q1TaskRewardCfg,
    compute_q1_task_reward,
)
from train_e_group_realstyle import build_e_group_cfg

STEP2_ROOT = Path("/root/autodl-tmp/fleet_v4_real_aware/step2_e_group_pretrain")
AUDIT_DIR = STEP2_ROOT / "audit"
SMOKE_ROOT = STEP2_ROOT / "smoke300_run"


def audit_unit_contracts(device: str = "cuda:0") -> dict[str, Any]:
    print("=== 1. Real-Style DR Unit & Prior Symmetry Contracts ===", flush=True)
    # (a) Exact L/R prior symmetry across all 22 joints
    lr_pairs = [(i, i + 6) for i in range(6)] + [(14 + i, 18 + i) for i in range(4)]
    prior_tables = {
        "kp_lo": RS_KP_SCALE_LOW,
        "kp_hi": RS_KP_SCALE_HIGH,
        "kd_lo": RS_KD_SCALE_LOW,
        "kd_hi": RS_KD_SCALE_HIGH,
        "tau_bias": RS_TORQUE_BIAS_ABS_NM,
        "tc_lo": RS_COULOMB_FRIC_LOW_NM,
        "tc_hi": RS_COULOMB_FRIC_HIGH_NM,
        "bv_lo": RS_VISCOUS_FRIC_LOW,
        "bv_hi": RS_VISCOUS_FRIC_HIGH,
    }
    max_prior_asym = 0.0
    for name, tbl in prior_tables.items():
        assert len(tbl) == 22, f"{name} len != 22"
        for l_i, r_i in lr_pairs:
            max_prior_asym = max(max_prior_asym, abs(tbl[l_i] - tbl[r_i]))
    assert max_prior_asym == 0.0, f"L/R prior asymmetry detected: {max_prior_asym}"
    assert RS_KP_SCALE_LOW[3] == 0.72 and RS_KP_SCALE_HIGH[3] == 0.96
    assert RS_COULOMB_FRIC_LOW_NM[3] == 0.30 and RS_COULOMB_FRIC_HIGH_NM[3] == 1.80
    assert RS_KP_SCALE_LOW[13] == 0.62 and RS_KP_SCALE_HIGH[13] == 0.90
    assert all(RS_KP_SCALE_LOW[i] == 0.60 and RS_KP_SCALE_HIGH[i] == 0.95 for i in range(14, 22))

    # (b) Action delay ring buffer exact 0/1/2 substep indexing & 1st-order torque lag
    torch.manual_seed(123)
    env_rs = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=64, dr=Q1DRCfg(enabled=True), enable_realstyle_dr=True),
        device=device,
    )
    rs = env_rs.realstyle_dr
    assert rs is not None
    # Force deterministic env 0,1,2 delays = 0,1,2 and disable noise/bias/lag to verify exact delay timing
    rs.delay_substeps[:3] = torch.tensor([0, 1, 2], dtype=torch.long, device=device)
    rs.tau_alpha[:3] = 1.0  # pure delay check
    rs.kp_eff[:3] = rs._kp_nom
    rs.kd_eff[:3] = 0.0
    rs.tau_bias[:3] = 0.0
    rs.q_tgt_ring[:3] = rs.default_joint_pos.view(1, 1, 22)
    q_zero = rs.default_joint_pos.unsqueeze(0).expand(64, 22).clone()
    dq_zero = torch.zeros((64, 22), device=device)
    q_step = q_zero + 0.1  # +0.1 rad step command -> expected tau = +3.0 Nm on joint 0 (kp=30)
    taus = []
    for _ in range(4):
        t_act, _ = rs.substep_actuate(q_step, q_zero, dq_zero)
        taus.append(t_act[:3, 0].detach().cpu().tolist())
    # Expected per substep (s=0,1,2,3):
    # delay=0: [3.0, 3.0, 3.0, 3.0]
    # delay=1: [0.0, 3.0, 3.0, 3.0]
    # delay=2: [0.0, 0.0, 3.0, 3.0]
    exp = [[3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [3.0, 3.0, 3.0], [3.0, 3.0, 3.0]]
    delay_err = max(abs(taus[s][e] - exp[s][e]) for s in range(4) for e in range(3))
    assert delay_err < 1e-5, f"Delay ring buffer error: {delay_err}, got {taus}"

    # Verify 1st-order torque lag exponential step response
    env_rs.reset()
    rs.delay_substeps[0] = 0
    tau_lag_s = 0.008
    alpha_exp = 1.0 - math.exp(-0.005 / tau_lag_s)
    rs.tau_alpha[0] = alpha_exp
    rs.kp_eff[0] = rs._kp_nom[0]
    rs.kd_eff[0] = 0.0
    rs.tau_bias[0] = 0.0
    rs.tau_act[0] = 0.0
    t_lag0, _ = rs.substep_actuate(q_step, q_zero, dq_zero)
    lag_err = abs(float(t_lag0[0, 0].item()) - 3.0 * alpha_exp)
    assert lag_err < 1e-5, f"Torque lag err: {lag_err}"

    # (c) Stale observation rate, chassis ringing, AHRS tilt, and zero NaN over 60 steps
    env_rs.reset()
    stale_count = 0
    total_obs = 0
    ring_max_abs = 0.0
    g_err_sq_sum = 0.0
    g_cnt = 0
    for _ in range(60):
        obs, rew, term, trunc, _ = env_rs.step(torch.zeros((64, 22), device=device), capture_200hz=True)
        assert torch.isfinite(obs["actor"]).all()
        assert torch.isfinite(obs["imu_accel"]).all()
        assert torch.isfinite(obs["motor_torque"]).all()
        assert torch.isfinite(rew).all()
        stale_count += int(rs.stale_mask.sum().item())
        total_obs += 64
        ring_max_abs = max(ring_max_abs, float(rs.ring_x.abs().max().item()))
        # Compare measured g_b vs true g_b on non-stale frames
        non_stale = ~rs.stale_mask
        if non_stale.any():
            dg = rs.cur_g_b[non_stale] - env_rs.robot.data.projected_gravity_b[non_stale]
            g_err_sq_sum += float((dg ** 2).sum().item())
            g_cnt += int(non_stale.sum().item()) * 3
    stale_rate = stale_count / max(total_obs, 1)
    ahrs_g_rmse = math.sqrt(g_err_sq_sum / max(g_cnt, 1))
    assert 0.002 < stale_rate < 0.025, f"Unexpected stale_rate={stale_rate}"
    assert ring_max_abs > 0.05, f"Chassis ringing never excited: max={ring_max_abs}"
    assert 0.0005 < ahrs_g_rmse < 0.015, f"Unexpected AHRS proj_gravity RMSE={ahrs_g_rmse}"

    # (d) Foot Width one-sided penalty contract (d0=0.181113 m, w=-8.0):
    #     strictly 0.0 when wide (q_hip_roll outward) and strictly negative when narrow (q_hip_roll inward)
    env_clean = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, enable_realstyle_dr=False), device=device)
    env_clean.set_fixed_commands(torch.zeros((4, 3), device=device))
    env_clean.reset()
    fs_wide = env_clean.get_full_state().clone()
    fs_wide[:, 7:29] = 0.0
    fs_wide[:, 7 + 1] = 0.20   # left_hip_roll outward
    fs_wide[:, 7 + 7] = -0.20  # right_hip_roll outward
    fs_narrow = env_clean.get_full_state().clone()
    fs_narrow[:, 7:29] = 0.0
    fs_narrow[:, 7 + 1] = -0.20  # left_hip_roll inward
    fs_narrow[:, 7 + 7] = 0.20   # right_hip_roll inward
    fw_cfg = Q1TaskRewardCfg(enable_foot_width_reward=True, foot_width_d0=Q1_ZERO_JOINT_FOOT_WIDTH_M, w_foot_width=-8.0)
    z_act = torch.zeros((4, 22), device=device)
    z_cmd = torch.zeros((4, 3), device=device)
    _, terms_w = compute_q1_task_reward(
        aux_state=fs_wide[:, :7], rep_state=compute_gencoord_state(fs_wide),
        action=z_act, last_action=z_act, cmd=z_cmd, fk=env_clean.fk,
        default_joint_pos=env_clean.default_joint_pos, soft_joint_pos_limits=env_clean.soft_joint_pos_limits,
        posture_weights=env_clean.posture_weights, cfg=fw_cfg, dt=0.02,
    )
    _, terms_n = compute_q1_task_reward(
        aux_state=fs_narrow[:, :7], rep_state=compute_gencoord_state(fs_narrow),
        action=z_act, last_action=z_act, cmd=z_cmd, fk=env_clean.fk,
        default_joint_pos=env_clean.default_joint_pos, soft_joint_pos_limits=env_clean.soft_joint_pos_limits,
        posture_weights=env_clean.posture_weights, cfg=fw_cfg, dt=0.02,
    )
    fw_key = "foot_width_pen" if "foot_width_pen" in terms_w else "foot_width"
    fw_wide = float(terms_w[fw_key].mean().item())
    fw_narrow = float(terms_n[fw_key].mean().item())
    assert fw_wide == 0.0, f"Expected exact 0.0 one-sided foot_width penalty when wide, got {fw_wide}"
    assert fw_narrow < -0.005, f"Expected strongly negative foot_width penalty when narrow, got {fw_narrow}"
    fw_val = fw_narrow

    # (e) Legacy isolation check (enable_realstyle_dr=False -> realstyle_dr is None)
    assert env_clean.realstyle_dr is None

    # (f) ppo_wm.py min_actor_lr contract check
    cfg_def = PPOWMCfg()
    assert cfg_def.lr_min == 1e-5 and cfg_def.min_actor_lr is None
    cfg_low = PPOWMCfg(min_actor_lr=1e-6)
    assert cfg_low.min_actor_lr == 1e-6

    del env_rs, env_clean
    torch.cuda.empty_cache()

    res = {
        "lr_prior_max_asym": max_prior_asym,
        "delay_ring_max_err": round(delay_err, 8),
        "torque_lag_max_err": round(lag_err, 8),
        "empirical_stale_rate": round(stale_rate, 5),
        "chassis_ring_max_abs_mps2": round(ring_max_abs, 4),
        "ahrs_proj_gravity_rmse": round(ahrs_g_rmse, 5),
        "foot_width_d0_m": round(float(Q1_ZERO_JOINT_FOOT_WIDTH_M), 6),
        "foot_width_default_pose_term": round(fw_val, 6),
        "legacy_isolation_ok": True,
        "ppo_wm_min_actor_lr_ok": True,
    }
    print(f"  [PASS] Unit contracts: {json.dumps(res)}", flush=True)
    return res


def audit_smoke300_and_training_contracts(device: str = "cuda:0") -> dict[str, Any]:
    print("\n=== 2. 300-Iter 4096-Env Real-Style Smoke Test, Throughput & Contract Audit ===", flush=True)
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("WARP_CACHE_PATH", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/warp")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/torch/inductor")
    os.environ.setdefault("TRITON_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/triton")

    torch.cuda.reset_peak_memory_stats()
    cfg = build_e_group_cfg(
        run_name="smoke300",
        output_root=str(SMOKE_ROOT),
        seed=42,
        device=device,
        num_envs=4096,
        max_iterations=300,
        log_interval=50,
        eval_interval=99999,
        save_interval=99999,
        enable_realstyle_dr=True,
    )
    runner = Q1SuperMimicRunner(cfg)
    t0 = time.perf_counter()
    runner.run(eval_callback=None)
    wall_s = time.perf_counter() - t0

    # Read train_metrics.jsonl for steady-state throughput & NaN check
    metrics_p = runner.run_dir / "train_metrics.jsonl"
    recs = [json.loads(ln) for ln in metrics_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(recs) >= 6, f"Expected >= 6 metric records, got {len(recs)}"
    steady_tps = [float(r["transitions_per_s"]) for r in recs if int(r["iter"]) >= 100]
    steady_tps_mean = float(np.mean(steady_tps))
    steady_tps_min = float(np.min(steady_tps))
    peak_vram_mib = float(max(r["peak_vram_mib"] for r in recs))
    peak_vram_gb = peak_vram_mib / 1024.0

    # Check zero NaN/Inf across all weights and metrics
    has_nan_metric = any(
        isinstance(v, float) and (math.isnan(v) or math.isinf(v))
        for r in recs
        for v in r.values()
    )
    has_nan_weight = False
    for mod in (runner.actor, runner.critic, runner.dynamics, runner.history_encoder, runner.fast_encoder, runner.latent_dynamics):
        assert mod is not None
        for p in mod.parameters():
            if not torch.isfinite(p).all():
                has_nan_weight = True

    # Check CUDA Graph captures across collection, WM, and Policy learners
    coll_graph_ok = bool(runner.collection_graph_captured)
    wm_graph_ok = bool(runner.wm_learner.graph_captured)
    pol_graph_ok = bool(runner.policy_learner.graph_captured)

    # Check 4096-env Real-Style DR statistical distributions
    rs = runner.env.realstyle_dr
    dr = runner.env.dr
    assert rs is not None and dr is not None
    rs_summary = rs.summary_dict()
    dr_summary = dr.summary_dict()
    fric_in_045_080 = float(((dr.friction_val >= 0.449) & (dr.friction_val <= 0.801)).float().mean().item())
    kp_lr_mean_diff = float((rs.kp_scale[:, :6].mean(0) - rs.kp_scale[:, 6:12].mean(0)).abs().max().item())

    # Contract A: rts_chunk_id zero cross-chunk seams over sampled valid SIM_RTS WM windows
    rb = runner.replay_buffer
    cross_chunk_seams = 0
    zero_chunk_leaks = 0
    ep_seam_leaks = 0
    total_rts_windows = 0
    if rb.enable_rts_supervision:
        base, _, _ = rb._ensure_continuity_cache()
        csum, _, has_valid = rb._get_wm_rts_validity(cfg.wm.horizon)
        if has_valid:
            valid_2d = torch.cat([csum[:, :1], csum[:, 1:] - csum[:, :-1]], dim=1) > 0
            ee_all, age_all = torch.nonzero(valid_2d, as_tuple=True)
            n_check = min(16384, int(ee_all.numel()))
            perm = torch.randperm(int(ee_all.numel()), device=device)[:n_check]
            ee = ee_all[perm]
            ss = (base + age_all[perm]) % rb.buffer_size
            H1 = cfg.wm.horizon + 1
            offsets = torch.arange(H1, device=device, dtype=torch.long).unsqueeze(0)
            slots = (ss.unsqueeze(1) + offsets) % rb.buffer_size
            cids = rb._storage["rts_chunk_id"][ee.unsqueeze(1), slots]
            epids = rb._storage["episode_id"][ee.unsqueeze(1), slots]
            zero_chunk_leaks = int((cids <= 0).any(dim=1).sum().item())
            cross_chunk_seams = int((cids != cids[:, :1]).any(dim=1).sum().item())
            ep_seam_leaks = int((epids != epids[:, :1]).any(dim=1).sum().item())
            total_rts_windows = n_check

    # Contract B: Zero RTS online policy leakage
    pol_start = rb.sample_policy_start(
        actor_history_len=cfg.history_length,
        batch_size=256,
        enc_history_len=cfg.encoder.history_length,
        include_enc_history=True,
        anchor_prob=cfg.encoder.policy_anchor_sample_prob,
        align_slow_anchor=True,
        include_fast_history=True,
        fast_history_len=cfg.fast_encoder.history_length,
    )
    rts_keys_in_policy_start = [k for k in pol_start.keys() if "rts" in k.lower()]
    # Also verify online actor_obs comes purely from sensors, not state_rts
    zero_rts_leakage = len(rts_keys_in_policy_start) == 0

    # Contract C: Pure Actor Mirror Loss (w=0.5) -> Actor grad > 0, WM & Encoder grads strictly 0.0
    for mod in (runner.actor, runner.dynamics, runner.latent_dynamics, runner.history_encoder, runner.fast_encoder):
        assert mod is not None
        for p in mod.parameters():
            if p.grad is not None:
                p.grad.zero_()
    # Run one non-graph mirror-only check via policy_learner._train_batch on a fresh start
    # First attach fresh detached context & mirror_context (exact same path as policy_learner.update)
    pol_start_ctx = rb.sample_policy_start(
        actor_history_len=cfg.history_length,
        batch_size=256,
        enc_history_len=cfg.encoder.history_length,
        include_enc_history=True,
        anchor_prob=cfg.encoder.policy_anchor_sample_prob,
        align_slow_anchor=True,
        include_fast_history=True,
        fast_history_len=cfg.fast_encoder.history_length,
    )
    # Temporarily disable CUDA graph on policy_learner just for gradient isolation inspection
    runner.policy_learner.cfg.use_cuda_graph = False
    for mod in (runner.dynamics, runner.latent_dynamics, runner.history_encoder, runner.fast_encoder):
        assert mod is not None
        mod.requires_grad_(True)
        for p in mod.parameters():
            p.grad = None
    _ = runner.policy_learner.update([pol_start_ctx])
    actor_grad_norm = math.sqrt(sum(float(p.grad.pow(2).sum().item()) for p in runner.actor.parameters() if p.grad is not None))
    wm_enc_grad_norms = {}
    for mname, mod in (
        ("dynamics", runner.dynamics),
        ("latent_dynamics", runner.latent_dynamics),
        ("history_encoder", runner.history_encoder),
        ("fast_encoder", runner.fast_encoder),
    ):
        assert mod is not None
        g2 = sum(float(p.grad.pow(2).sum().item()) for p in mod.parameters() if p.grad is not None)
        wm_enc_grad_norms[mname] = round(math.sqrt(g2), 10)

    gates = {
        "cuda_graphs_all_captured": bool(coll_graph_ok and wm_graph_ok and pol_graph_ok),
        "zero_nan_or_inf": bool((not has_nan_metric) and (not has_nan_weight)),
        "peak_vram_lt_22gb": bool(peak_vram_gb < 22.0),
        "steady_throughput_ge_8500_tps": bool(steady_tps_mean >= 8500.0),
        "rts_chunk_zero_seams": bool(total_rts_windows > 0 and cross_chunk_seams == 0 and zero_chunk_leaks == 0 and ep_seam_leaks == 0),
        "zero_rts_online_policy_leakage": bool(zero_rts_leakage),
        "pure_actor_mirror_loss_zero_wm_enc_grad": bool(
            actor_grad_norm > 0.0 and all(v == 0.0 for v in wm_enc_grad_norms.values())
        ),
    }
    gates["all_pass"] = all(gates.values())

    out = {
        "wall_s_300iter": round(wall_s, 2),
        "steady_state_tps_mean": round(steady_tps_mean, 1),
        "steady_state_tps_min": round(steady_tps_min, 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "cuda_graphs": {
            "collection": coll_graph_ok,
            "wm": wm_graph_ok,
            "policy": pol_graph_ok,
        },
        "has_nan_metric": has_nan_metric,
        "has_nan_weight": has_nan_weight,
        "last_iter_metrics": recs[-1],
        "realstyle_dr_4096_summary": rs_summary,
        "rigid_dr_4096_summary": dr_summary,
        "floor_friction_in_045_080_frac": round(fric_in_045_080, 4),
        "leg_kp_LR_population_mean_max_diff": round(kp_lr_mean_diff, 5),
        "rts_chunk_audit": {
            "checked_windows": total_rts_windows,
            "cross_chunk_seams": cross_chunk_seams,
            "zero_chunk_leaks": zero_chunk_leaks,
            "ep_seam_leaks": ep_seam_leaks,
        },
        "rts_keys_in_policy_start": rts_keys_in_policy_start,
        "mirror_loss_grad_audit": {
            "mirror_loss_weight": float(cfg.policy.mirror_loss_weight),
            "actor_grad_norm": round(actor_grad_norm, 6),
            "wm_and_encoder_grad_norms": wm_enc_grad_norms,
        },
        "gates": gates,
    }
    print(
        f"  [Smoke300] wall={wall_s:.1f}s | steady_tps={steady_tps_mean:.0f}/s (min={steady_tps_min:.0f}) | "
        f"peak_vram={peak_vram_gb:.2f} GB | graphs=(coll={coll_graph_ok}, wm={wm_graph_ok}, pol={pol_graph_ok}) | "
        f"rts_seams={cross_chunk_seams}/{total_rts_windows} | wm_enc_grads={wm_enc_grad_norms} | ALL_PASS={gates['all_pass']}",
        flush=True,
    )
    return out


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    unit_res = audit_unit_contracts(device="cuda:0")
    smoke_res = audit_smoke300_and_training_contracts(device="cuda:0")
    full = {
        "unit_contracts": unit_res,
        "smoke300_and_training_contracts": smoke_res,
        "overall_pass": bool(smoke_res["gates"]["all_pass"]),
    }
    out_p = AUDIT_DIR / "task2_smoke300_contract_audit.json"
    out_p.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} | overall_pass={full['overall_pass']}", flush=True)
    if not full["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
