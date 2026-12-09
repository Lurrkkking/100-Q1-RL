#!/usr/bin/env python3
"""Complete 3-Seed Validation for Joint-RTS-PPO + Fast Persistent-Env Phase 4 GPU Eval.

Reuses a SINGLE persistent `Q1VelocityEnv(num_envs=32)` for `evaluate_gait_and_symmetry`
instead of rebuilding Warp/MuJoCo 60 times (10x faster with identical numerical results).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from supermimic.utils.gencoord_helpers import compute_gencoord_state
from tensordict import TensorDict

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from run_final_mechanism_validation import (
    DGROUP_10500_CKPT,
    DG_SIM_GT_TRAIN,
    DG_SIM_GT_VAL,
    DG_SIM_RTS_TRAIN,
    _eval_old6,
)
from run_ppo_wm_vs_bptt import (
    CKPT_ROOT,
    CONDITION,
    OUT_ROOT,
    PPO_EXTRA_SEED_FULL_EVAL_ITERS,
    PPO_EXTRA_SEED_SAVE_ITERS,
    SCALE,
    SCALE_B_CKPTS,
    SCALE_B_DS,
    _cpu_realstyle_eval_worker,
    _json_default,
    _sha256,
)
from q1_supermimic.algo.history_encoder import CausalContextSmoother
from q1_supermimic.assets.q1_asset import Q1_FOOT_SOLE_Z_OFFSET
from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.deep_diagnostics import eval_pred_vs_true_reward_gap
from q1_supermimic.continual.pool import (
    PROVENANCE_REAL_EST,
    PROVENANCE_SIM_GT,
    STEP_CONVENTION_PRE,
    build_pool_from_dict,
)
from q1_supermimic.continual.ppo_wm import PPOWMCfg, train_ppo_wm
from q1_supermimic.continual.trainer import save_continual_checkpoint
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, compute_q1_fk_bodies
from q1_supermimic.scripts.eval_gait_symmetry import (
    GAIT_SYMMETRY_REGIMES,
    _asym_pct,
    _extract_contact_episodes,
    _extract_swing_peaks_and_steps,
)
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle


@torch.no_grad()
def evaluate_gait_and_symmetry_cached(
    bundle,
    env: Q1VelocityEnv,
    cmds: torch.Tensor,
    *,
    device: str = "cuda:0",
    envs_per_regime: int = 4,
    eval_steps: int = 300,
    settle_steps: int = 50,
    d0: float = Q1_ZERO_JOINT_FOOT_WIDTH_M,
) -> dict[str, Any]:
    """Exact same logic as `evaluate_gait_and_symmetry`, reusing a persistent `Q1VelocityEnv`."""
    actor = bundle.actor.eval()
    slow_enc = bundle.history_encoder.eval() if bundle.history_encoder is not None else None
    fast_enc = bundle.fast_encoder.eval() if bundle.fast_encoder is not None else None

    regime_names = list(GAIT_SYMMETRY_REGIMES.keys())
    num_envs = len(regime_names) * envs_per_regime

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
            l_arm_rom.append(float(np.ptp(qe[:, 14]) + np.ptp(qe[:, 17])))
            r_arm_rom.append(float(np.ptp(qe[:, 18]) + np.ptp(qe[:, 21])))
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
            "foot_width_mean_m": round(float(np.mean(ls)), 4),
            "foot_width_p05_m": round(float(np.percentile(ls, 5)), 4),
            "foot_width_below_d0_pct": round(float(100.0 * np.mean(ls < d0)), 2),
            "step_len_asym_pct": round(_asym_pct(_m(l_step), _m(r_step)), 2),
            "stance_asym_pct": round(_asym_pct(_m(l_stance), _m(r_stance)), 2),
            "swing_asym_pct": round(_asym_pct(_m(l_swing), _m(r_swing)), 2),
            "swing_peak_asym_pct": round(_asym_pct(_m(l_peak), _m(r_peak)), 2),
            "arm_rom_asym_pct": round(_asym_pct(_m(l_arm_rom), _m(r_arm_rom)), 2),
            "leg_rom_asym_pct": round(_asym_pct(_m(l_leg_rom), _m(r_leg_rom)), 2),
        }

    cat_ls = np.concatenate(all_lat_sep) if all_lat_sep else np.array([0.0])
    lp, ln = per_regime.get("lat_pos", {}), per_regime.get("lat_neg", {})
    tp, tn = per_regime.get("turn_pos", {}), per_regime.get("turn_neg", {})
    f5, f8, b4 = per_regime.get("fwd_05", {}), per_regime.get("fwd_08", {}), per_regime.get("bwd_04", {})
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
    return {"ckpt": "<cached-env>", "dr_preset": None, "summary": summary, "per_regime": per_regime}


def main() -> None:
    device = "cuda:0"
    report_path = OUT_ROOT / "formal_matrix_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    def _save() -> None:
        report_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")

    ref_bundle = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=ref_bundle.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )
    sim_gt_train = build_pool_from_dict(
        torch.load(DG_SIM_GT_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_rts_train = build_pool_from_dict(
        torch.load(DG_SIM_RTS_TRAIN, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    sim_gt_val = build_pool_from_dict(
        torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
    rs_rts_train = build_pool_from_dict(
        torch.load(SCALE_B_DS / f"{CONDITION}_{SCALE}_train_sim_rts.pt", map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_REAL_EST, step_convention=STEP_CONVENTION_PRE, device=device,
    )

    # 1. Add 2 extra seeds (1142, 2142) for Joint-RTS-PPO so ALL 3 Joint PPO-WM variants have 3 seeds!
    print("================ [STEP 1] 3-SEED VALIDATION FOR Joint-RTS-PPO ================", flush=True)
    ckpt0_rts = SCALE_B_CKPTS / "REALSTYLE-Joint-RTS" / "ckpt_step000.pt"
    pl0_rts = torch.load(ckpt0_rts, map_location="cpu", weights_only=False)
    for seed in (1142, 2142):
        arm_name = f"Joint-RTS-PPO-s{seed}"
        if arm_name in report["arms"] and report["arms"][arm_name].get("train_done", False):
            print(f"  [Skip] {arm_name} already trained.", flush=True)
            continue
        b_arm = load_checkpoint_bundle(ckpt0_rts, device=device)
        arm_ckpt_dir = CKPT_ROOT / arm_name
        stages: dict[str, Any] = {}

        def _cb(it: int, cur_b, cur_c, meta: dict[str, Any], _dir=arm_ckpt_dir, _st=stages, _an=arm_name, _sd=seed):
            p = save_continual_checkpoint(
                pl0_rts, cur_b, cur_c, _dir / f"ckpt_iter{it:03d}.pt",
                counters_update={"condition": CONDITION, "arm": _an, "wm_init": "Joint-RTS", "method": "PPO-WM", "ppo_iter": it, "seed": _sd},
            )
            _st[f"iter{it}"] = {"ckpt_path": str(p), "ckpt_sha256": _sha256(p), "train_meta": meta}
            return {"saved": str(p)}

        print(f"  >>> Training {arm_name} ...", flush=True)
        res = train_ppo_wm(
            b_arm, ref_bundle, rep, tmp_env, pl0_rts, sim_gt_train, rs_rts_train,
            PPOWMCfg(
                num_envs=4096, horizon=24, num_iterations=180,
                critic_warmup_iters=2, critic_warmup_epochs=8,
                num_learning_epochs=4, num_mini_batches=4,
                init_std=0.08, std_min=0.03, std_max=0.25,
                actor_lr=5e-5, critic_lr=3e-4, lr_min=1e-5, lr_max=2e-4,
                desired_kl=0.008, entropy_coef=0.0, anchor_weight=2.0,
                use_torch_compile=True, seed=seed,
            ),
            sim_rts_pool=sim_rts_train,
            save_iters=PPO_EXTRA_SEED_SAVE_ITERS,
            save_callback=_cb,
        )
        print(
            f"  <<< Done {arm_name}: wall={res['train_wall_s']:.2f}s | tps={res['train_throughput_tps']:.0f} | VRAM={res['peak_vram_mb']:.1f} MB",
            flush=True,
        )
        report["arms"][arm_name] = {
            "arm_name": arm_name,
            "wm_init": "Joint-RTS",
            "method": "PPO-WM",
            "seed": seed,
            "is_multiseed_extra": True,
            "full_eval_keys": [f"iter{i}" for i in PPO_EXTRA_SEED_FULL_EVAL_ITERS],
            "train_done": True,
            "train_wall_s": res["train_wall_s"],
            "compile_warmup_s": res["compile_warmup_s"],
            "rollout_wall_s": res["rollout_wall_s"],
            "update_wall_s": res["update_wall_s"],
            "imagined_transitions": res["imagined_transitions"],
            "rollout_throughput_tps": res["rollout_throughput_tps"],
            "train_throughput_tps": res["train_throughput_tps"],
            "peak_vram_mb": res["peak_vram_mb"],
            "warmup_value_losses": res["warmup_value_losses"],
            "adapter_totals": res["adapter_totals"],
            "train_log": res["ppo_log"],
            "stages": stages,
        }
        _save()
        torch.cuda.empty_cache()

    # 2. 12-worker parallel CPU evaluation for any newly added checkpoints
    cpu_jobs = []
    for arm_name, arm_d in report["arms"].items():
        for sk, ev in arm_d["stages"].items():
            need_cl = "realstyle_target_closed_loop" not in ev
            need_gap = "target_closed_loop_imagined_vs_real_gap" not in ev
            if need_cl or need_gap:
                cpu_jobs.append({
                    "job_id": f"arms::{arm_name}::{sk}",
                    "ckpt_path": ev["ckpt_path"],
                    "eval_closed_loop": need_cl,
                    "eval_target_cl_gap": need_gap,
                })
    if cpu_jobs:
        print(f"\n================ [STEP 2] 12x PARALLEL REAL-STYLE EVAL ({len(cpu_jobs)} jobs) ================", flush=True)
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=12) as pool:
            for res_j in pool.imap_unordered(_cpu_realstyle_eval_worker, cpu_jobs):
                _, an, sk = res_j["job_id"].split("::")
                ev = report["arms"][an]["stages"][sk]
                if "realstyle_target_closed_loop" in res_j:
                    ev["realstyle_target_closed_loop"] = res_j["realstyle_target_closed_loop"]
                    ev["realstyle_unloaded_closed_loop"] = res_j["realstyle_unloaded_closed_loop"]
                if "target_closed_loop_imagined_vs_real_gap" in res_j:
                    ev["target_closed_loop_imagined_vs_real_gap"] = res_j["target_closed_loop_imagined_vs_real_gap"]
        _save()
        print(f"  Completed {len(cpu_jobs)} parallel evals in {time.perf_counter() - t0:.1f}s!", flush=True)

    # 3. FAST Persistent-Env Phase 4 GPU Batch Eval (1 persistent gait env + 1 persistent old6 cache!)
    print("\n================ [STEP 3] FAST PERSISTENT-ENV PHASE 4 GPU EVAL ================", flush=True)
    env_cache = {p: build_shift_eval_env(ref_bundle.env_cfg, ShiftSpec(p, p), device=device) for p in OLD_DR_PRESETS}
    regime_names = list(GAIT_SYMMETRY_REGIMES.keys())
    gait_num_envs = len(regime_names) * 4
    gait_cfg = Q1VelocityEnvCfg(
        num_envs=gait_num_envs,
        physics_dt=ref_bundle.env_cfg.physics_dt,
        decimation=ref_bundle.env_cfg.decimation,
        episode_length_s=300 * ref_bundle.env_cfg.step_dt + 2.0,
        use_ideal_pd=ref_bundle.env_cfg.use_ideal_pd,
        include_visuals=False,
        action_scale=ref_bundle.env_cfg.action_scale,
        action_bound=ref_bundle.env_cfg.action_bound,
        init_pos_z=ref_bundle.env_cfg.init_pos_z,
        reward=ref_bundle.env_cfg.reward,
        dr=Q1DRCfg(enabled=False, eval_preset=None),
    )
    gait_env = Q1VelocityEnv(gait_cfg, device=device)
    gait_cmds = torch.zeros((gait_num_envs, 3), device=device)
    for r_i, r_name in enumerate(regime_names):
        gait_cmds[r_i * 4 : (r_i + 1) * 4] = torch.tensor(GAIT_SYMMETRY_REGIMES[r_name], device=device)

    t_g0 = time.perf_counter()
    done_cnt = 0
    # Reusable bundle: swap state_dicts in 0.02s instead of rebuilding Q1VelocityEnv 80 times!
    b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    for arm_name, arm_d in report["arms"].items():
        full_keys = set(arm_d.get("full_eval_keys", []))
        for sk, ev in arm_d["stages"].items():
            need_nom = "pred_vs_true_gap_nominal" not in ev
            need_old6 = (sk in full_keys) and ("old6_retention" not in ev)
            need_gait = (sk in full_keys) and ("gait_symmetry_unloaded" not in ev)
            if not (need_nom or need_old6 or need_gait):
                continue
            pl_ck = torch.load(Path(ev["ckpt_path"]), map_location=device, weights_only=False)
            b_ev.actor.load_state_dict(pl_ck["actor"])
            b_ev.dynamics.load_state_dict(pl_ck["dynamics"])
            b_ev.latent_dynamics.load_state_dict(pl_ck["latent_dynamics"])
            b_ev.history_encoder.load_state_dict(pl_ck["history_encoder"])
            b_ev.fast_encoder.load_state_dict(pl_ck["fast_encoder"])
            b_ev.actor.eval()
            b_ev.dynamics.eval()
            b_ev.latent_dynamics.eval()
            b_ev.history_encoder.eval()
            b_ev.fast_encoder.eval()
            if need_nom:
                ev["pred_vs_true_gap_nominal"] = eval_pred_vs_true_reward_gap(
                    b_ev, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616
                )
            if need_old6:
                ev["old6_retention"] = _eval_old6(b_ev, env_cache, device)
            if need_gait:
                ev["gait_symmetry_unloaded"] = evaluate_gait_and_symmetry_cached(
                    b_ev, gait_env, gait_cmds, device=device, envs_per_regime=4, eval_steps=300
                )
            done_cnt += 1
            if done_cnt % 10 == 0:
                print(f"    [Fast GPU Eval] {done_cnt} checkpoints done ({time.perf_counter() - t_g0:.1f}s)", flush=True)
                _save()
        _save()

    gait_env.close()
    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    _save()
    print(f"  Fast Phase 4 completed {done_cnt} checkpoints in {time.perf_counter() - t_g0:.1f}s!", flush=True)

    # Print Joint-RTS 3-seed summary right away
    for an in ("Joint-RTS-PPO", "Joint-RTS-PPO-s1142", "Joint-RTS-PPO-s2142"):
        ad = report["arms"][an]
        print(f"\n--- {an} ---", flush=True)
        for sk, ev in ad["stages"].items():
            tm = ev["train_meta"]
            st = ev["realstyle_target_closed_loop"]["summary"]
            su = ev["realstyle_unloaded_closed_loop"]["summary"]
            gt = ev["target_closed_loop_imagined_vs_real_gap"]["signed_per_step_gap_wm_minus_true"]
            print(
                f"  {sk:7s} ({tm['imagined_transitions']/1e6:5.2f}M, {tm['train_wall_s']:5.1f}s) | "
                f"TGT fall={st['fall_pct']:4.1f}% surv={st['mean_surv_s']:.2f}s vx={st['mean_vx_rmse']:.4f} "
                f"vy={st['mean_vy_rmse']:.4f} maxP={st['max_abs_pitch_deg']:4.1f}° | UNL vx={su['mean_vx_rmse']:.4f} | tgtGap={gt:+.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
