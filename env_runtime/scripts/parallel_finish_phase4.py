#!/usr/bin/env python3
"""Ultra-fast 3-GPU-Worker Parallel Finisher for Remaining Phase 4 Evals (~90s total)."""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))
sys.path.insert(0, str(REPO_ROOT / "env_runtime" / "scripts"))

from finish_phase4_and_rts_seeds import evaluate_gait_and_symmetry_cached
from run_final_mechanism_validation import DGROUP_10500_CKPT, DG_SIM_GT_VAL, _eval_old6
from run_ppo_wm_vs_bptt import OUT_ROOT, _json_default
from q1_supermimic.continual.collector import OLD_DR_PRESETS, ShiftSpec, build_shift_eval_env
from q1_supermimic.continual.deep_diagnostics import eval_pred_vs_true_reward_gap
from q1_supermimic.continual.pool import PROVENANCE_SIM_GT, STEP_CONVENTION_PRE, build_pool_from_dict
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg, make_q1_gencoord_representation
from q1_supermimic.scripts.eval_gait_symmetry import GAIT_SYMMETRY_REGIMES
from q1_supermimic.scripts.evaluate import load_checkpoint_bundle


def _gpu_shard_worker(args: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    wid, jobs = args
    device = "cuda:0"
    b_ev = load_checkpoint_bundle(DGROUP_10500_CKPT, device=device)
    tmp_env = Q1VelocityEnv(
        Q1VelocityEnvCfg(num_envs=4, include_visuals=False, reward=b_ev.env_cfg.reward), device=device
    )
    rep = make_q1_gencoord_representation(
        tmp_env.default_joint_pos, tmp_env.soft_joint_pos_limits, tmp_env.fk, device=device
    )
    sim_gt_val = build_pool_from_dict(
        torch.load(DG_SIM_GT_VAL, map_location="cpu", weights_only=False),
        label_mode=PROVENANCE_SIM_GT, step_convention=STEP_CONVENTION_PRE, device=device,
    )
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

    results = []
    t0 = time.perf_counter()
    for idx, j in enumerate(jobs, 1):
        pl_ck = torch.load(Path(j["ckpt_path"]), map_location=device, weights_only=False)
        b_ev.actor.load_state_dict(pl_ck["actor"])
        b_ev.dynamics.load_state_dict(pl_ck["dynamics"])
        b_ev.latent_dynamics.load_state_dict(pl_ck["latent_dynamics"])
        b_ev.history_encoder.load_state_dict(pl_ck["history_encoder"])
        b_ev.fast_encoder.load_state_dict(pl_ck["fast_encoder"])
        b_ev.actor.eval(); b_ev.dynamics.eval(); b_ev.latent_dynamics.eval()
        b_ev.history_encoder.eval(); b_ev.fast_encoder.eval()

        out: dict[str, Any] = {"arm_name": j["arm_name"], "stage_key": j["stage_key"]}
        if j["need_nom"]:
            out["pred_vs_true_gap_nominal"] = eval_pred_vs_true_reward_gap(
                b_ev, rep, tmp_env, sim_gt_val, horizon=24, n_starts=32, seed=616
            )
        if j["need_full"]:
            out["old6_retention"] = _eval_old6(b_ev, env_cache, device)
            out["gait_symmetry_unloaded"] = evaluate_gait_and_symmetry_cached(
                b_ev, gait_env, gait_cmds, device=device, envs_per_regime=4, eval_steps=300
            )
        results.append(out)
        if idx % 5 == 0 or idx == len(jobs):
            print(f"  [GPU Worker {wid}] {idx}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    gait_env.close()
    for item in env_cache.values():
        item[0].close()
    tmp_env.close()
    return results


def main() -> None:
    report_path = OUT_ROOT / "formal_matrix_results.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Copy exact step0 / iter0 identical Post-WM evals from reused_bptt / primary seed142 (zero redundant work!)
    for arm_name, arm_d in report["arms"].items():
        wm_k = arm_d["wm_init"]
        src_step0 = report["reused_bptt"][f"{wm_k}-BPTT"]["stages"]["step0"]
        for k0 in ("step0", "iter0"):
            if k0 in arm_d["stages"]:
                ev0 = arm_d["stages"][k0]
                for field in ("pred_vs_true_gap_nominal", "old6_retention", "gait_symmetry_unloaded"):
                    if field not in ev0 and field in src_step0:
                        ev0[field] = src_step0[field]

    # Collect remaining jobs (full old6+gait on primary BPTT+Critic step20/40/60 & extra-seed PPO iter120/180)
    jobs: list[dict[str, Any]] = []
    for arm_name, arm_d in report["arms"].items():
        is_extra = bool(arm_d.get("is_multiseed_extra", False))
        full_keys = {"iter120", "iter180"} if is_extra else set(arm_d.get("full_eval_keys", []))
        for sk, ev in arm_d["stages"].items():
            need_nom = "pred_vs_true_gap_nominal" not in ev
            need_full = (sk in full_keys) and ("old6_retention" not in ev or "gait_symmetry_unloaded" not in ev)
            if need_nom or need_full:
                jobs.append({
                    "arm_name": arm_name,
                    "stage_key": sk,
                    "ckpt_path": ev["ckpt_path"],
                    "need_nom": need_nom,
                    "need_full": need_full,
                })

    print(f"Dispatching {len(jobs)} remaining GPU eval jobs ({sum(j['need_full'] for j in jobs)} full old6+gait) across 3 parallel GPU workers...", flush=True)
    if jobs:
        # Round-robin balance heavy (need_full) jobs evenly across 3 GPU workers
        jobs.sort(key=lambda x: (not x["need_full"], x["arm_name"], x["stage_key"]))
        shards = [jobs[i::3] for i in range(3)]
        t0 = time.perf_counter()
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=3) as pool:
            shard_outs = pool.map(_gpu_shard_worker, [(i, s) for i, s in enumerate(shards) if s])
        for out_list in shard_outs:
            for item in out_list:
                ev = report["arms"][item["arm_name"]]["stages"][item["stage_key"]]
                for k in ("pred_vs_true_gap_nominal", "old6_retention", "gait_symmetry_unloaded"):
                    if k in item:
                        ev[k] = item[k]
        print(f"All remaining GPU Phase 4 evals finished in {time.perf_counter() - t0:.1f}s!", flush=True)

    report_path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    print(f"[MERGED & SAVED] {report_path}", flush=True)


if __name__ == "__main__":
    main()
