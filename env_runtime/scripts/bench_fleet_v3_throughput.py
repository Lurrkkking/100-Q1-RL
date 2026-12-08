"""Fleet V3 Steady-State Throughput Benchmark & Stage-Level CUDA Event Profiler (Section 2 & 8).

Uses the exact production V3 configuration (4096 envs, DR + AMP + Slow(64->16) + Fast(16->8)
+ LatentDynamics, WM batch_size=2048 x 6, horizon=8, Policy batch_size=2048, horizon=24)
loaded from the trained V3 10k checkpoint + replay buffer.

Separates:
  - Warmup / CUDA Graph capture cost (excluded from steady-state)
  - Per-stage CUDA Event kernel time vs CPU wall-clock dispatch time (11 stages)
  - Repeated steady-state end-to-end iteration benchmarks (Median / P95 ms/iter, trans/s, peak VRAM)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import tyro
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import FastEncoderCfg, HistoryEncoderCfg
from q1_supermimic.algo.q1_learners import (
    Q1PolicyLearnerCfg,
    Q1WorldModelLearnerCfg,
    add_encoder_sensor_noise,
)
from q1_supermimic.algo.q1_models import FastLatentDynamicsCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg


@dataclass
class BenchCliCfg:
    tag: str = "baseline"
    checkpoint: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/checkpoint_it10000.pt"
    replay_path: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/q1_fleet_v3_slowfast_10000/checkpoints/replay_latest.pt"
    output_json: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs/fleet_v3/throughput_bench/baseline.json"
    num_envs: int = 4096
    warmup_iters: int = 8
    repeats: int = 3
    iters_per_repeat: int = 25
    stage_profile_iters: int = 10
    device: str = "cuda:0"


def _cuda_timed(fn):
    """Run ``fn()`` and return ``(result, cuda_ms, cpu_wall_ms)``."""
    torch.cuda.synchronize()
    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    s_ev.record()
    out = fn()
    e_ev.record()
    t_dispatch = (time.perf_counter() - t0) * 1000.0
    torch.cuda.synchronize()
    t_wall = (time.perf_counter() - t0) * 1000.0
    t_cuda = s_ev.elapsed_time(e_ev)
    return out, t_cuda, t_dispatch, t_wall


def _build_runner(cli: BenchCliCfg) -> tuple[Q1SuperMimicRunner, float]:
    t0 = time.perf_counter()
    cfg = Q1TrainCfg(
        run_name=f"bench_{cli.tag}",
        output_root="/root/autodl-tmp/supermimic_ws/env_runtime/tmp/bench_runs",
        seed=42,
        device=cli.device,
        env=Q1VelocityEnvCfg(num_envs=cli.num_envs, dr=Q1DRCfg(enabled=True)),
        buffer_size=256,
        history_length=4,
        encoder=HistoryEncoderCfg(enabled=True),
        fast_encoder=FastEncoderCfg(enabled=True),
        latent_dynamics=FastLatentDynamicsCfg(),
        actor_uses_context=True,
        wm=Q1WorldModelLearnerCfg(
            lr=3e-4, num_batches=6, batch_size=2048, horizon=8,
            consistency_loss_weight=0.01, fast_pred_loss_weight=0.005,
        ),
        policy=Q1PolicyLearnerCfg(num_batches=1, batch_size=2048, horizon=24, use_cuda_graph=True),
        amp=AMPConfig(enabled=True),
        replay_ratio=24.0,
        max_iterations=100,
        warmup_collect_steps=16,
        wm_pretrain_iters=0,
        use_cuda_graph=True,
    )
    runner = Q1SuperMimicRunner(cfg)
    ckpt_p = Path(cli.checkpoint)
    rep_p = Path(cli.replay_path)
    runner.load_checkpoint(ckpt_p, replay_path=rep_p if rep_p.exists() else None)
    # Run 20 collection steps so buffer has fresh non-truncated contiguous tail
    for _ in range(20):
        runner.collect_step(add_exploration=True)
    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t0
    return runner, setup_s


def profile_stages(runner: Q1SuperMimicRunner, n_iters: int = 10) -> dict[str, Any]:
    """Measure per-stage CUDA kernel time, CPU dispatch, & wall-clock across all 11 stages."""
    stages: dict[str, dict[str, list[float]]] = {
        k: {"cuda_ms": [], "dispatch_ms": [], "wall_ms": []}
        for k in (
            "1_collection_enc_actor",
            "2_physics_sim_step",
            "3_replay_insert_and_norm",
            "4_replay_continuity_check_1x",
            "5_replay_sample_wm_6x",
            "6_replay_sample_amp_and_policy",
            "7_wm_update_6x_graph",
            "7b_fast_target_enc_6x_isolated",
            "8_amp_update",
            "9_policy_bptt_update",
            "10_logging_host_sync",
        )
    }

    def _rec(k: str, cuda_ms: float, disp_ms: float, wall_ms: float) -> None:
        stages[k]["cuda_ms"].append(cuda_ms)
        stages[k]["dispatch_ms"].append(disp_ms)
        stages[k]["wall_ms"].append(wall_ms)

    use_enc = runner.history_encoder is not None
    use_fast = runner.fast_encoder is not None and runner.latent_dynamics is not None
    use_pair = use_enc and float(runner.cfg.wm.consistency_loss_weight) > 0.0
    smooth_int = max(1, int(runner.cfg.encoder.context_update_interval_steps))
    fast_len = runner.fast_encoder.history_length if runner.fast_encoder is not None else 16

    for _ in range(n_iters):
        # Stage 1 + 2 + 3: Decomposed collect_step (exact production path)
        with torch.no_grad():
            def _s1():
                obs = runner.env.get_observations()
                actor_td, actions, refresh_mask = runner._collect_compute_actions(obs, add_exploration=True)
                return obs, actor_td, actions, refresh_mask

            (obs, actor_td, actions, refresh_mask), c1, d1, w1 = _cuda_timed(_s1)
            _rec("1_collection_enc_actor", c1, d1, w1)

            (next_obs, rewards, term, trunc, extras), c2, d2, w2 = _cuda_timed(lambda: runner.env.step(actions))
            _rec("2_physics_sim_step", c2, d2, w2)

            def _s3():
                dones = term | trunc
                fields = {
                    "actor_obs": obs["actor"],
                    "motor_torque": obs["motor_torque"],
                    "imu_accel": obs["imu_accel"],
                    "action": actions,
                    "prev_action": runner.env.last_action.clone(),
                    "command": obs["command"],
                    "state": obs["full_state"],
                    "state_provenance": torch.zeros((runner.env.num_envs,), dtype=torch.uint8, device=runner.device),
                    "timestamp": obs["timestamp"],
                    "episode_id": obs["episode_id"],
                    "robot_id": obs["robot_id"],
                    "model_version": torch.full((runner.env.num_envs,), runner.iteration, dtype=torch.int32, device=runner.device),
                    "terminated": term,
                    "truncated": trunc,
                    "context_refresh_anchor": refresh_mask,
                    "sim_ctx": runner.context_provider.get_context(runner.env.num_envs, runner.device),
                }
                runner.replay_buffer.insert(TensorDict(fields, batch_size=[runner.env.num_envs]))
                runner._advance_histories(next_obs, dones)
                raw_enc_frame = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
                runner.wm_learner.update_normalization(obs["full_state"], actions, enc_frame=raw_enc_frame)
                runner.actor.train()
                runner.actor.update_normalization(actor_td)

            _, c3, d3, w3 = _cuda_timed(_s3)
            _rec("3_replay_insert_and_norm", c3, d3, w3)

        # Stage 4: Single replay continuity check cost
        base = runner.replay_buffer._step if runner.replay_buffer.num_transitions == runner.replay_buffer.buffer_size else 0
        _, c4, d4, w4 = _cuda_timed(lambda: runner.replay_buffer._is_contiguous_transition(base))
        _rec("4_replay_continuity_check_1x", c4, d4, w4)

        # Stage 5: 6x sample_wm_batch
        wm_batches, c5, d5, w5 = _cuda_timed(
            lambda: [
                runner.replay_buffer.sample_wm_batch(
                    rollout_steps=runner.cfg.wm.horizon,
                    batch_size=runner.cfg.wm.batch_size,
                    enc_history_len=runner.cfg.encoder.history_length,
                    include_enc_history=use_enc,
                    include_temporal_pair=use_pair,
                    pair_delta_min=runner.cfg.wm.consistency_delta_min,
                    pair_delta_max=runner.cfg.wm.consistency_delta_max,
                    cross_cmd_boost=runner.cfg.wm.consistency_cross_cmd_boost,
                    smoothing_num_anchors=1,
                    smoothing_interval_steps=smooth_int,
                    align_slow_anchor=runner._align_slow_anchor,
                    include_fast_sequence=use_fast,
                    fast_history_len=fast_len,
                )
                for _ in range(runner.cfg.wm.num_batches)
            ]
        )
        _rec("5_replay_sample_wm_6x", c5, d5, w5)

        # Stage 6: AMP + Policy start replay sampling
        (amp_seq, starts), c6, d6, w6 = _cuda_timed(
            lambda: (
                runner.replay_buffer.sample_amp_pairs(max(runner.cfg.amp.batch_size * 2, 1024)),
                [
                    runner.replay_buffer.sample_policy_start(
                        actor_history_len=runner.cfg.history_length,
                        batch_size=runner.cfg.policy.batch_size,
                        enc_history_len=runner.cfg.encoder.history_length,
                        include_enc_history=use_enc,
                        anchor_prob=runner.cfg.encoder.policy_anchor_sample_prob,
                        smoothing_num_anchors=1,
                        smoothing_interval_steps=smooth_int,
                        align_slow_anchor=runner._align_slow_anchor,
                        include_fast_history=use_fast,
                        fast_history_len=fast_len,
                    )
                    for _ in range(runner.cfg.policy.num_batches)
                ],
            )
        )
        _rec("6_replay_sample_amp_and_policy", c6, d6, w6)

        # Stage 7b: Isolated Fast Encoder target calculation (6x batches x 8 target windows)
        def _s7b():
            with torch.no_grad():
                for td in wm_batches:
                    fw = td["fast_seq_history"].unfold(1, fast_len, 1).transpose(-1, -2).contiguous()
                    fm = td["fast_seq_valid_mask"].unfold(1, fast_len, 1).contiguous()
                    B_f = fw.shape[0]
                    H_f = runner.cfg.wm.horizon
                    tgt_h = fw[:, 1 : 1 + H_f].reshape(B_f * H_f, fast_len, 97)
                    tgt_m = fm[:, 1 : 1 + H_f].reshape(B_f * H_f, fast_len)
                    with torch.autocast("cuda", torch.bfloat16, enabled=True):
                        fn = (
                            runner.wm_learner._fast_enc_tgt_fn
                            if runner.wm_learner._fast_enc_tgt_fn is not None
                            else runner.fast_encoder
                        )
                        _ = fn(tgt_h, tgt_m)

        _, c7b, d7b, w7b = _cuda_timed(_s7b)
        _rec("7b_fast_target_enc_6x_isolated", c7b, d7b, w7b)

        # Stage 7: Full 6x WM update (CUDA Graph)
        wm_logs, c7, d7, w7 = _cuda_timed(lambda: runner.wm_learner.update(wm_batches))
        _rec("7_wm_update_6x_graph", c7, d7, w7)

        # Stage 8: AMP update (production path: filter/sample before batched FK)
        amp_logs, c8, d8, w8 = _cuda_timed(lambda: runner._run_amp_update(amp_seq))
        _rec("8_amp_update", c8, d8, w8)

        # Stage 9: Policy BPTT update
        pol_logs, c9, d9, w9 = _cuda_timed(lambda: runner.policy_learner.update(starts))
        _rec("9_policy_bptt_update", c9, d9, w9)

        # Stage 10: Logging host sync (single batched stack().cpu().tolist() on all logs)
        def _s10():
            merged = {}
            for d in (wm_logs, amp_logs, pol_logs):
                merged.update(d)
            return runner._sync_scalar_dict(merged)

        _, c10, d10, w10 = _cuda_timed(_s10)
        _rec("10_logging_host_sync", c10, d10, w10)

    summary = {}
    for k, v in stages.items():
        summary[k] = {
            "cuda_median_ms": round(float(np.median(v["cuda_ms"])), 3),
            "dispatch_median_ms": round(float(np.median(v["dispatch_ms"])), 3),
            "wall_median_ms": round(float(np.median(v["wall_ms"])), 3),
        }
    return summary


def run_steady_state_benchmark(
    runner: Q1SuperMimicRunner,
    *,
    warmup_iters: int,
    repeats: int,
    iters_per_repeat: int,
) -> dict[str, Any]:
    """Run full end-to-end steady-state training iterations (collect_step + update_step)."""
    t_warm0 = time.perf_counter()
    for _ in range(warmup_iters):
        runner.iteration += 1
        runner.collect_step(add_exploration=True, sync_logs=False)
        runner.update_step(train_policy=True, sync_logs=False)
    torch.cuda.synchronize()
    warmup_capture_s = time.perf_counter() - t_warm0

    torch.cuda.reset_peak_memory_stats()
    repeat_results = []
    all_iter_ms: list[float] = []
    for rep_idx in range(repeats):
        iter_ms = []
        torch.cuda.synchronize()
        t_rep0 = time.perf_counter()
        for step_i in range(1, iters_per_repeat + 1):
            t0 = time.perf_counter()
            runner.iteration += 1
            do_sync = (step_i % 20 == 0)
            runner.collect_step(add_exploration=True, sync_logs=do_sync)
            runner.update_step(train_policy=True, sync_logs=do_sync)
            torch.cuda.synchronize()
            iter_ms.append((time.perf_counter() - t0) * 1000.0)
        rep_wall = time.perf_counter() - t_rep0
        all_iter_ms.extend(iter_ms)
        tps = (iters_per_repeat * runner.env.num_envs) / rep_wall
        repeat_results.append(
            {
                "repeat": rep_idx,
                "median_ms": round(float(np.median(iter_ms)), 3),
                "p95_ms": round(float(np.percentile(iter_ms, 95)), 3),
                "mean_ms": round(float(np.mean(iter_ms)), 3),
                "transitions_per_s": round(tps, 1),
            }
        )

    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    med_ms = float(np.median(all_iter_ms))
    p95_ms = float(np.percentile(all_iter_ms, 95))
    mean_ms = float(np.mean(all_iter_ms))
    tps_med = runner.env.num_envs / (med_ms / 1000.0)
    tps_mean = runner.env.num_envs / (mean_ms / 1000.0)
    return {
        "warmup_and_graph_capture_s": round(warmup_capture_s, 3),
        "wm_graph_captured": runner.wm_learner.graph_captured,
        "policy_graph_captured": runner.policy_learner.graph_captured,
        "collection_graph_captured": runner.collection_graph_captured,
        "median_ms_per_iter": round(med_ms, 3),
        "p95_ms_per_iter": round(p95_ms, 3),
        "mean_ms_per_iter": round(mean_ms, 3),
        "transitions_per_s_from_median": round(tps_med, 1),
        "transitions_per_s_from_mean": round(tps_mean, 1),
        "projected_10k_train_min": round(10000 * (mean_ms / 1000.0) / 60.0, 1),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "repeats": repeat_results,
    }


def main() -> None:
    cli = tyro.cli(BenchCliCfg)
    runner, setup_s = _build_runner(cli)
    steady = run_steady_state_benchmark(
        runner,
        warmup_iters=cli.warmup_iters,
        repeats=cli.repeats,
        iters_per_repeat=cli.iters_per_repeat,
    )
    stages = profile_stages(runner, n_iters=cli.stage_profile_iters)

    res = {
        "tag": cli.tag,
        "num_envs": cli.num_envs,
        "setup_and_restore_s": round(setup_s, 3),
        "steady_state": steady,
        "stage_breakdown": stages,
    }
    out_p = Path(cli.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))

    print(
        f"\n[BENCH:{cli.tag}] median={steady['median_ms_per_iter']:.2f}ms "
        f"p95={steady['p95_ms_per_iter']:.2f}ms mean={steady['mean_ms_per_iter']:.2f}ms "
        f"| tps(mean)={steady['transitions_per_s_from_mean']:.1f}/s "
        f"| proj10k={steady['projected_10k_train_min']:.1f}min | VRAM={steady['peak_vram_mib']:.1f}MiB",
        flush=True,
    )
    print("Stage Breakdown (median ms): cuda | dispatch | wall", flush=True)
    for k, v in stages.items():
        print(f"  {k:32s}: cuda={v['cuda_median_ms']:6.2f}ms | disp={v['dispatch_median_ms']:6.2f}ms | wall={v['wall_median_ms']:6.2f}ms", flush=True)


if __name__ == "__main__":
    main()
