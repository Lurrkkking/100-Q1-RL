#!/usr/bin/env python3
"""Reproducible launcher for Real-Aware Fleet V3 from-scratch pretraining (D-group & ablations).

Matches BASE_10500 (`q1_fleet_v3_slowfast_mdwalk2_nostand_armcoll_10500`) hyperparameters 1:1
while exposing independent switches for:
  - SIM_GT + SIM_RTS (200 Hz E1 + RTS_adapt_s15) hybrid WM supervision (`--sim-rts`)
  - One-sided Foot Width reward (`--foot-width`, `d0 = 0.181113 m`)
  - Actor-only Mirror Symmetry Loss (`--mirror-loss`)

Never inherits BASE_10500 or any checkpoint (always trains from random initialization).
Always writes outputs to an independent directory (`/root/autodl-tmp/fleet_v4_real_aware/runs`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from q1_supermimic.algo.history_encoder import FastEncoderCfg, HistoryEncoderCfg
from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg, Q1WorldModelLearnerCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg, SimRTSCfg
from q1_supermimic.amp.amp_dataset import DEFAULT_Q1_AMP_PATHS
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, Q1TaskRewardCfg
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import evaluate_policy_and_wm


def build_cfg(args: argparse.Namespace) -> Q1TrainCfg:
    # Exact BASE_10500 reward config + independent Foot Width switch
    rew_cfg = Q1TaskRewardCfg(
        enable_foot_width_reward=bool(args.foot_width),
        foot_width_d0=Q1_ZERO_JOINT_FOOT_WIDTH_M,
        w_foot_width=float(args.w_foot_width),
    )
    # Exact BASE_10500 Moderate DR (no suspended payload training, no expanded DR range)
    dr_cfg = Q1DRCfg(enabled=True, randomize_on_reset=False)
    env_cfg = Q1VelocityEnvCfg(
        num_envs=int(args.num_envs),
        reward=rew_cfg,
        dr=dr_cfg,
    )
    enc_cfg = HistoryEncoderCfg(
        enabled=True,
        history_length=64,
        latent_dim=16,
        context_update_interval_steps=24,
        policy_anchor_sample_prob=0.85,
        context_smoothing_enabled=False,
        torque_noise_std=0.25,
        imu_acc_noise_std=0.15,
    )
    fast_cfg = FastEncoderCfg(
        enabled=True,
        history_length=16,
        latent_dim=8,
        channels=48,
        kernel_size=3,
        dilations=(1, 2, 4),
        latent_norm="layernorm",
        latent_bound=4.0,
        torque_noise_std=0.25,
        imu_acc_noise_std=0.15,
    )
    wm_cfg = Q1WorldModelLearnerCfg(
        lr=3e-4,
        num_batches=6,
        batch_size=2048,
        horizon=8,
        supervise_base_vel=True,
        nominal_error_lin_vel=0.25,
        nominal_error_ang_vel=0.50,
        consistency_loss_weight=0.01,
        consistency_delta_min=64,
        consistency_delta_max=128,
        consistency_cross_cmd_boost=2.0,
        fast_pred_loss_weight=0.005,
    )
    pol_cfg = Q1PolicyLearnerCfg(
        lr=2e-4,
        critic_lr=3e-4,
        num_batches=1,
        batch_size=2048,
        horizon=24,
        gamma=0.99,
        lam=0.95,
        survival_masking=True,
        beta2=0.95,
        grad_clip_norm=1.0,
        grad_clip_value=0.1,
        critic_epochs=5,
        critic_minibatches=4,
        use_cuda_graph=True,
        enable_mirror_loss=bool(args.mirror_loss),
        mirror_loss_weight=float(args.mirror_weight),
    )
    amp_cfg = AMPConfig(
        enabled=True,
        expert_paths=DEFAULT_Q1_AMP_PATHS,
        mirror_augment=True,
        reward_scale=5.0,
        command_gating=True,
        gate_min_vx=0.15,
        gate_max_abs_vy=0.20,
        gate_max_abs_wz=0.50,
    )
    sim_rts_cfg = SimRTSCfg(
        enabled=bool(args.sim_rts),
        mix_ratio=float(args.sim_rts_mix),
        warmup_iters=int(args.sim_rts_warmup_iters),
        ramp_iters=int(args.sim_rts_ramp_iters),
        rts_method=str(args.rts_method),
        warmup_collect_steps=int(args.sim_rts_warmup_collect),
        chunk_steps=int(args.sim_rts_chunk_steps),
        pad_left_steps=16,
        pad_right_steps=16,
        micro_batch_envs=int(args.sim_rts_micro_batch),
        dtype="float64",
    )
    return Q1TrainCfg(
        run_name=args.run_name,
        output_root=args.output_root,
        seed=int(args.seed),
        device=args.device,
        env=env_cfg,
        buffer_size=256,
        history_length=4,
        use_phase_clock_obs=False,
        encoder=enc_cfg,
        fast_encoder=fast_cfg,
        align_slow_anchor=True,
        actor_uses_context=True,
        wm=wm_cfg,
        policy=pol_cfg,
        amp=amp_cfg,
        sim_rts=sim_rts_cfg,
        replay_ratio=24.0,
        max_iterations=int(args.max_iterations),
        warmup_collect_steps=16,
        wm_pretrain_iters=30,
        expl_noise_start=0.12,
        expl_noise_end=0.02,
        expl_noise_decay_iters=2000,
        log_interval=int(args.log_interval),
        eval_interval=int(args.eval_interval),
        save_interval=int(args.save_interval),
        save_replay=bool(args.save_replay),
        use_cuda_graph=True,
        use_torch_compile=True,
        use_collection_cuda_graph=True,
        resume_from=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--output-root", default="/root/autodl-tmp/fleet_v4_real_aware/runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=10500)
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--eval-interval", type=int, default=1000)
    ap.add_argument("--save-interval", type=int, default=1000)
    ap.add_argument("--save-replay", action="store_true", default=False)
    # Independent switches
    ap.add_argument("--sim-rts", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sim-rts-mix", type=float, default=0.50)
    ap.add_argument("--sim-rts-warmup-iters", type=int, default=0)
    ap.add_argument("--sim-rts-ramp-iters", type=int, default=0)
    ap.add_argument("--rts-method", default="RTS_adapt_s15")
    ap.add_argument("--sim-rts-warmup-collect", type=int, default=48)
    ap.add_argument("--sim-rts-chunk-steps", type=int, default=64)
    ap.add_argument("--sim-rts-micro-batch", type=int, default=1024)
    ap.add_argument("--foot-width", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--w-foot-width", type=float, default=-8.0)
    ap.add_argument("--mirror-loss", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--mirror-weight", type=float, default=0.5)
    ap.add_argument("--skip-final-gait-eval", action="store_true", default=False)
    args = ap.parse_args()

    # Keep all cache paths strictly on data disk
    os.environ.setdefault("WARP_CACHE_PATH", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/warp")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/torch/inductor")
    os.environ.setdefault("TRITON_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/triton")

    cfg = build_cfg(args)
    runner = Q1SuperMimicRunner(cfg)
    eval_log_path = runner.run_dir / "eval_history.jsonl"

    def _eval_cb(r: Q1SuperMimicRunner, it: int) -> None:
        res = evaluate_policy_and_wm(
            actor=r.actor,
            dynamics=r.dynamics,
            context_provider=r.context_provider,
            env_cfg=r.cfg.env,
            history_length=r.cfg.history_length,
            history_encoder=r.history_encoder,
            fast_encoder=r.fast_encoder,
            latent_dynamics=r.latent_dynamics,
            amp_module=r.amp_module,
            device=r.device,
            envs_per_regime=4,
            eval_steps=300,
            render_video_path=None,
        )
        res["iter"] = it
        res["total_env_steps"] = r.total_env_steps
        with eval_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        ov = res["overall"]
        wm = res["wm_open_loop_audit"]
        print(
            f"  [EVAL it={it}] surv={ov['survival_s']:.2f}s fall={ov['fall_rate']:.2f} "
            f"vx_rmse={ov['vx_rmse']:.3f} vy_rmse={ov['vy_rmse']:.3f} wz_rmse={ov['wz_rmse']:.3f} "
            f"real_r={ov['real_task_reward_rate']:.2f} img_gap={wm.get('imagination_minus_real_task_gap', 0.0):+.2f} "
            f"WM_h1(v={wm.get('open_loop_h1',{}).get('lin_vel_rmse_mps',0):.3f}) "
            f"WM_h8(qj={wm.get('open_loop_h8',{}).get('joint_pos_rmse_rad',0):.3f}, "
            f"v={wm.get('open_loop_h8',{}).get('lin_vel_rmse_mps',0):.3f}) "
            f"WM_h24(v={wm.get('open_loop_h24',{}).get('lin_vel_rmse_mps',0):.3f}) "
            f"actRate={ov['action_rate_l2']:.2f} tauSat={ov['torque_sat_pct']:.1f}%",
            flush=True,
        )

    runner.run(eval_callback=_eval_cb)

    if not args.skip_final_gait_eval:
        final_ckpt = runner.ckpt_dir / f"checkpoint_it{cfg.max_iterations:05d}.pt"
        if final_ckpt.is_file():
            torch.cuda.empty_cache()
            gait = evaluate_gait_and_symmetry(final_ckpt, device=cfg.device)
            gait_out = runner.run_dir / f"gait_symmetry_it{cfg.max_iterations:05d}.json"
            gait_out.write_text(json.dumps(gait, indent=2), encoding="utf-8")
            print(f"  [GAIT_SYMMETRY it={cfg.max_iterations}] {json.dumps(gait['summary'])}", flush=True)


if __name__ == "__main__":
    main()
