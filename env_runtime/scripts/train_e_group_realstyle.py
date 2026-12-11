#!/usr/bin/env python3
"""Reproducible launcher for Step 2: Native Real-Style Base Policy E_group_10500 (from scratch).

Matches D_group_10500 (`d_group_sim_rts50_fw_mir_10500`) architecture, reward, AMP,
50% SIM_GT + 50% SIM_RTS (RTS_adapt_s15), Foot Width (w=-8.0), Actor Mirror Loss (w=0.5),
and Old-6 rigid-body DR 1:1, while enabling CUDA-Graph-compatible GPU Real-Style DR
(`enable_realstyle_dr=True`).

When `enable_realstyle_dr=True`, 200 Hz sensor noise/biases/ringing/AHRS tilt are already
synthesized inside `Q1VelocityEnv.step(..., capture_200hz=True)`, so extra `SimRTSCfg`
synthetic sensor noise is set to 0.0 to avoid double-noising the 200 Hz RTS stream.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path("/root/autodl-tmp/supermimic_ws_real_aware")
sys.path.insert(0, str(REPO_ROOT / "q1_supermimic" / "src"))

import torch

from q1_supermimic.algo.history_encoder import FastEncoderCfg, HistoryEncoderCfg
from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg, Q1WorldModelLearnerCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg, SimRTSCfg
from q1_supermimic.amp.amp_dataset import DEFAULT_Q1_AMP_PATHS
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_dr import Q1DRCfg, Q1RealStyleDRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import Q1_ZERO_JOINT_FOOT_WIDTH_M, Q1TaskRewardCfg
from q1_supermimic.scripts.eval_gait_symmetry import evaluate_gait_and_symmetry
from q1_supermimic.scripts.evaluate import evaluate_policy_and_wm


def build_e_group_cfg(
    *,
    run_name: str = "e_group_realstyle_rts50_fw_mir_10500",
    output_root: str = "/root/autodl-tmp/fleet_v4_real_aware/runs",
    seed: int = 42,
    device: str = "cuda:0",
    num_envs: int = 4096,
    max_iterations: int = 10500,
    log_interval: int = 100,
    eval_interval: int = 1500,
    save_interval: int = 1500,
    enable_realstyle_dr: bool = True,
    sim_rts: bool = True,
    sim_rts_mix: float = 0.50,
    foot_width: bool = True,
    w_foot_width: float = -8.0,
    mirror_loss: bool = True,
    mirror_weight: float = 0.5,
    save_replay: bool = False,
) -> Q1TrainCfg:
    rew_cfg = Q1TaskRewardCfg(
        enable_foot_width_reward=bool(foot_width),
        foot_width_d0=Q1_ZERO_JOINT_FOOT_WIDTH_M,
        w_foot_width=float(w_foot_width),
    )
    dr_cfg = Q1DRCfg(
        enabled=True,
        randomize_on_reset=False,
        realstyle_base_friction_range=(0.45, 0.80) if enable_realstyle_dr else None,
    )
    rs_dr_cfg = Q1RealStyleDRCfg()
    env_cfg = Q1VelocityEnvCfg(
        num_envs=int(num_envs),
        reward=rew_cfg,
        dr=dr_cfg,
        enable_realstyle_dr=bool(enable_realstyle_dr),
        realstyle_dr=rs_dr_cfg,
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
        enable_mirror_loss=bool(mirror_loss),
        mirror_loss_weight=float(mirror_weight),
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
    # When enable_realstyle_dr=True, 200 Hz measured stream already contains calibrated
    # q/dq/gyro/acc noise, biases, AHRS tilt, and chassis impact ringing -> avoid double noise.
    sim_rts_cfg = SimRTSCfg(
        enabled=bool(sim_rts),
        mix_ratio=float(sim_rts_mix),
        warmup_iters=0,
        ramp_iters=0,
        rts_method="RTS_adapt_s15",
        warmup_collect_steps=48,
        chunk_steps=64,
        pad_left_steps=16,
        pad_right_steps=16,
        micro_batch_envs=1024,
        dtype="float64",
        q_noise_std=0.0 if enable_realstyle_dr else 5e-4,
        dq_noise_std=0.0 if enable_realstyle_dr else 8e-3,
        gyro_noise_std=0.0 if enable_realstyle_dr else 8e-3,
        acc_noise_std=0.0 if enable_realstyle_dr else 0.03,
        acc_bias_std=0.0 if enable_realstyle_dr else 0.015,
        gyro_bias_std=0.0 if enable_realstyle_dr else 0.002,
    )
    return Q1TrainCfg(
        run_name=run_name,
        output_root=output_root,
        seed=int(seed),
        device=device,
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
        max_iterations=int(max_iterations),
        warmup_collect_steps=16,
        wm_pretrain_iters=30,
        expl_noise_start=0.12,
        expl_noise_end=0.02,
        expl_noise_decay_iters=2000,
        log_interval=int(log_interval),
        eval_interval=int(eval_interval),
        save_interval=int(save_interval),
        save_replay=bool(save_replay),
        use_cuda_graph=True,
        use_torch_compile=True,
        use_collection_cuda_graph=True,
        resume_from=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="e_group_realstyle_rts50_fw_mir_10500")
    ap.add_argument("--output-root", default="/root/autodl-tmp/fleet_v4_real_aware/runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--max-iterations", type=int, default=10500)
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--eval-interval", type=int, default=1500)
    ap.add_argument("--save-interval", type=int, default=1500)
    ap.add_argument("--realstyle-dr", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--skip-final-gait-eval", action="store_true", default=False)
    args = ap.parse_args()

    os.environ.setdefault("WARP_CACHE_PATH", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/warp")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/torch/inductor")
    os.environ.setdefault("TRITON_CACHE_DIR", "/root/autodl-tmp/supermimic_ws/env_runtime/cache/triton")

    cfg = build_e_group_cfg(
        run_name=args.run_name,
        output_root=args.output_root,
        seed=args.seed,
        device=args.device,
        num_envs=args.num_envs,
        max_iterations=args.max_iterations,
        log_interval=args.log_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        enable_realstyle_dr=args.realstyle_dr,
    )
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
            f"WM_h8(v={wm.get('open_loop_h8',{}).get('lin_vel_rmse_mps',0):.3f}) "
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
