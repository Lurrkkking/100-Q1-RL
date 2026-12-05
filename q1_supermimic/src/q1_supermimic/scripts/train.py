"""CLI entrypoint to train Q1 SuperMimic Velocity Tracking (+ optional AMP)."""
from __future__ import annotations

import json
from pathlib import Path

import tyro

from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg
from q1_supermimic.scripts.evaluate import evaluate_policy_and_wm


def main() -> None:
    cfg = tyro.cli(Q1TrainCfg)
    runner = Q1SuperMimicRunner(cfg)
    if cfg.resume_from is not None:
        print(
            f"[train] Resumed from {cfg.resume_from} at iter={runner.iteration}, "
            f"replay_transitions={runner.replay_buffer.num_transitions}, "
            f"actor_uses_context={runner._actor_uses_context}, reinit_actor={cfg.reinit_actor_on_resume}",
            flush=True,
        )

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
            render_video_path=(r.run_dir / f"eval_it{it:05d}.mp4" if it == r.cfg.max_iterations else None),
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
            f"WM_h8(qj={wm.get('open_loop_h8',{}).get('joint_pos_rmse_rad',0):.3f}, "
            f"v={wm.get('open_loop_h8',{}).get('lin_vel_rmse_mps',0):.3f}) "
            f"actRate={ov['action_rate_l2']:.2f} tauSat={ov['torque_sat_pct']:.1f}%",
            flush=True,
        )

    runner.run(eval_callback=_eval_cb)


if __name__ == "__main__":
    main()
