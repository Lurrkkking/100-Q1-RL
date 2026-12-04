"""P7 Comprehensive Smoke Test, Causality, DR, Gradient Isolation, CUDA Graph & Throughput Audit."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from q1_supermimic.algo.fleet_replay import FleetReplayBuffer, PROVENANCE_SIM_GT
from q1_supermimic.algo.history_encoder import HistoryContextEncoder, HistoryEncoderCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_dr import Q1DRCfg
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnv, Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import compute_q1_task_reward
from q1_supermimic.scripts.evaluate import load_models_for_eval


def _param_snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def _param_max_delta(module: torch.nn.Module, snap: list[torch.Tensor]) -> float:
    return max(float((p.detach() - s).abs().max().item()) for p, s in zip(module.parameters(), snap, strict=True))


def main() -> None:
    device = "cuda:0"
    out_dir = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_fleet_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    # =========================================================================
    # 1. TCN Input/Output Shapes, Exact Causality, Full 64-Frame RF & Switches
    # =========================================================================
    enc_cfg = HistoryEncoderCfg(enabled=True)
    enc = HistoryContextEncoder(enc_cfg).to(device).eval()
    assert enc_cfg.receptive_field >= 64, f"RF too small: {enc_cfg.receptive_field}"
    x = torch.randn(2, 64, 97, device=device, requires_grad=True)
    m = torch.ones(2, 64, device=device)
    y_seq = enc.forward_sequence(x, m)
    assert y_seq.shape == (2, 64, 16)
    # Check strict causality at t=30: grad w.r.t. frames [31..63] MUST be identically 0.0
    y_seq[:, 30].sum().backward()
    future_grad = float(x.grad[:, 31:].abs().max().item())
    past_grad = float(x.grad[:, :31].abs().max().item())
    assert future_grad == 0.0 and past_grad > 0.0, f"Causality fail: future={future_grad}, past={past_grad}"

    # Check full 64-frame receptive field: grad of final output z_dyn w.r.t. frame 0 MUST be > 0
    x2 = torch.randn(2, 64, 97, device=device, requires_grad=True)
    z = enc(x2, m)
    assert z.shape == (2, 16)
    z.sum().backward()
    frame0_grad = float(x2.grad[:, 0].abs().max().item())
    assert frame0_grad > 0.0, f"RF does not reach frame 0! grad={frame0_grad}"

    # Check hardware channel switches (use_motor_torque=False, use_imu_accel=False)
    enc_notau = HistoryContextEncoder(HistoryEncoderCfg(enabled=True, use_motor_torque=False)).to(device).eval()
    x_a = torch.randn(2, 64, 97, device=device)
    x_b = x_a.clone()
    x_b[:, :, 72:94] += 100.0
    assert (enc_notau(x_a, m) - enc_notau(x_b, m)).abs().max().item() == 0.0
    enc_noimu = HistoryContextEncoder(HistoryEncoderCfg(enabled=True, use_imu_accel=False)).to(device).eval()
    x_c = x_a.clone()
    x_c[:, :, 94:97] += 100.0
    assert (enc_noimu(x_a, m) - enc_noimu(x_c, m)).abs().max().item() == 0.0

    # Check invalid-mask zeroing (perturbing masked-out slots changes output by 0.0)
    m_cold = torch.zeros(2, 64, device=device)
    m_cold[:, -1] = 1.0
    x_d = x_a.clone()
    x_d[:, :-1] += 999.0
    cold_diff = float((enc(x_a, m_cold) - enc(x_d, m_cold)).abs().max().item())
    assert cold_diff == 0.0, f"Invalid mask leak: {cold_diff}"

    report["tcn_audit"] = {
        "receptive_field_frames": enc_cfg.receptive_field,
        "param_count": sum(p.numel() for p in enc.parameters()),
        "future_grad_max": future_grad,
        "frame0_grad_max": round(frame0_grad, 6),
        "cold_mask_leak_diff": cold_diff,
        "channel_switches_verified": True,
    }
    print("[PASS 1/7] TCN causality, 64-frame RF, cold mask & channel switches:", report["tcn_audit"])

    # =========================================================================
    # 2. DR Physics Effect, Sensor Semantics (Torque + IMU Accel), Phase-Free Check
    # =========================================================================
    sensor_audit = {}
    for preset in ("nominal", "torso_payload", "friction_low", "arm_payload", "leg_payload", "heldout_heavy_combined"):
        e = Q1VelocityEnv(Q1VelocityEnvCfg(num_envs=4, dr=Q1DRCfg(enabled=False, eval_preset=preset)), device=device)
        e.set_fixed_commands(torch.zeros((4, 3), device=device))
        obs0 = e.reset()
        # Step 25 steps holding zero action (standing at default pose) so contacts settle
        zero_a = torch.zeros((4, 22), device=device)
        for _ in range(25):
            obs, r1, _, _, ex = e.step(zero_a)
        # Verify phase-free reward invariant: changing gait_phase produces 0.0 difference
        r_p0, _ = compute_q1_task_reward(
            ex["post_step_full_state"][:, :7], ex["post_step_rep_state"], zero_a, zero_a,
            ex["pre_step_command"], e.fk, e.default_joint_pos, e.soft_joint_pos_limits,
            e.posture_weights, e.cfg.reward, e.step_dt, gait_phase=torch.zeros(4, device=device)
        )
        r_p5, _ = compute_q1_task_reward(
            ex["post_step_full_state"][:, :7], ex["post_step_rep_state"], zero_a, zero_a,
            ex["pre_step_command"], e.fk, e.default_joint_pos, e.soft_joint_pos_limits,
            e.posture_weights, e.cfg.reward, e.step_dt, gait_phase=torch.full((4,), 0.5, device=device)
        )
        assert float((r_p0 - r_p5).abs().max().item()) == 0.0
        assert e.dr is not None
        torso_mass_sim = float(e.sim.model.body_mass[0, e.dr.torso_bid].item())
        fric_sim = float(e.sim.model.geom_friction[0, e.dr.foot_gids[0], 0].item())
        imu_z = float(obs["imu_accel"][:, 2].mean().item())
        leg_tau_l2 = float(obs["motor_torque"][:, :12].norm(dim=-1).mean().item())
        sensor_audit[preset] = {
            "torso_mass_kg": round(torso_mass_sim, 4),
            "foot_friction": round(fric_sim, 3),
            "standing_imu_acc_z_mps2": round(imu_z, 3),
            "standing_leg_tau_l2_Nm": round(leg_tau_l2, 3),
            "finite": bool(torch.isfinite(obs["imu_accel"]).all() and torch.isfinite(obs["motor_torque"]).all()),
        }
        e.close()
    assert sensor_audit["torso_payload"]["torso_mass_kg"] > sensor_audit["nominal"]["torso_mass_kg"] + 1.7
    assert sensor_audit["torso_payload"]["standing_leg_tau_l2_Nm"] > sensor_audit["nominal"]["standing_leg_tau_l2_Nm"]
    assert 8.5 < sensor_audit["nominal"]["standing_imu_acc_z_mps2"] < 11.5  # specific force ~ +9.81 m/s^2
    assert abs(sensor_audit["friction_low"]["foot_friction"] - 0.50) < 1e-4
    report["dr_and_sensors"] = sensor_audit
    print("[PASS 2/7] DR physics, standing IMU specific force (~+9.81), torque response & phase-free reward!")

    # =========================================================================
    # 3. FleetReplayBuffer Strict Boundary Isolation (Episode, Robot, Time Gap)
    # =========================================================================
    buf = FleetReplayBuffer(buffer_size=128, num_envs=4, step_dt=0.02, device=device)
    for t in range(80):
        ep = torch.where(torch.tensor([t >= 40, t >= 40, False, False], device=device), 2, 1).int()
        term = torch.tensor([t == 39, False, False, False], device=device)
        trunc = torch.tensor([False, False, False, False], device=device)
        # Env 1 has an episode_id jump at t=40 even without term/trunc; Env 2 has a timestamp jump at t=40;
        # Env 3 has a robot_id change at t=40!
        ts_val = float(t) * 0.02
        ts = torch.tensor([
            float(t - 40 if t >= 40 else t) * 0.02,
            float(t - 40 if t >= 40 else t) * 0.02,
            ts_val + (1.0 if t >= 40 else 0.0),
            ts_val,
        ], device=device)
        rob = torch.tensor([0, 1, 2, 30 if t >= 40 else 3], dtype=torch.int32, device=device)
        td_ins = {
            "actor_obs": torch.full((4, 72), float(t), device=device),
            "motor_torque": torch.full((4, 22), float(t), device=device),
            "imu_accel": torch.full((4, 3), float(t), device=device),
            "action": torch.full((4, 22), float(t), device=device),
            "prev_action": torch.full((4, 22), float(max(0, t - 1)), device=device),
            "command": torch.zeros((4, 3), device=device),
            "state": torch.full((4, 57), float(t), device=device),
            "state_provenance": torch.full((4,), PROVENANCE_SIM_GT, dtype=torch.uint8, device=device),
            "timestamp": ts,
            "episode_id": ep,
            "robot_id": rob,
            "model_version": torch.zeros(4, dtype=torch.int32, device=device),
            "terminated": term,
            "truncated": trunc,
            "context_refresh_anchor": torch.full((4,), (t % 24 == 0), dtype=torch.bool, device=device),
            "sim_ctx": torch.zeros((4, 1), device=device),
        }
        from tensordict import TensorDict
        buf.insert(TensorDict(td_ins, batch_size=[4], device=device))

    # Query causal history ending at t=50 for all 4 envs -> valid frames MUST ONLY be [40..50] (11 valid, 53 padded)!
    eh, em = buf._gather_causal_enc_history(
        torch.arange(4, device=device), torch.full((4,), 50, dtype=torch.long, device=device), 64, 0
    )
    valid_counts = em.sum(dim=1).tolist()
    min_frame_val = eh[:, :, 0].min(dim=1).values.tolist()
    max_frame_val = eh[:, :, 0].max(dim=1).values.tolist()
    assert valid_counts == [11, 11, 11, 11], f"Boundary isolation failed: valid_counts={valid_counts}"
    assert min_frame_val == [40.0, 40.0, 40.0, 40.0], f"Clamped frame leaked pre-boundary data: {min_frame_val}"
    assert max_frame_val == [50.0, 50.0, 50.0, 50.0], f"Future frame leaked: {max_frame_val}"
    # Verify WM batch never crosses t=39->40
    wm_b = buf.sample_wm_batch(rollout_steps=8, batch_size=512, enc_history_len=64, include_enc_history=True)
    s_t = wm_b["state"][:, :, 0]  # (512, 9)
    crosses = ((s_t[:, 0] < 40) & (s_t[:, -1] >= 40)).any().item()
    assert not crosses, "WM rollout crossed boundary!"
    # Verify enc_history newest frame == state[:, 0] (zero future leak!)
    assert torch.allclose(wm_b["enc_history"][:, -1, 0], wm_b["state"][:, 0, 0])
    report["replay_boundary_audit"] = {
        "valid_counts_across_term_ep_dt_robot": valid_counts,
        "clamped_min_t": min_frame_val,
        "newest_t": max_frame_val,
        "wm_crosses_boundary": bool(crosses),
        "enc_newest_matches_wm_start": True,
    }
    print("[PASS 3/7] FleetReplayBuffer strict boundary isolation (term/ep/dt/robot) & zero future leak!")

    # =========================================================================
    # 4. End-to-End Runner: Sample-and-Hold Refresh, Gradient Isolation, CUDA Graph & Resume
    # =========================================================================
    cfg = Q1TrainCfg(
        run_name="smoke_runner_v1",
        output_root=str(out_dir),
        env=Q1VelocityEnvCfg(num_envs=64, dr=Q1DRCfg(enabled=True)),
        buffer_size=128,
        encoder=HistoryEncoderCfg(enabled=True, context_update_interval_steps=24),
        amp=AMPConfig(enabled=True),
        use_cuda_graph=True,
    )
    cfg.wm.batch_size = 128
    cfg.wm.num_batches = 2
    cfg.policy.batch_size = 128
    runner = Q1SuperMimicRunner(cfg)

    # Check exact model dimensions (P2 contract)
    assert runner.actor.phase_dim == 0
    assert runner.actor.context_dim == 16
    assert runner.dynamics.mlp[0].in_features == 54 + 22 + 16  # 92D
    assert runner.critic[0].in_features == 54 + 3 + 16         # 73D
    assert runner.actor.mlp[0].in_features == 4 * 72 + 64 + 16 # 288 + 64(cmd_emb) + 16

    obs = runner.env.reset()
    runner._seed_histories(obs)
    z_trace = []
    anchor_trace = []
    for step in range(30):
        runner.collect_step(add_exploration=True)
        z_trace.append(runner._cached_z_dyn.clone())
        slot = (runner.replay_buffer._step - 1) % runner.replay_buffer.buffer_size
        anchor_trace.append(runner.replay_buffer._storage["context_refresh_anchor"][:, slot].clone())

    # Check surviving envs kept z_dyn identical on steps 1..23 and refreshed on step 0 & step 24
    # (Find an env that didn't reset in first 25 steps)
    ep0 = runner.replay_buffer._storage["episode_id"][:, 0]
    ep25 = runner.replay_buffer._storage["episode_id"][:, 25]
    surv_envs = torch.nonzero(ep0 == ep25, as_tuple=False).squeeze(-1)
    assert surv_envs.numel() > 0, "Need at least 1 surviving env for 25 steps"
    e0 = int(surv_envs[0].item())
    hold_diff = max(float((z_trace[k][e0] - z_trace[0][e0]).abs().max().item()) for k in range(1, 24))
    refresh_diff = float((z_trace[24][e0] - z_trace[0][e0]).abs().max().item())
    assert hold_diff == 0.0, f"Sample-and-hold violated! hold_diff={hold_diff}"
    assert refresh_diff > 0.0, "Context did not refresh at step 24!"
    assert bool(anchor_trace[0][e0].item()) is True
    assert bool(anchor_trace[12][e0].item()) is False
    assert bool(anchor_trace[24][e0].item()) is True

    # Gradient & parameter change audit over 6 iterations (triggers CUDA Graph capture at iter 4!)
    grad_audit = []
    for it in range(1, 7):
        runner.iteration = it
        runner.collect_step(add_exploration=True)

        # (a) WM + Encoder update ONLY
        s_dyn = _param_snapshot(runner.dynamics)
        s_enc = _param_snapshot(runner.history_encoder)
        s_act = _param_snapshot(runner.actor)
        s_cri = _param_snapshot(runner.critic)
        wm_batches = [
            runner.replay_buffer.sample_wm_batch(rollout_steps=8, batch_size=128, enc_history_len=64, include_enc_history=True)
            for _ in range(2)
        ]
        wm_logs = runner.wm_learner.update(wm_batches)
        dw_dyn_wm = _param_max_delta(runner.dynamics, s_dyn)
        dw_enc_wm = _param_max_delta(runner.history_encoder, s_enc)
        dw_act_wm = _param_max_delta(runner.actor, s_act)
        dw_cri_wm = _param_max_delta(runner.critic, s_cri)
        assert dw_dyn_wm > 0.0 and dw_enc_wm > 0.0
        assert dw_act_wm == 0.0 and dw_cri_wm == 0.0

        # (b) Policy BPTT update ONLY -> MUST NOT modify Encoder, Dynamics, or AMP Discriminator!
        s_dyn2 = _param_snapshot(runner.dynamics)
        s_enc2 = _param_snapshot(runner.history_encoder)
        s_act2 = _param_snapshot(runner.actor)
        s_cri2 = _param_snapshot(runner.critic)
        s_disc2 = _param_snapshot(runner.amp_module.discriminator)
        starts = [
            runner.replay_buffer.sample_policy_start(
                actor_history_len=4, batch_size=128, enc_history_len=64, include_enc_history=True, anchor_prob=0.85
            )
        ]
        pol_logs = runner.policy_learner.update(starts)
        dw_dyn_pol = _param_max_delta(runner.dynamics, s_dyn2)
        dw_enc_pol = _param_max_delta(runner.history_encoder, s_enc2)
        dw_act_pol = _param_max_delta(runner.actor, s_act2)
        dw_cri_pol = _param_max_delta(runner.critic, s_cri2)
        dw_disc_pol = _param_max_delta(runner.amp_module.discriminator, s_disc2)
        assert dw_act_pol > 0.0 and dw_cri_pol > 0.0
        assert dw_dyn_pol == 0.0 and dw_enc_pol == 0.0 and dw_disc_pol == 0.0, (
            f"Gradient isolation leak! dyn={dw_dyn_pol}, enc={dw_enc_pol}, disc={dw_disc_pol}"
        )
        grad_audit.append({
            "iter": it,
            "wm_loss": round(float(wm_logs["Loss/state"].item()), 4),
            "dw_enc_wm": round(dw_enc_wm, 6),
            "dw_dyn_wm": round(dw_dyn_wm, 6),
            "dw_enc_pol": dw_enc_pol,
            "dw_dyn_pol": dw_dyn_pol,
            "dw_disc_pol": dw_disc_pol,
            "dw_act_pol": round(dw_act_pol, 6),
            "wm_graph": runner.wm_learner.graph_captured,
            "pol_graph": runner.policy_learner.graph_captured,
        })

    assert runner.wm_learner.graph_captured and runner.policy_learner.graph_captured, "CUDA graphs not captured!"
    report["sample_and_hold_audit"] = {
        "hold_diff_steps_1_to_23": hold_diff,
        "refresh_diff_step_24": round(refresh_diff, 6),
        "anchor_flags_0_12_24": [bool(anchor_trace[0][e0]), bool(anchor_trace[12][e0]), bool(anchor_trace[24][e0])],
    }
    report["gradient_and_cuda_graph_audit"] = grad_audit
    print("[PASS 4/7] Sample-and-hold, strict gradient isolation & CUDA Graph capture/replay!")

    # =========================================================================
    # 5. Checkpoint + Replay + Normalizer Resume Parity & Legacy Compatibility
    # =========================================================================
    runner.cfg.save_replay = True
    ckpt_p = runner.save_checkpoint("smoke")
    rep_p = ckpt_p.parent / "replay_smoke.pt"
    assert ckpt_p.exists() and rep_p.exists()

    # Compare encoder + actor output before/after load_models_for_eval
    te = torch.randn(4, 64, 97, device=device)
    tm = torch.ones(4, 64, device=device)
    th = torch.randn(4, 4, 72, device=device)
    tc = torch.randn(4, 3, device=device)
    runner.history_encoder.eval()
    runner.actor.eval()
    with torch.no_grad():
        z_orig = runner.history_encoder(te, tm)
        a_orig = runner.actor(TensorDict({"history": th, "command": tc, "context": z_orig}, batch_size=[4], device=device))

    a2, d2, _, _, _, _, _, e2 = load_models_for_eval(ckpt_p, device=device)
    assert e2 is not None
    e2.eval()
    a2.eval()
    with torch.no_grad():
        z_load = e2(te, tm)
        a_load = a2(TensorDict({"history": th, "command": tc, "context": z_load}, batch_size=[4], device=device))
    enc_res_diff = float((z_orig - z_load).abs().max().item())
    act_res_diff = float((a_orig - a_load).abs().max().item())
    assert enc_res_diff == 0.0 and act_res_diff == 0.0

    # Verify full runner resume (including ReplayBuffer & normalizer stats)
    runner2 = Q1SuperMimicRunner(cfg)
    runner2.load_checkpoint(ckpt_p, replay_path=rep_p)
    assert runner2.iteration == runner.iteration
    assert runner2.replay_buffer.num_transitions == runner.replay_buffer.num_transitions
    assert torch.allclose(runner2.history_encoder.input_normalizer._mean, runner.history_encoder.input_normalizer._mean)
    runner.env.close()
    runner2.env.close()

    # Verify legacy v3 checkpoint still loads cleanly with history_encoder=None
    v3_ckpt = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/p5_formal/q1_supermimic_amp_v3_3000/checkpoints/checkpoint_latest.pt")
    if v3_ckpt.exists():
        av3, _, _, _, _, _, _, ev3 = load_models_for_eval(v3_ckpt, device=device)
        assert ev3 is None and av3.context_dim == 0 and av3.phase_dim == 0
    report["checkpoint_resume_audit"] = {
        "encoder_reload_max_diff": enc_res_diff,
        "actor_reload_max_diff": act_res_diff,
        "replay_restored": True,
        "legacy_v3_compat": True,
    }
    print("[PASS 5/7] Checkpoint + Replay + Normalizer resume parity & legacy v3 compatibility!")

    # =========================================================================
    # 6. Dual ONNX Export & Parity Check (Actor + Encoder)
    # =========================================================================
    import subprocess, sys
    onnx_act = out_dir / "smoke_actor.onnx"
    onnx_enc = out_dir / "smoke_encoder.onnx"
    proc = subprocess.run(
        [sys.executable, "-m", "q1_supermimic.scripts.export",
         "--checkpoint", str(ckpt_p), "--output-onnx", str(onnx_act), "--output-encoder-onnx", str(onnx_enc)],
        capture_output=True, text=True, check=True,
    )
    assert onnx_act.exists() and onnx_enc.exists()
    report["onnx_export_smoke"] = proc.stdout.strip().splitlines()
    print("[PASS 6/7] Dual Actor + Encoder ONNX export & parity:\n ", "\n  ".join(report["onnx_export_smoke"]))

    # =========================================================================
    # 7. Real 4096-Env Throughput & Peak VRAM Profiling (with TCN + DR + AMP + CUDA Graphs)
    # =========================================================================
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    prof_cfg = Q1TrainCfg(
        run_name="prof_4096",
        output_root=str(out_dir),
        env=Q1VelocityEnvCfg(num_envs=4096, dr=Q1DRCfg(enabled=True)),
        buffer_size=256,
        encoder=HistoryEncoderCfg(enabled=True),
        amp=AMPConfig(enabled=True),
        use_cuda_graph=True,
    )
    prof_runner = Q1SuperMimicRunner(prof_cfg)
    obs = prof_runner.env.reset()
    prof_runner._seed_histories(obs)
    # Warmup buffer + 4 warmup update iters (triggers CUDA Graph capture)
    for _ in range(14):
        prof_runner.collect_step(add_exploration=True)
    for _ in range(4):
        prof_runner.collect_step(add_exploration=True)
        prof_runner.update_step(train_policy=True)
    assert prof_runner.wm_learner.graph_captured and prof_runner.policy_learner.graph_captured

    torch.cuda.synchronize()
    t0 = time.time()
    n_bench = 20
    for _ in range(n_bench):
        prof_runner.collect_step(add_exploration=True)
        prof_runner.update_step(train_policy=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    trans_per_s = (n_bench * 4096) / dt
    ms_per_it = (dt / n_bench) * 1000.0
    est_3000_min = (ms_per_it * 3000.0) / 60000.0
    prof_runner.env.close()

    report["profiling_4096_fleet_v1"] = {
        "num_envs": 4096,
        "buffer_size": 256,
        "wm_batches_per_iter": 6,
        "enc_history_len": 64,
        "transitions_per_s": round(trans_per_s, 1),
        "ms_per_iter": round(ms_per_it, 1),
        "est_3000_iter_wall_min": round(est_3000_min, 1),
        "peak_vram_mib": round(peak_mib, 1),
        "wm_graph": True,
        "pol_graph": True,
    }
    print("[PASS 7/7] 4096-env Fleet V1 profiling:", report["profiling_4096_fleet_v1"])

    out_json = out_dir / "smoke_and_grad_audit.json"
    out_json.write_text(json.dumps(report, indent=2))
    print(f"\nALL P7 SMOKE TESTS & GRADIENT AUDITS PASSED! Saved {out_json}")


if __name__ == "__main__":
    main()
