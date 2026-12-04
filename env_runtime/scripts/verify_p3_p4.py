"""Comprehensive verification for P2 (Reward/Term), P3 (No-AMP), and P4 (AMP + CUDA Graph)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.utils.gencoord_helpers import compute_gencoord_state
from tensordict import TensorDict

from q1_supermimic.algo.q1_learners import Q1PolicyLearnerCfg
from q1_supermimic.algo.q1_runner import Q1SuperMimicRunner, Q1TrainCfg
from q1_supermimic.amp.amp_features import (
    extract_q1_amp_features,
    extract_q1_amp_features_from_full_state,
)
from q1_supermimic.amp.amp_module import AMPConfig
from q1_supermimic.env.q1_velocity_env import Q1VelocityEnvCfg
from q1_supermimic.env.task_reward import (
    compute_q1_soft_termination,
    compute_q1_task_reward,
)
from q1_supermimic.env.task_wm_env import sample_task_start

OUT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/verify_p3_p4")


def snap(mod: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in mod.parameters()]


def delta_l2(before: list[torch.Tensor], mod: torch.nn.Module) -> float:
    return sum((p.detach() - b).float().pow(2).sum().item() for b, p in zip(before, mod.parameters(), strict=True)) ** 0.5


def verify_p2_and_p3() -> dict:
    print("=== [P2 + P3] Verifying Q1 Task RL (No AMP) ===", flush=True)
    t0 = time.time()
    cfg = Q1TrainCfg(
        run_name="verify_p3_no_amp",
        output_root=str(OUT_DIR),
        env=Q1VelocityEnvCfg(num_envs=128),
        buffer_size=64,
        history_length=4,
        dynamics_hidden_dims=(1024, 1024, 1024),
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        wm=WorldModelLearnerCfg(lr=3e-4, num_batches=2, batch_size=256, horizon=8),
        policy=Q1PolicyLearnerCfg(lr=2e-4, critic_lr=3e-4, num_batches=1, batch_size=256, horizon=16),
        amp=AMPConfig(enabled=False),
        save_replay=True,
        use_cuda_graph=True,
    )
    runner = Q1SuperMimicRunner(cfg)

    # 1. Verify exact dimensions (57 / 54 / 28 / 72) & zero motion dependency
    assert runner.representation.full_state_dim == 57
    assert runner.representation.rep_state_dim == 54
    assert runner.representation.prediction_dim == 28
    assert runner.representation.proprio_obs_dim(22) == 72
    assert "motion_time" not in runner.replay_buffer._storage.keys()
    assert "amp_reward" not in runner.replay_buffer._storage.keys()
    expected_max_step = cfg.env.reward.max_step_reward(0.02)
    assert abs(runner.wm_env.max_step_reward - expected_max_step) < 1e-6
    assert abs(runner.policy_learner.v_max - expected_max_step / (1.0 - cfg.policy.gamma)) < 1e-4

    # 2. Verify P2 reward & termination exact parity between real env and WM reward fn
    obs0 = runner.env.reset()
    runner._seed_sim_history(obs0["actor"])
    prev_act = runner.env.last_action.clone()
    cmd0 = obs0["command"].clone()
    a0 = 0.2 * torch.randn(runner.env.num_envs, 22, device=runner.device)
    next_obs, r_env, term_env, trunc_env, extras = runner.env.step(a0)
    post_full = extras["post_step_full_state"]
    r_wm_direct, _ = compute_q1_task_reward(
        aux_state=post_full[:, :7],
        rep_state=compute_gencoord_state(post_full),
        action=a0,
        last_action=prev_act,
        cmd=cmd0,
        fk=runner.env.fk,
        default_joint_pos=runner.env.default_joint_pos,
        soft_joint_pos_limits=runner.env.soft_joint_pos_limits,
        posture_weights=runner.env.posture_weights,
        cfg=cfg.env.reward,
        dt=runner.env.step_dt,
        gait_phase=extras["post_step_gait_phase"],
    )
    rew_parity_diff = (r_env - r_wm_direct).abs().max().item()
    assert rew_parity_diff < 1e-6, f"Reward parity mismatch: {rew_parity_diff}"

    # Verify soft termination calibration at healthy vs threshold states
    rep_healthy = torch.zeros(1, 54, device=runner.device)
    rep_healthy[:, 0] = 0.41
    rep_healthy[:, 3] = -1.0
    rep_thresh_z = rep_healthy.clone()
    rep_thresh_z[:, 0] = 0.25
    rep_thresh_ori = rep_healthy.clone()
    rep_thresh_ori[:, 3] = -0.50
    p_healthy = float(compute_q1_soft_termination(rep_healthy, cfg.env.reward).item())
    p_tz = float(compute_q1_soft_termination(rep_thresh_z, cfg.env.reward).item())
    p_to = float(compute_q1_soft_termination(rep_thresh_ori, cfg.env.reward).item())
    assert p_healthy < 1e-4 and abs(p_tz - 0.5) < 1e-5 and abs(p_to - 0.5) < 1e-5
    print(f"  [P2] Reward parity max_diff={rew_parity_diff:.2e}, V_max={runner.policy_learner.v_max:.2f}, "
          f"soft_term(healthy/z=0.25/tilt=60deg)=({p_healthy:.2e}/{p_tz:.3f}/{p_to:.3f})", flush=True)

    # 3. Verify real-env vs WM synthesized proprio observation parity (noise=False)
    rep_post = compute_gencoord_state(post_full)
    synth_proprio = runner.representation.compute_actor_sensor(
        rep_post,
        runner.context_provider.get_context(runner.env.num_envs, runner.device),
        aux_state=post_full[:, :7],
        joint_state=runner.representation.joint_state(rep_post),
        last_action=a0,
        noisy=False,
    )
    # Compare on non-reset envs (where next_obs["actor"] == post-step state)
    non_reset = ~(term_env | trunc_env)
    proprio_diff = (next_obs["actor"][non_reset] - synth_proprio[non_reset]).abs().max().item()
    assert proprio_diff < 1e-5, f"Proprio synth vs real env mismatch: {proprio_diff}"
    print(f"  [P3] Proprio real vs WM-synth parity max_diff={proprio_diff:.2e}", flush=True)

    # 4. Collect 20 steps into ReplayBuffer & verify sequence integrity
    obs0 = runner.env.reset()
    runner._seed_sim_history(obs0["actor"])
    for _ in range(20):
        runner.collect_step(add_exploration=True)
    seq = runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size)
    assert not (seq["terminated"][:, :-1] | seq["truncated"][:, :-1]).any().item()

    # 5. Run 6 complete iterations (warmup 1-3 + CUDA graph capture iter 4 + replay iters 5-6)
    iters = []
    for it in range(1, 7):
        runner.iteration = it
        runner.collect_step(add_exploration=True)
        d0, a0_s, c0 = snap(runner.dynamics), snap(runner.actor), snap(runner.critic)

        wm_batches = [runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size) for _ in range(cfg.wm.num_batches)]
        wm_logs = runner.wm_learner.update(wm_batches)
        d_wm = delta_l2(d0, runner.dynamics)
        a_wm = delta_l2(a0_s, runner.actor)

        d_mid = snap(runner.dynamics)
        starts = [sample_task_start(runner.replay_buffer, cfg.history_length, cfg.policy.batch_size) for _ in range(cfg.policy.num_batches)]
        pol_logs = runner.policy_learner.update(starts)
        d_pol = delta_l2(d_mid, runner.dynamics)
        a_pol = delta_l2(a0_s, runner.actor)
        c_pol = delta_l2(c0, runner.critic)

        row = {
            "iter": it,
            "wm_graph": runner.wm_learner._captured_update._graph is not None,
            "pol_graph": runner.policy_learner._captured_update._graph is not None,
            "wm_loss": float(wm_logs["Loss/state"].item()),
            "wm_qj_rmse": float(wm_logs["WM_RMSE/joint_pos"].item()),
            "wm_v_rmse": float(wm_logs["WM_RMSE/lin_vel"].item()),
            "wm_h_rmse": float(wm_logs["WM_RMSE/height"].item()),
            "pol_task_rate": float(pol_logs["Policy/task_reward_rate"].item()),
            "pol_gn": float(pol_logs["Policy/grad_norm"].item()),
            "cri_loss": float(pol_logs["Policy/value_function"].item()),
            "cri_ret_max": float(pol_logs["Policy/critic_ret_max"].item()),
            "dW_dyn_wm": d_wm,
            "dW_dyn_pol": d_pol,
            "dW_act_pol": a_pol,
            "dW_cri_pol": c_pol,
        }
        iters.append(row)
        print(
            f"  [P3 it {it}] graph=({row['wm_graph']}/{row['pol_graph']}) "
            f"WM={row['wm_loss']:.3f} (qj={row['wm_qj_rmse']:.4f} v={row['wm_v_rmse']:.4f} h={row['wm_h_rmse']:.4f}) | "
            f"Img_r={row['pol_task_rate']:.3f} gn={row['pol_gn']:.3f} Cri={row['cri_loss']:.4f} retMax={row['cri_ret_max']:.2f} | "
            f"dW(dyn/act/cri)=({d_wm:.4f}/{a_pol:.4f}/{c_pol:.4f}) dyn_frozen={d_pol==0.0}",
            flush=True,
        )
        assert d_wm > 0.0 and a_wm == 0.0 and d_pol == 0.0 and a_pol > 0.0 and c_pol > 0.0
        assert row["cri_ret_max"] <= runner.policy_learner.v_max + 1e-4

    assert iters[-1]["wm_graph"] and iters[-1]["pol_graph"]

    # 6. Full checkpoint save (incl. optimizers + ReplayBuffer) & fresh runner reload parity
    ckpt_path = runner.save_checkpoint("p3_test")
    replay_path = runner.ckpt_dir / "replay_p3_test.pt"
    assert replay_path.exists()

    runner2 = Q1SuperMimicRunner(cfg)
    runner2.load_checkpoint(ckpt_path, replay_path=replay_path)
    assert runner2.iteration == runner.iteration
    assert runner2.replay_buffer.num_transitions == runner.replay_buffer.num_transitions

    runner.actor.eval()
    runner2.actor.eval()
    with torch.no_grad():
        th = torch.randn(16, cfg.history_length, 72, device=runner.device)
        tc = torch.randn(16, 3, device=runner.device)
        td = TensorDict({"history": th, "command": tc}, batch_size=[16], device=runner.device)
        inf_diff = (runner.actor(td) - runner2.actor(td)).abs().max().item()
    assert inf_diff == 0.0, f"Inference parity diff: {inf_diff}"

    # Run 2 resumed iterations on runner2
    for r_it in range(1, 3):
        runner2.iteration += 1
        runner2.collect_step(add_exploration=True)
        res_logs = runner2.update_step(train_policy=True)
        print(f"  [P3 resumed {r_it}] WM={res_logs['Loss/state']:.3f} Img_r={res_logs['Policy/task_reward_rate']:.3f}", flush=True)

    # 7. Explicit BPTT gradient check on fresh runner2 (after CUDA graph tests)
    runner2.actor.train()
    for m in (runner2.dynamics, runner2.representation, runner2.critic):
        m.eval()
        m.requires_grad_(False)
    for p in runner2.actor.parameters():
        p.grad = None
    st = sample_task_start(runner2.replay_buffer, cfg.history_length, 64)
    obs_i = runner2.wm_env.reset(st)
    ret = torch.zeros(64, device=runner2.device)
    surv = torch.ones(64, device=runner2.device)
    for t in range(8):
        act_i = runner2.actor(obs_i)
        obs_i, r_i, tp_i, _, _ = runner2.wm_env.step(act_i)
        ret = ret + (0.99 ** t) * surv * r_i
        surv = surv * (1.0 - tp_i)
    (-ret).mean().backward()
    bptt_gn = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in runner2.actor.parameters() if p.grad is not None)).item()
    dyn_grad_any = any(p.grad is not None and p.requires_grad for p in runner2.dynamics.parameters())
    assert bptt_gn > 0.0 and not dyn_grad_any
    print(f"  [P3] Explicit BPTT grad check: actor_grad_norm={bptt_gn:.4f}, dyn_requires_grad={dyn_grad_any}, "
          f"ckpt_inf_diff={inf_diff:.1e} ({time.time()-t0:.1f}s)", flush=True)

    return {
        "reward_parity_diff": rew_parity_diff,
        "proprio_parity_diff": proprio_diff,
        "v_max": runner.policy_learner.v_max,
        "soft_term": {"healthy": p_healthy, "thresh_z": p_tz, "thresh_ori": p_to},
        "iters": iters,
        "ckpt_inference_diff": inf_diff,
        "bptt_actor_grad_norm": bptt_gn,
    }


def verify_p4_amp() -> dict:
    print("\n=== [P4] Verifying Q1 AMP Integration + CUDA Graph + Gradient Isolation ===", flush=True)
    t0 = time.time()
    cfg = Q1TrainCfg(
        run_name="verify_p4_amp",
        output_root=str(OUT_DIR),
        env=Q1VelocityEnvCfg(num_envs=128),
        buffer_size=64,
        history_length=4,
        dynamics_hidden_dims=(1024, 1024, 1024),
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        wm=WorldModelLearnerCfg(lr=3e-4, num_batches=2, batch_size=256, horizon=8),
        policy=Q1PolicyLearnerCfg(lr=2e-4, critic_lr=3e-4, num_batches=1, batch_size=256, horizon=16),
        amp=AMPConfig(enabled=True, batch_size=256, updates_per_iter=1, reward_scale=1.5),
        use_cuda_graph=True,
    )
    runner = Q1SuperMimicRunner(cfg)
    assert runner.amp_module is not None and runner.amp_dataset is not None and runner.amp_learner is not None
    print(f"  [P4] Loaded {len(runner.amp_dataset.clips)} AMP clips ({runner.amp_dataset.total_pairs} pairs): "
          f"{runner.amp_dataset.clip_stats}", flush=True)
    expected_amp_max = cfg.env.reward.max_step_reward(0.02) + 0.02 * cfg.amp.max_amp_rate()
    assert abs(runner.wm_env.max_step_reward - expected_amp_max) < 1e-6

    # 1. Verify AMP feature extraction parity: real full_state vs imagined (aux, rep)
    obs0 = runner.env.reset()
    runner._seed_sim_history(obs0["actor"])
    full0 = obs0["full_state"]
    f_real = extract_q1_amp_features_from_full_state(full0, runner.env.fk, runner.env.default_joint_pos)
    f_imag = extract_q1_amp_features(
        full0[:, :7], compute_gencoord_state(full0), runner.env.fk, runner.env.default_joint_pos
    )
    feat_diff = (f_real - f_imag).abs().max().item()
    assert feat_diff == 0.0 and f_real.shape == (128, 78)

    # 2. Verify command gating behavior
    cmds_test = torch.tensor([
        [0.0, 0.0, 0.0],    # stand -> covered (~1)
        [0.6, 0.0, 0.0],    # forward -> covered (~1)
        [-0.35, 0.0, 0.0],  # backward -> out of coverage (~0)
        [0.0, 0.35, 0.0],   # lateral -> out of coverage (~0)
        [0.0, 0.0, 0.8],    # fast turn -> out of coverage (~0)
    ], device=runner.device)
    gates = runner.amp_module.command_gate(cmds_test).cpu().tolist()
    print(f"  [P4] Feature parity diff={feat_diff:.1e}, Command gates(stand/fwd/bwd/lat/turn)={[round(g,3) for g in gates]}", flush=True)
    assert gates[0] > 0.7 and gates[1] > 0.9 and gates[2] < 0.05 and gates[3] < 0.1 and gates[4] < 0.1

    # 3. Collect 20 steps into ReplayBuffer
    for _ in range(20):
        runner.collect_step(add_exploration=True)

    # 4. Run 6 full iterations with AMP + CUDA Graphs!
    iters = []
    for it in range(1, 7):
        runner.iteration = it
        runner.collect_step(add_exploration=True)

        d0 = snap(runner.dynamics)
        a0 = snap(runner.actor)
        c0 = snap(runner.critic)
        disc0 = snap(runner.amp_module.discriminator)

        # 4a. WM update (must NOT touch discriminator or actor)
        wm_batches = [runner.replay_buffer.sample(cfg.wm.horizon, cfg.wm.batch_size) for _ in range(cfg.wm.num_batches)]
        wm_logs = runner.wm_learner.update(wm_batches)
        d_wm = delta_l2(d0, runner.dynamics)
        disc_after_wm = delta_l2(disc0, runner.amp_module.discriminator)
        assert d_wm > 0.0 and disc_after_wm == 0.0

        # 4b. AMP Discriminator update on REAL transitions (must NOT touch dynamics or actor)
        d_mid1 = snap(runner.dynamics)
        amp_seq = runner.replay_buffer.sample(2, 512)
        with torch.no_grad():
            fp = extract_q1_amp_features_from_full_state(amp_seq["state"][:, 0], runner.env.fk, runner.env.default_joint_pos)
            fn = extract_q1_amp_features_from_full_state(amp_seq["state"][:, 1], runner.env.fk, runner.env.default_joint_pos)
        amp_logs = runner.amp_learner.update(fp, fn, amp_seq["command"][:, 0])
        disc_delta_amp = delta_l2(disc0, runner.amp_module.discriminator)
        d_after_amp = delta_l2(d_mid1, runner.dynamics)
        assert disc_delta_amp > 0.0 and d_after_amp == 0.0

        # 4c. BPTT Actor-Critic update WITH online AMP reward inside imagination (must freeze BOTH Dynamics & Discriminator!)
        d_mid2 = snap(runner.dynamics)
        disc_mid2 = snap(runner.amp_module.discriminator)
        starts = [sample_task_start(runner.replay_buffer, cfg.history_length, cfg.policy.batch_size) for _ in range(cfg.policy.num_batches)]
        pol_logs = runner.policy_learner.update(starts)
        d_after_pol = delta_l2(d_mid2, runner.dynamics)
        disc_after_pol = delta_l2(disc_mid2, runner.amp_module.discriminator)
        a_delta_pol = delta_l2(a0, runner.actor)
        c_delta_pol = delta_l2(c0, runner.critic)

        assert d_after_pol == 0.0, "WM changed during AMP-enabled policy update!"
        assert disc_after_pol == 0.0, "Discriminator changed during BPTT policy update!"
        assert a_delta_pol > 0.0 and c_delta_pol > 0.0

        row = {
            "iter": it,
            "wm_graph": runner.wm_learner._captured_update._graph is not None,
            "pol_graph": runner.policy_learner._captured_update._graph is not None,
            "wm_loss": float(wm_logs["Loss/state"].item()),
            "amp_loss": float(amp_logs["AMP/loss"].item()),
            "amp_gp": float(amp_logs["AMP/gp"].item()),
            "amp_exp_logit": float(amp_logs["AMP/expert_logit"].item()),
            "amp_agt_logit": float(amp_logs["AMP/agent_logit"].item()),
            "pol_task_rate": float(pol_logs["Policy/task_reward_rate"].item()),
            "pol_amp_rate": float(pol_logs["Policy/amp_reward_rate"].item()),
            "dW_disc_amp": disc_delta_amp,
            "dW_disc_pol": disc_after_pol,
            "dW_dyn_pol": d_after_pol,
            "dW_act_pol": a_delta_pol,
        }
        iters.append(row)
        print(
            f"  [P4 it {it}] graph=({row['wm_graph']}/{row['pol_graph']}) "
            f"WM={row['wm_loss']:.3f} | AMP_D={row['amp_loss']:.3f} GP={row['amp_gp']:.3f} "
            f"logits(E/A)=({row['amp_exp_logit']:+.2f}/{row['amp_agt_logit']:+.2f}) | "
            f"Img(task/amp)=({row['pol_task_rate']:.2f}/{row['pol_amp_rate']:.2f}) | "
            f"frozen_in_pol(dyn={d_after_pol==0.0}, disc={disc_after_pol==0.0})",
            flush=True,
        )

    assert iters[-1]["wm_graph"] and iters[-1]["pol_graph"]

    # 5. Explicit AMP-only BPTT input-gradient test (prove AMP reward gradient flows to Actor while Disc & WM params stay frozen!)
    runner_grad = Q1SuperMimicRunner(cfg)
    ckpt_p4 = runner.save_checkpoint("p4_test")
    runner_grad.load_checkpoint(ckpt_p4)
    assert runner_grad.amp_module is not None

    runner_grad.actor.train()
    for m in (runner_grad.dynamics, runner_grad.representation, runner_grad.critic, runner_grad.amp_module.discriminator):
        m.eval()
        m.requires_grad_(False)
    for p in runner_grad.actor.parameters():
        p.grad = None

    st = sample_task_start(runner.replay_buffer, cfg.history_length, 64)
    st = st.clone()
    st["command"][:, 0] = 0.5  # inside covered forward regime
    st["command"][:, 1] = 0.0
    st["command"][:, 2] = 0.0
    obs_i = runner_grad.wm_env.reset(st)
    amp_only_sum = torch.zeros(64, device=runner.device)
    for _ in range(4):
        act_i = runner_grad.actor(obs_i)
        obs_i, _, _, _, amp_r = runner_grad.wm_env.step(act_i)
        amp_only_sum = amp_only_sum + amp_r
    (-amp_only_sum).mean().backward()

    actor_amp_gn = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in runner_grad.actor.parameters() if p.grad is not None)).item()
    disc_has_grad = any(p.grad is not None for p in runner_grad.amp_module.discriminator.parameters())
    dyn_has_grad = any(p.grad is not None for p in runner_grad.dynamics.parameters())
    assert actor_amp_gn > 0.0 and not disc_has_grad and not dyn_has_grad
    print(f"  [P4] Pure AMP->WM->Actor BPTT grad flow verified: actor_amp_grad_norm={actor_amp_gn:.4f}, "
          f"disc_has_grad={disc_has_grad}, dyn_has_grad={dyn_has_grad} ({time.time()-t0:.1f}s)", flush=True)

    return {
        "clip_stats": runner.amp_dataset.clip_stats,
        "total_expert_pairs": runner.amp_dataset.total_pairs,
        "feature_parity_diff": feat_diff,
        "command_gates": dict(zip(["stand", "forward", "backward", "lateral", "turn"], [round(g, 4) for g in gates])),
        "iters": iters,
        "amp_only_actor_grad_norm": actor_amp_gn,
        "disc_has_grad_in_bptt": disc_has_grad,
        "dyn_has_grad_in_bptt": dyn_has_grad,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p3 = verify_p2_and_p3()
    p4 = verify_p4_amp()
    summary = {"p2_p3": p3, "p4_amp": p4}
    (OUT_DIR / "p3_p4_verification.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[ALL PASS] Saved P3 & P4 verification summary to {OUT_DIR / 'p3_p4_verification.json'}", flush=True)


if __name__ == "__main__":
    main()
