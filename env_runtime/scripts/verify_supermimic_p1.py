"""P1 Verification: End-to-end smoke test of vanilla SuperMimic-GenCoord-G1 on GPU."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.envs.world_model_env import WorldModelEnv, sample_start
from supermimic.learners.policy_learner import (
    ActorCriticPolicyLearner,
    ActorCriticPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import (
    SuperMimicRunner,
    SuperMimicRunnerCfg,
    build_actor,
    build_world_model,
)
from supermimic.scripts.train_utils import create_env, setup_device

MOTION_NPZ = "/root/autodl-tmp/supermimic_ws/env_runtime/datasets/g1_smoke_run_50hz.npz"
CKPT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/p1_smoke_ckpt")


def param_snapshot(module: torch.nn.Module) -> list[torch.Tensor]:
    return [p.detach().clone() for p in module.parameters()]


def param_l2_delta(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    sq = sum((p.detach() - b).float().pow(2).sum().item() for b, p in zip(before, module.parameters(), strict=True))
    return sq ** 0.5


def main() -> None:
    t0 = time.time()
    device = setup_device("cuda:0")
    print(f"=== P1 SuperMimic-GenCoord-G1 Verification (device={device}) ===")

    # 1. Build SuperMimic-GenCoord-G1 env with modest num_envs for safe VRAM alongside other jobs
    env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
    env_cfg.commands["motion"].motion_file = MOTION_NPZ
    env_cfg.commands["motion"].sampling_mode = "external"

    runner_cfg = SuperMimicRunnerCfg(
        run_name="p1_smoke_gencoord_g1",
        buffer_size=64,
        representation="gencoord",
        actor_obs="proprio",
        history_length=4,
        termination_softness=0.05,
        dynamics_hidden_dims=(512, 512),  # reduced width only? Wait: test default or note clearly!
        actor_hidden_dims=(512, 256),
        critic_hidden_dims=(256, 128),
        wm=WorldModelLearnerCfg(lr=2e-4, num_batches=2, batch_size=128, horizon=8),
        policy=ActorCriticPolicyLearnerCfg(lr=2e-4, num_batches=1, batch_size=128, horizon=16),
        replay_ratio=16,
        slot_mix={"motion": 1.0, "velocity": 0.0},
        sampling_mode="return",
    )
    # Wait: use EXACT vanilla default hidden dims to verify true vanilla SuperMimic architecture!
    runner_cfg.dynamics_hidden_dims = (2048, 2048, 2048)
    runner_cfg.actor_hidden_dims = (2048, 1024, 512, 256)
    runner_cfg.critic_hidden_dims = (256, 128)

    num_envs = 64
    env = create_env(env_cfg, num_envs=num_envs, device=device)
    print(f"[1] GPU MuJoCo Warp env created: num_envs={env.num_envs}, num_actions={env.num_actions}, "
          f"step_dt={env.unwrapped.step_dt}, decimation={env.unwrapped.cfg.decimation}")

    runner = SuperMimicRunner(
        env=env,
        cfg=runner_cfg,
        task_id="SuperMimic-GenCoord-G1",
        registry_name=None,
        device=device,
    )
    obs_reset, _ = env.reset()
    runner._seed_sim_history()

    print("[1] Observation shapes:", {k: tuple(v.shape) for k, v in obs_reset.items()})
    print(f"[1] Representation: full={runner._representation.full_state_dim}, "
          f"rep={runner._representation.rep_state_dim}, pred={runner._representation.prediction_dim}, "
          f"proprio={runner._representation.proprio_obs_dim(runner._num_actions)}")
    print(f"[1] SimContext: dim={runner._sim_context.output_dim}, specs={[(s.name, s.dim) for s in runner._sim_context.specs]}")
    print(f"[1] Actor task specs: {[(ts.name, ts.goal_dim) for ts in runner.policy_learner.actor.task_specs]}")

    # 2. Collect transitions into ReplayBuffer (>= wm.horizon + history_length)
    collect_steps = 16
    for _ in range(collect_steps):
        runner.step()
    assert runner.replay_buffer.num_transitions == collect_steps
    wm_seq = runner.replay_buffer.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size)
    start_batch = sample_start(runner.replay_buffer, runner_cfg.history_length, runner_cfg.policy.batch_size)
    # Verify done-free interior of wm_seq
    interior_dones = (wm_seq["terminated"][:, :-1] | wm_seq["truncated"][:, :-1]).any().item()
    assert not interior_dones, "ReplayBuffer.sample returned interior done!"
    print(f"[2] ReplayBuffer verified: num_transitions={runner.replay_buffer.num_transitions}, "
          f"wm_seq={ {k: tuple(v.shape) for k, v in wm_seq.items()} }")
    print(f"[2] sample_start (H={runner_cfg.history_length}): sensor_window={tuple(start_batch['sensor_window'].shape)}, "
          f"pad_mask={tuple(start_batch['pad_mask'].shape)}, interior_dones={interior_dones}")

    # 3. Run 6 complete training iterations FIRST (vanilla path: warmup 1-3 + CUDA graph capture iter 4 + replay iters 5-6)
    actor = runner.policy_learner.actor
    critic = runner.policy_learner.critic
    num_iters = 6
    history_logs = []
    print(f"\n[3] Running {num_iters} complete training iterations (WM + BPTT Actor + GAE Critic, incl. CUDA graph capture/replay)...", flush=True)
    for it in range(1, num_iters + 1):
        runner.step()
        dyn_before = param_snapshot(runner._dynamics)
        act_before = param_snapshot(actor)
        cri_before = param_snapshot(critic)

        data = [runner.replay_buffer.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size)
                for _ in range(runner_cfg.wm.num_batches)]
        starts = [sample_start(runner.replay_buffer, runner_cfg.history_length, runner_cfg.policy.batch_size)
                  for _ in range(runner_cfg.policy.num_batches)]

        wm_logs = runner.world_model_learner.update(data)
        dyn_delta_after_wm = param_l2_delta(dyn_before, runner._dynamics)
        act_delta_after_wm = param_l2_delta(act_before, actor)

        dyn_mid = param_snapshot(runner._dynamics)
        pol_logs = runner.policy_learner.update(starts)
        dyn_delta_after_pol = param_l2_delta(dyn_mid, runner._dynamics)
        act_delta_after_pol = param_l2_delta(act_before, actor)
        cri_delta_after_pol = param_l2_delta(cri_before, critic)

        row = {
            "iter": it,
            "wm_loss_state": float(wm_logs["Loss/state"].item()),
            "wm_root_pos": float(wm_logs["Loss/root_pos"].item()),
            "wm_root_ori": float(wm_logs["Loss/root_ori"].item()),
            "wm_joint_pos": float(wm_logs["Loss/joint_pos"].item()),
            "wm_joint_vel": float(wm_logs["Loss/joint_vel"].item()),
            "policy_reward": float(pol_logs["Policy/reward"].item()),
            "policy_grad_norm": float(pol_logs["Policy/grad_norm"].item()),
            "critic_loss": float(pol_logs["Policy/value_function"].item()),
            "dyn_delta_wm": dyn_delta_after_wm,
            "dyn_delta_pol": dyn_delta_after_pol,
            "act_delta_pol": act_delta_after_pol,
            "cri_delta_pol": cri_delta_after_pol,
            "wm_cuda_graph_captured": runner.world_model_learner._captured_update._graph is not None,
            "pol_cuda_graph_captured": runner.policy_learner._captured_update._graph is not None,
        }
        history_logs.append(row)
        print(
            f"  iter {it} (graph={row['wm_cuda_graph_captured']}/{row['pol_cuda_graph_captured']}): "
            f"WM_state={row['wm_loss_state']:.3f} "
            f"(pos={row['wm_root_pos']:.2e}, qj={row['wm_joint_pos']:.2e}, vj={row['wm_joint_vel']:.2e}) | "
            f"Pol_rew={row['policy_reward']:.3f}, Pol_gn={row['policy_grad_norm']:.3f}, Cri_loss={row['critic_loss']:.4f} | "
            f"dW(dyn/act/cri)=({row['dyn_delta_wm']:.4f}/{row['act_delta_pol']:.4f}/{row['cri_delta_pol']:.4f}) "
            f"dyn_frozen_in_pol={row['dyn_delta_pol']==0.0}",
            flush=True,
        )
        assert row["dyn_delta_wm"] > 0.0, "Dynamics params did not update!"
        assert act_delta_after_wm == 0.0, "Actor updated during WM step!"
        assert row["dyn_delta_pol"] == 0.0, "Dynamics changed during policy step!"
        assert row["act_delta_pol"] > 0.0, "Actor params did not update!"
        assert row["cri_delta_pol"] > 0.0, "Critic params did not update!"

    assert history_logs[-1]["wm_cuda_graph_captured"] and history_logs[-1]["pol_cuda_graph_captured"]

    # 4. Checkpoint save & reload verification + 2 resumed iterations
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    wm_path = CKPT_DIR / "world_model.pt"
    actor_path = CKPT_DIR / "actor.pt"
    critic_path = CKPT_DIR / "critic.pt"
    torch.save(runner._wm.bundle(), wm_path)
    torch.save(actor.state_dict(), actor_path)
    torch.save(critic.state_dict(), critic_path)

    wm_reloaded = build_world_model(runner_cfg, env, device)
    wm_reloaded.load_bundle(torch.load(wm_path, map_location=device))
    actor_reloaded = build_actor(runner_cfg, wm_reloaded, device)
    actor_reloaded.load_state_dict(torch.load(actor_path, map_location=device))
    critic_in_dim = (
        wm_reloaded.representation.rep_state_dim
        + wm_reloaded.num_goals
        + wm_reloaded.sim_context.output_dim
    )
    critic_reloaded = build_mlp(critic_in_dim, runner_cfg.critic_hidden_dims, output_dim=1).to(device)
    critic_reloaded.load_state_dict(torch.load(critic_path, map_location=device))

    runner._dynamics.eval()
    wm_reloaded.dynamics.eval()
    actor.eval()
    actor_reloaded.eval()
    critic.eval()
    critic_reloaded.eval()

    with torch.no_grad():
        test_start = sample_start(runner.replay_buffer, runner_cfg.history_length, 32)
        obs_test = runner.wm_env.reset(test_start)
        a_orig = actor(obs_test)
        a_load = actor_reloaded(obs_test)
        c_orig = critic(obs_test["critic"])
        c_load = critic_reloaded(obs_test["critic"])
        rep0 = runner._representation.represent(test_start["state"])
        aux0 = runner._representation.extract_aux_state(test_start["state"])
        d_orig_aux, d_orig_rep = runner._dynamics(rep0, a_orig, aux0, test_start["sim_ctx"])
        d_load_aux, d_load_rep = wm_reloaded.dynamics(rep0, a_load, aux0, test_start["sim_ctx"])

    act_diff = (a_orig - a_load).abs().max().item()
    cri_diff = (c_orig - c_load).abs().max().item()
    dyn_diff = max((d_orig_aux - d_load_aux).abs().max().item(), (d_orig_rep - d_load_rep).abs().max().item())
    print(f"\n[4] Checkpoint save/load parity: actor_max_diff={act_diff:.3e}, "
          f"critic_max_diff={cri_diff:.3e}, dynamics_max_diff={dyn_diff:.3e}", flush=True)
    assert act_diff == 0.0 and cri_diff == 0.0 and dyn_diff == 0.0

    # Resume training for 2 iterations using reloaded models
    wm_learner_resumed = WorldModelLearner(wm_reloaded.dynamics, wm_reloaded.representation, runner_cfg.wm, device=device)
    wm_env_resumed = WorldModelEnv(
        dynamics=wm_reloaded.dynamics,
        representation=wm_reloaded.representation,
        env=env,
        task_specs=[ts for ts in actor_reloaded.task_specs if runner_cfg.slot_mix.get(ts.name, 0.0) > 0.0],
        history_length=runner_cfg.history_length,
        termination_softness=runner_cfg.termination_softness,
    )
    pol_learner_resumed = ActorCriticPolicyLearner(
        actor_reloaded, critic_reloaded, wm_env_resumed, runner_cfg.policy, device=device
    )
    resumed_logs = []
    for r_it in range(1, 3):
        data = [runner.replay_buffer.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size)
                for _ in range(runner_cfg.wm.num_batches)]
        starts = [sample_start(runner.replay_buffer, runner_cfg.history_length, runner_cfg.policy.batch_size)
                  for _ in range(runner_cfg.policy.num_batches)]
        w_l = wm_learner_resumed.update(data)
        p_l = pol_learner_resumed.update(starts)
        r_row = {
            "resumed_iter": r_it,
            "wm_loss_state": float(w_l["Loss/state"].item()),
            "policy_reward": float(p_l["Policy/reward"].item()),
            "policy_grad_norm": float(p_l["Policy/grad_norm"].item()),
            "critic_loss": float(p_l["Policy/value_function"].item()),
        }
        resumed_logs.append(r_row)
        print(f"  resumed iter {r_it}: WM_state={r_row['wm_loss_state']:.3f}, "
              f"Pol_rew={r_row['policy_reward']:.3f}, Pol_gn={r_row['policy_grad_norm']:.3f}, "
              f"Cri_loss={r_row['critic_loss']:.4f}", flush=True)

    # 5. Explicit gradient-flow check (on reloaded eager modules, after CUDA graph capture tests)
    wm_reloaded.dynamics.train()
    for p in wm_reloaded.dynamics.parameters():
        p.requires_grad_(True)
        p.grad = None
    full_s = wm_seq["state"]
    acts = wm_seq["action"]
    all_rep = wm_reloaded.representation.represent(full_s)
    all_aux = wm_reloaded.representation.extract_aux_state(full_s)
    pred_rep, pred_aux = wm_learner_resumed._rollout(all_rep[:, 0], acts, all_aux[:, 0], wm_seq["sim_ctx"][:, 0])
    loss_state, _ = wm_learner_resumed._compute_losses(pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:])
    loss_state.backward()
    wm_grad_norm = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in wm_reloaded.dynamics.parameters() if p.grad is not None)).item()
    wm_nonzero_grads = sum(1 for p in wm_reloaded.dynamics.parameters() if p.grad is not None and p.grad.abs().sum().item() > 0)

    actor_reloaded.train()
    for m in (wm_reloaded.dynamics, wm_reloaded.representation, critic_reloaded):
        m.eval()
        m.requires_grad_(False)
    for p in actor_reloaded.parameters():
        p.grad = None
    obs_img = wm_env_resumed.reset(start_batch)
    ret, surv = 0.0, 1.0
    for t in range(runner_cfg.policy.horizon):
        a_img = actor_reloaded(obs_img)
        obs_img, r_img, tp_img = wm_env_resumed.step(a_img)
        ret = ret + (runner_cfg.policy.gamma ** t) * surv * r_img
        surv = surv * (1.0 - tp_img)
    ret = ret + pol_learner_resumed._bootstrap(obs_img, surv, tp_img)
    (-ret).mean().backward()
    enc_motion_gn = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in actor_reloaded.encoders["motion"].parameters() if p.grad is not None)).item()
    dec_gn = torch.sqrt(sum(p.grad.detach().float().pow(2).sum() for p in actor_reloaded.decoder.parameters() if p.grad is not None)).item()
    print(f"\n[5] Explicit grad checks: WM_grad_norm={wm_grad_norm:.4f} ({wm_nonzero_grads}/{len(list(wm_reloaded.dynamics.parameters()))}), "
          f"BPTT enc_motion_gn={enc_motion_gn:.4f}, decoder_gn={dec_gn:.4f}", flush=True)
    assert wm_grad_norm > 0.0 and enc_motion_gn > 0.0 and dec_gn > 0.0

    mem_peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    summary = {
        "device": device,
        "num_envs": num_envs,
        "elapsed_s": round(time.time() - t0, 2),
        "peak_cuda_mem_mb": round(mem_peak_mb, 1),
        "wm_eager_grad_norm": wm_grad_norm,
        "bptt_enc_motion_grad_norm": enc_motion_gn,
        "bptt_decoder_grad_norm": dec_gn,
        "iters": history_logs,
        "resumed_iters": resumed_logs,
        "ckpt_parity": {"actor": act_diff, "critic": cri_diff, "dynamics": dyn_diff},
    }
    (CKPT_DIR / "p1_verification_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[PASS] P1 complete in {summary['elapsed_s']}s, peak PyTorch VRAM={mem_peak_mb:.1f} MiB", flush=True)
    env.close()


if __name__ == "__main__":
    main()
