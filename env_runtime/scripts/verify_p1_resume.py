"""Verify P1 checkpoint load & resume in a completely fresh process."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "disabled")

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.envs.world_model_env import sample_start
from supermimic.learners.policy_learner import ActorCriticPolicyLearnerCfg
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import create_env, setup_device

MOTION_NPZ = "/root/autodl-tmp/supermimic_ws/env_runtime/datasets/g1_smoke_run_50hz.npz"
CKPT_DIR = Path("/root/autodl-tmp/supermimic_ws/env_runtime/runs/p1_smoke_ckpt")


def param_l2_delta(before: list[torch.Tensor], module: torch.nn.Module) -> float:
    return sum((p.detach() - b).float().pow(2).sum().item() for b, p in zip(before, module.parameters(), strict=True)) ** 0.5


def main() -> None:
    t0 = time.time()
    device = setup_device("cuda:0")
    wm_path = CKPT_DIR / "world_model.pt"
    actor_path = CKPT_DIR / "actor.pt"
    critic_path = CKPT_DIR / "critic.pt"
    for p in (wm_path, actor_path, critic_path):
        assert p.exists(), f"Missing checkpoint {p}"
        print(f"[CKPT] {p.name}: {p.stat().st_size / (1024**2):.2f} MiB", flush=True)

    env_cfg = load_env_cfg("SuperMimic-GenCoord-G1", play=False)
    env_cfg.commands["motion"].motion_file = MOTION_NPZ
    env_cfg.commands["motion"].sampling_mode = "external"

    runner_cfg = SuperMimicRunnerCfg(
        run_name="p1_smoke_resume",
        buffer_size=64,
        representation="gencoord",
        actor_obs="proprio",
        history_length=4,
        termination_softness=0.05,
        dynamics_hidden_dims=(2048, 2048, 2048),
        actor_hidden_dims=(2048, 1024, 512, 256),
        critic_hidden_dims=(256, 128),
        wm=WorldModelLearnerCfg(lr=2e-4, num_batches=2, batch_size=128, horizon=8),
        policy=ActorCriticPolicyLearnerCfg(lr=2e-4, num_batches=1, batch_size=128, horizon=16),
        replay_ratio=16,
        slot_mix={"motion": 1.0, "velocity": 0.0},
        sampling_mode="return",
    )

    env = create_env(env_cfg, num_envs=64, device=device)
    runner = SuperMimicRunner(env=env, cfg=runner_cfg, task_id="SuperMimic-GenCoord-G1", device=device)
    # Disable torch.compile on resumed smoke test only? NO — keep exact vanilla runner!
    # Wait: load saved checkpoints into runner._wm, actor, critic
    wm_bundle = torch.load(wm_path, map_location=device)
    actor_sd = torch.load(actor_path, map_location=device)
    critic_sd = torch.load(critic_path, map_location=device)

    runner._wm.load_bundle(wm_bundle)
    runner.policy_learner.actor.load_state_dict(actor_sd)
    runner.policy_learner.critic.load_state_dict(critic_sd)

    # Verify bitwise state_dict parity (including EmpiricalNormalization buffers!)
    dyn_max_err = max((v.float() - wm_bundle["dynamics"][k].float()).abs().max().item()
                      for k, v in runner._dynamics.state_dict().items())
    ctx_max_err = max((v.float() - wm_bundle["sim_context"][k].float()).abs().max().item()
                      for k, v in runner._sim_context.state_dict().items())
    act_max_err = max((v.float() - actor_sd[k].float()).abs().max().item()
                      for k, v in runner.policy_learner.actor.state_dict().items())
    cri_max_err = max((v.float() - critic_sd[k].float()).abs().max().item()
                      for k, v in runner.policy_learner.critic.state_dict().items())
    norm_count = float(runner._dynamics.state_normalizer.count)
    print(f"[PARITY] max_diff(dyn/ctx/act/cri)=({dyn_max_err:.1e}/{ctx_max_err:.1e}/{act_max_err:.1e}/{cri_max_err:.1e}), "
          f"state_normalizer.count={norm_count}", flush=True)
    assert dyn_max_err == 0.0 and ctx_max_err == 0.0 and act_max_err == 0.0 and cri_max_err == 0.0 and norm_count > 0

    # Collect transitions and run 2 resumed training iterations
    env.reset()
    runner._seed_sim_history()
    for _ in range(12):
        runner.step()

    resumed_rows = []
    for it in range(1, 3):
        runner.step()
        dyn_b = [p.detach().clone() for p in runner._dynamics.parameters()]
        act_b = [p.detach().clone() for p in runner.policy_learner.actor.parameters()]
        cri_b = [p.detach().clone() for p in runner.policy_learner.critic.parameters()]

        data = [runner.replay_buffer.sample(runner_cfg.wm.horizon, runner_cfg.wm.batch_size)
                for _ in range(runner_cfg.wm.num_batches)]
        starts = [sample_start(runner.replay_buffer, runner_cfg.history_length, runner_cfg.policy.batch_size)
                  for _ in range(runner_cfg.policy.num_batches)]

        w_logs = runner.world_model_learner.update(data)
        p_logs = runner.policy_learner.update(starts)
        row = {
            "resumed_iter": it,
            "wm_loss_state": float(w_logs["Loss/state"].item()),
            "policy_reward": float(p_logs["Policy/reward"].item()),
            "policy_grad_norm": float(p_logs["Policy/grad_norm"].item()),
            "critic_loss": float(p_logs["Policy/value_function"].item()),
            "dyn_delta": param_l2_delta(dyn_b, runner._dynamics),
            "act_delta": param_l2_delta(act_b, runner.policy_learner.actor),
            "cri_delta": param_l2_delta(cri_b, runner.policy_learner.critic),
        }
        resumed_rows.append(row)
        print(f"  resumed iter {it}: WM_state={row['wm_loss_state']:.3f} | "
              f"Pol_rew={row['policy_reward']:.3f}, Pol_gn={row['policy_grad_norm']:.3f}, Cri_loss={row['critic_loss']:.4f} | "
              f"dW(dyn/act/cri)=({row['dyn_delta']:.4f}/{row['act_delta']:.4f}/{row['cri_delta']:.4f})", flush=True)
        assert row["dyn_delta"] > 0 and row["act_delta"] > 0 and row["cri_delta"] > 0

    out = {
        "ckpt_sizes_mib": {
            "world_model.pt": round(wm_path.stat().st_size / (1024**2), 2),
            "actor.pt": round(actor_path.stat().st_size / (1024**2), 2),
            "critic.pt": round(critic_path.stat().st_size / (1024**2), 2),
        },
        "parity_max_diff": {"dynamics": dyn_max_err, "sim_context": ctx_max_err, "actor": act_max_err, "critic": cri_max_err},
        "restored_state_normalizer_count": norm_count,
        "resumed_iters": resumed_rows,
        "elapsed_s": round(time.time() - t0, 2),
    }
    (CKPT_DIR / "p1_resume_summary.json").write_text(json.dumps(out, indent=2))
    print(f"[PASS] Checkpoint save & fresh-process resume verified in {out['elapsed_s']}s!", flush=True)
    env.close()


if __name__ == "__main__":
    main()
