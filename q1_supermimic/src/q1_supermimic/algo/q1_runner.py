"""Training runner for Q1 SuperMimic Velocity Tracking (+ optional AMP)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.runners.supermimic_runner import Ratio
from tensordict import TensorDict

from q1_supermimic.algo.checkpoint import load_full_checkpoint, save_full_checkpoint
from q1_supermimic.algo.context_provider import ContextProvider, NominalConstantContextProvider
from q1_supermimic.algo.q1_learners import (
    Q1ActorCriticLearner,
    Q1PolicyLearnerCfg,
    Q1WorldModelLearner,
)
from q1_supermimic.algo.q1_models import Q1TaskActor, build_q1_critic
from q1_supermimic.amp.amp_dataset import Q1AMPDataset
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.amp.amp_module import AMPConfig, AMPLearner, AMPModule
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv, sample_task_start


@dataclass
class Q1TrainCfg:
    run_name: str = "q1_supermimic_nom"
    output_root: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs"
    seed: int = 42
    device: str = "cuda:0"

    # Environment & Replay
    env: Q1VelocityEnvCfg = field(default_factory=Q1VelocityEnvCfg)
    buffer_size: int = 256
    history_length: int = 4
    context_dim: int = 1
    use_phase_clock_obs: bool = False

    # Network architectures
    dynamics_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)

    # Learners & scheduling
    wm: WorldModelLearnerCfg = field(
        default_factory=lambda: WorldModelLearnerCfg(
            lr=3e-4, num_batches=6, batch_size=2048, horizon=8
        )
    )
    policy: Q1PolicyLearnerCfg = field(default_factory=Q1PolicyLearnerCfg)
    amp: AMPConfig = field(default_factory=AMPConfig)
    replay_ratio: float = 8.0
    max_iterations: int = 2000
    warmup_collect_steps: int = 16
    wm_pretrain_iters: int = 20  # train WM before first BPTT policy update!

    # Collection exploration noise (applied ONLY during real-env collection, never in eval/imagination)
    expl_noise_start: float = 0.12
    expl_noise_end: float = 0.02
    expl_noise_decay_iters: int = 1200

    # Logging, eval, checkpointing
    log_interval: int = 25
    eval_interval: int = 200
    save_interval: int = 200
    save_replay: bool = False
    use_cuda_graph: bool = True
    resume_from: str | None = None


class Q1SuperMimicRunner:
    """End-to-end training runner for Q1 Velocity Tracking + optional AMP."""

    def __init__(self, cfg: Q1TrainCfg, context_provider: ContextProvider | None = None) -> None:
        self.cfg = cfg
        self.device = cfg.device
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg.seed)

        self.run_dir = Path(cfg.output_root) / cfg.run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.metrics_path = self.run_dir / "train_metrics.jsonl"

        # 1. Real Q1 mjlab GPU env
        self.env = Q1VelocityEnv(cfg.env, device=self.device)

        # 2. GenCoord representation (57 full -> 54 rep -> 28 pred, 72 proprio/frame)
        self.representation = make_q1_gencoord_representation(
            default_joint_pos=self.env.default_joint_pos,
            soft_joint_pos_limits=self.env.soft_joint_pos_limits,
            fk=self.env.fk,
            step_dt=self.env.step_dt,
            decimation=cfg.env.decimation,
            device=self.device,
        )

        # 3. Context provider (nominal constant, replaceable later)
        self.context_provider: ContextProvider = (
            context_provider
            if context_provider is not None
            else NominalConstantContextProvider(cfg.context_dim)
        ).to(self.device)

        # 4. World Model Dynamics (reuses vanilla supermimic.models.Dynamics!)
        self.dynamics = Dynamics(
            representation=self.representation,
            num_actions=self.env.num_actions,
            sim_ctx_dim=self.context_provider.output_dim,
            action_scale=self.env.action_scale,
            action_offset=self.env.action_offset,
            hidden_dims=cfg.dynamics_hidden_dims,
        ).to(self.device)

        # 5. Actor & Critic
        proprio_dim = self.representation.proprio_obs_dim(self.env.num_actions)  # 72
        phase_dim = 2 if cfg.use_phase_clock_obs else 0
        self.actor = Q1TaskActor(
            obs_dim=proprio_dim,
            cmd_dim=3,
            action_dim=self.env.num_actions,
            history_length=cfg.history_length,
            hidden_dims=cfg.actor_hidden_dims,
            action_bound=cfg.env.action_bound,
            phase_dim=phase_dim,
        ).to(self.device)
        self.critic = build_q1_critic(
            rep_state_dim=self.representation.rep_state_dim,
            cmd_dim=3,
            phase_dim=phase_dim,
            context_dim=self.context_provider.output_dim,
            hidden_dims=cfg.critic_hidden_dims,
        ).to(self.device)

        # 6. Optional AMP module & learner
        self.amp_module: AMPModule | None = None
        self.amp_dataset: Q1AMPDataset | None = None
        self.amp_learner: AMPLearner | None = None
        if cfg.amp.enabled:
            self.amp_dataset = Q1AMPDataset(
                cfg.amp.expert_paths,
                device=self.device,
                fk=self.env.fk,
                mirror_augment=cfg.amp.mirror_augment,
            )
            self.amp_module = AMPModule(cfg.amp, device=self.device)
            self.amp_learner = AMPLearner(self.amp_module, self.amp_dataset, cfg.amp, device=self.device)

        # 7. Differentiable TaskWorldModelEnv
        self.wm_env = TaskWorldModelEnv(
            dynamics=self.dynamics,
            representation=self.representation,
            fk=self.env.fk,
            default_joint_pos=self.env.default_joint_pos,
            soft_joint_pos_limits=self.env.soft_joint_pos_limits,
            posture_weights=self.env.posture_weights,
            reward_cfg=cfg.env.reward,
            history_length=cfg.history_length,
            amp_module=self.amp_module,
            use_phase_clock_obs=cfg.use_phase_clock_obs,
        )

        # 8. Replay Buffer (ZERO motion_time, ZERO stale AMP reward!)
        schema = {
            "state": FieldSpec(self.representation.full_state_dim),       # 57
            "action": FieldSpec(self.env.num_actions),                    # 22
            "prev_action": FieldSpec(self.env.num_actions),               # 22
            "command": FieldSpec(3),                                      # 3
            "gait_phase": FieldSpec(),                                    # scalar phase in [0, 1)
            "sim_ctx": FieldSpec(self.context_provider.output_dim),       # C
            "terminated": FieldSpec(dtype=torch.bool),
            "truncated": FieldSpec(dtype=torch.bool),
        }
        if cfg.history_length > 1:
            schema["actor_obs"] = FieldSpec(proprio_dim)                  # 72
        self.replay_buffer = ReplayBuffer(
            schema=schema,
            buffer_size=cfg.buffer_size,
            num_envs=self.env.num_envs,
            device=self.device,
        )

        # 9. Learners
        cfg.policy.use_cuda_graph = cfg.use_cuda_graph
        self.wm_learner = Q1WorldModelLearner(
            self.dynamics,
            self.representation,
            cfg.wm,
            device=self.device,
            use_cuda_graph=cfg.use_cuda_graph,
        )
        self.policy_learner = Q1ActorCriticLearner(
            self.actor,
            self.critic,
            self.wm_env,
            cfg.policy,
            device=self.device,
        )

        # Runtime trackers
        self._sim_history: torch.Tensor | None = None
        self.iteration = 0
        self.total_env_steps = 0
        self.total_wm_updates = 0
        self.total_policy_updates = 0
        self.total_amp_updates = 0
        self._ep_return = torch.zeros(self.env.num_envs, device=self.device)
        self._ep_len = torch.zeros(self.env.num_envs, device=self.device)
        self._ep_returns_window: list[float] = []
        self._ep_lens_window: list[float] = []
        self._ep_falls = 0
        self._ep_dones = 0

        if cfg.resume_from is not None:
            self.load_checkpoint(Path(cfg.resume_from))

    def _seed_sim_history(self, actor_obs: torch.Tensor) -> None:
        if self.cfg.history_length == 1:
            self._sim_history = None
            return
        seed = self.representation.add_proprio_noise(actor_obs)
        self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

    def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
        if self.cfg.history_length == 1:
            return
        assert self._sim_history is not None
        next_sensor = self.representation.add_proprio_noise(next_actor)
        shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
        reset = dones.bool().view(-1, 1, 1)
        self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

    def _current_expl_std(self) -> float:
        if self.cfg.expl_noise_decay_iters <= 0:
            return self.cfg.expl_noise_end
        frac = min(1.0, self.iteration / float(self.cfg.expl_noise_decay_iters))
        return self.cfg.expl_noise_start + frac * (self.cfg.expl_noise_end - self.cfg.expl_noise_start)

    def collect_step(self, add_exploration: bool = True) -> dict[str, float]:
        """Step real GPU Q1 env once, store transition in ReplayBuffer, update normalizers."""
        with torch.no_grad():
            obs = self.env.get_observations()
            curr_states = obs["full_state"]
            sim_actor = obs["actor"]
            cmds = obs["command"]
            gait_phase = obs["gait_phase"]
            phase_clock = obs["phase_clock"]
            prev_action = self.env.last_action.clone()
            sim_ctx = self.context_provider.get_context(self.env.num_envs, self.device)

            if self.cfg.history_length == 1:
                hist = self.representation.add_proprio_noise(sim_actor).unsqueeze(1)
            else:
                if self._sim_history is None:
                    self._seed_sim_history(sim_actor)
                assert self._sim_history is not None
                hist = self._sim_history

            actor_td = TensorDict(
                {"history": hist, "command": cmds, "phase_clock": phase_clock},
                batch_size=[self.env.num_envs],
                device=self.device,
            )

            self.actor.eval()
            actions = self.actor(actor_td)
            if add_exploration:
                sigma = self._current_expl_std()
                if sigma > 0.0:
                    actions = torch.clamp(
                        actions + sigma * torch.randn_like(actions),
                        -self.cfg.env.action_bound,
                        self.cfg.env.action_bound,
                    )

            next_obs, rewards, terminated, truncated, extras = self.env.step(actions)
            dones = terminated | truncated

            fields = {
                "state": curr_states,
                "action": actions,
                "prev_action": prev_action,
                "command": cmds,
                "gait_phase": gait_phase,
                "sim_ctx": sim_ctx,
                "terminated": terminated,
                "truncated": truncated,
            }
            if self.cfg.history_length > 1:
                fields["actor_obs"] = sim_actor
            self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

            self._advance_sim_history(next_obs["actor"], dones)

            # Episode stats
            self._ep_return += rewards
            self._ep_len += 1
            if dones.any():
                done_ids = torch.nonzero(dones, as_tuple=False).squeeze(-1)
                self._ep_returns_window.extend(self._ep_return[done_ids].cpu().tolist())
                self._ep_lens_window.extend(self._ep_len[done_ids].cpu().tolist())
                self._ep_falls += int(terminated[done_ids].sum().item())
                self._ep_dones += int(done_ids.numel())
                self._ep_return[done_ids] = 0.0
                self._ep_len[done_ids] = 0.0
                # Keep recent window bounded
                if len(self._ep_returns_window) > 512:
                    self._ep_returns_window = self._ep_returns_window[-512:]
                    self._ep_lens_window = self._ep_lens_window[-512:]

            self.total_env_steps += self.env.num_envs

            # Update normalizers cleanly in-place
            self.wm_learner.update_normalization(curr_states, actions)
            self.actor.train()
            self.actor.update_normalization(actor_td)

            # Real velocity tracking RMSE telemetry on post-step state
            post_rep = extras["post_step_rep_state"]
            v_b = post_rep[:, 4:7]
            w_b = post_rep[:, 7:10]
            lin_rmse = torch.sqrt(((v_b[:, :2] - cmds[:, :2]) ** 2).mean()).item()
            ang_rmse = torch.sqrt(((w_b[:, 2] - cmds[:, 2]) ** 2).mean()).item()
            return {
                "env_reward_rate": float(rewards.mean().item() / self.env.step_dt),
                "env_lin_rmse": lin_rmse,
                "env_ang_rmse": ang_rmse,
            }

    def update_step(self, train_policy: bool = True) -> dict[str, float]:
        """Run one WM update (+ optional AMP Discriminator update + BPTT Actor-Critic update)."""
        logs: dict[str, float] = {}

        # 1. World Model multi-step supervised update (NEVER receives AMP gradients)
        wm_batches = [
            self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
            for _ in range(self.cfg.wm.num_batches)
        ]
        wm_logs = self.wm_learner.update(wm_batches)
        self.total_wm_updates += self.cfg.wm.num_batches
        for k, v in wm_logs.items():
            logs[k] = float(v.item())

        # 2. Optional AMP Discriminator update on REAL consecutive env transitions (horizon=2)
        if self.amp_learner is not None:
            amp_seq = self.replay_buffer.sample(2, max(self.cfg.amp.batch_size * 2, 1024))
            with torch.no_grad():
                f_prev = extract_q1_amp_features_from_full_state(
                    amp_seq["state"][:, 0], self.env.fk, self.env.default_joint_pos
                )
                f_next = extract_q1_amp_features_from_full_state(
                    amp_seq["state"][:, 1], self.env.fk, self.env.default_joint_pos
                )
            amp_logs = self.amp_learner.update(f_prev, f_next, amp_seq["command"][:, 0])
            self.total_amp_updates += self.cfg.amp.updates_per_iter
            for k, v in amp_logs.items():
                logs[k] = float(v.item())

        # 3. BPTT Actor-Critic update inside TaskWorldModelEnv
        if train_policy:
            starts = [
                sample_task_start(self.replay_buffer, self.cfg.history_length, self.cfg.policy.batch_size)
                for _ in range(self.cfg.policy.num_batches)
            ]
            pol_logs = self.policy_learner.update(starts)
            self.total_policy_updates += self.cfg.policy.num_batches
            for k, v in pol_logs.items():
                logs[k] = float(v.item())

        return logs

    def save_checkpoint(self, tag: str = "latest") -> Path:
        return save_full_checkpoint(
            self.ckpt_dir,
            dynamics=self.dynamics,
            context_provider=self.context_provider,
            actor=self.actor,
            critic=self.critic,
            wm_optimizers=self.wm_learner.optimizers,
            actor_optimizers=self.policy_learner.actor_optimizers,
            critic_optimizers=self.policy_learner.critic_optimizers,
            amp_module=self.amp_module,
            amp_optimizer=self.amp_learner.optimizer if self.amp_learner is not None else None,
            counters={
                "iteration": self.iteration,
                "total_env_steps": self.total_env_steps,
                "total_wm_updates": self.total_wm_updates,
                "total_policy_updates": self.total_policy_updates,
                "total_amp_updates": self.total_amp_updates,
            },
            config=self.cfg,
            replay_buffer=self.replay_buffer,
            save_replay=self.cfg.save_replay,
            tag=tag,
        )

    def load_checkpoint(self, ckpt_path: Path, replay_path: Path | None = None) -> None:
        counters = load_full_checkpoint(
            ckpt_path,
            dynamics=self.dynamics,
            context_provider=self.context_provider,
            actor=self.actor,
            critic=self.critic,
            wm_optimizers=self.wm_learner.optimizers,
            actor_optimizers=self.policy_learner.actor_optimizers,
            critic_optimizers=self.policy_learner.critic_optimizers,
            amp_module=self.amp_module,
            amp_optimizer=self.amp_learner.optimizer if self.amp_learner is not None else None,
            replay_buffer=self.replay_buffer,
            replay_path=replay_path,
            device=self.device,
        )
        self.iteration = int(counters.get("iteration", 0))
        self.total_env_steps = int(counters.get("total_env_steps", 0))
        self.total_wm_updates = int(counters.get("total_wm_updates", 0))
        self.total_policy_updates = int(counters.get("total_policy_updates", 0))
        self.total_amp_updates = int(counters.get("total_amp_updates", 0))
        obs = self.env.reset()
        self._seed_sim_history(obs["actor"])

    def run(self, eval_callback=None) -> dict[str, float]:
        """Execute full training loop with throughput telemetry and periodic evaluation."""
        obs = self.env.reset()
        self._seed_sim_history(obs["actor"])

        # Save resolved config
        (self.run_dir / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))

        # Warmup collection so ReplayBuffer has >= wm.horizon valid trajectories
        min_warmup = max(self.cfg.warmup_collect_steps, self.cfg.wm.horizon + self.cfg.history_length)
        while self.replay_buffer.num_transitions < min_warmup:
            self.collect_step(add_exploration=True)

        # Short WM warm-start before first BPTT policy update (prevents noisy initial WM gradients)
        if self.iteration == 0 and self.cfg.wm_pretrain_iters > 0:
            for _ in range(self.cfg.wm_pretrain_iters):
                self.update_step(train_policy=False)

        should_train = Ratio(
            self.env.num_envs
            / self.cfg.wm.num_batches
            / self.cfg.wm.batch_size
            / self.cfg.wm.horizon
            * self.cfg.replay_ratio
        )

        t_start = time.time()
        t_win = t_start
        win_steps = 0
        win_wm = 0
        win_pol = 0
        last_logs: dict[str, float] = {}
        start_iter = self.iteration

        for it in range(start_iter + 1, self.cfg.max_iterations + 1):
            self.iteration = it
            step_stats = self.collect_step(add_exploration=True)
            win_steps += self.env.num_envs

            n_upd = should_train(it - start_iter)
            for _ in range(n_upd):
                if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
                    continue
                upd_logs = self.update_step(train_policy=True)
                win_wm += self.cfg.wm.num_batches
                win_pol += self.cfg.policy.num_batches
                last_logs.update(upd_logs)

            last_logs.update(step_stats)

            if it % self.cfg.log_interval == 0 or it == self.cfg.max_iterations:
                now = time.time()
                dt_win = max(now - t_win, 1e-6)
                mem_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                mean_ep_ret = sum(self._ep_returns_window) / len(self._ep_returns_window) if self._ep_returns_window else 0.0
                mean_ep_len = sum(self._ep_lens_window) / len(self._ep_lens_window) if self._ep_lens_window else 0.0
                fall_rate = self._ep_falls / max(self._ep_dones, 1)

                rec = {
                    "iter": it,
                    "wall_s": round(now - t_start, 2),
                    "total_env_steps": self.total_env_steps,
                    "transitions_per_s": round(win_steps / dt_win, 1),
                    "wm_updates_per_s": round(win_wm / dt_win, 2),
                    "policy_updates_per_s": round(win_pol / dt_win, 2),
                    "peak_vram_mib": round(mem_mib, 1),
                    "expl_std": round(self._current_expl_std(), 4),
                    "ep_return_mean": round(mean_ep_ret, 3),
                    "ep_len_mean": round(mean_ep_len, 1),
                    "ep_fall_rate": round(fall_rate, 3),
                    **{k: round(v, 5) for k, v in last_logs.items()},
                }
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

                amp_str = (
                    f" | AMP_r={rec.get('Policy/amp_reward_rate', 0.0):.2f} D={rec.get('AMP/loss', 0.0):.3f}"
                    if self.cfg.amp.enabled
                    else ""
                )
                print(
                    f"[it {it:4d}/{self.cfg.max_iterations}] "
                    f"steps={self.total_env_steps/1e6:.2f}M ({rec['transitions_per_s']:.0f}/s) | "
                    f"WM={rec.get('Loss/state', 0.0):.3f} (qj={rec.get('WM_RMSE/joint_pos', 0.0):.3f}, "
                    f"v={rec.get('WM_RMSE/lin_vel', 0.0):.3f}, h={rec.get('WM_RMSE/height', 0.0):.3f}) | "
                    f"Img_r={rec.get('Policy/task_reward_rate', 0.0):.2f} Env_r={rec.get('env_reward_rate', 0.0):.2f} "
                    f"Cri={rec.get('Policy/value_function', 0.0):.4f}{amp_str} | "
                    f"epLen={mean_ep_len:.0f} fall={fall_rate:.2f} vRMSE={rec.get('env_lin_rmse', 0.0):.3f}",
                    flush=True,
                )
                t_win = now
                win_steps = 0
                win_wm = 0
                win_pol = 0
                self._ep_falls = 0
                self._ep_dones = 0

            if it % self.cfg.save_interval == 0 or it == self.cfg.max_iterations:
                self.save_checkpoint("latest")
                self.save_checkpoint(f"it{it:05d}")

            if eval_callback is not None and (it % self.cfg.eval_interval == 0 or it == self.cfg.max_iterations):
                eval_callback(self, it)

        return last_logs
