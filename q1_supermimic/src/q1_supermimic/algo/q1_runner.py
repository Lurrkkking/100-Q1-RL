"""Training runner for Q1 SuperMimic Velocity Tracking + AMP (+ Fleet V1 History Context Encoder)."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from supermimic.models import Dynamics
from supermimic.runners.supermimic_runner import Ratio
from tensordict import TensorDict

from q1_supermimic.algo.checkpoint import load_full_checkpoint, save_full_checkpoint
from q1_supermimic.algo.context_provider import ContextProvider, NominalConstantContextProvider
from q1_supermimic.algo.fleet_replay import FleetReplayBuffer, PROVENANCE_SIM_GT
from q1_supermimic.algo.history_encoder import (
    CausalContextSmoother,
    FastContextEncoder,
    FastEncoderCfg,
    HistoryContextEncoder,
    HistoryEncoderCfg,
)
from q1_supermimic.algo.q1_learners import (
    Q1ActorCriticLearner,
    Q1PolicyLearnerCfg,
    Q1WorldModelLearner,
    Q1WorldModelLearnerCfg,
    _AsyncCapturedUpdate,
    add_encoder_sensor_noise,
)
from supermimic.learners.learner_utils import graph_state
from q1_supermimic.algo.q1_models import (
    FastLatentDynamics,
    FastLatentDynamicsCfg,
    Q1TaskActor,
    build_q1_critic,
)
from q1_supermimic.amp.amp_dataset import Q1AMPDataset
from q1_supermimic.amp.amp_features import extract_q1_amp_features_from_full_state
from q1_supermimic.amp.amp_module import AMPConfig, AMPLearner, AMPModule
from q1_supermimic.env.q1_velocity_env import (
    Q1VelocityEnv,
    Q1VelocityEnvCfg,
    make_q1_gencoord_representation,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv
from q1_supermimic.state_estimation.rts_smoother import (
    RTS_CONFIGS,
    build_state57_from_rts_torch,
    run_e1_rts_200hz_torch,
)


@dataclass
class SimRTSCfg:
    """Offline 200 Hz E1 + RTS_adapt_s15 paired WM supervision config (independent switch).

    Strictly OFFLINE WM supervision only — NEVER enters online Actor/Encoder control or deployment.
    Sensor noise defaults are grounded in verified real Q1 200 Hz logs (not arbitrarily inflated).
    """

    enabled: bool = False
    mix_ratio: float = 0.50               # 50% SIM_GT + 50% SIM_RTS complete legal WM windows
    warmup_iters: int = 0                 # 0 = direct 50:50 from iter 1; >0 = GT warmup before ramp
    ramp_iters: int = 0                   # linear ramp from 0 -> mix_ratio after warmup_iters
    rts_method: str = "RTS_adapt_s15"
    warmup_collect_steps: int = 48        # initial 50 Hz steps before first RTS pass (>= H + pad_right + 16)
    chunk_steps: int = 64                 # 50 Hz steps committed per periodic GPU RTS refresh
    pad_left_steps: int = 16              # 0.32 s forward EKF warmup context
    pad_right_steps: int = 16             # 0.32 s backward RTS lookahead
    micro_batch_envs: int = 1024          # keeps peak scratch VRAM <= ~3.2 GB in float64
    dtype: str = "float64"                # "float64" matches canonical CPU RTS to 1.4e-15
    # Verified real-log 200 Hz sensor noise floor (injected ONLY into 200 Hz E1/RTS input stream)
    q_noise_std: float = 5e-4             # rad
    dq_noise_std: float = 8e-3            # rad/s
    gyro_noise_std: float = 8e-3          # rad/s
    acc_noise_std: float = 0.03           # m/s^2
    acc_bias_std: float = 0.015           # per-episode constant accel bias [m/s^2] (<= init_ba_sigma=0.02)
    gyro_bias_std: float = 0.002          # per-episode constant gyro bias [rad/s] (<= init_bg_sigma=0.01)


@dataclass
class Q1TrainCfg:
    run_name: str = "q1_supermimic_fleet_v1"
    output_root: str = "/root/autodl-tmp/supermimic_ws/env_runtime/runs"
    seed: int = 42
    device: str = "cuda:0"

    # Environment & Replay
    env: Q1VelocityEnvCfg = field(default_factory=Q1VelocityEnvCfg)
    buffer_size: int = 256
    history_length: int = 4
    context_dim: int = 1
    use_phase_clock_obs: bool = False  # Phase-free standard default

    # Fleet V1/V2/V3 Causal TCN Slow History Context Encoder (24-step S&H, 64->16D)
    encoder: HistoryEncoderCfg = field(default_factory=HistoryEncoderCfg)
    # Fleet V3 Lightweight 50 Hz Causal TCN Fast Context Encoder (16->8D) + Latent Dynamics (100->128->128->8)
    fast_encoder: FastEncoderCfg = field(default_factory=FastEncoderCfg)
    latent_dynamics: FastLatentDynamicsCfg = field(default_factory=FastLatentDynamicsCfg)
    # Explicit Slow S&H anchor alignment toggle (None -> True when fast_encoder.enabled else False;
    # resolved explicitly into config.json so V2a vs V3 differences are always auditable).
    align_slow_anchor: bool | None = None
    # Fleet-B (Scheme B): when False with encoder.enabled=True, WM & Critic still use
    # context while Actor takes ONLY 4x72 proprio + 3D cmd (context_dim=0).
    actor_uses_context: bool = True
    # Fair paired A/B warm-start: load WM+Encoder+Critic+AMP+Replay+Actor normalizers, reinit Actor weights
    reinit_actor_on_resume: bool = False

    # Network architectures
    dynamics_hidden_dims: tuple[int, ...] = (1024, 1024, 1024)
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 256, 128)

    # Learners & scheduling
    wm: Q1WorldModelLearnerCfg = field(
        default_factory=lambda: Q1WorldModelLearnerCfg(
            lr=3e-4, num_batches=6, batch_size=2048, horizon=8
        )
    )
    policy: Q1PolicyLearnerCfg = field(default_factory=Q1PolicyLearnerCfg)
    amp: AMPConfig = field(default_factory=AMPConfig)
    sim_rts: SimRTSCfg = field(default_factory=SimRTSCfg)
    replay_ratio: float = 24.0
    max_iterations: int = 3000
    warmup_collect_steps: int = 16
    wm_pretrain_iters: int = 30  # train WM (+ Encoder) before first BPTT policy update!

    # Collection exploration noise (applied ONLY during real-env collection, never in eval/imagination)
    expl_noise_start: float = 0.12
    expl_noise_end: float = 0.02
    expl_noise_decay_iters: int = 2000

    # Logging, eval, checkpointing
    log_interval: int = 25
    eval_interval: int = 300
    save_interval: int = 1000
    save_replay: bool = False
    use_cuda_graph: bool = True
    use_torch_compile: bool = True
    use_collection_cuda_graph: bool = True
    resume_from: str | None = None
    # Optional fine-tuning reset: loads weights + optimizer moments from checkpoint, resets iter=0 & overrides LR
    finetune_reset_counters: bool = False


class Q1SuperMimicRunner:
    """End-to-end training runner for Q1 SuperMimic (+ AMP + Fleet V1 History Context Encoder)."""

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

        # 1. Real Q1 mjlab GPU env (with optional physically consistent Moderate DR)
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

        # 3. Context provider (nominal constant fallback) + optional Causal TCN HistoryContextEncoder
        self.context_provider: ContextProvider = (
            context_provider
            if context_provider is not None
            else NominalConstantContextProvider(cfg.context_dim)
        ).to(self.device)

        self.history_encoder: HistoryContextEncoder | None = (
            HistoryContextEncoder(cfg.encoder).to(self.device) if cfg.encoder.enabled else None
        )
        if cfg.fast_encoder.enabled and self.history_encoder is None:
            raise ValueError("Fleet V3 fast_encoder.enabled=True requires encoder.enabled=True (Slow Encoder)")
        self.fast_encoder: FastContextEncoder | None = (
            FastContextEncoder(cfg.fast_encoder).to(self.device) if cfg.fast_encoder.enabled else None
        )
        # Resolve explicit align_slow_anchor boolean into config so config.json always records it
        if cfg.align_slow_anchor is None:
            cfg.align_slow_anchor = bool(cfg.fast_encoder.enabled)
        self._align_slow_anchor = bool(cfg.align_slow_anchor)
        slow_ctx_dim = (
            self.history_encoder.output_dim
            if self.history_encoder is not None
            else self.context_provider.output_dim
        )
        fast_ctx_dim = self.fast_encoder.output_dim if self.fast_encoder is not None else 0
        effective_ctx_dim = slow_ctx_dim + fast_ctx_dim
        self._actor_uses_context = bool(self.history_encoder is not None and cfg.actor_uses_context)
        actor_ctx_dim = effective_ctx_dim if self._actor_uses_context else 0

        # 4. World Model Dynamics (54 + 22 + ctx_dim -> 28; V2: 92D, V3: 100D) + optional V3 Fast Latent Dynamics
        self.dynamics = Dynamics(
            representation=self.representation,
            num_actions=self.env.num_actions,
            sim_ctx_dim=effective_ctx_dim,
            action_scale=self.env.action_scale,
            action_offset=self.env.action_offset,
            hidden_dims=cfg.dynamics_hidden_dims,
        ).to(self.device)
        self.latent_dynamics: FastLatentDynamics | None = (
            FastLatentDynamics(
                rep_state_dim=self.representation.rep_state_dim,
                num_actions=self.env.num_actions,
                slow_ctx_dim=slow_ctx_dim,
                fast_ctx_dim=fast_ctx_dim,
                action_scale=self.env.action_scale,
                action_offset=self.env.action_offset,
                hidden_dims=cfg.latent_dynamics.hidden_dims,
                latent_bound=cfg.latent_dynamics.latent_bound,
                latent_norm=cfg.latent_dynamics.latent_norm,
            ).to(self.device)
            if self.fast_encoder is not None
            else None
        )

        # 5. Actor (4*72 + cmd(3) + z_dyn(16) = 307D logical) & Critic (54 + 3 + 16 = 73D)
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
            context_dim=actor_ctx_dim,
        ).to(self.device)
        self.critic = build_q1_critic(
            rep_state_dim=self.representation.rep_state_dim,
            cmd_dim=3,
            phase_dim=phase_dim,
            context_dim=effective_ctx_dim,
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

        # 7. Differentiable TaskWorldModelEnv (fixed z_slow + recursive z_fast in V3)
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
            actor_uses_context=self._actor_uses_context,
            latent_dynamics=self.latent_dynamics,
            use_torch_compile=cfg.use_torch_compile,
        )

        # 8. Fleet-ready Replay Buffer (contiguous storage; dynamic 64-frame / 16-frame history windows)
        self.replay_buffer = FleetReplayBuffer(
            buffer_size=cfg.buffer_size,
            num_envs=self.env.num_envs,
            step_dt=self.env.step_dt,
            full_state_dim=self.representation.full_state_dim,
            proprio_dim=proprio_dim,
            action_dim=self.env.num_actions,
            sim_ctx_dim=self.context_provider.output_dim,
            include_gait_phase=(cfg.use_phase_clock_obs or cfg.env.reward.use_gait_phase_reward),
            enable_rts_supervision=cfg.sim_rts.enabled,
            device=self.device,
        )

        # 9. Learners
        cfg.policy.use_cuda_graph = cfg.use_cuda_graph
        self.wm_learner = Q1WorldModelLearner(
            self.dynamics,
            self.representation,
            cfg.wm,
            history_encoder=self.history_encoder,
            fast_encoder=self.fast_encoder,
            latent_dynamics=self.latent_dynamics,
            device=self.device,
            use_cuda_graph=cfg.use_cuda_graph,
            use_torch_compile=cfg.use_torch_compile,
        )
        self.policy_learner = Q1ActorCriticLearner(
            self.actor,
            self.critic,
            self.wm_env,
            cfg.policy,
            history_encoder=self.history_encoder,
            fast_encoder=self.fast_encoder,
            device=self.device,
            use_torch_compile=cfg.use_torch_compile,
        )

        # Compiled batched AMP feature extraction (pure FK math on 2*U*bs states, zero state_dict impact)
        if cfg.use_torch_compile and str(self.device).startswith("cuda"):
            self._amp_feat_from_full_state_fn = torch.compile(
                self._extract_amp_feat_from_full_state_impl, mode="default"
            )
            self._fast_enc_collect_fn = (
                torch.compile(self.fast_encoder, mode="default")
                if self.fast_encoder is not None
                else None
            )
        else:
            self._amp_feat_from_full_state_fn = self._extract_amp_feat_from_full_state_impl
            self._fast_enc_collect_fn = self.fast_encoder

        # P1 Collection CUDA Graph (captures 50 Hz FastEncoder + Actor + exploration noise with
        # static buffers & in-place expl_std GPU scalar; Slow S&H refresh remains outside graph).
        self._expl_std_gpu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._collect_graph: _AsyncCapturedUpdate | None = (
            _AsyncCapturedUpdate(self._collect_hot_step, self._collect_graph_state, warmup=3)
            if (
                cfg.use_cuda_graph
                and cfg.use_collection_cuda_graph
                and str(self.device).startswith("cuda")
                and self.fast_encoder is not None
                and self._actor_uses_context
            )
            else None
        )

        # Runtime collection trackers (4-frame actor ring + 64-frame encoder ring + sample-and-hold/smoothed z_dyn)
        self._sim_history: torch.Tensor | None = None
        self._enc_history: torch.Tensor | None = None
        self._enc_valid_mask: torch.Tensor | None = None
        self._cached_z_dyn: torch.Tensor | None = None
        self._ctx_smoother: CausalContextSmoother | None = (
            CausalContextSmoother(
                self.env.num_envs,
                self.history_encoder.output_dim,
                enabled=cfg.encoder.context_smoothing_enabled,
                beta=cfg.encoder.context_smoothing_beta,
                num_anchors=cfg.encoder.context_smoothing_num_anchors,
                device=self.device,
            )
            if self.history_encoder is not None
            else None
        )
        self._ctx_steps_since_refresh = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.device)
        self._ctx_need_refresh = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

        self.iteration = 0
        self.total_env_steps = 0
        self.total_wm_updates = 0
        self.total_policy_updates = 0
        self.total_amp_updates = 0
        self._ep_return = torch.zeros(self.env.num_envs, device=self.device)
        self._ep_len = torch.zeros(self.env.num_envs, device=self.device)
        # GPU-side episode stat accumulators (zero per-step CPU-GPU syncs; synced only at log_interval)
        self._ep_ret_sum_gpu = torch.zeros((), device=self.device, dtype=torch.float64)
        self._ep_len_sum_gpu = torch.zeros((), device=self.device, dtype=torch.float64)
        self._ep_falls_gpu = torch.zeros((), device=self.device, dtype=torch.long)
        self._ep_dones_gpu = torch.zeros((), device=self.device, dtype=torch.long)
        self._ep_returns_window: list[float] = []
        self._ep_lens_window: list[float] = []
        self._ep_falls = 0
        self._ep_dones = 0
        # Cached static tensors for replay insertion metadata (avoid per-step full() allocations)
        self._sim_prov_buf = torch.full(
            (self.env.num_envs,), PROVENANCE_SIM_GT, dtype=torch.uint8, device=self.device
        )
        self._model_ver_buf = torch.zeros((self.env.num_envs,), dtype=torch.int32, device=self.device)
        self._ones_col_bool = torch.ones((self.env.num_envs, 1), dtype=torch.bool, device=self.device)
        self._reset_enc_mask_row = torch.zeros(
            (1, self.cfg.encoder.history_length), dtype=torch.bool, device=self.device
        )
        self._reset_enc_mask_row[:, -1] = True

        # Optional 200 Hz GPU ring buffer for offline SIM_RTS reconstruction (strictly offline WM only)
        self._rts_total_steps: int = 0
        self._rts_since_refresh: int = 0
        self._rts_last_stats: dict[str, float] = {}
        if cfg.sim_rts.enabled:
            if cfg.sim_rts.rts_method not in RTS_CONFIGS:
                raise ValueError(f"Unknown sim_rts.rts_method={cfg.sim_rts.rts_method!r}")
            W = int(cfg.sim_rts.pad_left_steps + cfg.sim_rts.chunk_steps + cfg.sim_rts.pad_right_steps)
            if W > cfg.buffer_size:
                raise ValueError(f"sim_rts window ({W}) exceeds replay buffer_size ({cfg.buffer_size})")
            self._rts_buf_len = W
            N = self.env.num_envs
            A = self.env.num_actions
            dec_m1 = int(cfg.env.decimation) - 1
            self._rts_pre_q = torch.zeros((N, W, A), dtype=torch.float32, device=self.device)
            self._rts_pre_dq = torch.zeros((N, W, A), dtype=torch.float32, device=self.device)
            self._rts_pre_w = torch.zeros((N, W, 3), dtype=torch.float32, device=self.device)
            self._rts_pre_a = torch.zeros((N, W, 3), dtype=torch.float32, device=self.device)
            self._rts_pre_quat = torch.zeros((N, W, 4), dtype=torch.float32, device=self.device)
            self._rts_sub_q = torch.zeros((N, W, dec_m1, A), dtype=torch.float32, device=self.device)
            self._rts_sub_dq = torch.zeros((N, W, dec_m1, A), dtype=torch.float32, device=self.device)
            self._rts_sub_w = torch.zeros((N, W, dec_m1, 3), dtype=torch.float32, device=self.device)
            self._rts_sub_a = torch.zeros((N, W, dec_m1, 3), dtype=torch.float32, device=self.device)
            self._rts_sub_quat = torch.zeros((N, W, dec_m1, 4), dtype=torch.float32, device=self.device)
            self._rts_end_q = torch.zeros((N, W, A), dtype=torch.float32, device=self.device)
            self._rts_end_dq = torch.zeros((N, W, A), dtype=torch.float32, device=self.device)
            self._rts_end_w = torch.zeros((N, W, 3), dtype=torch.float32, device=self.device)
            self._rts_end_a = torch.zeros((N, W, 3), dtype=torch.float32, device=self.device)
            self._rts_end_quat = torch.zeros((N, W, 4), dtype=torch.float32, device=self.device)
            self._rts_ended = torch.zeros((N, W), dtype=torch.bool, device=self.device)
            self._rts_ep_id = torch.zeros((N, W), dtype=torch.int32, device=self.device)
            self._rts_replay_slot = torch.zeros((W,), dtype=torch.long, device=self.device)
            self._rts_acc_bias = torch.randn((N, 3), dtype=torch.float32, device=self.device) * float(cfg.sim_rts.acc_bias_std)
            self._rts_gyro_bias = torch.randn((N, 3), dtype=torch.float32, device=self.device) * float(cfg.sim_rts.gyro_bias_std)

        if cfg.resume_from is not None:
            ckpt_p = Path(cfg.resume_from)
            rep_p = ckpt_p.parent / ckpt_p.name.replace("checkpoint_", "replay_")
            self.load_checkpoint(ckpt_p, replay_path=rep_p if rep_p.exists() else None)

    def _build_noisy_enc_frame(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        raw = torch.cat([obs["actor"], obs["motor_torque"], obs["imu_accel"]], dim=-1)
        return add_encoder_sensor_noise(
            raw,
            self.representation,
            self.cfg.encoder.torque_noise_std,
            self.cfg.encoder.imu_acc_noise_std,
        )

    def _seed_histories(self, obs: dict[str, torch.Tensor]) -> None:
        if self.cfg.history_length == 1:
            self._sim_history = None
        else:
            seed = self.representation.add_proprio_noise(obs["actor"])
            self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

        if self.history_encoder is not None:
            L = self.cfg.encoder.history_length
            f0 = self._build_noisy_enc_frame(obs)
            self._enc_history = f0.unsqueeze(1).repeat(1, L, 1)
            self._enc_valid_mask = torch.zeros((self.env.num_envs, L), dtype=torch.bool, device=self.device)
            self._enc_valid_mask[:, -1] = True
            self._cached_z_dyn = torch.zeros(
                (self.env.num_envs, self.history_encoder.output_dim), device=self.device
            )
            if self._ctx_smoother is not None:
                self._ctx_smoother.reset()
            self._ctx_steps_since_refresh.zero_()
            self._ctx_need_refresh.fill_(True)

    def _advance_histories(self, next_obs: dict[str, torch.Tensor], dones: torch.Tensor) -> None:
        done_b = dones.bool()
        if self.cfg.history_length > 1:
            assert self._sim_history is not None
            next_sensor = self.representation.add_proprio_noise(next_obs["actor"])
            shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
            self._sim_history = torch.where(done_b.view(-1, 1, 1), next_sensor.unsqueeze(1), shifted)

        if self.history_encoder is not None:
            assert self._enc_history is not None and self._enc_valid_mask is not None
            next_frame = self._build_noisy_enc_frame(next_obs)
            shifted_h = torch.cat([self._enc_history[:, 1:], next_frame.unsqueeze(1)], dim=1)
            self._enc_history = torch.where(done_b.view(-1, 1, 1), next_frame.unsqueeze(1), shifted_h)

            shifted_m = torch.cat([self._enc_valid_mask[:, 1:], self._ones_col_bool], dim=1)
            self._enc_valid_mask = torch.where(done_b.unsqueeze(-1), self._reset_enc_mask_row, shifted_m)

            self._ctx_steps_since_refresh = torch.where(
                done_b, torch.zeros_like(self._ctx_steps_since_refresh), self._ctx_steps_since_refresh + 1
            )
            self._ctx_need_refresh = self._ctx_need_refresh | done_b
            if self._ctx_smoother is not None:
                self._ctx_smoother.reset(done_b)

    def _current_expl_std(self) -> float:
        if self.cfg.expl_noise_decay_iters <= 0:
            return self.cfg.expl_noise_end
        frac = min(1.0, self.iteration / float(self.cfg.expl_noise_decay_iters))
        return self.cfg.expl_noise_start + frac * (self.cfg.expl_noise_end - self.cfg.expl_noise_start)

    def _current_sim_rts_fraction(self) -> float:
        sr = self.cfg.sim_rts
        if not sr.enabled or sr.mix_ratio <= 0.0:
            return 0.0
        if sr.warmup_iters <= 0:
            return float(sr.mix_ratio)
        if self.iteration < sr.warmup_iters:
            return 0.0
        if sr.ramp_iters <= 0:
            return float(sr.mix_ratio)
        frac = min(1.0, (self.iteration - sr.warmup_iters) / float(sr.ramp_iters))
        return float(sr.mix_ratio) * frac

    @torch.no_grad()
    def _record_200hz_step(
        self,
        *,
        pre_q: torch.Tensor,
        pre_dq: torch.Tensor,
        pre_w: torch.Tensor,
        pre_a: torch.Tensor,
        pre_quat: torch.Tensor,
        sub_200: dict[str, torch.Tensor],
        dones: torch.Tensor,
        ep_id: torch.Tensor,
        replay_slot: int,
    ) -> None:
        """Record one 50 Hz step (pre + 4 substeps at 200 Hz) with verified real sensor noise floor."""
        sr = self.cfg.sim_rts
        slot = self._rts_total_steps % self._rts_buf_len

        def _noisy(x: torch.Tensor, std: float, bias: torch.Tensor | None = None) -> torch.Tensor:
            out = x
            if bias is not None:
                out = out + (bias.unsqueeze(1) if x.ndim == 3 else bias)
            if std > 0.0:
                out = out + torch.randn_like(out) * std
            return out

        self._rts_pre_q[:, slot] = _noisy(pre_q, sr.q_noise_std)
        self._rts_pre_dq[:, slot] = _noisy(pre_dq, sr.dq_noise_std)
        self._rts_pre_w[:, slot] = _noisy(pre_w, sr.gyro_noise_std, self._rts_gyro_bias)
        self._rts_pre_a[:, slot] = _noisy(pre_a, sr.acc_noise_std, self._rts_acc_bias)
        self._rts_pre_quat[:, slot] = pre_quat

        self._rts_sub_q[:, slot] = _noisy(sub_200["q"][:, :-1], sr.q_noise_std)
        self._rts_sub_dq[:, slot] = _noisy(sub_200["dq"][:, :-1], sr.dq_noise_std)
        self._rts_sub_w[:, slot] = _noisy(sub_200["w_b"][:, :-1], sr.gyro_noise_std, self._rts_gyro_bias)
        self._rts_sub_a[:, slot] = _noisy(sub_200["a_b"][:, :-1], sr.acc_noise_std, self._rts_acc_bias)
        self._rts_sub_quat[:, slot] = sub_200["quat"][:, :-1]

        self._rts_end_q[:, slot] = _noisy(sub_200["q"][:, -1], sr.q_noise_std)
        self._rts_end_dq[:, slot] = _noisy(sub_200["dq"][:, -1], sr.dq_noise_std)
        self._rts_end_w[:, slot] = _noisy(sub_200["w_b"][:, -1], sr.gyro_noise_std, self._rts_gyro_bias)
        self._rts_end_a[:, slot] = _noisy(sub_200["a_b"][:, -1], sr.acc_noise_std, self._rts_acc_bias)
        self._rts_end_quat[:, slot] = sub_200["quat"][:, -1]

        self._rts_ended[:, slot] = dones.bool()
        self._rts_ep_id[:, slot] = ep_id
        self._rts_replay_slot[slot] = int(replay_slot)

        # Resample per-episode constant IMU bias for envs that reset at end of this step
        if dones.any():
            m = dones.bool().unsqueeze(-1)
            if sr.acc_bias_std > 0.0:
                new_ab = torch.randn_like(self._rts_acc_bias) * float(sr.acc_bias_std)
                self._rts_acc_bias = torch.where(m, new_ab, self._rts_acc_bias)
            if sr.gyro_bias_std > 0.0:
                new_gb = torch.randn_like(self._rts_gyro_bias) * float(sr.gyro_bias_std)
                self._rts_gyro_bias = torch.where(m, new_gb, self._rts_gyro_bias)

        self._rts_total_steps += 1
        self._rts_since_refresh += 1

    @torch.no_grad()
    def _refresh_sim_rts_chunk(self, *, is_warmup: bool = False) -> dict[str, float]:
        """Run offline batched 200 Hz RTS_adapt_s15 on the rolling GPU chunk and write into ReplayBuffer."""
        sr = self.cfg.sim_rts
        if not sr.enabled or self._rts_total_steps < self.cfg.wm.horizon + 2:
            return {}
        t0 = time.perf_counter()
        W = self._rts_buf_len
        L = min(self._rts_total_steps, W)
        g_start = self._rts_total_steps - L
        ring_idx = (torch.arange(L, device=self.device, dtype=torch.long) + g_start) % W

        pad_r = min(int(sr.pad_right_steps), max(0, L - self.cfg.wm.horizon - 2))
        if is_warmup:
            c_lo = 0
            c_hi = max(1, L - pad_r)
        else:
            c_hi = max(1, L - pad_r)
            c_lo = max(0, min(int(sr.pad_left_steps), c_hi - int(sr.chunk_steps)))
        K = c_hi - c_lo
        if K <= 0:
            return {}

        dec = int(self.cfg.env.decimation)
        physics_dt = float(self.cfg.env.physics_dt)
        rts_cfg = RTS_CONFIGS[sr.rts_method]
        rts_dtype = torch.float64 if sr.dtype == "float64" else torch.float32

        N = self.env.num_envs
        mb = max(1, int(sr.micro_batch_envs))
        state_rts_commit = torch.empty((N, K, 57), dtype=torch.float32, device=self.device)
        valid_rts_commit = torch.empty((N, K), dtype=torch.bool, device=self.device)
        vb_rts_commit = torch.empty((N, K, 3), dtype=torch.float32, device=self.device)

        T200 = L * dec + 1
        t_200_1d = torch.arange(T200, device=self.device, dtype=rts_dtype) * physics_dt
        sample_idx_50 = torch.arange(L, device=self.device, dtype=torch.long) * dec

        for e0 in range(0, N, mb):
            e1 = min(N, e0 + mb)
            B = e1 - e0
            sl = slice(e0, e1)

            pre_q = self._rts_pre_q[sl][:, ring_idx]      # (B, L, 22)
            pre_dq = self._rts_pre_dq[sl][:, ring_idx]    # (B, L, 22)
            pre_w = self._rts_pre_w[sl][:, ring_idx]      # (B, L, 3)
            pre_a = self._rts_pre_a[sl][:, ring_idx]      # (B, L, 3)
            pre_quat = self._rts_pre_quat[sl][:, ring_idx]  # (B, L, 4)

            sub_q = self._rts_sub_q[sl][:, ring_idx]      # (B, L, 3, 22)
            sub_dq = self._rts_sub_dq[sl][:, ring_idx]
            sub_w = self._rts_sub_w[sl][:, ring_idx]
            sub_a = self._rts_sub_a[sl][:, ring_idx]
            sub_quat = self._rts_sub_quat[sl][:, ring_idx]

            end_q = self._rts_end_q[sl, ring_idx[-1]]     # (B, 22)
            end_dq = self._rts_end_dq[sl, ring_idx[-1]]
            end_w = self._rts_end_w[sl, ring_idx[-1]]
            end_a = self._rts_end_a[sl, ring_idx[-1]]
            end_quat = self._rts_end_quat[sl, ring_idx[-1]]

            ended = self._rts_ended[sl][:, ring_idx]      # (B, L)
            ep_id = self._rts_ep_id[sl][:, ring_idx]      # (B, L)

            # Assemble exact 200 Hz stream (B, 4*L+1, ...)
            def _pack_200(pre_x: torch.Tensor, sub_x: torch.Tensor, end_x: torch.Tensor) -> torch.Tensor:
                blk = torch.cat([pre_x.unsqueeze(2), sub_x], dim=2).reshape(B, L * dec, pre_x.shape[-1])
                return torch.cat([blk, end_x.unsqueeze(1)], dim=1)

            q_200 = _pack_200(pre_q, sub_q, end_q)
            dq_200 = _pack_200(pre_dq, sub_dq, end_dq)
            w_200 = _pack_200(pre_w, sub_w, end_w)
            a_200 = _pack_200(pre_a, sub_a, end_a)
            quat_200 = _pack_200(pre_quat, sub_quat, end_quat)

            reset_50 = torch.zeros((B, L), dtype=torch.bool, device=self.device)
            reset_50[:, 0] = True
            if L > 1:
                reset_50[:, 1:] = ended[:, :-1] | (ep_id[:, 1:] != ep_id[:, :-1])
            reset_200 = torch.zeros((B, T200), dtype=torch.bool, device=self.device)
            reset_200[:, 0] = True
            if L > 1:
                reset_200[:, sample_idx_50[1:]] = reset_50[:, 1:]

            t_200 = t_200_1d.unsqueeze(0).expand(B, T200)
            rts_out = run_e1_rts_200hz_torch(
                t_200=t_200,
                q_200=q_200,
                dq_200=dq_200,
                w_b_200=w_200,
                a_b_200=a_200,
                quat_200=quat_200,
                reset_200=reset_200,
                cfg=rts_cfg,
                device=self.device,
                dtype=rts_dtype,
            )
            built = build_state57_from_rts_torch(
                rts_out=rts_out,
                q_50=pre_q,
                dq_50=pre_dq,
                w_b_50=pre_w,
                quat_50=pre_quat,
                reset_50=reset_50,
                sample_idx_50=sample_idx_50,
                dt_50=self.env.step_dt,
                reintegrate_pos=True,
                device=self.device,
            )
            state_rts_commit[sl] = built["state_57"][:, c_lo:c_hi]
            # Keep reinit frames excluded from valid_50; also exclude reset frames (k==0 of segment)
            v50 = built["valid_50"][:, c_lo:c_hi]
            valid_rts_commit[sl] = v50
            vb_rts_commit[sl] = built["v_b_50"][:, c_lo:c_hi]

        commit_ring_idx = ring_idx[c_lo:c_hi]
        commit_slots = self._rts_replay_slot[commit_ring_idx]
        commit_ep_id = self._rts_ep_id[:, commit_ring_idx]
        n_written = self.replay_buffer.write_rts_states(
            commit_slots,
            state_rts_commit,
            valid_rts_commit,
            expected_episode_id=commit_ep_id,
        )

        # Detached diagnostic: compare SIM_RTS vs paired SIM_GT body linear velocity on committed valid frames
        gt_states = self.replay_buffer._storage["state"][:, commit_slots]
        gt_rep = self.representation.represent(gt_states)
        gt_vb = gt_rep[..., 4:7]
        v_mask = self.replay_buffer._storage["rts_valid"][:, commit_slots]
        if v_mask.any():
            dv = (vb_rts_commit - gt_vb)[v_mask]
            vb_rmse = float(torch.sqrt((dv ** 2).mean()).item())
        else:
            vb_rmse = 0.0
        dt_s = time.perf_counter() - t0
        self._rts_since_refresh = 0
        stats = {
            "SIM_RTS/refresh_s": dt_s,
            "SIM_RTS/valid_frac": float(n_written) / float(max(N * K, 1)),
            "SIM_RTS/vb_rmse_vs_gt": vb_rmse,
        }
        self._rts_last_stats = stats
        return stats

    @staticmethod
    def _sync_scalar_dict(d: dict[str, torch.Tensor | float]) -> dict[str, float]:
        """Batch-convert GPU scalar tensors to Python floats via a single device->host transfer."""
        if not d:
            return {}
        t_keys = [k for k, v in d.items() if torch.is_tensor(v)]
        if not t_keys:
            return {k: float(v) for k, v in d.items()}
        vals = torch.stack([d[k].detach().float() for k in t_keys]).cpu().tolist()
        out: dict[str, float] = {k: float(v) for k, v in d.items() if not torch.is_tensor(v)}
        for k, val in zip(t_keys, vals, strict=True):
            out[k] = float(val)
        return out

    def _extract_amp_feat_from_full_state_impl(self, full_states: torch.Tensor) -> torch.Tensor:
        return extract_q1_amp_features_from_full_state(
            full_states, self.env.fk, self.env.default_joint_pos
        )

    def _run_amp_update(self, amp_seq: TensorDict) -> dict[str, torch.Tensor]:
        """Filter/sample covered AMP pairs BEFORE running a single batched compiled FK pass."""
        assert self.amp_learner is not None
        if amp_seq["command"].shape[0] == 0:
            zero = torch.zeros((), device=self.device)
            return {"AMP/loss": zero, "AMP/gp": zero, "AMP/expert_logit": zero, "AMP/agent_logit": zero}
        idx = self.amp_learner.select_real_indices(amp_seq["command"])  # (U, bs)
        if idx.numel() == 0:
            zero = torch.zeros((), device=self.device)
            return {"AMP/loss": zero, "AMP/gp": zero, "AMP/expert_logit": zero, "AMP/agent_logit": zero}
        U, bs = idx.shape
        flat_idx = idx.reshape(-1)
        s_prev = amp_seq["state_prev"][flat_idx]
        s_next = amp_seq["state_next"][flat_idx]
        with torch.no_grad():
            feats = self._amp_feat_from_full_state_fn(torch.cat([s_prev, s_next], dim=0))
            n_half = flat_idx.shape[0]
            f_prev = feats[:n_half].view(U, bs, -1)
            f_next = feats[n_half:].view(U, bs, -1)
        return self.amp_learner.update_preselected(f_prev, f_next)

    @property
    def collection_graph_captured(self) -> bool:
        return self._collect_graph is not None and self._collect_graph._graph is not None

    def _collect_graph_state(self) -> list[torch.Tensor]:
        mods: list[torch.nn.Module] = [self.actor]
        if self.fast_encoder is not None:
            mods.append(self.fast_encoder)
        return graph_state(mods, [])

    def _collect_hot_step(self, inp: TensorDict) -> dict[str, torch.Tensor]:
        """Fixed-shape 50 Hz collection hot path (FastEncoder + Actor + exploration noise)."""
        assert self.fast_encoder is not None and self._fast_enc_collect_fn is not None
        with torch.no_grad():
            with torch.autocast("cuda", torch.bfloat16, enabled=inp["fast_hist"].is_cuda):
                z_fast = self._fast_enc_collect_fn(inp["fast_hist"], inp["fast_mask"]).float()
            ctx = torch.cat([inp["z_slow"], z_fast], dim=-1)
            actor_fields: dict[str, torch.Tensor] = {
                "history": inp["history"],
                "command": inp["command"],
                "context": ctx,
            }
            if "phase_clock" in inp.keys():
                actor_fields["phase_clock"] = inp["phase_clock"]
            actor_td = TensorDict(actor_fields, batch_size=[inp["history"].shape[0]], device=inp["history"].device)
            actions = self.actor(actor_td)
            sigma = inp["expl_std"]
            actions = torch.clamp(
                actions + sigma * torch.randn_like(actions),
                -self.cfg.env.action_bound,
                self.cfg.env.action_bound,
            )
            return {"actions": actions, "context": ctx}

    def _collect_compute_actions(
        self, obs: dict[str, torch.Tensor], add_exploration: bool = True
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor]:
        """Compute Slow S&H refresh + 50 Hz FastEncoder + Actor actions (+ exploration noise)."""
        sim_actor = obs["actor"]
        cmds = obs["command"]

        if self.cfg.history_length == 1:
            hist = self.representation.add_proprio_noise(sim_actor).unsqueeze(1)
        else:
            if self._sim_history is None:
                self._seed_histories(obs)
            assert self._sim_history is not None
            hist = self._sim_history

        refresh_mask = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device)
        actor_fields: dict[str, torch.Tensor] = {"history": hist, "command": cmds}
        if self.cfg.use_phase_clock_obs:
            actor_fields["phase_clock"] = obs["phase_clock"]

        if self.history_encoder is not None:
            if self._enc_history is None:
                self._seed_histories(obs)
            assert self._enc_history is not None and self._enc_valid_mask is not None and self._cached_z_dyn is not None
            interval = max(1, int(self.cfg.encoder.context_update_interval_steps))
            refresh_mask = self._ctx_need_refresh | (self._ctx_steps_since_refresh >= interval)
            if refresh_mask.any():
                self.history_encoder.eval()
                idx = torch.nonzero(refresh_mask, as_tuple=False).squeeze(-1)
                with torch.autocast("cuda", torch.bfloat16, enabled=self._enc_history.is_cuda):
                    z_new = self.history_encoder(self._enc_history[idx], self._enc_valid_mask[idx]).float()
                if self._ctx_smoother is not None:
                    z_eff = self._ctx_smoother.push_and_compute(idx, z_new)
                else:
                    z_eff = z_new
                self._cached_z_dyn[idx] = z_eff
                self._ctx_steps_since_refresh[idx] = 0
                self._ctx_need_refresh[idx] = False

            # P1 Collection CUDA Graph fast path (V3 50 Hz FastEncoder + Actor + exploration noise)
            if self._collect_graph is not None and self.fast_encoder is not None and self._actor_uses_context:
                self.fast_encoder.eval()
                self.actor.eval()
                L_f = self.fast_encoder.history_length
                sigma = self._current_expl_std() if add_exploration else 0.0
                self._expl_std_gpu.fill_(sigma)
                inp_fields: dict[str, torch.Tensor] = {
                    "history": hist,
                    "command": cmds,
                    "z_slow": self._cached_z_dyn,
                    "fast_hist": self._enc_history[:, -L_f:, :],
                    "fast_mask": self._enc_valid_mask[:, -L_f:],
                    "expl_std": self._expl_std_gpu,
                }
                if self.cfg.use_phase_clock_obs:
                    inp_fields["phase_clock"] = obs["phase_clock"]
                g_out = self._collect_graph(TensorDict(inp_fields, batch_size=[], device=self.device))
                actor_fields["context"] = g_out["context"]
                actor_td = TensorDict(actor_fields, batch_size=[self.env.num_envs], device=self.device)
                return actor_td, g_out["actions"], refresh_mask

            if self._actor_uses_context:
                if self.fast_encoder is not None:
                    self.fast_encoder.eval()
                    L_f = self.fast_encoder.history_length
                    with torch.autocast("cuda", torch.bfloat16, enabled=self._enc_history.is_cuda):
                        fn = self._fast_enc_collect_fn if self._fast_enc_collect_fn is not None else self.fast_encoder
                        z_fast = fn(
                            self._enc_history[:, -L_f:, :],
                            self._enc_valid_mask[:, -L_f:],
                        ).float()
                    actor_fields["context"] = torch.cat([self._cached_z_dyn, z_fast], dim=-1)
                else:
                    actor_fields["context"] = self._cached_z_dyn

        actor_td = TensorDict(actor_fields, batch_size=[self.env.num_envs], device=self.device)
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
        return actor_td, actions, refresh_mask

    def collect_step(
        self, add_exploration: bool = True, *, sync_logs: bool = True
    ) -> dict[str, float] | dict[str, torch.Tensor]:
        """Step real GPU Q1 env once with 24-step sample-and-hold Context refresh, insert into FleetReplayBuffer."""
        with torch.no_grad():
            obs = self.env.get_observations()
            curr_states = obs["full_state"]
            sim_actor = obs["actor"]
            motor_torque = obs["motor_torque"]
            imu_accel = obs["imu_accel"]
            cmds = obs["command"]
            prev_action = self.env.last_action.clone()
            sim_ctx = self.context_provider.get_context(self.env.num_envs, self.device)

            actor_td, actions, refresh_mask = self._collect_compute_actions(
                obs, add_exploration=add_exploration
            )

            capture_200 = bool(self.cfg.sim_rts.enabled)
            if capture_200:
                pre_q, pre_dq, pre_w, pre_a, pre_quat = self.env.get_pre_200hz_sensors()
                pre_replay_slot = int(self.replay_buffer._step)

            next_obs, rewards, terminated, truncated, extras = self.env.step(
                actions, capture_200hz=capture_200
            )
            dones = terminated | truncated

            # Store clean pre-step transition under the Fleet-ready Replay Data Contract
            self._model_ver_buf.fill_(self.iteration)
            fields: dict[str, torch.Tensor] = {
                "actor_obs": sim_actor,
                "motor_torque": motor_torque,
                "imu_accel": imu_accel,
                "action": actions,
                "prev_action": prev_action,
                "command": cmds,
                "state": curr_states,
                "state_provenance": self._sim_prov_buf,
                "timestamp": obs["timestamp"],
                "episode_id": obs["episode_id"],
                "robot_id": obs["robot_id"],
                "model_version": self._model_ver_buf,
                "terminated": terminated,
                "truncated": truncated,
                "context_refresh_anchor": refresh_mask,
                "sim_ctx": sim_ctx,
            }
            if "gait_phase" in self.replay_buffer._storage.keys():
                fields["gait_phase"] = obs["gait_phase"]
            self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

            if capture_200:
                self._record_200hz_step(
                    pre_q=pre_q,
                    pre_dq=pre_dq,
                    pre_w=pre_w,
                    pre_a=pre_a,
                    pre_quat=pre_quat,
                    sub_200=extras["sub_200hz"],
                    dones=dones,
                    ep_id=obs["episode_id"],
                    replay_slot=pre_replay_slot,
                )

            self._advance_histories(next_obs, dones)

            # Branchless GPU-side episode stats (zero CPU-GPU synchronization per step)
            self._ep_return.add_(rewards)
            self._ep_len.add_(1.0)
            done_f = dones.to(dtype=torch.float64)
            self._ep_ret_sum_gpu.add_((self._ep_return.to(dtype=torch.float64) * done_f).sum())
            self._ep_len_sum_gpu.add_((self._ep_len.to(dtype=torch.float64) * done_f).sum())
            self._ep_falls_gpu.add_((terminated & dones).long().sum())
            self._ep_dones_gpu.add_(dones.long().sum())
            zero_f = torch.zeros_like(self._ep_return)
            self._ep_return = torch.where(dones, zero_f, self._ep_return)
            self._ep_len = torch.where(dones, zero_f, self._ep_len)

            self.total_env_steps += self.env.num_envs

            # Update normalizers cleanly in-place (Dynamics + Encoder + Actor)
            raw_enc_frame = torch.cat([sim_actor, motor_torque, imu_accel], dim=-1) if self.history_encoder is not None else None
            self.wm_learner.update_normalization(curr_states, actions, enc_frame=raw_enc_frame)
            self.actor.train()
            self.actor.update_normalization(actor_td)

            # Real velocity tracking RMSE telemetry on post-step state (stays on GPU when sync_logs=False)
            post_rep = extras["post_step_rep_state"]
            v_b = post_rep[:, 4:7]
            w_b = post_rep[:, 7:10]
            stats_gpu: dict[str, torch.Tensor] = {
                "env_reward_rate": rewards.mean() / self.env.step_dt,
                "env_lin_rmse": torch.sqrt(((v_b[:, :2] - cmds[:, :2]) ** 2).mean()),
                "env_ang_rmse": torch.sqrt(((w_b[:, 2] - cmds[:, 2]) ** 2).mean()),
            }
            if sync_logs:
                return self._sync_scalar_dict(stats_gpu)
            return stats_gpu

    def update_step(
        self, train_policy: bool = True, *, sync_logs: bool = True
    ) -> dict[str, float] | dict[str, torch.Tensor]:
        """Run WM (+ TCN Encoder) update, optional AMP Discriminator update, and BPTT Policy update."""
        logs_gpu: dict[str, torch.Tensor] = {}
        use_enc = self.history_encoder is not None
        use_fast = self.fast_encoder is not None and self.latent_dynamics is not None
        use_pair = use_enc and float(self.cfg.wm.consistency_loss_weight) > 0.0
        smooth_k = (
            max(1, int(self.cfg.encoder.context_smoothing_num_anchors))
            if (use_enc and self.cfg.encoder.context_smoothing_enabled and self.cfg.encoder.context_smoothing_beta < 1.0)
            else 1
        )
        smooth_int = max(1, int(self.cfg.encoder.context_update_interval_steps))
        fast_len = self.fast_encoder.history_length if self.fast_encoder is not None else 16

        # 1. Joint World Model + Slow/Fast Context Encoder (+ Latent Dynamics in V3) supervised update
        sim_rts_frac = self._current_sim_rts_fraction()
        wm_batches = [
            self.replay_buffer.sample_wm_batch(
                rollout_steps=self.cfg.wm.horizon,
                batch_size=self.cfg.wm.batch_size,
                enc_history_len=self.cfg.encoder.history_length,
                include_enc_history=use_enc,
                include_temporal_pair=use_pair,
                pair_delta_min=self.cfg.wm.consistency_delta_min,
                pair_delta_max=self.cfg.wm.consistency_delta_max,
                cross_cmd_boost=self.cfg.wm.consistency_cross_cmd_boost,
                smoothing_num_anchors=smooth_k,
                smoothing_interval_steps=smooth_int,
                align_slow_anchor=self._align_slow_anchor,
                include_fast_sequence=use_fast,
                fast_history_len=fast_len,
                sim_rts_fraction=sim_rts_frac,
            )
            for _ in range(self.cfg.wm.num_batches)
        ]
        wm_logs = self.wm_learner.update(wm_batches)
        self.total_wm_updates += self.cfg.wm.num_batches
        logs_gpu.update(wm_logs)

        # 2. Optional AMP Discriminator update on REAL consecutive env transitions
        if self.amp_learner is not None:
            amp_seq = self.replay_buffer.sample_amp_pairs(max(self.cfg.amp.batch_size * 2, 1024))
            amp_logs = self._run_amp_update(amp_seq)
            self.total_amp_updates += self.cfg.amp.updates_per_iter
            logs_gpu.update(amp_logs)

        # 3. BPTT Actor-Critic update (Encoders, Dynamics, LatentDynamics, AMP strictly frozen)
        if train_policy:
            starts = [
                self.replay_buffer.sample_policy_start(
                    actor_history_len=self.cfg.history_length,
                    batch_size=self.cfg.policy.batch_size,
                    enc_history_len=self.cfg.encoder.history_length,
                    include_enc_history=use_enc,
                    anchor_prob=self.cfg.encoder.policy_anchor_sample_prob,
                    smoothing_num_anchors=smooth_k,
                    smoothing_interval_steps=smooth_int,
                    align_slow_anchor=self._align_slow_anchor,
                    include_fast_history=use_fast,
                    fast_history_len=fast_len,
                )
                for _ in range(self.cfg.policy.num_batches)
            ]
            pol_logs = self.policy_learner.update(starts)
            self.total_policy_updates += self.cfg.policy.num_batches
            logs_gpu.update(pol_logs)

        if sync_logs:
            return self._sync_scalar_dict(logs_gpu)
        return logs_gpu

    def save_checkpoint(self, tag: str = "latest", save_replay_override: bool | None = None) -> Path:
        do_save_replay = self.cfg.save_replay if save_replay_override is None else bool(save_replay_override)
        return save_full_checkpoint(
            self.ckpt_dir,
            dynamics=self.dynamics,
            context_provider=self.context_provider,
            actor=self.actor,
            critic=self.critic,
            wm_optimizers=self.wm_learner.optimizers,
            actor_optimizers=self.policy_learner.actor_optimizers,
            critic_optimizers=self.policy_learner.critic_optimizers,
            history_encoder=self.history_encoder,
            fast_encoder=self.fast_encoder,
            latent_dynamics=self.latent_dynamics,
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
            save_replay=do_save_replay,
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
            history_encoder=self.history_encoder,
            fast_encoder=self.fast_encoder,
            latent_dynamics=self.latent_dynamics,
            amp_module=self.amp_module,
            amp_optimizer=self.amp_learner.optimizer if self.amp_learner is not None else None,
            replay_buffer=self.replay_buffer,
            replay_path=replay_path,
            reinit_actor=self.cfg.reinit_actor_on_resume,
            device=self.device,
        )
        self.iteration = int(counters.get("iteration", 0))
        self.total_env_steps = int(counters.get("total_env_steps", 0))
        self.total_wm_updates = int(counters.get("total_wm_updates", 0))
        self.total_policy_updates = int(counters.get("total_policy_updates", 0))
        self.total_amp_updates = int(counters.get("total_amp_updates", 0))
        if self.cfg.finetune_reset_counters:
            self.iteration = 0
            self.policy_learner.set_actor_lr(float(self.cfg.policy.lr))
            self.wm_learner.set_lr(float(self.cfg.wm.lr) * float(self.cfg.wm.wm_lr_scale))
        obs = self.env.reset()
        self._seed_histories(obs)

    @staticmethod
    def _cosine_schedule(start_val: float, end_val: float, progress: float) -> float:
        p = min(max(float(progress), 0.0), 1.0)
        return float(end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * p)))

    def _apply_lr_schedules(self, it: int, start_iter: int) -> None:
        total_span = max(int(self.cfg.max_iterations) - int(start_iter) - 1, 1)
        prog = float(it - start_iter - 1) / float(total_span)
        if self.cfg.policy.actor_lr_end is not None:
            new_actor_lr = self._cosine_schedule(float(self.cfg.policy.lr), float(self.cfg.policy.actor_lr_end), prog)
            self.policy_learner.set_actor_lr(new_actor_lr)
        if self.cfg.wm.wm_lr_end_scale is not None:
            wm_s = float(self.cfg.wm.lr) * float(self.cfg.wm.wm_lr_scale)
            wm_e = float(self.cfg.wm.lr) * float(self.cfg.wm.wm_lr_end_scale)
            self.wm_learner.set_lr(self._cosine_schedule(wm_s, wm_e, prog))

    def run(self, eval_callback=None) -> dict[str, float]:
        """Execute full training loop with throughput telemetry and periodic evaluation."""
        obs = self.env.reset()
        self._seed_histories(obs)

        # Save resolved config (+ DR summary if active)
        cfg_dict = asdict(self.cfg)
        if self.env.dr is not None:
            cfg_dict["dr_summary"] = self.env.dr.summary_dict()
        if self.env.realstyle_dr is not None:
            cfg_dict["realstyle_dr_summary"] = self.env.realstyle_dr.summary_dict()
        (self.run_dir / "config.json").write_text(json.dumps(cfg_dict, indent=2))

        # Warmup collection so ReplayBuffer has >= wm.horizon + 1 valid contiguous trajectories
        min_warmup = max(self.cfg.warmup_collect_steps, self.cfg.wm.horizon + self.cfg.history_length + 1)
        if self.cfg.sim_rts.enabled:
            min_warmup = max(min_warmup, int(self.cfg.sim_rts.warmup_collect_steps))
        while self.replay_buffer.num_transitions < min_warmup:
            self.collect_step(add_exploration=True, sync_logs=False)

        if self.cfg.sim_rts.enabled:
            rts_init = self._refresh_sim_rts_chunk(is_warmup=True)
            print(
                f"[SIM_RTS warmup] method={self.cfg.sim_rts.rts_method} mix={self._current_sim_rts_fraction():.2f} "
                f"refresh={rts_init.get('SIM_RTS/refresh_s', 0.0):.2f}s "
                f"valid={rts_init.get('SIM_RTS/valid_frac', 0.0)*100:.1f}% "
                f"vb_rmse_vs_gt={rts_init.get('SIM_RTS/vb_rmse_vs_gt', 0.0):.4f} m/s",
                flush=True,
            )

        # Short WM (+ Encoder) warm-start before first BPTT policy update
        if self.iteration == 0 and self.cfg.wm_pretrain_iters > 0:
            for _ in range(self.cfg.wm_pretrain_iters):
                self.update_step(train_policy=False, sync_logs=False)
            # Refresh cached z_dyn immediately after Encoder warm-start
            if self.history_encoder is not None:
                self._ctx_need_refresh.fill_(True)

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
        last_logs_gpu: dict[str, torch.Tensor | float] = {}
        last_logs: dict[str, float] = {}
        start_iter = self.iteration

        for it in range(start_iter + 1, self.cfg.max_iterations + 1):
            self.iteration = it
            self._apply_lr_schedules(it, start_iter)
            step_stats = self.collect_step(add_exploration=True, sync_logs=False)
            win_steps += self.env.num_envs

            if self.cfg.sim_rts.enabled and self._rts_since_refresh >= int(self.cfg.sim_rts.chunk_steps):
                self._refresh_sim_rts_chunk(is_warmup=False)

            n_upd = should_train(it - start_iter)
            for _ in range(n_upd):
                if self.replay_buffer.num_transitions < self.cfg.wm.horizon + 1:
                    continue
                upd_logs = self.update_step(train_policy=True, sync_logs=False)
                win_wm += self.cfg.wm.num_batches
                win_pol += self.cfg.policy.num_batches
                last_logs_gpu.update(upd_logs)

            last_logs_gpu.update(step_stats)

            if it % self.cfg.log_interval == 0 or it == self.cfg.max_iterations:
                # Single batched GPU->CPU transfer for all scalar logs & episode accumulators
                last_logs = self._sync_scalar_dict(last_logs_gpu)
                ep_stats = torch.stack([
                    self._ep_ret_sum_gpu.float(),
                    self._ep_len_sum_gpu.float(),
                    self._ep_falls_gpu.float(),
                    self._ep_dones_gpu.float(),
                ]).cpu().tolist()
                ep_ret_sum, ep_len_sum, ep_falls_f, ep_dones_f = ep_stats
                self._ep_ret_sum_gpu.zero_()
                self._ep_len_sum_gpu.zero_()
                self._ep_falls_gpu.zero_()
                self._ep_dones_gpu.zero_()
                ep_dones_i = int(round(ep_dones_f))
                ep_falls_i = int(round(ep_falls_f))

                now = time.time()
                dt_win = max(now - t_win, 1e-6)
                mem_mib = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
                mean_ep_ret = ep_ret_sum / ep_dones_i if ep_dones_i > 0 else 0.0
                mean_ep_len = ep_len_sum / ep_dones_i if ep_dones_i > 0 else 0.0
                fall_rate = ep_falls_i / max(ep_dones_i, 1)

                rec = {
                    "iter": it,
                    "wall_s": round(now - t_start, 2),
                    "total_env_steps": self.total_env_steps,
                    "total_wm_updates": self.total_wm_updates,
                    "total_policy_updates": self.total_policy_updates,
                    "total_amp_updates": self.total_amp_updates,
                    "transitions_per_s": round(win_steps / dt_win, 1),
                    "wm_updates_per_s": round(win_wm / dt_win, 2),
                    "policy_updates_per_s": round(win_pol / dt_win, 2),
                    "peak_vram_mib": round(mem_mib, 1),
                    "expl_std": round(self._current_expl_std(), 4),
                    "actor_lr": round(self.policy_learner.current_actor_lr, 8),
                    "wm_lr": round(self.wm_learner.current_lr, 8),
                    "ep_return_mean": round(mean_ep_ret, 3),
                    "ep_len_mean": round(mean_ep_len, 1),
                    "ep_fall_rate": round(fall_rate, 3),
                    **{k: round(v, 5) for k, v in last_logs.items()},
                    **{k: round(v, 5) for k, v in self._rts_last_stats.items()},
                }
                with self.metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")

                amp_str = (
                    f" | AMP_r={rec.get('Policy/amp_reward_rate', 0.0):.2f} D={rec.get('AMP/loss', 0.0):.3f}"
                    if self.cfg.amp.enabled
                    else ""
                )
                rts_str = (
                    f" | RTS(frac={rec.get('WM/rts_frac', 0.0):.2f} L_gt={rec.get('WM_GT/loss', 0.0):.3f} "
                    f"L_rts={rec.get('WM_RTS/loss', 0.0):.3f} vb_err={rec.get('SIM_RTS/vb_rmse_vs_gt', 0.0):.3f})"
                    if self.cfg.sim_rts.enabled
                    else ""
                )
                mir_str = (
                    f" mir={rec.get('Policy/mirror_loss', 0.0):.4f}"
                    if self.cfg.policy.enable_mirror_loss
                    else ""
                )
                enc_str = ""
                if self.history_encoder is not None:
                    inv_part = (
                        f" L_inv={rec.get('Loss/consistency', 0.0):.4f}(dz={rec.get('Encoder/pair_z_l2_diff', 0.0):.2f})"
                        if self.cfg.wm.consistency_loss_weight > 0.0
                        else ""
                    )
                    fast_part = (
                        f" L_fast={rec.get('Loss/fast_pred', 0.0):.4f} zFStd={rec.get('FastEncoder/z_std_mean', 0.0):.3f}"
                        if self.fast_encoder is not None
                        else ""
                    )
                    enc_str = f" | zStd={rec.get('Encoder/z_std_mean', 0.0):.3f}{inv_part}{fast_part}"
                print(
                    f"[it {it:4d}/{self.cfg.max_iterations}] "
                    f"steps={self.total_env_steps/1e6:.2f}M ({rec['transitions_per_s']:.0f}/s) | "
                    f"WM={rec.get('Loss/state', 0.0):.3f} (qj={rec.get('WM_RMSE/joint_pos', 0.0):.3f}, "
                    f"v={rec.get('WM_RMSE/lin_vel', 0.0):.3f}, h={rec.get('WM_RMSE/height', 0.0):.3f}){rts_str} | "
                    f"Img_r={rec.get('Policy/task_reward_rate', 0.0):.2f} Env_r={rec.get('env_reward_rate', 0.0):.2f} "
                    f"Cri={rec.get('Policy/value_function', 0.0):.4f}{mir_str}{amp_str}{enc_str} | "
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
                self.save_checkpoint(f"it{it:05d}", save_replay_override=False)

            if eval_callback is not None and (it % self.cfg.eval_interval == 0 or it == self.cfg.max_iterations):
                eval_callback(self, it)

        return last_logs
