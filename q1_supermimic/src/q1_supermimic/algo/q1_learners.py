"""Q1 World Model Learner (with optional TCN History Context Encoder) and BPTT Actor-Critic Learner.

Reuses SuperMimic's core ``Dynamics``, ``GenCoordRepresentation``, ``CapturedUpdate``,
``build_optimizers`` (Muon + capturable Adam), and ``gae_returns`` without modifying
the upstream ``supermimic`` repository.

Gradient isolation contract (P3):
  - ``Q1WorldModelLearner`` jointly updates ``Dynamics`` + ``HistoryContextEncoder`` using
    ONLY the multi-step physical state prediction loss (including explicit base linear &
    angular velocity supervision).
  - ``Q1ActorCriticLearner`` strictly freezes ``HistoryContextEncoder``, ``Dynamics``,
    ``GenCoordRepresentation``, and ``AMPModule.discriminator`` during imagination + BPTT;
    fresh detached ``z_dyn`` is recomputed from raw Replay history using the current Encoder.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn as nn
from supermimic.learners.learner_utils import (
    CapturedUpdate,
    _capture_stream_and_pool,
    _identity,
    _optimize_step,
    build_optimizers,
    graph_state,
)
from supermimic.learners.policy_learner import gae_returns
from supermimic.learners.wm_learner import WorldModelLearnerCfg
from supermimic.models import Dynamics
from supermimic.representations import GenCoordRepresentation
from supermimic.utils.gencoord_helpers import decompose_rep_state
from tensordict import TensorDict

from q1_supermimic.algo.history_encoder import (
    FastContextEncoder,
    HistoryContextEncoder,
    Q1_ENCODER_PROPRIO_DIM,
    Q1_ENCODER_TORQUE_DIM,
    compute_anchor_smoothing_weights,
)
from q1_supermimic.algo.q1_models import FastLatentDynamics
from q1_supermimic.algo.symmetry import (
    mirror_q1_actor_td,
    mirror_q1_dof,
    mirror_q1_enc_frame,
    mirror_q1_rep_state,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


def _build_q1_optimizers(
    modules: list[nn.Module],
    lr: float,
    betas: tuple[float, float] = (0.9, 0.999),
    device: str = "cuda:0",
) -> list[torch.optim.Optimizer]:
    """Use upstream SuperMimic Muon+fused-capturable Adam on CUDA; clean CPU fallback for smoke tests."""
    if str(device).startswith("cuda"):
        return build_optimizers(modules, lr, betas=betas, device=device)
    params = [p for m in modules for p in m.parameters()]
    return [torch.optim.Adam(params, lr=lr, betas=betas)]


def _set_optimizers_lr(optimizers: list[torch.optim.Optimizer], lr: float) -> bool:
    """Update optimizer LRs cleanly (in-place fill for GPU-tensor Adam LR; float assignment for Muon).

    Returns ``True`` if any optimizer stores ``lr`` as a Python float (e.g. Muon), which requires
    periodic CUDA-graph invalidation for the new LR to take effect inside captured replay.
    """
    has_float_lr = False
    lr_f = float(lr)
    for opt in optimizers:
        for pg in opt.param_groups:
            cur = pg["lr"]
            if torch.is_tensor(cur):
                cur.fill_(lr_f)
            else:
                pg["lr"] = lr_f
                has_float_lr = True
    return has_float_lr


def _module_grad_norm(module: nn.Module, device: torch.device | str) -> torch.Tensor:
    """CUDA-graph-safe L2 gradient norm for a module using fused foreach_norm (zero host syncs)."""
    grads = [p.grad.detach() for p in module.parameters() if p.grad is not None]
    if not grads:
        return torch.zeros((), device=device)
    per_param_norms = torch._foreach_norm(grads, ord=2)
    return torch.linalg.vector_norm(torch.stack([n.float() for n in per_param_norms]))


class _AsyncCapturedUpdate:
    """CUDA-graph capture/replay wrapper matching upstream CapturedUpdate without per-replay host sync.

    GPU stream ordering on ``torch.cuda.current_stream()`` guarantees that input buffer
    updates, graph replay, and downstream consumers execute strictly in order without
    blocking the CPU via ``torch.cuda.current_stream().synchronize()``.
    """

    def __init__(
        self,
        fn,
        state,
        warmup: int = 3,
    ) -> None:
        self._fn = fn
        self._state = state
        self._warmup = warmup
        self._inputs: TensorDict | None = None
        self._graph: torch.cuda.CUDAGraph | None = None
        self._identity: list[int] = []
        self._outputs: dict[str, torch.Tensor] = {}

    def reset_graph(self) -> None:
        """Invalidate captured CUDA graph so updated float optimizer LRs (Muon) take effect."""
        self._graph = None
        self._outputs = {}
        self._identity = []
        self._warmup = 1

    def __call__(self, inputs: TensorDict) -> dict[str, torch.Tensor]:
        state = self._state()
        if not state[0].is_cuda:
            return self._fn(inputs)
        with torch.cuda.device(state[0].device):
            stream, pool = _capture_stream_and_pool(state[0].device)
            if self._inputs is None:
                self._inputs = inputs.clone()
            else:
                self._inputs.update_(inputs)
            if self._warmup > 0:
                self._warmup -= 1
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    outputs = self._fn(self._inputs)
                torch.cuda.current_stream().wait_stream(stream)
                return outputs
            if self._graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    self._outputs = self._fn(self._inputs)
                self._graph, self._identity = graph, _identity(self._state())
            elif _identity(state) != self._identity:
                raise RuntimeError("a captured tensor moved")
            self._graph.replay()
            return self._outputs


def add_encoder_sensor_noise(
    enc_hist: torch.Tensor,
    representation: GenCoordRepresentation,
    torque_noise_std: float,
    imu_acc_noise_std: float,
) -> torch.Tensor:
    """Apply shared deployable sensor noise to ``(..., 97)`` encoder frames/windows."""
    p_dim = Q1_ENCODER_PROPRIO_DIM
    t_end = p_dim + Q1_ENCODER_TORQUE_DIM
    proprio = representation.add_proprio_noise(enc_hist[..., :p_dim])
    torque = enc_hist[..., p_dim:t_end]
    if torque_noise_std > 0.0:
        torque = torque + (torque_noise_std * torch.randn_like(torque)).detach()
    imu_acc = enc_hist[..., t_end:]
    if imu_acc_noise_std > 0.0:
        imu_acc = imu_acc + (imu_acc_noise_std * torch.randn_like(imu_acc)).detach()
    return torch.cat([proprio, torque, imu_acc], dim=-1)


@dataclass
class Q1WorldModelLearnerCfg(WorldModelLearnerCfg):
    """Extends SuperMimic's WorldModelLearnerCfg with base velocity supervision, V2a consistency, & V3 fast latent prediction."""

    # Explicit Bryson-scaled base linear & angular velocity supervision (P3.3):
    supervise_base_vel: bool = True
    nominal_error_lin_vel: float = 0.25
    nominal_error_ang_vel: float = 0.50

    # Fleet V2a / V3 Slow Temporal Dynamics Consistency:
    # Applied strictly to Slow Encoder (NEVER to Fast Encoder!).
    consistency_loss_weight: float = 0.0
    consistency_delta_min: int = 64
    consistency_delta_max: int = 128
    consistency_cross_cmd_boost: float = 2.0

    # Fleet V3 Fast Latent Recursive Prediction Loss weight (lambda_fast):
    # L_total = L_physical + 0.01 * L_slow_inv + fast_pred_loss_weight * L_fast_prediction
    # Targets are stop-gradient fast encoder outputs on future real causal windows.
    # Calibrated to 0.005 with LayerNorm fast latent so L_fast_pred stays ~1-5% of L_physical
    # (strong direct supervision on LatentDynamics without collapsing FastEncoder).
    fast_pred_loss_weight: float = 0.005

    # Optional WM LR scaling & cosine annealing (defaults preserve exact legacy constant wm.lr)
    wm_lr_scale: float = 1.0
    wm_lr_end_scale: float | None = None


@dataclass
class Q1PolicyLearnerCfg:
    lr: float = 2e-4
    actor_lr_end: float | None = None
    critic_lr: float = 3e-4
    num_batches: int = 1
    batch_size: int = 2048
    horizon: int = 24
    gamma: float = 0.99
    lam: float = 0.95
    survival_masking: bool = True
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    grad_clip_value: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    use_cuda_graph: bool = True
    # Independent Actor Mirror Symmetry Loss switch (updates Actor ONLY; WM/Encoders/Critic strictly frozen)
    enable_mirror_loss: bool = False
    mirror_loss_weight: float = 0.5
    mirror_rollout_steps: tuple[int, ...] = (0,)


class Q1WorldModelLearner:
    """Supervised multi-step GenCoord WM learner (+ Slow Encoder + optional V3 Fast Encoder & Latent Dynamics)."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        history_encoder: HistoryContextEncoder | None = None,
        fast_encoder: FastContextEncoder | None = None,
        latent_dynamics: FastLatentDynamics | None = None,
        device: str = "cuda:0",
        use_cuda_graph: bool = True,
        use_torch_compile: bool = True,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.history_encoder = history_encoder
        self.fast_encoder = fast_encoder
        self.latent_dynamics = latent_dynamics
        self.cfg = cfg
        self.device = device
        self.use_cuda_graph = use_cuda_graph
        self.use_torch_compile = bool(use_torch_compile) and str(device).startswith("cuda")

        if (fast_encoder is None) != (latent_dynamics is None):
            raise ValueError("fast_encoder and latent_dynamics must both be provided or both be None")
        if fast_encoder is not None and history_encoder is None:
            raise ValueError("Fleet V3 Slow-Fast mode requires history_encoder (Slow Encoder) to be enabled")

        self._supervise_base_vel = bool(getattr(cfg, "supervise_base_vel", False))
        self._named_modules: dict[str, nn.Module] = {"dynamics": dynamics}
        if history_encoder is not None:
            self._named_modules["slow_encoder"] = history_encoder
        if fast_encoder is not None:
            self._named_modules["fast_encoder"] = fast_encoder
        if latent_dynamics is not None:
            self._named_modules["latent_dynamics"] = latent_dynamics
        self._modules: list[nn.Module] = list(self._named_modules.values())
        self._all_params = [p for m in self._modules for p in m.parameters()]
        init_wm_lr = float(cfg.lr) * float(getattr(cfg, "wm_lr_scale", 1.0))
        self.optimizers = _build_q1_optimizers(self._modules, init_wm_lr, device=device)
        self._current_lr: float = init_wm_lr
        self._captured_muon_lr: float = init_wm_lr

        self.loss_group_weights: dict[str, float] = {
            name: 1.0 / getattr(cfg, attr) ** 2
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }
        if self._supervise_base_vel:
            self.loss_group_weights["lin_vel"] = 1.0 / (float(getattr(cfg, "nominal_error_lin_vel", 0.25)) ** 2)
            self.loss_group_weights["ang_vel"] = 1.0 / (float(getattr(cfg, "nominal_error_ang_vel", 0.50)) ** 2)

        # Private torch.compile wrappers (mode="default" for CUDA-graph safety; raw nn.Modules
        # stay unwrapped so state_dict(), parameters(), checkpointing, and ONNX export are unchanged).
        if self.use_torch_compile:
            self._slow_enc_fn = (
                torch.compile(self.history_encoder, mode="default")
                if self.history_encoder is not None
                else None
            )
            self._fast_enc_train_fn = (
                torch.compile(self.fast_encoder, mode="default")
                if self.fast_encoder is not None
                else None
            )
            self._fast_enc_tgt_fn = (
                torch.compile(self.fast_encoder, mode="default")
                if self.fast_encoder is not None
                else None
            )
            self._rollout_v2_fn = torch.compile(self._rollout_impl, mode="default")
            self._rollout_sf_fn = torch.compile(self._rollout_slow_fast_impl, mode="default")
        else:
            self._slow_enc_fn = self.history_encoder
            self._fast_enc_train_fn = self.fast_encoder
            self._fast_enc_tgt_fn = self.fast_encoder
            self._rollout_v2_fn = self._rollout_impl
            self._rollout_sf_fn = self._rollout_slow_fast_impl

        # Async single-batch CUDA graph: replays K=6 sequential micro-batches directly on the
        # current CUDA stream without intermediate host synchronize() calls and without
        # allocating a ~1 GB stacked 6-batch copy. GPU stream ordering guarantees strict
        # sequential execution (each micro-batch sees weights updated by the previous one).
        self._captured_update = _AsyncCapturedUpdate(self._train_batch, self._graph_state)

    @property
    def slow_fast_enabled(self) -> bool:
        return self.fast_encoder is not None and self.latent_dynamics is not None

    @property
    def graph_captured(self) -> bool:
        return self._captured_update._graph is not None

    @property
    def current_lr(self) -> float:
        return self._current_lr

    def set_lr(self, new_lr: float, *, recapture_rel_tol: float = 0.04) -> None:
        """Update WM optimizer LR cleanly (CUDA-graph-safe for both Adam tensor LR and Muon float LR)."""
        lr_f = float(new_lr)
        has_float_lr = _set_optimizers_lr(self.optimizers, lr_f)
        self._current_lr = lr_f
        if has_float_lr and self._captured_update._graph is not None:
            rel = abs(lr_f - self._captured_muon_lr) / max(self._captured_muon_lr, 1e-12)
            if rel >= recapture_rel_tol:
                self._captured_update.reset_graph()
                self._captured_muon_lr = lr_f
        elif not self.graph_captured:
            self._captured_muon_lr = lr_f

    def _graph_state(self) -> list[torch.Tensor]:
        mods: list[nn.Module] = [self.dynamics, self.representation]
        if self.history_encoder is not None:
            mods.append(self.history_encoder)
        if self.fast_encoder is not None:
            mods.append(self.fast_encoder)
        if self.latent_dynamics is not None:
            mods.append(self.latent_dynamics)
        return graph_state(mods, self.optimizers)

    def update_normalization(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        enc_frame: torch.Tensor | None = None,
    ) -> None:
        rep_states = self.representation.represent(states)
        rep_flat = rep_states.reshape(-1, rep_states.shape[-1])
        act_flat = actions.reshape(-1, actions.shape[-1])
        normalizers = list(self.dynamics.normalizers())
        if self.latent_dynamics is not None:
            normalizers.extend(self.latent_dynamics.normalizers())
        for n in normalizers:
            n.train()
        self.dynamics.state_normalizer.update(rep_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(act_flat))
        if self.latent_dynamics is not None:
            self.latent_dynamics.state_normalizer.update(rep_flat)
            self.latent_dynamics.action_normalizer.update(self.latent_dynamics.proc(act_flat))
        for n in normalizers:
            n.eval()
        if self.history_encoder is not None and enc_frame is not None:
            self.history_encoder.update_normalization(enc_frame)
        if self.fast_encoder is not None and enc_frame is not None:
            self.fast_encoder.update_normalization(enc_frame)

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        for mod in self._modules:
            mod.train()
        for p in self._all_params:
            p.requires_grad_(True)

        use_graph = self.use_cuda_graph and self._all_params[0].is_cuda
        use_consistency = (
            self.history_encoder is not None
            and float(getattr(self.cfg, "consistency_loss_weight", 0.0)) > 0.0
        )
        use_smoothing = (
            self.history_encoder is not None
            and bool(self.history_encoder.cfg.context_smoothing_enabled)
            and float(self.history_encoder.cfg.context_smoothing_beta) < 1.0
            and int(self.history_encoder.cfg.context_smoothing_num_anchors) > 1
        )
        totals: dict[str, torch.Tensor] = {}
        n = 0
        for td in data:
            n += 1
            if self.history_encoder is not None:
                keys = ["state", "action", "enc_history", "enc_valid_mask"]
                if use_consistency and "pair_enc_history" in td.keys():
                    keys.extend(["pair_enc_history", "pair_enc_valid_mask", "pair_valid"])
                if use_smoothing and "enc_anchor_histories" in td.keys():
                    keys.extend(["enc_anchor_histories", "enc_anchor_valid_masks", "enc_anchor_present"])
                if self.slow_fast_enabled and "fast_seq_history" in td.keys():
                    keys.extend(["fast_seq_history", "fast_seq_valid_mask"])
                if "is_rts" in td.keys():
                    keys.append("is_rts")
                batch_td = td.select(*keys)
            else:
                keys = ["state", "action", "sim_ctx"]
                if "is_rts" in td.keys():
                    keys.append("is_rts")
                batch_td = td.select(*keys)
            out = self._captured_update(batch_td) if use_graph else self._train_batch(batch_td)
            for k, v in out.items():
                totals[k] = totals[k] + v if k in totals else v.clone()

        if n == 0:
            return {}
        return {k: v / n for k, v in totals.items()}

    def _encode_effective_context(self, td: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ctx_effective, z_raw_current)`` for WM rollout & optional V2a/V3 consistency."""
        assert self.history_encoder is not None
        cfg_e = self.history_encoder.cfg
        use_smoothing = (
            bool(cfg_e.context_smoothing_enabled)
            and float(cfg_e.context_smoothing_beta) < 1.0
            and int(cfg_e.context_smoothing_num_anchors) > 1
            and "enc_anchor_histories" in td.keys()
        )
        if use_smoothing:
            a_hist = td["enc_anchor_histories"]        # (B, K, L, 97)
            a_mask = td["enc_anchor_valid_masks"]      # (B, K, L)
            a_pres = td["enc_anchor_present"]          # (B, K)
            B, K, L, D_in = a_hist.shape
            noisy_a = add_encoder_sensor_noise(
                a_hist.reshape(B * K, L, D_in),
                self.representation,
                cfg_e.torque_noise_std,
                cfg_e.imu_acc_noise_std,
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=noisy_a.is_cuda):
                assert self._slow_enc_fn is not None
                z_all = self._slow_enc_fn(noisy_a, a_mask.reshape(B * K, L)).float().view(B, K, -1)
            w = compute_anchor_smoothing_weights(a_pres, cfg_e.context_smoothing_beta)  # (B, K)
            ctx_eff = (w.unsqueeze(-1) * z_all).sum(dim=1)
            z_raw = z_all[:, 0]
            return ctx_eff, z_raw

        enc_hist = add_encoder_sensor_noise(
            td["enc_history"],
            self.representation,
            cfg_e.torque_noise_std,
            cfg_e.imu_acc_noise_std,
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=enc_hist.is_cuda):
            assert self._slow_enc_fn is not None
            ctx = self._slow_enc_fn(enc_hist, td["enc_valid_mask"]).float()
        return ctx, ctx

    def _train_batch(self, td: TensorDict) -> dict[str, torch.Tensor]:
        full_states = td["state"]
        actions = td["action"]
        all_rep = self.representation.represent(full_states)
        all_aux = self.representation.extract_aux_state(full_states)

        z_raw: torch.Tensor | None = None
        if self.history_encoder is not None:
            ctx_slow, z_raw = self._encode_effective_context(td)
        else:
            raw_ctx = td["sim_ctx"]
            ctx_slow = raw_ctx[:, 0] if raw_ctx.ndim == 3 else raw_ctx

        n_roll = min(actions.shape[1], full_states.shape[1] - 1)
        loss_fast_pred = all_rep.new_zeros(())
        loss_fast_step1 = all_rep.new_zeros(())
        loss_fast_stepH = all_rep.new_zeros(())
        z_fast_0: torch.Tensor | None = None
        z_fast_step_diff = all_rep.new_zeros(())
        lam_fast = float(getattr(self.cfg, "fast_pred_loss_weight", 0.01))

        if self.slow_fast_enabled:
            assert self.fast_encoder is not None and self.latent_dynamics is not None
            cfg_f = self.fast_encoder.cfg
            L_f = self.fast_encoder.history_length
            # Add deployable sensor noise ONCE to the contiguous [B, L_f + H, 97] sensor sequence
            # so overlapping causal windows share identical per-timestep noisy measurements.
            noisy_fast_seq = add_encoder_sensor_noise(
                td["fast_seq_history"],
                self.representation,
                cfg_f.torque_noise_std,
                cfg_f.imu_acc_noise_std,
            )
            fast_seq_mask = td["fast_seq_valid_mask"]
            # Exact causal unfolding: index m in [0..n_roll] is H^{fast}_{t_0 + m} of shape (B, L_f, 97)
            fast_windows = noisy_fast_seq.unfold(1, L_f, 1).transpose(-1, -2).contiguous()  # (B, H+1, L_f, 97)
            fast_masks = fast_seq_mask.unfold(1, L_f, 1).contiguous()                        # (B, H+1, L_f)

            # Initial fast context at t_0 (WITH gradients -> trained by L_physical and rollout consistency!)
            assert self._fast_enc_train_fn is not None and self._fast_enc_tgt_fn is not None
            with torch.autocast("cuda", torch.bfloat16, enabled=fast_windows.is_cuda):
                z_fast_0 = self._fast_enc_train_fn(fast_windows[:, 0], fast_masks[:, 0]).float()

            # Future causal fast context targets at t_0+1 .. t_0+H (STRICT stop-gradient!)
            B_f = fast_windows.shape[0]
            D_f = fast_windows.shape[3]
            tgt_h = fast_windows[:, 1 : 1 + n_roll].reshape(B_f * n_roll, L_f, D_f)
            tgt_m = fast_masks[:, 1 : 1 + n_roll].reshape(B_f * n_roll, L_f)
            with torch.no_grad():
                with torch.autocast("cuda", torch.bfloat16, enabled=tgt_h.is_cuda):
                    z_fast_targets = (
                        self._fast_enc_tgt_fn(tgt_h, tgt_m).float().view(B_f, n_roll, -1).detach()
                    )

            # Joint recursive rollout of physical state and predicted fast latent (NO teacher forcing!)
            pred_rep, pred_aux, pred_z_fast = self._rollout_slow_fast(
                all_rep[:, 0], actions[:, :n_roll], all_aux[:, 0], ctx_slow, z_fast_0
            )
            fast_sq_err = (pred_z_fast - z_fast_targets) ** 2
            loss_fast_pred = fast_sq_err.mean()
            loss_fast_step1 = fast_sq_err[:, 0].mean().detach()
            loss_fast_stepH = fast_sq_err[:, -1].mean().detach()
            z_fast_step_diff = (z_fast_targets[:, 0] - z_fast_0.detach()).norm(dim=-1).mean()
        else:
            pred_rep, pred_aux = self._rollout(all_rep[:, 0], actions[:, :n_roll], all_aux[:, 0], ctx_slow)

        loss_state, group_mse, per_sample_loss = self._compute_losses(
            pred_rep, pred_aux, all_rep[:, 1 : 1 + n_roll], all_aux[:, 1 : 1 + n_roll]
        )

        lam_inv = float(getattr(self.cfg, "consistency_loss_weight", 0.0))
        loss_inv = loss_state.new_zeros(())
        pair_valid_frac = loss_state.new_zeros(())
        pair_z_l2 = loss_state.new_zeros(())
        total_loss = loss_state

        if self.history_encoder is not None and lam_inv > 0.0 and "pair_enc_history" in td.keys():
            assert z_raw is not None
            if "enc_anchor_histories" in td.keys():
                enc_h_t = add_encoder_sensor_noise(
                    td["enc_history"],
                    self.representation,
                    self.history_encoder.cfg.torque_noise_std,
                    self.history_encoder.cfg.imu_acc_noise_std,
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=enc_h_t.is_cuda):
                    assert self._slow_enc_fn is not None
                    z_t = self._slow_enc_fn(enc_h_t, td["enc_valid_mask"]).float()
            else:
                z_t = z_raw
            pair_hist = add_encoder_sensor_noise(
                td["pair_enc_history"],
                self.representation,
                self.history_encoder.cfg.torque_noise_std,
                self.history_encoder.cfg.imu_acc_noise_std,
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=pair_hist.is_cuda):
                assert self._slow_enc_fn is not None
                z_prev = self._slow_enc_fn(pair_hist, td["pair_enc_valid_mask"]).float()
            p_mask = td["pair_valid"].float()
            denom = p_mask.sum().clamp(min=1.0)
            # Strictly Slow Encoder temporal consistency loss (zero gradient into Fast Encoder or Dynamics!)
            diff = z_t - z_prev
            per_pair_mse = diff.pow(2).mean(dim=-1)
            loss_inv = (per_pair_mse * p_mask).sum() / denom
            pair_valid_frac = p_mask.mean()
            pair_z_l2 = (diff.detach().norm(dim=-1) * p_mask).sum() / denom
            total_loss = total_loss + lam_inv * loss_inv

        if self.slow_fast_enabled:
            total_loss = total_loss + lam_fast * loss_fast_pred

        # Backward + per-module pre-clip gradient norms + clip + step (100% CUDA-graph-safe)
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        mod_gnorms = {
            name: _module_grad_norm(mod, total_loss.device)
            for name, mod in self._named_modules.items()
        }
        grad_norm = torch.nn.utils.clip_grad_norm_(self._all_params, max_norm=1.0)
        for optimizer in self.optimizers:
            optimizer.step()

        ch_err = self._channel_rmse(pred_rep.detach(), all_rep[:, 1 : 1 + n_roll].detach())
        out: dict[str, torch.Tensor] = {
            "Loss/state": loss_state.detach(),
            "Loss/total": total_loss.detach(),
        }
        if "is_rts" in td.keys():
            # Strictly detached diagnostic telemetry (never fed to any network or loss weight)
            rts_m = td["is_rts"].float()
            gt_m = 1.0 - rts_m
            n_rts = rts_m.sum().clamp(min=1.0)
            n_gt = gt_m.sum().clamp(min=1.0)
            out["WM/rts_frac"] = rts_m.mean().detach()
            out["WM_GT/loss"] = ((per_sample_loss.detach() * gt_m).sum() / n_gt).detach()
            out["WM_RTS/loss"] = ((per_sample_loss.detach() * rts_m).sum() / n_rts).detach()
            _, _, pv_d, _, _, _ = decompose_rep_state(pred_rep.detach())
            _, _, gv_d, _, _, _ = decompose_rep_state(all_rep[:, 1 : 1 + n_roll].detach())
            v_sq_b = ((pv_d - gv_d) ** 2).mean(dim=(1, 2))
            out["WM_GT/lin_vel_rmse"] = torch.sqrt(((v_sq_b * gt_m).sum() / n_gt) + 1e-12).detach()
            out["WM_RTS/lin_vel_rmse"] = torch.sqrt(((v_sq_b * rts_m).sum() / n_rts) + 1e-12).detach()
        if self.history_encoder is not None and lam_inv > 0.0:
            out["Loss/consistency"] = loss_inv.detach()
            out["Loss/consistency_weighted"] = (lam_inv * loss_inv).detach()
            out["Encoder/pair_valid_frac"] = pair_valid_frac.detach()
            out["Encoder/pair_z_l2_diff"] = pair_z_l2.detach()
        if self.slow_fast_enabled and z_fast_0 is not None:
            out["Loss/fast_pred"] = loss_fast_pred.detach()
            out["Loss/fast_pred_weighted"] = (lam_fast * loss_fast_pred).detach()
            out["Loss/fast_pred_step1"] = loss_fast_step1
            out["Loss/fast_pred_stepH"] = loss_fast_stepH
            out["FastEncoder/z_std_mean"] = z_fast_0.detach().std(dim=0).mean()
            out["FastEncoder/z_norm_mean"] = z_fast_0.detach().norm(dim=-1).mean()
            out["FastEncoder/z_step_diff_l2"] = z_fast_step_diff.detach()
        for name, val in zip(self.loss_group_weights.keys(), group_mse.detach(), strict=True):
            out[f"Loss/{name}"] = val
        ch_names = ["height", "ori_g", "lin_vel", "ang_vel", "joint_pos", "joint_vel"]
        for cname, val in zip(ch_names, ch_err, strict=True):
            out[f"WM_RMSE/{cname}"] = val
        out["WM/grad_norm"] = grad_norm.detach()
        for mname, gn in mod_gnorms.items():
            out[f"WM/grad_norm_{mname}"] = gn.detach()
        if self.history_encoder is not None:
            out["Encoder/z_std_mean"] = ctx_slow.detach().std(dim=0).mean()
            out["Encoder/z_norm_mean"] = ctx_slow.detach().norm(dim=-1).mean()
        return out

    def _rollout(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive open-loop rollout with fixed ``sim_ctx`` over ``actions`` (V1/V2)."""
        return self._rollout_v2_fn(init_rep, actions, init_aux, sim_ctx)

    def _rollout_impl(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rep, aux = init_rep, init_aux
        preds_rep, preds_aux = [], []
        n_steps = actions.shape[1]
        for k in range(n_steps):
            aux, rep = self.dynamics(rep, actions[:, k], aux, sim_ctx)
            preds_rep.append(rep)
            preds_aux.append(aux)
        return torch.stack(preds_rep, dim=1), torch.stack(preds_aux, dim=1)

    def _rollout_slow_fast(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        z_slow: torch.Tensor,
        init_z_fast: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint recursive open-loop rollout of physical state & predicted fast latent (Fleet V3)."""
        return self._rollout_sf_fn(init_rep, actions, init_aux, z_slow, init_z_fast)

    def _rollout_slow_fast_impl(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        z_slow: torch.Tensor,
        init_z_fast: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint recursive open-loop rollout of physical state & predicted fast latent (Fleet V3).

        At every step ``k = 0..H-1``:
          - ``ctx_k = concat(z_slow, z_fast_k)`` (24D; ``z_slow`` fixed, ``z_fast_k`` predicted)
          - ``aux_{k+1}, rep_{k+1} = dynamics(rep_k, a_k, aux_k, ctx_k)``
          - ``z_fast_{k+1} = latent_dynamics(rep_k, a_k, z_slow, z_fast_k)``
        Both transitions consume the exact same timestep ``(rep_k, a_k, z_slow, z_fast_k)``,
        with ZERO teacher forcing of future true fast latents.
        """
        assert self.latent_dynamics is not None
        rep, aux, z_fast = init_rep, init_aux, init_z_fast
        preds_rep, preds_aux, preds_z_fast = [], [], []
        n_steps = actions.shape[1]
        for k in range(n_steps):
            a_k = actions[:, k]
            ctx_k = torch.cat([z_slow, z_fast], dim=-1)
            next_aux, next_rep = self.dynamics(rep, a_k, aux, ctx_k)
            next_z_fast = self.latent_dynamics(rep, a_k, z_slow, z_fast)
            rep, aux, z_fast = next_rep, next_aux, next_z_fast
            preds_rep.append(rep)
            preds_aux.append(aux)
            preds_z_fast.append(z_fast)
        return (
            torch.stack(preds_rep, dim=1),
            torch.stack(preds_aux, dim=1),
            torch.stack(preds_z_fast, dim=1),
        )

    def _compute_losses(
        self,
        pred_rep: torch.Tensor,
        pred_aux: torch.Tensor,
        gt_rep: torch.Tensor,
        gt_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lb = self.representation.loss_blocks
        p_blocks = dict(lb(pred_rep, pred_aux))
        g_blocks = dict(lb(gt_rep, gt_aux))
        if self._supervise_base_vel:
            _, _, pv, pw, _, _ = decompose_rep_state(pred_rep)
            _, _, gv, gw, _, _ = decompose_rep_state(gt_rep)
            p_blocks["lin_vel"] = pv
            g_blocks["lin_vel"] = gv
            p_blocks["ang_vel"] = pw
            g_blocks["ang_vel"] = gw

        sq_errs = {k: (p_blocks[k] - g_blocks[k]) ** 2 for k in self.loss_group_weights}
        group_mse = torch.stack([sq.mean() for sq in sq_errs.values()])
        widths = torch.stack([group_mse.new_full((), sq.shape[-1]) for sq in sq_errs.values()])
        weights = torch.stack([group_mse.new_full((), self.loss_group_weights[k]) for k in sq_errs])
        loss_state = (group_mse * weights * widths).sum() / widths.sum()
        # Per-sample weighted state loss (B,) for detached GT/RTS telemetry
        per_b_num = sum(
            sq.mean(dim=tuple(range(1, sq.ndim))) * (self.loss_group_weights[k] * sq.shape[-1])
            for k, sq in sq_errs.items()
        )
        per_sample_loss = per_b_num / widths.sum()
        return loss_state, group_mse, per_sample_loss

    @staticmethod
    def _channel_rmse(pred_rep: torch.Tensor, gt_rep: torch.Tensor) -> torch.Tensor:
        """Per-channel RMSE across rollout horizon: [height, ori_g, lin_vel, ang_vel, qj, vj]."""
        pz, pg, pv, pw, pq, pvj = decompose_rep_state(pred_rep)
        gz, gg, gv, gw, gq, gvj = decompose_rep_state(gt_rep)
        return torch.stack([
            torch.sqrt(((pz - gz) ** 2).mean() + 1e-12),
            torch.sqrt(((pg - gg) ** 2).mean() + 1e-12),
            torch.sqrt(((pv - gv) ** 2).mean() + 1e-12),
            torch.sqrt(((pw - gw) ** 2).mean() + 1e-12),
            torch.sqrt(((pq - gq) ** 2).mean() + 1e-12),
            torch.sqrt(((pvj - gvj) ** 2).mean() + 1e-12),
        ])


class Q1ActorCriticLearner:
    """BPTT Actor-Critic learner in TaskWorldModelEnv with frozen Encoders/Dynamics/LatentDynamics/AMP."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        wm_env: TaskWorldModelEnv,
        cfg: Q1PolicyLearnerCfg,
        history_encoder: HistoryContextEncoder | None = None,
        fast_encoder: FastContextEncoder | None = None,
        device: str = "cuda:0",
        use_torch_compile: bool = True,
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.wm_env = wm_env
        self.history_encoder = history_encoder
        self.fast_encoder = fast_encoder
        self.cfg = cfg
        self.device = device
        self.use_torch_compile = bool(use_torch_compile) and str(device).startswith("cuda")
        if self.use_torch_compile:
            self._slow_enc_eval_fn = (
                torch.compile(self.history_encoder, mode="default")
                if self.history_encoder is not None
                else None
            )
            self._fast_enc_eval_fn = (
                torch.compile(self.fast_encoder, mode="default")
                if self.fast_encoder is not None
                else None
            )
        else:
            self._slow_enc_eval_fn = self.history_encoder
            self._fast_enc_eval_fn = self.fast_encoder

        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.critic.parameters())
        self.actor_optimizers = _build_q1_optimizers(
            [self.actor], cfg.lr, betas=(0.9, cfg.beta2), device=device
        )
        self.critic_optimizers = _build_q1_optimizers(
            [self.critic], cfg.critic_lr, device=device
        )
        self._current_actor_lr: float = float(cfg.lr)
        self._captured_muon_lr: float = float(cfg.lr)
        raw_steps = getattr(cfg, "mirror_rollout_steps", (0,))
        self._mirror_steps: tuple[int, ...] = tuple(
            sorted({int(s) for s in raw_steps if 0 <= int(s) < int(cfg.horizon)})
        )
        self._max_mirror_step: int = max(self._mirror_steps) if self._mirror_steps else 0
        self._v_max = self.wm_env.max_step_reward / (1.0 - cfg.gamma)
        self._captured_update = _AsyncCapturedUpdate(self._train_batch, self._graph_state)

    @property
    def v_max(self) -> float:
        return self._v_max

    @property
    def graph_captured(self) -> bool:
        return self._captured_update._graph is not None

    @property
    def current_actor_lr(self) -> float:
        return self._current_actor_lr

    def set_actor_lr(self, new_lr: float, *, recapture_rel_tol: float = 0.04) -> None:
        """Update Actor optimizer LR cleanly (CUDA-graph-safe for both Adam tensor LR and Muon float LR)."""
        lr_f = float(new_lr)
        has_float_lr = _set_optimizers_lr(self.actor_optimizers, lr_f)
        self._current_actor_lr = lr_f
        if has_float_lr and self._captured_update._graph is not None:
            rel = abs(lr_f - self._captured_muon_lr) / max(self._captured_muon_lr, 1e-12)
            if rel >= recapture_rel_tol:
                self._captured_update.reset_graph()
                self._captured_muon_lr = lr_f
        elif not self.graph_captured:
            self._captured_muon_lr = lr_f

    def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.actor.train()
        for p in self.actor_params:
            p.requires_grad_(True)
        # Strictly freeze Slow Encoder, Fast Encoder, Physical Dynamics, Fast Latent Dynamics,
        # Representation, and AMP Discriminator so Actor BPTT NEVER updates any of them
        # while preserving complete differentiable input gradients through both transitions!
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)
        if self.wm_env.latent_dynamics is not None:
            self.wm_env.latent_dynamics.eval()
            self.wm_env.latent_dynamics.requires_grad_(False)
        if self.history_encoder is not None:
            self.history_encoder.eval()
            self.history_encoder.requires_grad_(False)
        if self.fast_encoder is not None:
            self.fast_encoder.eval()
            self.fast_encoder.requires_grad_(False)
        if self.wm_env.amp_enabled and self.wm_env.amp_module is not None:
            self.wm_env.amp_module.discriminator.eval()
            self.wm_env.amp_module.discriminator.requires_grad_(False)

        use_graph = self.cfg.use_cuda_graph and self.actor_params[0].is_cuda
        totals: dict[str, torch.Tensor] = {}
        n = 0
        for start in starts:
            n += 1
            # Recompute fresh detached z_slow (+ z_fast in V3) from raw Replay history using current Encoders
            if self.history_encoder is not None and "enc_history" in start.keys():
                cfg_e = self.history_encoder.cfg
                use_smoothing = (
                    bool(cfg_e.context_smoothing_enabled)
                    and float(cfg_e.context_smoothing_beta) < 1.0
                    and int(cfg_e.context_smoothing_num_anchors) > 1
                    and "enc_anchor_histories" in start.keys()
                )
                with torch.no_grad():
                    use_mirror_ctx = bool(self.cfg.enable_mirror_loss and self.cfg.mirror_loss_weight > 0.0)
                    z_slow_mir: torch.Tensor | None = None
                    if use_smoothing:
                        a_hist = start["enc_anchor_histories"]
                        a_mask = start["enc_anchor_valid_masks"]
                        a_pres = start["enc_anchor_present"]
                        B_s, K_s, L_s, D_s = a_hist.shape
                        noisy_a = add_encoder_sensor_noise(
                            a_hist.reshape(B_s * K_s, L_s, D_s),
                            self.wm_env.representation,
                            cfg_e.torque_noise_std,
                            cfg_e.imu_acc_noise_std,
                        )
                        with torch.autocast("cuda", torch.bfloat16, enabled=noisy_a.is_cuda):
                            assert self._slow_enc_eval_fn is not None
                            z_all = self._slow_enc_eval_fn(noisy_a, a_mask.reshape(B_s * K_s, L_s)).float().view(B_s, K_s, -1)
                        w = compute_anchor_smoothing_weights(a_pres, cfg_e.context_smoothing_beta)
                        z_slow = (w.unsqueeze(-1) * z_all).sum(dim=1).detach()
                        if use_mirror_ctx:
                            noisy_a_m = mirror_q1_enc_frame(noisy_a)
                            with torch.autocast("cuda", torch.bfloat16, enabled=noisy_a_m.is_cuda):
                                z_all_m = self._slow_enc_eval_fn(noisy_a_m, a_mask.reshape(B_s * K_s, L_s)).float().view(B_s, K_s, -1)
                            z_slow_mir = (w.unsqueeze(-1) * z_all_m).sum(dim=1).detach()
                    else:
                        enc_hist = add_encoder_sensor_noise(
                            start["enc_history"],
                            self.wm_env.representation,
                            cfg_e.torque_noise_std,
                            cfg_e.imu_acc_noise_std,
                        )
                        with torch.autocast("cuda", torch.bfloat16, enabled=enc_hist.is_cuda):
                            assert self._slow_enc_eval_fn is not None
                            z_slow = self._slow_enc_eval_fn(enc_hist, start["enc_valid_mask"]).float().detach()
                        if use_mirror_ctx:
                            enc_hist_m = mirror_q1_enc_frame(enc_hist)
                            with torch.autocast("cuda", torch.bfloat16, enabled=enc_hist_m.is_cuda):
                                z_slow_mir = self._slow_enc_eval_fn(enc_hist_m, start["enc_valid_mask"]).float().detach()

                    z_fast: torch.Tensor | None = None
                    z_fast_mir: torch.Tensor | None = None
                    if self.fast_encoder is not None and "fast_enc_history" in start.keys():
                        cfg_f = self.fast_encoder.cfg
                        fast_hist = add_encoder_sensor_noise(
                            start["fast_enc_history"],
                            self.wm_env.representation,
                            cfg_f.torque_noise_std,
                            cfg_f.imu_acc_noise_std,
                        )
                        with torch.autocast("cuda", torch.bfloat16, enabled=fast_hist.is_cuda):
                            assert self._fast_enc_eval_fn is not None
                            z_fast = self._fast_enc_eval_fn(fast_hist, start["fast_enc_valid_mask"]).float().detach()
                        if use_mirror_ctx:
                            fast_hist_m = mirror_q1_enc_frame(fast_hist)
                            with torch.autocast("cuda", torch.bfloat16, enabled=fast_hist_m.is_cuda):
                                z_fast_mir = self._fast_enc_eval_fn(fast_hist_m, start["fast_enc_valid_mask"]).float().detach()

                drop_keys = {
                    "enc_history",
                    "enc_valid_mask",
                    "enc_anchor_histories",
                    "enc_anchor_valid_masks",
                    "enc_anchor_present",
                    "fast_enc_history",
                    "fast_enc_valid_mask",
                }
                keep_keys = [k for k in start.keys() if k not in drop_keys]
                graph_start = start.select(*keep_keys).clone()
                if z_fast is not None:
                    graph_start["z_slow"] = z_slow
                    graph_start["z_fast"] = z_fast
                    graph_start["sim_ctx"] = torch.cat([z_slow, z_fast], dim=-1)
                    if z_slow_mir is not None and z_fast_mir is not None:
                        graph_start["mirror_context"] = torch.cat([z_slow_mir, z_fast_mir], dim=-1)
                else:
                    graph_start["sim_ctx"] = z_slow
                    if z_slow_mir is not None:
                        graph_start["mirror_context"] = z_slow_mir
            else:
                graph_start = start

            batch_out = self._captured_update(graph_start) if use_graph else self._train_batch(graph_start)
            for k, v in batch_out.items():
                val = v.clone()
                totals[k] = totals[k] + val if k in totals else val

        dt = self.wm_env.dt
        h = self.cfg.horizon
        out = {
            "Policy/return": totals.pop("return") / n,
            "Policy/task_reward_rate": totals.pop("task_reward") / (h * n * dt),
            "Policy/amp_reward_rate": totals.pop("amp_reward") / (h * n * dt),
            "Policy/survival_end": totals.pop("survival_end") / n,
        }
        for k, v in totals.items():
            out[f"Policy/{k}"] = v / n
        return out

    def _train_batch(self, start: TensorDict) -> dict[str, torch.Tensor]:
        cfg = self.cfg
        obs = self.wm_env.reset(start)
        ret = torch.zeros(obs.shape[0], device=obs.device)
        task_sum = torch.zeros_like(ret)
        amp_sum = torch.zeros_like(ret)
        survival = torch.ones_like(ret)
        rollout: list[TensorDict] = []

        mirror_loss_sum = torch.zeros((), device=obs.device)
        use_mirror = bool(cfg.enable_mirror_loss and cfg.mirror_loss_weight > 0.0 and len(self._mirror_steps) > 0)
        mir_ctx = start["mirror_context"] if (use_mirror and "mirror_context" in start.keys()) else None
        multistep_mirror = bool(use_mirror and (len(self._mirror_steps) > 1 or self._mirror_steps != (0,)))
        z_slow_mir: torch.Tensor | None = None
        z_fast_mir: torch.Tensor | None = None
        if multistep_mirror and mir_ctx is not None and self.wm_env.slow_fast_enabled:
            assert self.wm_env.z_slow is not None
            s_dim = int(self.wm_env.z_slow.shape[-1])
            z_slow_mir = mir_ctx[..., :s_dim].detach()
            z_fast_mir = mir_ctx[..., s_dim:].detach()

        for t in range(cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                actions = self.actor(obs).float()
            if use_mirror and (t in self._mirror_steps):
                # Pure Actor-only mirror symmetry auxiliary loss on detached imagined observations &
                # detached frozen-Encoder / frozen-LatentDynamics mirrored contexts.
                # Strictly ZERO gradient to dynamics, latent_dynamics, history_encoder, fast_encoder, critic.
                if z_slow_mir is not None and z_fast_mir is not None:
                    mir_ctx_t = torch.cat([z_slow_mir, z_fast_mir], dim=-1)
                else:
                    mir_ctx_t = mir_ctx.detach() if mir_ctx is not None else None
                obs_det = obs.detach()
                obs_mir = mirror_q1_actor_td(obs_det, mirror_context=mir_ctx_t)
                with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                    a_cur_m = actions if t == 0 else self.actor(obs_det).float()
                    a_mir_m = self.actor(obs_mir).float()
                mirror_loss_sum = mirror_loss_sum + ((a_mir_m - mirror_q1_dof(a_cur_m)) ** 2).mean()
            if z_slow_mir is not None and z_fast_mir is not None and t < self._max_mirror_step:
                # Advance detached mirrored fast latent alongside frozen latent_dynamics (zero grad).
                assert self.wm_env.latent_dynamics is not None
                with torch.no_grad():
                    rep_m = mirror_q1_rep_state(self.wm_env.rep_state.detach())
                    act_m = mirror_q1_dof(actions.detach())
                    with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                        z_fast_mir = self.wm_env.latent_dynamics(rep_m, act_m, z_slow_mir, z_fast_mir).float()
            next_obs, reward, term_prob, task_r, amp_r = self.wm_env.step(actions)
            rollout.append(
                TensorDict(
                    {"critic": obs["critic"], "reward": reward, "done": term_prob},
                    batch_size=reward.shape,
                ).detach()
            )
            ret = ret + (cfg.gamma ** t) * survival * reward
            task_sum = task_sum + task_r.detach()
            amp_sum = amp_sum + amp_r.detach()
            if cfg.survival_masking:
                survival = survival * (1.0 - term_prob)
            obs = next_obs

        mirror_loss = mirror_loss_sum / float(len(self._mirror_steps)) if use_mirror else mirror_loss_sum

        # Critic bootstrap (frozen critic parameters, gradient flows w.r.t. obs["critic"])
        self.critic.requires_grad_(False)
        last_val = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if cfg.survival_masking else (1.0 - term_prob)
        ret = ret + (cfg.gamma ** cfg.horizon) * last_val * alive

        loss = (-ret).mean()
        if use_mirror:
            loss = loss + float(cfg.mirror_loss_weight) * mirror_loss
        grad_norm = _optimize_step(
            self.actor_optimizers,
            loss,
            self.actor_params,
            max_norm=cfg.grad_clip_norm,
            clip_value=cfg.grad_clip_value,
        )

        # Fit Critic on detached imagined rollout using GAE returns
        steps = torch.stack(rollout)
        with torch.no_grad():
            values = self.critic(steps["critic"])
            last_value = self.critic(obs["critic"])
        returns = gae_returns(
            values,
            last_value,
            steps["reward"].unsqueeze(-1),
            steps["done"].unsqueeze(-1),
            cfg.gamma,
            cfg.lam,
        ).clamp(max=self._v_max)

        c_obs = steps["critic"].flatten(0, 1)
        c_ret = returns.flatten(0, 1)
        mb = cfg.critic_minibatches
        n_usable = (len(c_ret) // mb) * mb
        perm = torch.randperm(n_usable, device=c_ret.device)
        self.critic.requires_grad_(True)
        c_losses = []
        for _ in range(cfg.critic_epochs):
            for idx in perm.view(mb, -1):
                c_loss = (c_ret[idx] - self.critic(c_obs[idx])).pow(2).mean()
                _optimize_step(
                    self.critic_optimizers, c_loss, self.critic_params, max_norm=1.0
                )
                c_losses.append(c_loss.detach())

        return {
            "return": ret.mean().detach(),
            "task_reward": task_sum.mean().detach(),
            "amp_reward": amp_sum.mean().detach(),
            "survival_end": survival.mean().detach(),
            "mirror_loss": mirror_loss.detach(),
            "mirror_loss_weighted": (float(cfg.mirror_loss_weight) * mirror_loss).detach() if use_mirror else mirror_loss.detach(),
            "grad_norm": grad_norm if grad_norm is not None else torch.zeros((), device=obs.device),
            "value_function": torch.stack(c_losses).mean(),
            "critic_val_mean": values.mean().detach(),
            "critic_ret_max": returns.max().detach(),
        }

    def _graph_state(self) -> list[torch.Tensor]:
        modules: list[nn.Module] = [
            self.actor,
            self.critic,
            self.wm_env.dynamics,
            self.wm_env.representation,
        ]
        if self.wm_env.latent_dynamics is not None:
            modules.append(self.wm_env.latent_dynamics)
        if self.wm_env.amp_enabled and self.wm_env.amp_module is not None:
            modules.append(self.wm_env.amp_module)
        opts = [*self.actor_optimizers, *self.critic_optimizers]
        return graph_state(modules, opts)
