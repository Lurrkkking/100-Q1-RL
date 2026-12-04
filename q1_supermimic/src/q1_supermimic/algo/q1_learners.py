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
    HistoryContextEncoder,
    Q1_ENCODER_PROPRIO_DIM,
    Q1_ENCODER_TORQUE_DIM,
    compute_anchor_smoothing_weights,
)
from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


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
    """Extends SuperMimic's WorldModelLearnerCfg with explicit base velocity supervision & V2a consistency."""

    # Explicit Bryson-scaled base linear & angular velocity supervision (P3.3):
    supervise_base_vel: bool = True
    nominal_error_lin_vel: float = 0.25
    nominal_error_ang_vel: float = 0.50

    # Fleet V2a Temporal Dynamics Consistency (P1):
    # L_total = L_WM + consistency_loss_weight * mean((E(H_t) - E(H_{t-Delta}))^2)
    # Applied strictly to Encoder only (zero gradient into Dynamics), using full-64-frame
    # same-episode / same-robot backward causal pairs with Delta in [min, max].
    consistency_loss_weight: float = 0.0
    consistency_delta_min: int = 64
    consistency_delta_max: int = 128
    consistency_cross_cmd_boost: float = 2.0


@dataclass
class Q1PolicyLearnerCfg:
    lr: float = 2e-4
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


class Q1WorldModelLearner:
    """Supervised multi-step GenCoord WM learner (+ optional joint TCN HistoryContextEncoder)."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        history_encoder: HistoryContextEncoder | None = None,
        device: str = "cuda:0",
        use_cuda_graph: bool = True,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.history_encoder = history_encoder
        self.cfg = cfg
        self.device = device
        self.use_cuda_graph = use_cuda_graph

        self._supervise_base_vel = bool(getattr(cfg, "supervise_base_vel", False))
        self._modules: list[nn.Module] = [dynamics]
        if history_encoder is not None:
            self._modules.append(history_encoder)
        self._all_params = [p for m in self._modules for p in m.parameters()]
        self.optimizers = build_optimizers(self._modules, cfg.lr, device=device)

        self.loss_group_weights: dict[str, float] = {
            name: 1.0 / getattr(cfg, attr) ** 2
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }
        if self._supervise_base_vel:
            self.loss_group_weights["lin_vel"] = 1.0 / (float(getattr(cfg, "nominal_error_lin_vel", 0.25)) ** 2)
            self.loss_group_weights["ang_vel"] = 1.0 / (float(getattr(cfg, "nominal_error_ang_vel", 0.50)) ** 2)

        # Capture a single batch so static CUDA graph buffer stays compact even with [B, 64, 97] histories
        self._captured_update = CapturedUpdate(self._train_batch, self._graph_state)

    @property
    def graph_captured(self) -> bool:
        return self._captured_update._graph is not None

    def _graph_state(self) -> list[torch.Tensor]:
        mods: list[nn.Module] = [self.dynamics, self.representation]
        if self.history_encoder is not None:
            mods.append(self.history_encoder)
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
        normalizers = self.dynamics.normalizers()
        for n in normalizers:
            n.train()
        self.dynamics.state_normalizer.update(rep_flat)
        self.dynamics.action_normalizer.update(self.dynamics.proc(act_flat))
        for n in normalizers:
            n.eval()
        if self.history_encoder is not None and enc_frame is not None:
            self.history_encoder.update_normalization(enc_frame)

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.dynamics.train()
        if self.history_encoder is not None:
            self.history_encoder.train()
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
                batch_td = td.select(*keys)
            else:
                batch_td = td.select("state", "action", "sim_ctx")
            out = self._captured_update(batch_td) if use_graph else self._train_batch(batch_td)
            for k, v in out.items():
                val = v.clone()
                totals[k] = totals[k] + val if k in totals else val

        return {k: v / n for k, v in totals.items()}

    def _encode_effective_context(self, td: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(ctx_effective, z_raw_current)`` for WM rollout & optional V2a consistency."""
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
                z_all = self.history_encoder(noisy_a, a_mask.reshape(B * K, L)).float().view(B, K, -1)
            w = compute_anchor_smoothing_weights(a_pres, cfg_e.context_smoothing_beta)  # (B, K)
            ctx_eff = (w.unsqueeze(-1) * z_all).sum(dim=1)
            # If consistency loss is also active, compute raw z at start_age (or anchor 0)
            z_raw = z_all[:, 0]
            return ctx_eff, z_raw

        enc_hist = add_encoder_sensor_noise(
            td["enc_history"],
            self.representation,
            cfg_e.torque_noise_std,
            cfg_e.imu_acc_noise_std,
        )
        with torch.autocast("cuda", torch.bfloat16, enabled=enc_hist.is_cuda):
            ctx = self.history_encoder(enc_hist, td["enc_valid_mask"]).float()
        return ctx, ctx

    def _train_batch(self, td: TensorDict) -> dict[str, torch.Tensor]:
        full_states = td["state"]
        actions = td["action"]
        all_rep = self.representation.represent(full_states)
        all_aux = self.representation.extract_aux_state(full_states)

        z_raw: torch.Tensor | None = None
        if self.history_encoder is not None:
            ctx, z_raw = self._encode_effective_context(td)
        else:
            raw_ctx = td["sim_ctx"]
            ctx = raw_ctx[:, 0] if raw_ctx.ndim == 3 else raw_ctx

        n_roll = min(actions.shape[1], full_states.shape[1] - 1)
        pred_rep, pred_aux = self._rollout(all_rep[:, 0], actions[:, :n_roll], all_aux[:, 0], ctx)
        loss_state, group_mse = self._compute_losses(
            pred_rep, pred_aux, all_rep[:, 1 : 1 + n_roll], all_aux[:, 1 : 1 + n_roll]
        )

        lam_inv = float(getattr(self.cfg, "consistency_loss_weight", 0.0))
        loss_inv = loss_state.new_zeros(())
        pair_valid_frac = loss_state.new_zeros(())
        pair_z_l2 = loss_state.new_zeros(())
        total_loss = loss_state

        if self.history_encoder is not None and lam_inv > 0.0 and "pair_enc_history" in td.keys():
            assert z_raw is not None
            # If smoothing was active, encode start_age directly so pair (t, t-Delta) is exact
            if "enc_anchor_histories" in td.keys():
                enc_h_t = add_encoder_sensor_noise(
                    td["enc_history"],
                    self.representation,
                    self.history_encoder.cfg.torque_noise_std,
                    self.history_encoder.cfg.imu_acc_noise_std,
                )
                with torch.autocast("cuda", torch.bfloat16, enabled=enc_h_t.is_cuda):
                    z_t = self.history_encoder(enc_h_t, td["enc_valid_mask"]).float()
            else:
                z_t = z_raw
            pair_hist = add_encoder_sensor_noise(
                td["pair_enc_history"],
                self.representation,
                self.history_encoder.cfg.torque_noise_std,
                self.history_encoder.cfg.imu_acc_noise_std,
            )
            with torch.autocast("cuda", torch.bfloat16, enabled=pair_hist.is_cuda):
                z_prev = self.history_encoder(pair_hist, td["pair_enc_valid_mask"]).float()
            p_mask = td["pair_valid"].float()
            denom = p_mask.sum().clamp(min=1.0)
            # Strictly Encoder-only temporal consistency loss (zero gradient into Dynamics!)
            diff = z_t - z_prev
            per_pair_mse = diff.pow(2).mean(dim=-1)
            loss_inv = (per_pair_mse * p_mask).sum() / denom
            pair_valid_frac = p_mask.mean()
            pair_z_l2 = (diff.detach().norm(dim=-1) * p_mask).sum() / denom
            total_loss = loss_state + lam_inv * loss_inv

        grad_norm = _optimize_step(self.optimizers, total_loss, self._all_params, max_norm=1.0)

        ch_err = self._channel_rmse(pred_rep.detach(), all_rep[:, 1 : 1 + n_roll].detach())
        out: dict[str, torch.Tensor] = {
            "Loss/state": loss_state.detach(),
            "Loss/total": total_loss.detach(),
        }
        if self.history_encoder is not None and lam_inv > 0.0:
            out["Loss/consistency"] = loss_inv.detach()
            out["Encoder/pair_valid_frac"] = pair_valid_frac.detach()
            out["Encoder/pair_z_l2_diff"] = pair_z_l2.detach()
        for name, val in zip(self.loss_group_weights.keys(), group_mse.detach(), strict=True):
            out[f"Loss/{name}"] = val
        ch_names = ["height", "ori_g", "lin_vel", "ang_vel", "joint_pos", "joint_vel"]
        for cname, val in zip(ch_names, ch_err, strict=True):
            out[f"WM_RMSE/{cname}"] = val
        if grad_norm is not None:
            out["WM/grad_norm"] = grad_norm.detach()
        if self.history_encoder is not None:
            out["Encoder/z_std_mean"] = ctx.detach().std(dim=0).mean()
            out["Encoder/z_norm_mean"] = ctx.detach().norm(dim=-1).mean()
        return out

    def _rollout(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive open-loop rollout with fixed ``sim_ctx`` over ``actions``."""
        rep, aux = init_rep, init_aux
        preds_rep, preds_aux = [], []
        # Support both FleetReplayBuffer (states=H+1, actions=H -> H rollout steps)
        # and legacy ReplayBuffer (states=H, actions=H -> H-1 rollout steps).
        n_steps = actions.shape[1]
        for k in range(n_steps):
            aux, rep = self.dynamics(rep, actions[:, k], aux, sim_ctx)
            preds_rep.append(rep)
            preds_aux.append(aux)
        return torch.stack(preds_rep, dim=1), torch.stack(preds_aux, dim=1)

    def _compute_losses(
        self,
        pred_rep: torch.Tensor,
        pred_aux: torch.Tensor,
        gt_rep: torch.Tensor,
        gt_aux: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return loss_state, group_mse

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
    """BPTT Actor-Critic learner in TaskWorldModelEnv with frozen Encoder/Dynamics/AMP."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        wm_env: TaskWorldModelEnv,
        cfg: Q1PolicyLearnerCfg,
        history_encoder: HistoryContextEncoder | None = None,
        device: str = "cuda:0",
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.wm_env = wm_env
        self.history_encoder = history_encoder
        self.cfg = cfg
        self.device = device

        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.critic.parameters())
        self.actor_optimizers = build_optimizers(
            [self.actor], cfg.lr, betas=(0.9, cfg.beta2), device=device
        )
        self.critic_optimizers = build_optimizers(
            [self.critic], cfg.critic_lr, device=device
        )
        self._v_max = self.wm_env.max_step_reward / (1.0 - cfg.gamma)
        self._captured_update = CapturedUpdate(self._train_batch, self._graph_state)

    @property
    def v_max(self) -> float:
        return self._v_max

    @property
    def graph_captured(self) -> bool:
        return self._captured_update._graph is not None

    def update(self, starts: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.actor.train()
        for p in self.actor_params:
            p.requires_grad_(True)
        # Strictly freeze HistoryContextEncoder, Dynamics, Representation, and AMP Discriminator
        # so Actor BPTT NEVER updates any of them while preserving differentiable input gradients.
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)
        if self.history_encoder is not None:
            self.history_encoder.eval()
            self.history_encoder.requires_grad_(False)
        if self.wm_env.amp_enabled and self.wm_env.amp_module is not None:
            self.wm_env.amp_module.discriminator.eval()
            self.wm_env.amp_module.discriminator.requires_grad_(False)

        use_graph = self.cfg.use_cuda_graph and self.actor_params[0].is_cuda
        totals: dict[str, torch.Tensor] = {}
        n = 0
        for start in starts:
            n += 1
            # Recompute fresh detached z_dyn from raw Replay history using current Encoder
            if self.history_encoder is not None and "enc_history" in start.keys():
                cfg_e = self.history_encoder.cfg
                use_smoothing = (
                    bool(cfg_e.context_smoothing_enabled)
                    and float(cfg_e.context_smoothing_beta) < 1.0
                    and int(cfg_e.context_smoothing_num_anchors) > 1
                    and "enc_anchor_histories" in start.keys()
                )
                with torch.no_grad():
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
                            z_all = self.history_encoder(noisy_a, a_mask.reshape(B_s * K_s, L_s)).float().view(B_s, K_s, -1)
                        w = compute_anchor_smoothing_weights(a_pres, cfg_e.context_smoothing_beta)
                        z_dyn = (w.unsqueeze(-1) * z_all).sum(dim=1).detach()
                    else:
                        enc_hist = add_encoder_sensor_noise(
                            start["enc_history"],
                            self.wm_env.representation,
                            cfg_e.torque_noise_std,
                            cfg_e.imu_acc_noise_std,
                        )
                        with torch.autocast("cuda", torch.bfloat16, enabled=enc_hist.is_cuda):
                            z_dyn = self.history_encoder(enc_hist, start["enc_valid_mask"]).float().detach()
                drop_keys = {
                    "enc_history",
                    "enc_valid_mask",
                    "enc_anchor_histories",
                    "enc_anchor_valid_masks",
                    "enc_anchor_present",
                }
                keep_keys = [k for k in start.keys() if k not in drop_keys]
                graph_start = start.select(*keep_keys).clone()
                graph_start["sim_ctx"] = z_dyn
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

        for t in range(cfg.horizon):
            with torch.autocast("cuda", torch.bfloat16, enabled=obs.is_cuda):
                actions = self.actor(obs).float()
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

        # Critic bootstrap (frozen critic parameters, gradient flows w.r.t. obs["critic"])
        self.critic.requires_grad_(False)
        last_val = self.critic(obs["critic"]).clamp(max=self._v_max).squeeze(-1)
        alive = survival if cfg.survival_masking else (1.0 - term_prob)
        ret = ret + (cfg.gamma ** cfg.horizon) * last_val * alive

        loss = (-ret).mean()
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
        if self.wm_env.amp_enabled and self.wm_env.amp_module is not None:
            modules.append(self.wm_env.amp_module)
        opts = [*self.actor_optimizers, *self.critic_optimizers]
        return graph_state(modules, opts)
