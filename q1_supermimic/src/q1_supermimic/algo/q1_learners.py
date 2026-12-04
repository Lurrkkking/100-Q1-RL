"""Q1 World Model Learner and BPTT Actor-Critic Learner (+ optional AMP).

Reuses SuperMimic's core ``Dynamics``, ``GenCoordRepresentation``, ``CapturedUpdate``,
``build_optimizers`` (Muon + capturable Adam), and ``gae_returns`` without modifying
the upstream ``supermimic`` repository.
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

from q1_supermimic.env.task_wm_env import TaskWorldModelEnv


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
    """Supervised multi-step GenCoord WM learner with independent per-channel error tracking."""

    def __init__(
        self,
        dynamics: Dynamics,
        representation: GenCoordRepresentation,
        cfg: WorldModelLearnerCfg,
        device: str = "cuda:0",
        use_cuda_graph: bool = True,
    ) -> None:
        self.dynamics = dynamics
        self.representation = representation
        self.cfg = cfg
        self.device = device
        self.use_cuda_graph = use_cuda_graph

        self._all_params = list(dynamics.parameters())
        self.optimizers = build_optimizers([dynamics], cfg.lr, device=device)
        self.loss_group_weights = {
            name: 1.0 / getattr(cfg, attr) ** 2
            for name, attr in representation.LOSS_WEIGHT_CONFIG.items()
        }
        self._captured_update = CapturedUpdate(
            self._update_from,
            lambda: graph_state([dynamics, representation], self.optimizers),
        )

    @property
    def graph_captured(self) -> bool:
        return self._captured_update._graph is not None

    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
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

    def update(self, data: Iterable[TensorDict]) -> dict[str, torch.Tensor]:
        self.dynamics.train()
        for p in self._all_params:
            p.requires_grad_(True)
        batches = torch.stack([td.select("state", "action", "sim_ctx") for td in data])
        if self.use_cuda_graph and self._all_params[0].is_cuda:
            return self._captured_update(batches)
        return self._update_from(batches)

    def _update_from(self, batches: TensorDict) -> dict[str, torch.Tensor]:
        stats = []
        channel_errs = []

        for td in batches.unbind(0):
            full_states = td["state"]
            actions = td["action"]
            all_rep = self.representation.represent(full_states)
            all_aux = self.representation.extract_aux_state(full_states)
            sim_ctx = td["sim_ctx"][:, 0]

            pred_rep, pred_aux = self._rollout(all_rep[:, 0], actions, all_aux[:, 0], sim_ctx)
            loss_state, group_mse = self._compute_losses(
                pred_rep, pred_aux, all_rep[:, 1:], all_aux[:, 1:]
            )
            _optimize_step(self.optimizers, loss_state, self._all_params, max_norm=1.0)

            stats.append(torch.cat([loss_state.unsqueeze(0), group_mse]).detach())
            channel_errs.append(self._channel_rmse(pred_rep.detach(), all_rep[:, 1:].detach()))

        names = ["state", *self.loss_group_weights]
        means = torch.stack(stats).mean(0)
        out = {f"Loss/{name}": m for name, m in zip(names, means, strict=True)}
        ch_names = ["height", "ori_g", "lin_vel", "ang_vel", "joint_pos", "joint_vel"]
        ch_means = torch.stack(channel_errs).mean(0)
        for cname, val in zip(ch_names, ch_means, strict=True):
            out[f"WM_RMSE/{cname}"] = val
        return out

    def _rollout(
        self,
        init_rep: torch.Tensor,
        actions: torch.Tensor,
        init_aux: torch.Tensor,
        sim_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rep, aux = init_rep, init_aux
        preds_rep, preds_aux = [], []
        for k in range(actions.shape[1] - 1):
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
        p_blocks = lb(pred_rep, pred_aux)
        g_blocks = lb(gt_rep, gt_aux)
        sq_errs = {k: (p_blocks[k] - g_blocks[k]) ** 2 for k in p_blocks}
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
    """BPTT Actor-Critic learner in TaskWorldModelEnv with optional frozen-Discriminator AMP."""

    def __init__(
        self,
        actor: nn.Module,
        critic: nn.Module,
        wm_env: TaskWorldModelEnv,
        cfg: Q1PolicyLearnerCfg,
        device: str = "cuda:0",
    ) -> None:
        self.actor = actor
        self.critic = critic
        self.wm_env = wm_env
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
        # Capture a single rollout+critic batch so CUDA graph node count stays bounded
        # regardless of cfg.num_batches.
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
        # Freeze Dynamics, Representation, and (if enabled) AMP Discriminator parameters
        # while preserving input gradients through all of them!
        for module in (self.wm_env.dynamics, self.wm_env.representation):
            module.eval()
            module.requires_grad_(False)
        if self.wm_env.amp_enabled and self.wm_env.amp_module is not None:
            self.wm_env.amp_module.discriminator.eval()
            self.wm_env.amp_module.discriminator.requires_grad_(False)

        use_graph = self.cfg.use_cuda_graph and self.actor_params[0].is_cuda
        totals: dict[str, torch.Tensor] = {}
        n = 0
        for start in starts:
            n += 1
            batch_out = self._captured_update(start) if use_graph else self._train_batch(start)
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
