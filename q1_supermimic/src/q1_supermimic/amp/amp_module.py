"""CUDA-graph-compatible AMP Discriminator, online reward, and learner for Q1 SuperMimic.

Guarantees:
1. Smooth SiLU discriminator for clean input gradients ``d(r_amp)/d(s_img)`` during BPTT.
2. In-place ``_CudaGraphRunningMeanStd`` so captured CUDA graphs never see stale pointers.
3. Optional smooth command-regime gating so forward/stand reference clips never fight
   out-of-coverage commands (backward, strong lateral strafe, fast in-place yaw).
4. Discriminator trained exclusively on REAL env transitions + reference motion pairs;
   no stale AMP rewards ever stored in ReplayBuffer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from q1_supermimic.amp.amp_dataset import DEFAULT_Q1_AMP_PATHS, Q1AMPDataset
from q1_supermimic.amp.amp_features import Q1_AMP_FEATURE_DIM, Q1_AMP_TRANSITION_DIM


@dataclass
class AMPConfig:
    enabled: bool = False
    expert_paths: tuple[str, ...] = DEFAULT_Q1_AMP_PATHS
    mirror_augment: bool = True   # exact XZ-plane L/R mirror doubling (462 -> 924 symmetric pairs)
    # Match original Q1 AMP discriminator capacity (128, 64) to prevent memorizing
    # the reference set and keep smooth, informative style gradients.
    hidden_dims: tuple[int, ...] = (128, 64)
    lr: float = 1e-4
    weight_decay: float = 2e-3
    input_noise_std: float = 0.05
    batch_size: int = 128
    updates_per_iter: int = 1
    gradient_penalty_coef: float = 10.0
    reward_scale: float = 5.0     # strong style prior (~35-45% of total reward in covered zone)
    reward_clip: float = 1.0      # sigmoid(2 * logit) in (0, 1) -> max AMP rate = reward_scale
    normalize_clip: float = 5.0
    # Smoothly gate AMP reward to forward-walking command regime covered by walk-only reference clips
    # (gate_min_vx=0.15 gates off standing cmd=0 cleanly, matching is_moving threshold ~0.12 m/s)
    command_gating: bool = True
    gate_min_vx: float = 0.15
    gate_max_abs_vy: float = 0.20
    gate_max_abs_wz: float = 0.50

    def max_amp_rate(self) -> float:
        return self.reward_scale if self.enabled else 0.0


class _CudaGraphRunningMeanStd(nn.Module):
    """In-place running mean/std normalizer safe for CUDA graph capture/replay."""

    def __init__(self, dim: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("std", torch.ones(dim))
        self.register_buffer("count", torch.tensor(float(eps)))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.numel() == 0:
            return
        x = x.detach().float()
        n = float(x.shape[0])
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        delta = b_mean - self.mean
        tot = self.count + n
        new_mean = self.mean + delta * (n / tot)
        m2 = self.var * self.count + b_var * n + delta.square() * (self.count * n / tot)
        new_var = m2 / tot
        self.mean.copy_(new_mean)
        self.var.copy_(new_var)
        self.std.copy_(torch.sqrt(new_var + 1e-8))
        self.count.copy_(tot)

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        return torch.clamp((x - self.mean) / self.std, -clip, clip)


class AMPDiscriminator(nn.Module):
    """Smooth SiLU transition discriminator ``(B, 156) -> (B, 1)`` for BPTT compatibility."""

    def __init__(
        self,
        transition_dim: int = Q1_AMP_TRANSITION_DIM,
        hidden_dims: tuple[int, ...] = (256, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_d = transition_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.SiLU()]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, transitions: torch.Tensor) -> torch.Tensor:
        return self.net(transitions)


class AMPModule(nn.Module):
    """Bundles Discriminator + normalizer + online differentiable AMP reward & gating."""

    def __init__(self, cfg: AMPConfig, device: str = "cuda:0") -> None:
        super().__init__()
        self.cfg = cfg
        self.feature_dim = Q1_AMP_FEATURE_DIM
        self.transition_dim = Q1_AMP_TRANSITION_DIM
        self.normalizer = _CudaGraphRunningMeanStd(self.feature_dim).to(device)
        self.discriminator = AMPDiscriminator(self.transition_dim, cfg.hidden_dims).to(device)

    def normalize_pair(self, prev_feat: torch.Tensor, next_feat: torch.Tensor) -> torch.Tensor:
        p = self.normalizer.normalize(prev_feat, self.cfg.normalize_clip)
        n = self.normalizer.normalize(next_feat, self.cfg.normalize_clip)
        return torch.cat([p, n], dim=-1)

    def command_gate(self, cmd: torch.Tensor) -> torch.Tensor:
        """Smooth gate in (0, 1) indicating whether ``cmd`` lies inside reference coverage."""
        if not self.cfg.command_gating:
            return torch.ones(cmd.shape[:-1], device=cmd.device, dtype=cmd.dtype)
        g_vx = torch.sigmoid((cmd[..., 0] - self.cfg.gate_min_vx) / 0.05)
        g_vy = torch.sigmoid((self.cfg.gate_max_abs_vy - cmd[..., 1].abs()) / 0.05)
        g_wz = torch.sigmoid((self.cfg.gate_max_abs_wz - cmd[..., 2].abs()) / 0.10)
        return g_vx * g_vy * g_wz

    def compute_reward(
        self,
        prev_feat: torch.Tensor,
        next_feat: torch.Tensor,
        cmd: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        """Online differentiable AMP reward ``(B,)`` scaled by ``dt``.

        Paired with LSGAN (targets +1 expert / -1 agent), ``sigmoid(2 * logit)``
        maps [-1, +1] smoothly into (0.12, 0.88) with strong non-vanishing
        gradients throughout training and strict upper bound ``dt * reward_scale``.
        """
        pair_n = self.normalize_pair(prev_feat, next_feat)
        logit = self.discriminator(pair_n).squeeze(-1)
        bounded = torch.sigmoid(2.0 * logit)
        gate = self.command_gate(cmd)
        return dt * self.cfg.reward_scale * gate * bounded


class AMPLearner:
    """Trains ``AMPModule`` on real env transitions vs expert reference clips with R1 GP."""

    def __init__(
        self,
        amp_module: AMPModule,
        dataset: Q1AMPDataset,
        cfg: AMPConfig,
        device: str = "cuda:0",
    ) -> None:
        self.amp = amp_module
        self.dataset = dataset
        self.cfg = cfg
        self.device = device
        self.optimizer = torch.optim.AdamW(
            self.amp.discriminator.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )

    def select_real_indices(self, real_cmd: torch.Tensor) -> torch.Tensor:
        """Select ``(updates_per_iter, batch_size)`` indices over covered real samples with ZERO host sync.

        Mathematically identical to filtering ``mask = command_gate(real_cmd) > 0.5`` when
        ``mask.sum() >= 32`` and uniformly sampling with replacement; falls back to uniform
        sampling over all ``N`` samples when fewer than 32 pass the command gate.
        """
        n_avail = int(real_cmd.shape[0])
        u = self.cfg.updates_per_iter
        bs = self.cfg.batch_size
        if n_avail == 0:
            return torch.empty((u, 0), dtype=torch.long, device=self.device)
        if not self.cfg.command_gating:
            return torch.randint(n_avail, (u, bs), device=self.device)
        with torch.no_grad():
            mask = self.amp.command_gate(real_cmd) > 0.5
            use_filtered = mask.sum() >= 32
            weights = torch.where(
                use_filtered,
                mask.float(),
                torch.ones(n_avail, device=self.device, dtype=torch.float32),
            )
            flat_idx = torch.multinomial(weights, num_samples=u * bs, replacement=True)
            return flat_idx.view(u, bs)

    def update_preselected(
        self,
        a_prev_batches: torch.Tensor,
        a_next_batches: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run ``updates_per_iter`` discriminator steps on pre-selected ``(U, bs, 78)`` real feature batches."""
        if a_prev_batches.numel() == 0:
            zero = torch.zeros((), device=self.device)
            return {"AMP/loss": zero, "AMP/gp": zero, "AMP/expert_logit": zero, "AMP/agent_logit": zero}

        self.amp.discriminator.train()
        self.amp.discriminator.requires_grad_(True)

        losses, gps, exp_logits, agt_logits = [], [], [], []
        bs = int(a_prev_batches.shape[1])
        for u_idx in range(a_prev_batches.shape[0]):
            a_prev = a_prev_batches[u_idx].detach()
            a_next = a_next_batches[u_idx].detach()
            e_pair = self.dataset.sample(bs)
            e_prev, e_next = e_pair[:, : Q1_AMP_FEATURE_DIM], e_pair[:, Q1_AMP_FEATURE_DIM:]

            # Update normalizer in-place on both expert & agent frames
            self.amp.normalizer.update(torch.cat([e_prev, e_next, a_prev, a_next], dim=0))

            e_in = self.amp.normalize_pair(e_prev, e_next).detach()
            a_in = self.amp.normalize_pair(a_prev, a_next).detach()
            if self.cfg.input_noise_std > 0.0:
                e_in = e_in + self.cfg.input_noise_std * torch.randn_like(e_in)
                a_in = a_in + self.cfg.input_noise_std * torch.randn_like(a_in)
            e_in = e_in.requires_grad_(True)

            e_logit = self.amp.discriminator(e_in)
            a_logit = self.amp.discriminator(a_in)

            # LSGAN loss (Peng et al. 2021): keeps logits bounded near [-1, +1]
            # so discriminator gradients never saturate or vanish on 850-pair reference sets.
            loss_e = (e_logit - 1.0).pow(2).mean()
            loss_a = (a_logit + 1.0).pow(2).mean()
            cls_loss = 0.5 * (loss_e + loss_a)

            grad = torch.autograd.grad(
                outputs=e_logit.sum(),
                inputs=e_in,
                create_graph=True,
                only_inputs=True,
            )[0]
            gp = grad.square().sum(dim=-1).mean()
            total_loss = cls_loss + 0.5 * self.cfg.gradient_penalty_coef * gp

            self.optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.amp.discriminator.parameters(), max_norm=1.0)
            self.optimizer.step()

            losses.append(total_loss.detach())
            gps.append(gp.detach())
            exp_logits.append(e_logit.mean().detach())
            agt_logits.append(a_logit.mean().detach())

        return {
            "AMP/loss": torch.stack(losses).mean(),
            "AMP/gp": torch.stack(gps).mean(),
            "AMP/expert_logit": torch.stack(exp_logits).mean(),
            "AMP/agent_logit": torch.stack(agt_logits).mean(),
        }

    def update(
        self,
        real_prev_feat: torch.Tensor,
        real_next_feat: torch.Tensor,
        real_cmd: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run ``updates_per_iter`` discriminator steps on real transitions vs expert pairs.

        ``real_prev_feat``, ``real_next_feat``: ``(N, 78)`` detached real-env AMP features.
        ``real_cmd``: ``(N, 3)`` real-env commands (used to filter to covered regime if gating enabled).
        """
        n_avail = real_prev_feat.shape[0]
        if n_avail == 0:
            zero = torch.zeros((), device=self.device)
            return {"AMP/loss": zero, "AMP/gp": zero, "AMP/expert_logit": zero, "AMP/agent_logit": zero}
        idx = self.select_real_indices(real_cmd)  # (U, bs)
        return self.update_preselected(real_prev_feat[idx], real_next_feat[idx])
