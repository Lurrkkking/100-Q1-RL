"""Q1 Task RL Actor and Critic networks (CUDA-graph-safe, no motion anchor / latent BC).

Actor consumes ONLY deployable proprioception history ``(B, H, 72)`` and velocity
command ``(B, 3)`` — NEVER privileged dynamics parameters or ground-truth root velocity.
Outputs smoothly bounded 22-DoF actions ``action_bound * tanh(raw / action_bound)``.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from supermimic.models import _CudaGraphNormalization, build_mlp
from tensordict import TensorDict

from q1_supermimic.assets.q1_asset import Q1_ACTION_BOUND


class Q1TaskActor(nn.Module):
    """Proprioception-history + velocity-command (+ optional dynamics context) actor."""

    def __init__(
        self,
        obs_dim: int = 72,
        cmd_dim: int = 3,
        action_dim: int = 22,
        history_length: int = 4,
        hidden_dims: tuple[int, ...] = (512, 256, 128),
        action_bound: float = Q1_ACTION_BOUND,
        phase_dim: int = 0,
        context_dim: int = 0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.cmd_dim = cmd_dim
        self.action_dim = action_dim
        self.history_length = history_length
        self.action_bound = float(action_bound)
        self.context_dim = int(context_dim)

        self.obs_normalizer = _CudaGraphNormalization(obs_dim)
        self.cmd_normalizer = _CudaGraphNormalization(cmd_dim)
        # Dedicated command (+ legacy optional 2-D gait phase clock) embedding -> 64
        self.phase_dim = int(phase_dim)
        self.cmd_embed_dim = 64
        self.cmd_encoder = nn.Sequential(
            nn.Linear(cmd_dim + self.phase_dim, self.cmd_embed_dim),
            nn.SiLU(),
        )
        # Logical input: history(4*72=288) + cmd(3) + z_dyn(context_dim=16) = 307D
        self.mlp = build_mlp(
            history_length * obs_dim + self.cmd_embed_dim + self.context_dim,
            hidden_dims,
            output_dim=action_dim,
        )
        # Small final layer init for stable initial standing/exploration
        last_linear = self.mlp[-1]
        assert isinstance(last_linear, nn.Linear)
        nn.init.uniform_(last_linear.weight, -0.02, 0.02)
        nn.init.zeros_(last_linear.bias)

    def forward(self, obs_td: TensorDict) -> torch.Tensor:
        history_n = self.obs_normalizer(obs_td["history"])
        cmd_n = self.cmd_normalizer(obs_td["command"])
        if self.phase_dim > 0:
            if "phase_clock" in obs_td.keys():
                phase = obs_td["phase_clock"]
            else:
                phase = torch.zeros(cmd_n.shape[0], self.phase_dim, device=cmd_n.device, dtype=cmd_n.dtype)
            cmd_in = torch.cat([cmd_n, phase], dim=-1)
        else:
            cmd_in = cmd_n
        cmd_emb = self.cmd_encoder(cmd_in)
        parts = [history_n.flatten(start_dim=1), cmd_emb]
        if self.context_dim > 0:
            if "context" in obs_td.keys():
                ctx = obs_td["context"]
            else:
                ctx = torch.zeros(cmd_n.shape[0], self.context_dim, device=cmd_n.device, dtype=cmd_n.dtype)
            parts.append(ctx)
        x = torch.cat(parts, dim=-1)
        raw = self.mlp(x)
        return self.action_bound * torch.tanh(raw / self.action_bound)

    @torch.jit.unused
    def update_normalization(self, obs_td: TensorDict) -> None:
        self.obs_normalizer.update(obs_td["history"][:, -1])
        self.cmd_normalizer.update(obs_td["command"])


def build_q1_critic(
    rep_state_dim: int = 54,
    cmd_dim: int = 3,
    phase_dim: int = 0,
    context_dim: int = 1,
    hidden_dims: tuple[int, ...] = (512, 256, 128),
) -> nn.Sequential:
    """Privileged value network consuming ``[rep_state, command, (optional phase_clock), context]``."""
    return build_mlp(rep_state_dim + cmd_dim + phase_dim + context_dim, hidden_dims, output_dim=1)
