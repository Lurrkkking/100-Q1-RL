"""Q1 Task RL Actor and Critic networks (CUDA-graph-safe, no motion anchor / latent BC).

Actor consumes ONLY deployable proprioception history ``(B, H, 72)`` and velocity
command ``(B, 3)`` — NEVER privileged dynamics parameters or ground-truth root velocity.
Outputs smoothly bounded 22-DoF actions ``action_bound * tanh(raw / action_bound)``.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from supermimic.models import _CudaGraphNormalization, build_mlp
from tensordict import TensorDict

from q1_supermimic.continual.pure_fk_math import Q1_ACTION_BOUND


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


@dataclass
class FastLatentDynamicsCfg:
    """Configuration for the Fleet V3 Fast Latent Dynamics Head (100 -> 128 -> 128 -> 8)."""

    hidden_dims: tuple[int, ...] = (128, 128)
    latent_norm: str = "layernorm"  # matches FastContextEncoder ("layernorm" or "tanh")
    latent_bound: float = 4.0       # used only when latent_norm == "tanh"


class FastLatentDynamics(nn.Module):
    """Differentiable Fast Latent Dynamics transition model for Fleet V3.

    Predicts next fast context ``z_fast_{t+1} [B, 8]`` from the EXACT same timestep
    inputs as Physical Dynamics:
      ``[state_norm(rep_state_t: 54), action_norm(proc(a_t): 22), z_slow(16), z_fast_t(8)]`` = 100D.

    Architecture: ``100 -> 128 (LN+GELU) -> 128 (LN+GELU) -> 8`` + matched output normalization
    (parameter-free ``LayerNorm(8)`` by default, matching ``FastContextEncoder`` with zero
    tanh corner saturation and guaranteed rollout boundedness in ``[-2.65, 2.65]``).
    Uses in-place ``_CudaGraphNormalization`` so both WM and BPTT Policy CUDA graphs stay safe.
    Only used during WM training & imagination; not required on real robot inference.
    """

    def __init__(
        self,
        rep_state_dim: int,
        num_actions: int,
        slow_ctx_dim: int,
        fast_ctx_dim: int,
        action_scale: torch.Tensor,
        action_offset: torch.Tensor,
        hidden_dims: tuple[int, ...] = (128, 128),
        latent_bound: float = 4.0,
        latent_norm: str = "layernorm",
    ) -> None:
        super().__init__()
        self.rep_state_dim = int(rep_state_dim)
        self.num_actions = int(num_actions)
        self.slow_ctx_dim = int(slow_ctx_dim)
        self.fast_ctx_dim = int(fast_ctx_dim)
        self.input_dim = self.rep_state_dim + self.num_actions + self.slow_ctx_dim + self.fast_ctx_dim
        self.latent_norm = str(latent_norm)
        self.latent_bound = float(latent_bound)

        self.register_buffer("action_scale", action_scale.clone())
        self.register_buffer("action_offset", action_offset.clone())

        self.state_normalizer = _CudaGraphNormalization(self.rep_state_dim)
        self.action_normalizer = _CudaGraphNormalization(self.num_actions)

        self.mlp = build_mlp(
            self.input_dim,
            hidden_dims,
            output_dim=self.fast_ctx_dim,
        )
        self.output_norm: nn.LayerNorm | None = (
            nn.LayerNorm(self.fast_ctx_dim, elementwise_affine=False)
            if self.latent_norm == "layernorm"
            else None
        )
        if self.latent_norm == "tanh":
            last = self.mlp[-1]
            assert isinstance(last, nn.Linear)
            nn.init.uniform_(last.weight, -0.05, 0.05)
            nn.init.zeros_(last.bias)

    def proc(self, action: torch.Tensor) -> torch.Tensor:
        """Map raw policy output to joint target scale (identical to ``Dynamics.proc``)."""
        return action * self.action_scale + self.action_offset

    def forward(
        self,
        rep_state: torch.Tensor,
        action: torch.Tensor,
        z_slow: torch.Tensor,
        z_fast: torch.Tensor,
    ) -> torch.Tensor:
        state_norm = self.state_normalizer(rep_state)
        action_norm = self.action_normalizer(self.proc(action))
        x = torch.cat([state_norm, action_norm, z_slow, z_fast], dim=-1)
        with torch.autocast("cuda", torch.bfloat16, enabled=x.is_cuda):
            raw = self.mlp(x).float()
        if self.output_norm is not None:
            return self.output_norm(raw)
        if self.latent_bound > 0.0:
            return self.latent_bound * torch.tanh(raw / self.latent_bound)
        return raw

    def normalizers(self) -> list[_CudaGraphNormalization]:
        return [self.state_normalizer, self.action_normalizer]
