"""Causal TCN History Context Encoder for Fleet-ready Q1 SuperMimic V1.

Consumes a 50 Hz causal sensor history window ``[B, T=64, 97]`` plus a boolean/float
validity mask ``[B, T=64]`` and outputs a continuous dynamics latent ``z_dyn [B, 16]``.

Single-frame 97-D feature layout (strictly deployable, zero future / zero privileged info):
  [0:3]   projected_gravity_b (3)
  [3:6]   base_ang_vel_b (3)
  [6:28]  joint_pos - default_joint_pos (22)
  [28:50] joint_vel (22)
  [50:72] prev_executed_action (22)
  [72:94] motor_torque (22)          -- toggleable via ``use_motor_torque``
  [94:97] imu_lin_acc (3)            -- toggleable via ``use_imu_accel``
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from supermimic.models import _CudaGraphNormalization

Q1_ENCODER_PROPRIO_DIM = 72
Q1_ENCODER_TORQUE_DIM = 22
Q1_ENCODER_IMU_ACC_DIM = 3
Q1_ENCODER_FRAME_DIM = Q1_ENCODER_PROPRIO_DIM + Q1_ENCODER_TORQUE_DIM + Q1_ENCODER_IMU_ACC_DIM  # 97


@dataclass
class HistoryEncoderCfg:
    """Configuration for the causal TCN History Context Encoder."""

    enabled: bool = False
    history_length: int = 64
    input_dim: int = Q1_ENCODER_FRAME_DIM
    latent_dim: int = 16
    channels: int = 64
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    latent_bound: float = 4.0  # soft safety bound 4*tanh(raw/4); linear in [-2, 2]

    # Independent hardware adaptation switches (allow zeroing unverified real-robot channels)
    use_motor_torque: bool = True
    use_imu_accel: bool = True

    # Context temporal sample-and-hold interval (control steps @ 50 Hz; 24 steps = 0.48 s)
    context_update_interval_steps: int = 24
    # Fraction of Actor imagination starts drawn preferentially from context refresh anchors
    policy_anchor_sample_prob: float = 0.85

    # Sensor measurement noise (applied identically in real collection & WM/policy history windows)
    torque_noise_std: float = 0.25      # Nm Gaussian noise (~0.7-1.1% of effort limit)
    imu_acc_noise_std: float = 0.15     # m/s^2 Gaussian noise (typical MEMS accelerometer @ 50 Hz)

    @property
    def receptive_field(self) -> int:
        """Exact causal receptive field in frames (stem k + sum of dilated residual blocks)."""
        rf = self.kernel_size  # stem Conv1d(d=1)
        for d in self.dilations:
            rf += (self.kernel_size - 1) * d
        return rf


class _CausalConv1d(nn.Module):
    """Strictly causal 1D convolution using explicit left-only padding."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class _ChannelLayerNorm(nn.Module):
    """Per-timestep LayerNorm over channel dim C on ``(B, C, T)`` tensors (strictly causal!)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _CausalResBlock(nn.Module):
    """Lightweight causal TCN residual block (Channel-first ``(B, C, T)``)."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = _ChannelLayerNorm(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm2 = _ChannelLayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = F.silu(self.norm2(self.conv2(h)))
        return x + h


class HistoryContextEncoder(nn.Module):
    """Causal TCN encoding ``(history [B, T, 97], valid_mask [B, T]) -> z_dyn [B, 16]``.

    Properties:
    - Receptive field with default ``k=3, dilations=(1,2,4,8,16)`` + stem ``k=3`` is
      ``3 + 2*(1+2+4+8+16) = 65 >= 64`` frames (covers the entire 64-frame window).
    - Strictly causal: frame ``t`` never sees frames ``> t``; output takes the final
      causal tap ``h[:, :, -1]``.
    - Invalid/padded cold-start frames are explicitly masked to zero after normalization
      AND signaled via a dedicated 1-channel validity indicator (``in_ch = 97 + 1 = 98``),
      so the encoder distinguishes cold-start padding from steady-state observations.
    - In-place ``_CudaGraphNormalization`` guarantees CUDA Graph capture/replay safety.
    """

    def __init__(self, cfg: HistoryEncoderCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_dim = int(cfg.input_dim)
        self.latent_dim = int(cfg.latent_dim)
        self.history_length = int(cfg.history_length)
        self.latent_bound = float(cfg.latent_bound)

        if cfg.receptive_field < cfg.history_length:
            raise ValueError(
                f"TCN receptive field ({cfg.receptive_field}) must cover "
                f"history_length ({cfg.history_length})"
            )

        self.input_normalizer = _CudaGraphNormalization(self.input_dim)

        # Static feature-enable mask for optional hardware channel ablations
        feat_mask = torch.ones(self.input_dim, dtype=torch.float32)
        if not cfg.use_motor_torque:
            feat_mask[Q1_ENCODER_PROPRIO_DIM : Q1_ENCODER_PROPRIO_DIM + Q1_ENCODER_TORQUE_DIM] = 0.0
        if not cfg.use_imu_accel:
            feat_mask[Q1_ENCODER_PROPRIO_DIM + Q1_ENCODER_TORQUE_DIM :] = 0.0
        self.register_buffer("feature_mask", feat_mask)

        c = int(cfg.channels)
        self.stem = _CausalConv1d(self.input_dim + 1, c, kernel_size=cfg.kernel_size, dilation=1)
        self.stem_norm = _ChannelLayerNorm(c)
        self.blocks = nn.ModuleList(
            [_CausalResBlock(c, kernel_size=cfg.kernel_size, dilation=d) for d in cfg.dilations]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(c),
            nn.Linear(c, c),
            nn.SiLU(),
            nn.Linear(c, self.latent_dim),
        )
        # Mild final init so initial z_dyn is near zero and smoothly separates during WM training
        last = self.head[-1]
        assert isinstance(last, nn.Linear)
        nn.init.uniform_(last.weight, -0.05, 0.05)
        nn.init.zeros_(last.bias)

    @property
    def output_dim(self) -> int:
        return self.latent_dim

    def forward_sequence(
        self, history: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return causal latent sequence ``(B, T, latent_dim)`` for causality / RF testing."""
        B, T, D = history.shape
        x_n = self.input_normalizer(history) * self.feature_mask
        if valid_mask is None:
            m = torch.ones((B, T, 1), device=history.device, dtype=x_n.dtype)
        else:
            m = valid_mask.to(device=history.device, dtype=x_n.dtype).unsqueeze(-1)
            x_n = x_n * m
        # Concatenate explicit validity channel -> (B, D+1, T)
        x_in = torch.cat([x_n, m], dim=-1).transpose(1, 2).contiguous()
        h = F.silu(self.stem_norm(self.stem(x_in)))
        for blk in self.blocks:
            h = blk(h)
        h_seq = h.transpose(1, 2)  # (B, T, C)
        raw = self.head(h_seq)
        if self.latent_bound > 0.0:
            return self.latent_bound * torch.tanh(raw / self.latent_bound)
        return raw

    def forward(
        self, history: torch.Tensor, valid_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode ``(B, T, 97)`` causal history -> ``z_dyn (B, latent_dim)`` at newest frame."""
        B, T, _ = history.shape
        x_n = self.input_normalizer(history) * self.feature_mask
        if valid_mask is None:
            m = torch.ones((B, T, 1), device=history.device, dtype=x_n.dtype)
        else:
            m = valid_mask.to(device=history.device, dtype=x_n.dtype).unsqueeze(-1)
            x_n = x_n * m
        x_in = torch.cat([x_n, m], dim=-1).transpose(1, 2).contiguous()
        h = F.silu(self.stem_norm(self.stem(x_in)))
        for blk in self.blocks:
            h = blk(h)
        last_feat = h[:, :, -1]  # (B, C) — strictly depends on frames [0..T-1]
        raw = self.head(last_feat)
        if self.latent_bound > 0.0:
            return self.latent_bound * torch.tanh(raw / self.latent_bound)
        return raw

    @torch.jit.unused
    def update_normalization(self, frame: torch.Tensor) -> None:
        """Update per-channel running mean/std in-place from single-step 97-D frames ``(N, 97)``."""
        self.input_normalizer.train()
        self.input_normalizer.update(frame.reshape(-1, self.input_dim))
        self.input_normalizer.eval()
