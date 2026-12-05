"""E2: small independent causal TCN base-velocity estimator (NOT sharing weights with V3 encoders).

Input: causal window of L frames of the V3 97D raw sensor contract at 50 Hz
       [g_b(AHRS) 3, gyro 3, q-q_def 22, dq 22, last_action 22, motor torque (ctrl-interval mean) 22,
        IMU specific force 3]. NO command, NO GT velocity/friction/mass.
Output: v_b (3) + per-axis log-variance (3) + per-foot contact logits (2).
Training targets (sim GT) are used ONLY for supervision.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .data import SUB, ctrl_index


def build_e2_frames(inp: dict, default_joint_pos: torch.Tensor, use_torque: bool = True) -> torch.Tensor:
    """(B,TS,...) substep inputs -> (B,T,97) or (B,T,75) control-rate frames."""
    B, TS = inp["q"].shape[:2]
    T = TS // SUB
    ci = ctrl_index(T)
    down = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64)
    g_b = (inp["R_ahrs"][:, ci].transpose(-1, -2) @ down).squeeze(-1)
    parts = [g_b, inp["gyro"][:, ci], inp["q"][:, ci] - default_joint_pos.to(torch.float64),
             inp["dq"][:, ci], inp["action"]]
    if use_torque:
        tau = inp["tau"].reshape(B, T, SUB, 22).mean(2)
        parts.append(tau)
    parts.append(inp["acc"][:, ci])
    return torch.cat(parts, -1).float()


def episode_start_index(reset_ctrl: torch.Tensor) -> torch.Tensor:
    """(B,T) bool -> (B,T) index of the first frame of the episode containing each frame."""
    B, T = reset_ctrl.shape
    idx = torch.arange(T).expand(B, T)
    marked = torch.where(reset_ctrl, idx, torch.zeros_like(idx))
    marked[:, 0] = 0
    return torch.cummax(marked, dim=1).values


def gather_windows(frames: torch.Tensor, start: torch.Tensor, b: torch.Tensor, t: torch.Tensor, L: int) -> torch.Tensor:
    """Causal windows (N,L,D) ending at (b,t); frames before the episode start are padded with the
    first valid frame (same convention as V3 history warm-start)."""
    offs = torch.arange(-L + 1, 1, device=frames.device)
    tt = t[:, None] + offs[None]
    tt = torch.maximum(tt, start[b, t][:, None])
    return frames[b[:, None], tt]


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


@dataclass
class E2Cfg:
    window: int = 32
    in_dim: int = 97
    channels: int = 64
    kernel: int = 3
    dilations: tuple = (1, 2, 4, 8)


class E2VelocityTCN(nn.Module):
    version = "E2-tcn-0.1"

    def __init__(self, cfg: E2Cfg):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("mu", torch.zeros(cfg.in_dim))
        self.register_buffer("sd", torch.ones(cfg.in_dim))
        layers, c = [], cfg.in_dim
        for d in cfg.dilations:
            layers += [CausalConv(c, cfg.channels, cfg.kernel, d), nn.SiLU()]
            c = cfg.channels
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(cfg.channels, 64), nn.SiLU(), nn.Linear(64, 8))

    def forward(self, win: torch.Tensor):
        x = ((win - self.mu) / self.sd).transpose(1, 2)
        h = self.tcn(x)[..., -1]
        o = self.head(h)
        return o[:, :3], o[:, 3:6].clamp(-10, 4), o[:, 6:8]
