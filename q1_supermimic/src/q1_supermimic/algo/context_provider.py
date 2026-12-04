"""Replaceable dynamics context provider interface for World Model and Critic.

Nominal phase uses a constant context vector; future Collective RL / Sim-to-Real
stages can plug in a HistoryContextEncoder without changing Dynamics or Runner APIs.
The Actor NEVER receives context from ContextProvider.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class ContextProvider(nn.Module, ABC):
    """Abstract provider of per-env dynamics context for World Model & Critic."""

    @property
    @abstractmethod
    def output_dim(self) -> int:
        ...

    @abstractmethod
    def get_context(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        """Return context tensor of shape ``(batch_size, output_dim)``."""
        ...


class NominalConstantContextProvider(ContextProvider):
    """Constant nominal context (zero vector of dim ``context_dim``) for nominal training."""

    def __init__(self, context_dim: int = 1, fill_value: float = 0.0) -> None:
        super().__init__()
        if context_dim < 1:
            raise ValueError(f"context_dim must be >= 1, got {context_dim}")
        self._dim = int(context_dim)
        self.register_buffer("_const", torch.full((1, self._dim), float(fill_value)))

    @property
    def output_dim(self) -> int:
        return self._dim

    def get_context(self, batch_size: int, device: torch.device | str) -> torch.Tensor:
        return self._const.to(device=device).expand(batch_size, self._dim).contiguous()
