from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class CandidateFeatureConfig:
    input_dim: int = 8
    hidden_dim: int = 32


class CandidateRanker(nn.Module):
    def __init__(self, config: CandidateFeatureConfig | None = None) -> None:
        super().__init__()
        config = config or CandidateFeatureConfig()
        self.net = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)
