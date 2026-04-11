from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


class HypothesisPriorModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 128,
        depth: int = 2,
        dropout: float = 0.1,
        failure_classes: int = 8,
        repair_classes: int = 3,
        regression_targets: int = 4,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = input_dim
        for _ in range(max(1, depth)):
            layers.append(nn.Linear(current, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            current = hidden_dim
        self.trunk = nn.Sequential(*layers)
        self.survival_head = nn.Linear(current, 1)
        self.exact_head = nn.Linear(current, 1)   # sharp exact-only binary prediction
        self.failure_head = nn.Linear(current, failure_classes)
        self.repair_head = nn.Linear(current, repair_classes)
        self.regression_head = nn.Linear(current, regression_targets)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.trunk(x)
        return {
            "survival_logits": self.survival_head(hidden).squeeze(-1),
            "exact_logits": self.exact_head(hidden).squeeze(-1),
            "failure_logits": self.failure_head(hidden),
            "repair_logits": self.repair_head(hidden),
            "regression": self.regression_head(hidden),
        }


@dataclass(frozen=True)
class PriorModelBundle:
    feature_spec: dict[str, Any]
    hidden_dim: int
    depth: int
    dropout: float
    regression_targets: list[str]
    state_dict: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_spec": self.feature_spec,
            "hidden_dim": self.hidden_dim,
            "depth": self.depth,
            "dropout": self.dropout,
            "regression_targets": self.regression_targets,
            "state_dict": self.state_dict,
        }


def build_model_from_bundle(bundle: PriorModelBundle) -> HypothesisPriorModel:
    input_dim = len(bundle.feature_spec["numeric_keys"]) + sum(
        len(bundle.feature_spec["categorical_vocab"][key]) for key in bundle.feature_spec["categorical_keys"]
    )
    model = HypothesisPriorModel(
        input_dim=input_dim,
        hidden_dim=bundle.hidden_dim,
        depth=bundle.depth,
        dropout=bundle.dropout,
        failure_classes=len(bundle.feature_spec["failure_mode_labels"]),
        repair_classes=len(bundle.feature_spec["repair_labels"]),
        regression_targets=len(bundle.regression_targets),
    )
    model.load_state_dict(bundle.state_dict)
    model.eval()
    return model
