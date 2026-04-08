from __future__ import annotations

from flex_arc.controller.types import ControllerAction, ControllerState


class LearnedController:
    def __init__(self, input_dim: int = 16, hidden_dim: int = 64) -> None:
        import torch
        from torch import nn

        self.actions = list(ControllerAction)
        self.model = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, len(self.actions)))
        self._torch = torch

    def featurize(self, state: ControllerState):
        values = [
            state.parse_uncertainty,
            max(state.schema_scores or [0.0]),
            max(state.trace_retrieval_scores or [0.0]),
            float(len(state.consistency_failures)),
            float(len(state.revision_history)),
            state.compactness,
            state.novelty,
        ]
        values.extend([0.0] * (16 - len(values)))
        return self._torch.tensor(values[:16], dtype=self._torch.float32)

    def decide(self, state: ControllerState) -> ControllerAction:
        with self._torch.no_grad():
            idx = int(self.model(self.featurize(state)).argmax().item())
        return self.actions[idx]

