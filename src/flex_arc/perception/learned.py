from __future__ import annotations

from flex_arc.perception.objects import ObjectWorld


class LearnedSlotObjectProposer:
    """Small trainable slot-like proposer. It returns soft masks plus a fallback handcrafted parse."""

    def __init__(self, slot_count: int = 8, hidden_dim: int = 64) -> None:
        import torch
        from torch import nn

        self.slot_count = slot_count
        self.hidden_dim = hidden_dim
        self.model = nn.Sequential(
            nn.Conv2d(10, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, slot_count, kernel_size=1),
        )
        self._torch = torch

    def forward_masks(self, grid: list[list[int]]):
        torch = self._torch
        arr = torch.tensor(grid, dtype=torch.long).unsqueeze(0)
        one_hot = torch.nn.functional.one_hot(arr, num_classes=10).permute(0, 3, 1, 2).float()
        return torch.softmax(self.model(one_hot), dim=1)[0]

    def propose(self, grid: list[list[int]]) -> list[ObjectWorld]:
        from flex_arc.perception.handcrafted import HandcraftedObjectProposer

        # The default engineering path remains deterministic; soft masks are exposed for training.
        _ = self.forward_masks(grid)
        return HandcraftedObjectProposer(max_candidate_parses=1).propose(grid)

