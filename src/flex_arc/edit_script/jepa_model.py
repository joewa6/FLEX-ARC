"""
JEPA-like latent compatibility model.

Architecture
------------
DeltaEncoder   : MLP  DELTA_DIM -> hidden_dim -> latent_dim
ScriptEncoder  : MLP  SCRIPT_DIM -> hidden_dim -> latent_dim

JEPACompatibilityModel:
  - encodes delta   -> z_delta
  - encodes script  -> z_script
  - compatibility_head : MLP([z_delta, z_script, |z_delta-z_script|]) -> 1 logit
  - second_step_head   : MLP(z_delta)                                  -> 1 logit
  - order_head         : MLP([z_delta, z_script])                      -> num_orders logits
  - repair_head        : MLP([z_delta, z_script])                      -> 1 logit

All heads share the encoders, so the latent space is jointly optimized.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from flex_arc.edit_script.jepa_features import DELTA_DIM, SCRIPT_DIM

# Canonical order classes used by the order head.
# "single" = one-step task, others are two-step orders.
ORDER_CLASSES = [
    "single",
    "crop->recolor",
    "recolor->crop",
    "tile->recolor",
    "recolor->tile",
    "crop->translate",
    "translate->crop",
    "other",
]
NUM_ORDER_CLASSES = len(ORDER_CLASSES)


# ------------------------------------------------------------------ #
# Building blocks
# ------------------------------------------------------------------ #

class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeltaEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 64, latent_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _MLP(DELTA_DIM, hidden_dim, latent_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.encoder(x), dim=-1)


class ScriptEncoder(nn.Module):
    def __init__(self, hidden_dim: int = 64, latent_dim: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = _MLP(SCRIPT_DIM, hidden_dim, latent_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.normalize(self.encoder(x), dim=-1)


# ------------------------------------------------------------------ #
# Full model
# ------------------------------------------------------------------ #

class JEPACompatibilityModel(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.delta_encoder  = DeltaEncoder(hidden_dim, latent_dim, dropout)
        self.script_encoder = ScriptEncoder(hidden_dim, latent_dim, dropout)

        # compatibility: concat [z_d, z_s, |z_d - z_s|] -> 1
        self.compatibility_head = _MLP(latent_dim * 3, hidden_dim, 1, dropout)

        # second_step: z_delta only -> 1
        self.second_step_head = _MLP(latent_dim, hidden_dim // 2, 1, dropout)

        # order: [z_d, z_s] -> num_orders
        self.order_head = _MLP(latent_dim * 2, hidden_dim, NUM_ORDER_CLASSES, dropout)

        # repair_helpful: [z_d, z_s] -> 1
        self.repair_head = _MLP(latent_dim * 2, hidden_dim // 2, 1, dropout)

    def encode(
        self,
        delta_vec: torch.Tensor,
        script_vec: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_delta  = self.delta_encoder(delta_vec)
        z_script = self.script_encoder(script_vec)
        return z_delta, z_script

    def forward(
        self,
        delta_vec: torch.Tensor,
        script_vec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        z_delta, z_script = self.encode(delta_vec, script_vec)
        diff = (z_delta - z_script).abs()

        compat_logits      = self.compatibility_head(torch.cat([z_delta, z_script, diff], dim=-1)).squeeze(-1)
        second_step_logits = self.second_step_head(z_delta).squeeze(-1)
        order_logits       = self.order_head(torch.cat([z_delta, z_script], dim=-1))
        repair_logits      = self.repair_head(torch.cat([z_delta, z_script], dim=-1)).squeeze(-1)

        return {
            "compat_logits":       compat_logits,       # (B,)
            "second_step_logits":  second_step_logits,  # (B,)
            "order_logits":        order_logits,         # (B, NUM_ORDER_CLASSES)
            "repair_logits":       repair_logits,        # (B,)
            "z_delta":             z_delta,              # (B, latent_dim)
            "z_script":            z_script,             # (B, latent_dim)
        }

    # ---------------------------------------------------------------- #
    # Serialization helpers
    # ---------------------------------------------------------------- #

    def save(self, path: Path, spec: dict[str, Any]) -> None:
        path = Path(path)
        torch.save({"state_dict": self.state_dict(), "spec": spec}, path)

    @classmethod
    def load(cls, path: Path) -> tuple["JEPACompatibilityModel", dict[str, Any]]:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        spec = ckpt["spec"]
        model = cls(
            hidden_dim=spec.get("hidden_dim", 64),
            latent_dim=spec.get("latent_dim", 32),
            dropout=spec.get("dropout", 0.1),
        )
        model.load_state_dict(ckpt["state_dict"])
        return model, spec


def build_model(config: dict[str, Any]) -> JEPACompatibilityModel:
    jepa_cfg = config.get("jepa", {})
    return JEPACompatibilityModel(
        hidden_dim=int(jepa_cfg.get("hidden_dim", 64)),
        latent_dim=int(jepa_cfg.get("latent_dim", 32)),
        dropout=float(jepa_cfg.get("dropout", 0.1)),
    )


def order_class_index(preferred_order: str) -> int:
    try:
        return ORDER_CLASSES.index(preferred_order)
    except ValueError:
        return ORDER_CLASSES.index("other")
