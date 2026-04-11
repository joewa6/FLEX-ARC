from __future__ import annotations

from pathlib import Path
from typing import Any

def train_plan5_prior(config: dict[str, Any]) -> Path:
    from flex_arc.hypothesis.prior_training import train_hypothesis_prior

    return train_hypothesis_prior(config)
