from __future__ import annotations

from pathlib import Path

from flex_arc.operators.registry import default_operator_registry
from flex_arc.utils.serialization import write_json


def train_operator_modules(config: dict) -> dict:
    registry = default_operator_registry()
    out = Path(config.get("run", {}).get("output_dir", "outputs/runs")) / "operators_training_stub"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "target": "operators",
        "operator_count": len(registry),
        "operators": sorted(registry),
        "status": "deterministic_operator_library_ready",
    }
    write_json(out / "summary.json", summary)
    return summary

