from __future__ import annotations

from pathlib import Path

from flex_arc.controller.learned import LearnedController
from flex_arc.utils.serialization import write_json


def train_controller(config: dict) -> dict:
    _ = LearnedController(hidden_dim=int(config.get("model", {}).get("controller_hidden_dim", 64)))
    out = Path(config.get("run", {}).get("output_dir", "outputs/runs")) / "controller_training_stub"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "target": "controller",
        "status": "initialized_trainable_controller",
        "actions": [
            "switch_parse",
            "switch_schema",
            "splice_trace",
            "patch_operator",
            "retune_params",
            "continue_search",
            "stop_and_commit",
        ],
    }
    write_json(out / "summary.json", summary)
    return summary

