from __future__ import annotations

from pathlib import Path

from flex_arc.perception.learned import LearnedSlotObjectProposer
from flex_arc.utils.serialization import write_json


def train_perception(config: dict) -> dict:
    train_cfg = config.get("train", {})
    model_cfg = config.get("model", {})
    _ = LearnedSlotObjectProposer(
        slot_count=int(model_cfg.get("slot_count", 8)),
        hidden_dim=int(model_cfg.get("hidden_dim", 64)),
    )
    out = Path(config.get("run", {}).get("output_dir", "outputs/runs")) / "perception_training_stub"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "target": "perception",
        "epochs": train_cfg.get("epochs", 0),
        "status": "initialized_trainable_model",
        "note": "Default path uses handcrafted pseudo-labels; extend with real synthetic batches for longer runs.",
    }
    write_json(out / "summary.json", summary)
    return summary

