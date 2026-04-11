from __future__ import annotations

from pathlib import Path
from typing import Any

from flex_arc.hypothesis.falsification_dataset import build_falsification_dataset
from flex_arc.utils.serialization import read_jsonl, write_jsonl


def build_plan5_dataset(config: dict[str, Any]) -> Path:
    result = build_falsification_dataset(config)
    output_override = config.get("hypothesis", {}).get("dataset_output_path")
    if output_override:
        rows = read_jsonl(result.candidates_path)
        write_jsonl(output_override, rows)
        return Path(output_override)
    return result.candidates_path
