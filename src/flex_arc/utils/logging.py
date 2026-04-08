from __future__ import annotations

import csv
import datetime as dt
import uuid
from pathlib import Path
from typing import Any

from flex_arc.utils.config import save_yaml
from flex_arc.utils.serialization import write_json


def make_run_dir(output_dir: str | Path, run_name: str) -> Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{run_name}_{uuid.uuid4().hex[:8]}"
    path = Path(output_dir) / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_summary_csv(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def persist_run_artifacts(run_dir: Path, config: dict[str, Any], metrics: dict[str, Any]) -> None:
    save_yaml(run_dir / "resolved_config.yaml", config)
    write_json(run_dir / "metrics.json", metrics)
    write_summary_csv(run_dir / "summary.csv", metrics)

