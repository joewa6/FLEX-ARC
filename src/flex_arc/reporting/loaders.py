"""Artifact loaders for FELIX run directories."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RunArtifacts:
    run_dir: Path
    run_id: str
    metrics: dict[str, Any]
    predictions: list[dict]
    search_rows: list[dict]
    prior_usage: list[dict]
    repair_rows: list[dict]
    source_mix: list[dict]
    family_mix: list[dict]
    novelty_rows: list[dict]
    teacher_candidates: list[dict]
    script_metrics: dict[str, Any]


def _load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def load_run(run_dir: Path) -> RunArtifacts:
    d = Path(run_dir)
    run_id = d.name
    metrics = _load_json(d / "metrics.json") or _load_json(d / "summary.json")
    predictions = _load_jsonl(d / "predictions.jsonl")
    search_rows = (_load_jsonl(d / "search_summary.jsonl")
                   or _load_jsonl(d / "hypothesis_ranked.jsonl")
                   or _load_jsonl(d / "falsification_summary.jsonl"))
    prior_usage = _load_jsonl(d / "prior_usage.jsonl")
    repair_rows = _load_jsonl(d / "repair_summary.jsonl")
    source_mix = _load_jsonl(d / "source_mix.jsonl")
    family_mix = _load_jsonl(d / "family_mix.jsonl")
    novelty_rows = _load_jsonl(d / "novelty_summary.jsonl")
    teacher_candidates = _load_jsonl(d / "teacher_candidates_ranked.jsonl")
    script_metrics = _load_json(d / "script_model_metrics.json")
    return RunArtifacts(
        run_dir=d, run_id=run_id, metrics=metrics, predictions=predictions,
        search_rows=search_rows, prior_usage=prior_usage, repair_rows=repair_rows,
        source_mix=source_mix, family_mix=family_mix, novelty_rows=novelty_rows,
        teacher_candidates=teacher_candidates, script_metrics=script_metrics,
    )
