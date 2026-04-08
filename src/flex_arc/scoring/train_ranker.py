from __future__ import annotations

from pathlib import Path

from flex_arc.scoring.candidate_ranker import CandidateFeatureConfig, CandidateRanker
from flex_arc.utils.serialization import write_json


def initialize_candidate_ranker(output_dir: str | Path = "outputs/runs/candidate_ranker") -> dict:
    ranker = CandidateRanker(CandidateFeatureConfig())
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"status": "initialized", "parameters": sum(p.numel() for p in ranker.parameters())}
    write_json(out / "summary.json", summary)
    return summary
