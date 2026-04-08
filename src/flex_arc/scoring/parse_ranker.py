from __future__ import annotations


def rank_parse_summaries(summaries: list[dict]) -> list[dict]:
    return sorted(summaries, key=lambda row: row.get("parse_score", row.get("score", 0.0)), reverse=True)
