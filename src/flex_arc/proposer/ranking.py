from __future__ import annotations

from dataclasses import dataclass

from flex_arc.proposer.verification import VerificationResult


@dataclass(frozen=True)
class RankingConfig:
    compactness_penalty: float = 0.05
    dead_copy_penalty: float = 1.0
    fallback_penalty: float = 0.75
    shape_mismatch_penalty: float = 0.25
    special_case_penalty: float = 0.25
    memory_reuse_bonus: float = 0.02


def score_candidate_explanation(result: VerificationResult, config: RankingConfig | None = None) -> float:
    config = config or RankingConfig()
    trace_id = result.candidate.metadata.get("trace_id", "")
    tags = set(result.failure_tags)
    score = 10.0 * result.exact_train_consistency
    score += 0.05 * result.candidate.proposal_score
    score -= config.compactness_penalty * result.compactness
    if trace_id == "copy" and result.exact_train_consistency < 1.0:
        score -= config.dead_copy_penalty
    if "fallback" in trace_id or "fallback_only" in tags:
        score -= config.fallback_penalty
    if "shape_mismatch" in tags:
        score -= config.shape_mismatch_penalty
    if result.candidate.metadata.get("special_case"):
        score -= config.special_case_penalty
    return score


def rank_verified_candidates(results: list[VerificationResult], config: RankingConfig | None = None) -> list[tuple[VerificationResult, float]]:
    return sorted(((result, score_candidate_explanation(result, config)) for result in results), key=lambda item: item[1], reverse=True)
