from __future__ import annotations

from dataclasses import dataclass

from flex_arc.memory.episode_store import EpisodeRecord


@dataclass(frozen=True)
class WriteGateConfig:
    min_consistency: float = 0.25
    margin: float = 0.05
    delta_consistency: float = 0.1
    max_trace_len: int = 6
    poor_compactness: float = 6.0
    frozen_splits: tuple[str, ...] = ("validation", "train_checkpoint_val", "public_evaluation")
    allow_unsolved_nonfallback: bool = True


@dataclass(frozen=True)
class WriteDecision:
    accepted: bool
    reason: str
    score: float


def score_episode(record: EpisodeRecord) -> tuple[float, dict[str, float]]:
    compactness_bonus = 1.0 / max(1.0, record.compactness)
    solve_flag = 1.0 if record.solved else 0.0
    dead_copy = 1.0 if record.dead_copy else 0.0
    fallback = 1.0 if record.fallback else 0.0
    special_case_penalty = 0.0
    if record.metadata.get("special_case"):
        special_case_penalty = 1.0
    score = (
        3.0 * record.train_consistency
        + 2.0 * solve_flag
        + 0.25 * compactness_bonus
        - 1.0 * dead_copy
        - 0.5 * fallback
        - 0.25 * special_case_penalty
    )
    return score, {
        "train_consistency": record.train_consistency,
        "solve_flag": solve_flag,
        "compactness_bonus": compactness_bonus,
        "dead_copy": dead_copy,
        "fallback": fallback,
        "special_case_penalty": special_case_penalty,
    }


def should_write_episode(
    record: EpisodeRecord,
    *,
    previous_best: EpisodeRecord | None = None,
    config: WriteGateConfig | None = None,
) -> WriteDecision:
    config = config or WriteGateConfig()
    score, _ = score_episode(record)
    previous_score = previous_best.score if previous_best else float("-inf")
    trace_len = len(record.trace_graph.nodes)
    if record.split in config.frozen_splits:
        return WriteDecision(False, "frozen_validation_split", score)
    if record.dead_copy and not record.solved:
        return WriteDecision(False, "dead_copy_unsolved", score)
    if record.train_consistency < config.min_consistency:
        return WriteDecision(False, "below_min_consistency", score)
    if trace_len > config.max_trace_len and record.compactness > config.poor_compactness:
        return WriteDecision(False, "long_poor_compactness_trace", score)
    if previous_best and score <= previous_score + config.margin:
        consistency_delta = record.train_consistency - previous_best.train_consistency
        fallback_avoided = previous_best.fallback and not record.fallback
        if not record.solved and consistency_delta < config.delta_consistency and not fallback_avoided:
            return WriteDecision(False, "no_material_improvement", score)
    if not record.solved and record.fallback and not config.allow_unsolved_nonfallback:
        return WriteDecision(False, "unsolved_fallback", score)
    if not record.solved and record.fallback:
        return WriteDecision(False, "fallback_unsolved", score)
    return WriteDecision(True, "accepted", score)
