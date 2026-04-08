from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def grid_exact(pred: list[list[int]], target: list[list[int]] | None) -> bool:
    return target is not None and pred == target


@dataclass
class MetricAccumulator:
    total_tasks: int = 0
    solved_tasks: int = 0
    total_tests: int = 0
    exact_tests: int = 0
    train_consistency_sum: float = 0.0
    search_steps_sum: int = 0
    revisions_sum: int = 0
    parse_switches_sum: int = 0
    schema_switches_sum: int = 0
    trace_reuse_sum: int = 0
    compactness_sum: float = 0.0
    retrieval_hits_sum: int = 0
    schema_retrieval_sum: int = 0
    memory_updates_sum: int = 0
    fallback_trace_sum: int = 0
    copy_trace_sum: int = 0
    dead_copy_trace_sum: int = 0
    candidate_count_sum: int = 0
    nonfallback_candidate_sum: int = 0

    def add(self, task_row: dict[str, Any]) -> None:
        self.total_tasks += 1
        self.solved_tasks += int(task_row["task_solved"])
        self.total_tests += task_row["num_tests"]
        self.exact_tests += task_row["exact_tests"]
        self.train_consistency_sum += task_row.get("train_consistency", 0.0)
        self.search_steps_sum += task_row.get("search_steps", 0)
        self.revisions_sum += task_row.get("revisions", 0)
        self.parse_switches_sum += task_row.get("parse_switches", 0)
        self.schema_switches_sum += task_row.get("schema_switches", 0)
        self.trace_reuse_sum += task_row.get("trace_reuse", 0)
        self.compactness_sum += task_row.get("compactness", 0.0)
        self.retrieval_hits_sum += task_row.get("retrieval_hits", 0)
        self.schema_retrieval_sum += task_row.get("schema_retrieval_count", 0)
        self.memory_updates_sum += task_row.get("memory_updates", 0)
        self.fallback_trace_sum += int(task_row.get("fallback_trace", False))
        self.copy_trace_sum += int(task_row.get("copy_trace", False))
        self.dead_copy_trace_sum += int(task_row.get("dead_copy_trace", False))
        self.candidate_count_sum += int(task_row.get("candidate_count", 0))
        self.nonfallback_candidate_sum += int(task_row.get("nonfallback_candidate_count", 0))

    def compute(self) -> dict[str, Any]:
        n = max(1, self.total_tasks)
        tests = max(1, self.total_tests)
        return {
            "total_tasks": self.total_tasks,
            "exact_task_solve_rate": self.solved_tasks / n,
            "exact_train_pair_consistency_rate": self.train_consistency_sum / n,
            "final_test_accuracy": self.exact_tests / tests,
            "average_search_steps": self.search_steps_sum / n,
            "revisions_per_solved_task": self.revisions_sum / max(1, self.solved_tasks),
            "parse_switch_frequency": self.parse_switches_sum / n,
            "schema_switch_frequency": self.schema_switches_sum / n,
            "trace_reuse_rate": self.trace_reuse_sum / n,
            "compactness_score": self.compactness_sum / n,
            "retrieval_hit_rate": self.retrieval_hits_sum / n,
            "schema_retrieval_count": self.schema_retrieval_sum / n,
            "memory_update_rate": self.memory_updates_sum / n,
            "fallback_trace_rate": self.fallback_trace_sum / n,
            "copy_trace_rate": self.copy_trace_sum / n,
            "dead_copy_trace_rate": self.dead_copy_trace_sum / n,
            "average_candidate_count": self.candidate_count_sum / n,
            "average_nonfallback_candidate_count": self.nonfallback_candidate_sum / n,
        }
