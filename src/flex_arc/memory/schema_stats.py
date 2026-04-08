from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from flex_arc.memory.episode_store import EpisodeRecord
from flex_arc.utils.serialization import read_jsonl, write_jsonl


@dataclass
class SchemaStats:
    schema_id: str
    attempted_count: int = 0
    solved_count: int = 0
    near_miss_count: int = 0
    consistency_sum: float = 0.0
    compactness_sum: float = 0.0
    dead_copy_count: int = 0
    fallback_count: int = 0
    failure_tags: dict[str, int] = field(default_factory=dict)
    trace_families: dict[str, int] = field(default_factory=dict)

    @property
    def average_consistency(self) -> float:
        return self.consistency_sum / max(1, self.attempted_count)

    @property
    def average_compactness(self) -> float:
        return self.compactness_sum / max(1, self.attempted_count)

    @property
    def average_dead_copy_rate(self) -> float:
        return self.dead_copy_count / max(1, self.attempted_count)

    @property
    def average_fallback_rate(self) -> float:
        return self.fallback_count / max(1, self.attempted_count)

    def update(self, record: EpisodeRecord, *, near_miss_threshold: float = 0.5) -> None:
        self.attempted_count += 1
        self.solved_count += int(record.solved)
        self.near_miss_count += int(not record.solved and record.train_consistency >= near_miss_threshold)
        self.consistency_sum += record.train_consistency
        self.compactness_sum += record.compactness
        self.dead_copy_count += int(record.dead_copy)
        self.fallback_count += int(record.fallback)
        if record.failure_tag:
            self.failure_tags[record.failure_tag] = self.failure_tags.get(record.failure_tag, 0) + 1
        family = record.trace_id.split("_", 1)[0]
        self.trace_families[family] = self.trace_families.get(family, 0) + 1

    def to_dict(self) -> dict:
        data = asdict(self)
        data.update(
            {
                "average_consistency": self.average_consistency,
                "average_compactness": self.average_compactness,
                "average_dead_copy_rate": self.average_dead_copy_rate,
                "average_fallback_rate": self.average_fallback_rate,
            }
        )
        return data


class SchemaStatsStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.stats: dict[str, SchemaStats] = {}
        if self.path.exists():
            self.load()

    def update(self, record: EpisodeRecord) -> SchemaStats:
        stats = self.stats.setdefault(record.schema_id, SchemaStats(record.schema_id))
        stats.update(record)
        return stats

    def all(self) -> list[SchemaStats]:
        return list(self.stats.values())

    def leaderboard(self) -> list[SchemaStats]:
        return sorted(self.stats.values(), key=lambda item: (item.solved_count, item.average_consistency), reverse=True)

    def rebuild(self, records: list[EpisodeRecord]) -> None:
        self.stats = {}
        for record in records:
            self.update(record)

    def save(self) -> None:
        write_jsonl(self.path, [stats.to_dict() for stats in self.stats.values()])

    def load(self) -> None:
        self.stats = {}
        for row in read_jsonl(self.path):
            stats = SchemaStats(
                schema_id=row["schema_id"],
                attempted_count=int(row.get("attempted_count", 0)),
                solved_count=int(row.get("solved_count", 0)),
                near_miss_count=int(row.get("near_miss_count", 0)),
                consistency_sum=float(row.get("consistency_sum", 0.0)),
                compactness_sum=float(row.get("compactness_sum", 0.0)),
                dead_copy_count=int(row.get("dead_copy_count", 0)),
                fallback_count=int(row.get("fallback_count", 0)),
                failure_tags=dict(row.get("failure_tags", {})),
                trace_families=dict(row.get("trace_families", {})),
            )
            self.stats[stats.schema_id] = stats


def aggregate_failure_tags(records: list[EpisodeRecord]) -> dict[str, int]:
    counts = Counter(record.failure_tag or "none" for record in records)
    return dict(counts)
