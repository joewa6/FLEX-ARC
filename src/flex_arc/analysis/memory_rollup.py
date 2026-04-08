from __future__ import annotations

from pathlib import Path
from typing import Any

from flex_arc.memory.episode_store import EpisodeStore
from flex_arc.memory.schema_stats import SchemaStatsStore
from flex_arc.memory.trace_fragments import TraceFragmentStore
from flex_arc.utils.serialization import write_json


def write_memory_rollup(memory_output_root: str | Path = "outputs/memory", output: str | Path = "outputs/continual/reports/memory_rollup.json") -> Path:
    root = Path(memory_output_root)
    episode_path = root / "episodes" / "episodes.jsonl"
    schema_path = root / "schema_stats" / "schema_stats.jsonl"
    fragment_path = root / "trace_fragments" / "trace_fragments.jsonl"
    episodes = EpisodeStore(episode_path).all() if episode_path.exists() else []
    schemas = SchemaStatsStore(schema_path).all() if schema_path.exists() else []
    fragments = TraceFragmentStore(fragment_path).all() if fragment_path.exists() else []
    payload: dict[str, Any] = {
        "episode_count": len(episodes),
        "schema_count": len(schemas),
        "trace_fragment_count": len(fragments),
        "solved_episode_count": sum(1 for record in episodes if record.solved),
        "dead_copy_episode_count": sum(1 for record in episodes if record.dead_copy),
        "fallback_episode_count": sum(1 for record in episodes if record.fallback),
        "top_schemas": [stats.to_dict() for stats in sorted(schemas, key=lambda s: (s.solved_count, s.average_consistency), reverse=True)[:20]],
        "promoted_fragments": [fragment.to_dict() for fragment in TraceFragmentStore(fragment_path).promoted() if fragment_path.exists()],
    }
    output = Path(output)
    write_json(output, payload)
    return output
