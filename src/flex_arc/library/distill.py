from __future__ import annotations

from flex_arc.memory.episode_store import EpisodeRecord
from flex_arc.library.fragments import LibraryFragment


def fragment_key(record: EpisodeRecord) -> str:
    ops = "->".join(node.operator for node in record.trace_graph.nodes)
    return f"{record.schema_id}:{ops}"


def distill_fragment(record: EpisodeRecord) -> LibraryFragment | None:
    if record.dead_copy or record.fallback:
        return None
    if record.train_consistency <= 0.0:
        return None
    ops = "->".join(node.operator for node in record.trace_graph.nodes)
    fragment = LibraryFragment(fragment_key(record), record.trace_graph, ops)
    fragment.schemas.add(record.schema_id)
    fragment.source_task_ids.add(record.task_id)
    fragment.usage_count = 1
    fragment.success_count = int(record.solved)
    fragment.metadata = {"train_consistency": record.train_consistency}
    return fragment


def promote_fragments(records: list[EpisodeRecord], *, threshold: int = 3) -> list[LibraryFragment]:
    fragments: dict[str, LibraryFragment] = {}
    for record in records:
        fragment = distill_fragment(record)
        if fragment is None:
            continue
        existing = fragments.setdefault(fragment.fragment_id, fragment)
        if existing is not fragment:
            existing.schemas.update(fragment.schemas)
            existing.source_task_ids.update(fragment.source_task_ids)
            existing.usage_count += 1
            existing.success_count += fragment.success_count
    promoted = []
    for fragment in fragments.values():
        if len(fragment.source_task_ids) >= threshold:
            fragment.metadata["promoted"] = True
            promoted.append(fragment)
    return promoted
