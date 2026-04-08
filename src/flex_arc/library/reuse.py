from __future__ import annotations

from flex_arc.library.fragments import LibraryFragment


def retrieve_fragments(fragments: list[LibraryFragment], *, schema_id: str | None = None, top_k: int = 5) -> list[LibraryFragment]:
    filtered = [fragment for fragment in fragments if schema_id is None or schema_id in fragment.schemas]
    return sorted(filtered, key=lambda item: (item.success_count, item.usage_count), reverse=True)[:top_k]
