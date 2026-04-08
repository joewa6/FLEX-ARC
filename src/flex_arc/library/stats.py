from __future__ import annotations

from collections import Counter

from flex_arc.library.fragments import LibraryFragment


def fragment_histogram(fragments: list[LibraryFragment]) -> dict[str, int]:
    return dict(Counter(fragment.operator_signature for fragment in fragments))
