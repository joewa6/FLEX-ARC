from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from flex_arc.proposer.base import ProposedTrace


@dataclass
class LLMProgramProposer:
    enabled: bool = False

    def propose(self, *, task, parse_summary: dict[str, Any], schema_hints: list[tuple[Any, float]]) -> list[ProposedTrace]:
        if self.enabled:
            raise RuntimeError("LLM proposer is intentionally optional and not wired for local default runs.")
        return []
