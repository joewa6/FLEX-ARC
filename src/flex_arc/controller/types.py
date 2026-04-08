from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ControllerAction(str, Enum):
    SWITCH_PARSE = "switch_parse"
    SWITCH_SCHEMA = "switch_schema"
    SPLICE_TRACE = "splice_trace"
    PATCH_OPERATOR = "patch_operator"
    RETUNE_PARAMS = "retune_params"
    CONTINUE_SEARCH = "continue_search"
    STOP_AND_COMMIT = "stop_and_commit"


@dataclass(frozen=True)
class ControllerState:
    parse_uncertainty: float
    schema_scores: list[float] = field(default_factory=list)
    trace_retrieval_scores: list[float] = field(default_factory=list)
    consistency_failures: list[str] = field(default_factory=list)
    revision_history: list[str] = field(default_factory=list)
    compactness: float = 0.0
    novelty: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

