from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PrimitiveEdit:
    edit: str
    params: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ComponentCorrespondence:
    input_index: int
    output_index: int
    score: float
    input_color: int
    output_color: int
    input_area: int
    output_area: int
    input_bbox: list[int]
    output_bbox: list[int]
    translation: dict[str, int]
    shape_equal: bool
    area_equal: bool
    color_equal: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairEditScript:
    task_id: str
    pair_index: int
    edits: list[PrimitiveEdit]
    source: str
    exact: bool
    script_signature: str
    next_edit: str
    correspondences: list[ComponentCorrespondence] = field(default_factory=list)
    invariants: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "pair_index": self.pair_index,
            "edits": [edit.to_dict() for edit in self.edits],
            "source": self.source,
            "exact": self.exact,
            "script_signature": self.script_signature,
            "next_edit": self.next_edit,
            "correspondences": [item.to_dict() for item in self.correspondences],
            "invariants": self.invariants,
            "diagnostics": self.diagnostics,
        }
