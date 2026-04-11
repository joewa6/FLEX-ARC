from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from flex_arc.teacher.types import TeacherHypothesis, TeacherRequest


class ExternalTeacherAdapter:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config
        self._top_k = int(config.get("top_k", 32))
        self._command = str(config.get("command", "")).strip()
        self._candidates_path = str(config.get("candidates_path", "")).strip()

    def name(self) -> str:
        return "external_teacher"

    def is_available(self) -> bool:
        return bool(self._command or self._candidates_path)

    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]:
        raw_items: list[dict[str, Any]] = []
        if self._candidates_path:
            path = Path(self._candidates_path.format(task_id=request.task_id))
            if path.is_file():
                if path.suffix == ".jsonl":
                    raw_items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                else:
                    payload = json.loads(path.read_text())
                    raw_items = payload if isinstance(payload, list) else payload.get("candidates", [])
        elif self._command:
            completed = subprocess.run(
                self._command,
                input=json.dumps(request.to_dict()),
                text=True,
                shell=True,
                check=True,
                capture_output=True,
            )
            stdout = completed.stdout.strip()
            if stdout:
                if stdout.startswith("["):
                    raw_items = json.loads(stdout)
                else:
                    raw_items = [json.loads(line) for line in stdout.splitlines() if line.strip()]

        hypotheses: list[TeacherHypothesis] = []
        for raw in raw_items[: self._top_k]:
            hypothesis = self._parse_hypothesis(raw)
            if hypothesis is not None:
                hypotheses.append(hypothesis)
        return hypotheses

    def _parse_hypothesis(self, raw: dict[str, Any]) -> TeacherHypothesis | None:
        required = {
            "template_family",
            "template_type",
            "operator_graph",
            "binding_rule_type",
            "binding_params",
            "composition_depth",
            "expected_output_shape_behavior",
            "source_perspective",
        }
        if not required.issubset(raw):
            return None
        try:
            return TeacherHypothesis(
                source=self.name(),
                source_perspective=str(raw.get("source_perspective", "identity")),
                teacher_hypothesis_id=str(raw.get("teacher_hypothesis_id", raw.get("id", "external_unknown"))),
                template_family=str(raw["template_family"]),
                template_type=str(raw["template_type"]),
                operator_graph=dict(raw["operator_graph"]),
                binding_rule_type=str(raw["binding_rule_type"]),
                binding_params=dict(raw.get("binding_params", {})),
                composition_depth=int(raw.get("composition_depth", 0)),
                global_or_local=str(raw.get("global_or_local", "global")),
                expected_output_shape_behavior=str(raw["expected_output_shape_behavior"]),
                uses_object_correspondence=bool(raw.get("uses_object_correspondence", False)),
                uses_subset_selection=bool(raw.get("uses_subset_selection", False)),
                uses_motif_extraction=bool(raw.get("uses_motif_extraction", False)),
                confidence=float(raw.get("external_confidence", raw.get("confidence", 0.0))),
                notes=str(raw.get("notes", "external teacher candidate")),
                raw_teacher_payload=dict(raw),
            )
        except Exception:
            return None
