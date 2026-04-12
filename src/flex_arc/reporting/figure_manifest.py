"""Figure manifest: tracks all generated figures for a report."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FigureEntry:
    path: Path
    title: str
    section: str
    description: str = ""


@dataclass
class FigureManifest:
    run_id: str
    entries: list[FigureEntry] = field(default_factory=list)

    def add(self, path: Path, title: str, section: str, description: str = "") -> None:
        self.entries.append(FigureEntry(path=path, title=title, section=section, description=description))

    def by_section(self) -> dict[str, list[FigureEntry]]:
        out: dict[str, list[FigureEntry]] = {}
        for e in self.entries:
            out.setdefault(e.section, []).append(e)
        return out

    def save(self, path: Path) -> None:
        data = {
            "run_id": self.run_id,
            "figures": [
                {"path": str(e.path), "title": e.title, "section": e.section, "description": e.description}
                for e in self.entries
            ]
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "FigureManifest":
        data = json.loads(path.read_text())
        m = cls(run_id=data["run_id"])
        for fig in data.get("figures", []):
            m.add(Path(fig["path"]), fig["title"], fig["section"], fig.get("description", ""))
        return m
