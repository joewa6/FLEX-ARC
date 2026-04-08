from __future__ import annotations

from pathlib import Path

from flex_arc.utils.serialization import write_json


def write_report(path: str | Path, title: str, payload: dict) -> None:
    write_json(path, {"title": title, **payload})

