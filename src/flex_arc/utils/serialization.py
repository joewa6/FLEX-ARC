from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import orjson
except ImportError:  # pragma: no cover - exercised only without optional dependency
    orjson = None


def read_json(path: str | Path) -> Any:
    with Path(path).open("rb") as f:
        data = f.read()
    if orjson is not None:
        return orjson.loads(data)
    return json.loads(data.decode("utf-8"))


def write_json(path: str | Path, obj: Any, *, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if orjson is not None:
        option = orjson.OPT_INDENT_2 if indent else 0
        path.write_bytes(orjson.dumps(obj, option=option) + b"\n")
    else:
        path.write_text(json.dumps(obj, indent=indent, sort_keys=True) + "\n")


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for row in rows:
            if orjson is not None:
                f.write(orjson.dumps(row, option=orjson.OPT_NON_STR_KEYS))
            else:
                f.write(json.dumps(row, sort_keys=True).encode("utf-8"))
            f.write(b"\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("rb") as f:
        for line in f:
            if line.strip():
                rows.append(orjson.loads(line) if orjson is not None else json.loads(line))
    return rows
