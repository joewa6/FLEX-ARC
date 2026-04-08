from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from flex_arc.utils.paths import project_root


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
        ):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve_default(ref: str, current_file: Path) -> Path:
    candidate = Path(ref)
    if not candidate.suffix:
        candidate = candidate.with_suffix(".yaml")
    if ref.startswith("."):
        return (current_file.parent / candidate).resolve()
    if ref.startswith(".."):
        return (current_file.parent / candidate).resolve()
    return (project_root() / "configs" / candidate).resolve()


def load_config(path: str | Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = (project_root() / path).resolve()
    if _seen is None:
        _seen = set()
    if path in _seen:
        return {}
    _seen.add(path)
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    defaults = data.pop("defaults", []) or []
    merged: dict[str, Any] = {}
    for ref in defaults:
        merged = deep_merge(merged, load_config(_resolve_default(str(ref), path), _seen=_seen))
    return deep_merge(merged, data)


def parse_scalar(value: str) -> Any:
    if value.lower() == "null":
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    out = copy.deepcopy(config)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must use key=value form, got {item!r}")
        key, raw_value = item.split("=", 1)
        target = out
        parts = key.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
            if not isinstance(target, dict):
                raise ValueError(f"Cannot set nested override {key!r}")
        target[parts[-1]] = parse_scalar(raw_value)
    return out


def save_yaml(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True)

