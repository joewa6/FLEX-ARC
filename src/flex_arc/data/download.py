from __future__ import annotations

import subprocess
from pathlib import Path

from flex_arc.utils.paths import ensure_dir

DATASET_REPOS = {
    "arc_agi_1": "https://github.com/fchollet/ARC-AGI.git",
    "arc_agi_2": "https://github.com/arcprize/ARC-AGI-2.git",
}


def download_dataset(dataset: str, raw_root: str | Path = "data/raw", *, update: bool = True) -> Path:
    if dataset not in DATASET_REPOS:
        raise ValueError(f"Unknown dataset {dataset!r}. Expected one of {sorted(DATASET_REPOS)}")
    raw_root = ensure_dir(raw_root)
    target = raw_root / dataset
    if target.exists():
        if update and (target / ".git").exists():
            subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], check=True)
        return target
    subprocess.run(["git", "clone", "--depth", "1", DATASET_REPOS[dataset], str(target)], check=True)
    return target

