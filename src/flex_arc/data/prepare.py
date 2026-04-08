from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

from flex_arc.data.splits import deterministic_train_validation_split
from flex_arc.data.types import ArcTask
from flex_arc.utils.paths import ensure_dir
from flex_arc.utils.serialization import read_json, write_json, write_jsonl


def _repo_root(dataset: str, raw_root: str | Path) -> Path:
    return Path(raw_root) / dataset


def _find_source_dir(repo: Path, split_name: str) -> Path:
    candidates = [
        repo / "data" / split_name,
        repo / split_name,
        repo / "arc-agi_training_challenges" if split_name == "training" else repo / "arc-agi_evaluation_challenges",
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Could not find {split_name!r} task directory under {repo}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_tasks(files: Iterable[Path], dataset: str, split: str) -> list[ArcTask]:
    tasks: list[ArcTask] = []
    for path in sorted(files):
        raw = read_json(path)
        task = ArcTask.from_arc_json(
            task_id=path.stem,
            dataset=dataset,
            split=split,
            raw=raw,
            metadata={"source_file": str(path), "sha256": _sha256(path)},
        )
        tasks.append(task)
    return tasks


def prepare_dataset(
    dataset: str,
    raw_root: str | Path = "data/raw",
    processed_root: str | Path = "data/processed",
    *,
    validation_fraction: float = 0.1,
    seed: int = 0,
    debug_limit: int | None = None,
    task_ids: list[str] | None = None,
) -> dict[str, int]:
    repo = _repo_root(dataset, raw_root)
    if not repo.exists():
        raise FileNotFoundError(f"Raw dataset not found at {repo}. Run data download first.")
    train_src = _find_source_dir(repo, "training")
    eval_src = _find_source_dir(repo, "evaluation")
    files = sorted(train_src.glob("*.json"))
    eval_files = sorted(eval_src.glob("*.json"))
    if task_ids:
        task_id_set = set(task_ids)
        files = [p for p in files if p.stem in task_id_set]
        eval_files = [p for p in eval_files if p.stem in task_id_set]
    if debug_limit is not None:
        files = files[:debug_limit]
        eval_files = eval_files[:debug_limit]
    train_files, val_files = deterministic_train_validation_split(files, validation_fraction, seed)
    out_root = ensure_dir(Path(processed_root) / dataset)
    counts = {}
    for split, split_files in {
        "train": train_files,
        "validation": val_files,
        "public_evaluation": eval_files,
    }.items():
        tasks = _load_tasks(split_files, dataset, split)
        write_jsonl(out_root / f"{split}.jsonl", [task.to_dict() for task in tasks])
        counts[split] = len(tasks)
    manifest = {
        "dataset": dataset,
        "raw_root": str(repo),
        "validation_fraction": validation_fraction,
        "seed": seed,
        "debug_limit": debug_limit,
        "counts": counts,
    }
    write_json(out_root / "manifest.json", manifest)
    return counts

