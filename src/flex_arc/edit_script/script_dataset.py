from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from flex_arc.analysis.proposal_recall import classify_task_family
from flex_arc.data.loader import load_tasks
from flex_arc.data.types import ArcTask
from flex_arc.edit_script.script_features import build_pair_script_feature_row
from flex_arc.edit_script.script_infer import infer_pair_script, pair_script_from_known_steps
from flex_arc.synthetic.script_tasks import make_script_synthetic_tasks
from flex_arc.utils.config import save_yaml
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import write_json, write_jsonl


def _stable_split(task_id: str, validation_fraction: float) -> str:
    bucket = sum(ord(ch) for ch in task_id) % 100
    return "validation" if bucket < int(validation_fraction * 100) else "train"


def _row_from_script(task: ArcTask, pair_index: int, origin: str, family: str, inference) -> dict[str, Any]:
    row = build_pair_script_feature_row(task, pair_index, origin=origin, task_family=family)
    edits = [item.edit for item in inference.edits]
    invariants = inference.invariants
    return {
        **row,
        "script_split": _stable_split(task.task_id, float(task.metadata.get("validation_fraction", 0.2))),
        "script_source": inference.source,
        "script_exact": inference.exact,
        "script_signature": inference.script_signature,
        "next_edit": inference.next_edit,
        "script_length": len(inference.edits),
        "first_edit": edits[0] if edits else "unknown",
        "second_edit": edits[1] if len(edits) > 1 else "none",
        "has_second_edit": int(len(edits) > 1),
        "one_step_sufficient": int(len(edits) <= 1),
        "unordered_edit_pair": "|".join(sorted(edits[:2])) if len(edits) > 1 else "single",
        "preferred_order": "->".join(edits[:2]) if len(edits) > 1 else "single",
        "target_invariant_color": int(invariants.get("color_invariant_fraction", 0.0) >= 0.999),
        "target_invariant_area": int(invariants.get("area_invariant_fraction", 0.0) >= 0.999),
        "target_invariant_shape": int(invariants.get("shape_invariant_fraction", 0.0) >= 0.999),
        "target_invariant_position": int(invariants.get("position_invariant_fraction", 0.0) >= 0.999),
        "script": [item.to_dict() for item in inference.edits],
        "diagnostics": inference.diagnostics,
    }


def build_script_dataset(config: dict[str, Any]) -> Path:
    script_cfg = config.setdefault("script", {})
    validation_fraction = float(script_cfg.get("validation_fraction", 0.2))
    run_name = str(script_cfg.get("name", "plan7_script_dataset"))
    run_dir = make_run_dir(script_cfg.get("dataset_output_dir", "outputs/script_datasets"), run_name)
    rows: list[dict[str, Any]] = []
    total_real_pairs = 0
    exact_real_pairs = 0

    if bool(script_cfg.get("include_real_pairs", True)):
        data_cfg = config.get("data", {})
        real_tasks = load_tasks(
            data_cfg.get("dataset", "arc_agi_1"),
            data_cfg.get("eval_split", "train"),
            data_cfg.get("processed_root", "data/processed"),
            limit=data_cfg.get("debug_limit"),
        )
        for task in real_tasks:
            family = classify_task_family(task)
            task.metadata["validation_fraction"] = validation_fraction
            for pair_index, pair in enumerate(task.train_pairs):
                if pair.output is None:
                    continue
                total_real_pairs += 1
                inference = infer_pair_script(task.task_id, pair_index, pair.input, pair.output, max_steps=int(script_cfg.get("max_script_steps", 2)))
                if not inference.exact and bool(script_cfg.get("real_pair_require_exact", True)):
                    continue
                exact_real_pairs += int(inference.exact)
                rows.append(_row_from_script(task, pair_index, "arc", family, inference))

    synthetic_tasks = make_script_synthetic_tasks(
        per_family=int(script_cfg.get("synthetic_tasks_per_family", 8)),
        validation_fraction=validation_fraction,
    )
    for task in synthetic_tasks:
        family = str(task.metadata.get("script_family", "synthetic"))
        steps = list(task.metadata.get("script_steps", []))
        for pair_index, pair in enumerate(task.train_pairs):
            if pair.output is None:
                continue
            inference = pair_script_from_known_steps(task.task_id, pair_index, pair.input, pair.output, steps)
            rows.append(_row_from_script(task, pair_index, "synthetic", family, inference))

    pairs_path = run_dir / "pairs.jsonl"
    write_jsonl(pairs_path, rows)
    save_yaml(run_dir / "resolved_config.yaml", config)

    origin_hist = Counter(row["origin"] for row in rows)
    family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    script_hist = Counter(row["script_signature"] for row in rows)
    next_edit_hist = Counter(row["next_edit"] for row in rows)
    second_edit_hist = Counter(row["second_edit"] for row in rows)
    preferred_order_hist = Counter(row["preferred_order"] for row in rows)
    one_step_hist = Counter(row["one_step_sufficient"] for row in rows)
    for row in rows:
        family_rows[row["task_family"]].append(row)
    family_stats = {
        family: {
            "rows": len(items),
            "train_rows": sum(1 for row in items if row["script_split"] == "train"),
            "validation_rows": sum(1 for row in items if row["script_split"] == "validation"),
            "origins": dict(Counter(row["origin"] for row in items)),
            "scripts": dict(Counter(row["script_signature"] for row in items)),
        }
        for family, items in sorted(family_rows.items())
    }
    script_stats = {
        script: {
            "rows": count,
            "next_edits": dict(Counter(row["next_edit"] for row in rows if row["script_signature"] == script)),
        }
        for script, count in sorted(script_hist.items())
    }
    summary = {
        "run_dir": str(run_dir),
        "pairs_path": str(pairs_path),
        "row_count": len(rows),
        "train_rows": sum(1 for row in rows if row["script_split"] == "train"),
        "validation_rows": sum(1 for row in rows if row["script_split"] == "validation"),
        "origin_histogram": dict(origin_hist),
        "task_family_histogram": {family: len(items) for family, items in family_rows.items()},
        "script_histogram": dict(script_hist),
        "next_edit_histogram": dict(next_edit_hist),
        "second_edit_histogram": dict(second_edit_hist),
        "preferred_order_histogram": dict(preferred_order_hist),
        "one_step_sufficient_histogram": {str(key): value for key, value in one_step_hist.items()},
        "two_step_fraction": sum(int(row["has_second_edit"]) for row in rows) / max(1, len(rows)),
        "real_pair_coverage": exact_real_pairs / max(1, total_real_pairs),
        "exact_real_pairs": exact_real_pairs,
        "total_real_pairs": total_real_pairs,
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "family_stats.json", family_stats)
    write_json(run_dir / "script_stats.json", script_stats)
    return pairs_path
