from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import accuracy_score

from flex_arc.utils.config import save_yaml
from flex_arc.utils.logging import make_run_dir
from flex_arc.utils.serialization import read_jsonl, write_json, write_jsonl

FEATURE_COLUMNS = [
    "origin",
    "task_family",
    "input_shape_h",
    "input_shape_w",
    "output_shape_h",
    "output_shape_w",
    "shape_delta_h",
    "shape_delta_w",
    "same_shape",
    "changed_fraction",
    "input_component_count",
    "output_component_count",
    "palette_in_size",
    "palette_out_size",
    "palette_delta_size",
    "translation_dr",
    "translation_dc",
    "tile_rows",
    "tile_cols",
    "crop_matches_bbox",
    "matched_correspondence_count",
    "matched_input_fraction",
    "matched_output_fraction",
    "invariant_color_fraction",
    "invariant_area_fraction",
    "invariant_shape_fraction",
    "invariant_position_fraction",
    "all_translation_equal",
    "post_crop_same_shape",
    "post_crop_exact",
    "post_crop_changed_fraction",
    "post_crop_palette_delta_size",
    "post_crop_consistent_color_map",
    "post_crop_non_identity_color_map_size",
    "crop_then_recolor_exact",
    "crop_then_recolor_mapping_size",
    "recolor_then_crop_exact",
    "recolor_then_crop_mapping_size",
    "crop_vs_recolor_crop_order_gap",
]

INVARIANT_TARGETS = [
    "target_invariant_color",
    "target_invariant_area",
    "target_invariant_shape",
    "target_invariant_position",
]


def _features(row: dict[str, Any]) -> dict[str, Any]:
    return {key: row[key] for key in FEATURE_COLUMNS}


def _fit_classifier(x_train, y_train, seed: int):
    if len(set(y_train)) <= 1:
        model = DummyClassifier(strategy="most_frequent")
    else:
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=seed,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
        )
    model.fit(x_train, y_train)
    return model


def _topk_accuracy(model, x_val, y_val, k: int = 3) -> float:
    if not hasattr(model, "predict_proba") or len(y_val) == 0:
        return 0.0
    probs = model.predict_proba(x_val)
    if not hasattr(model, "classes_"):
        return 0.0
    classes = list(model.classes_)
    hits = 0
    for idx, target in enumerate(y_val):
        ranking = sorted(zip(classes, probs[idx]), key=lambda item: float(item[1]), reverse=True)
        top = [label for label, _ in ranking[: min(k, len(ranking))]]
        hits += int(target in top)
    return hits / max(1, len(y_val))


def _py_float(value) -> float | None:
    return None if value is None else float(value)


def train_script_model(config: dict[str, Any]) -> Path:
    script_cfg = config.setdefault("script", {})
    dataset_path = Path(script_cfg["dataset_path"])
    rows = read_jsonl(dataset_path)
    train_rows = [row for row in rows if row["script_split"] == "train"]
    validation_rows = [row for row in rows if row["script_split"] == "validation"]
    if not train_rows:
        raise ValueError(f"No training rows found in {dataset_path}")

    vectorizer = DictVectorizer(sparse=False)
    x_train = vectorizer.fit_transform([_features(row) for row in train_rows])
    x_val = vectorizer.transform([_features(row) for row in validation_rows]) if validation_rows else vectorizer.transform([_features(row) for row in train_rows[:1]])
    seed = int(config.get("seed", 0))

    next_edit_model = _fit_classifier(x_train, [row["next_edit"] for row in train_rows], seed)
    first_edit_model = _fit_classifier(x_train, [row["first_edit"] for row in train_rows], seed)
    second_edit_model = _fit_classifier(x_train, [row["second_edit"] for row in train_rows], seed)
    has_second_edit_model = _fit_classifier(x_train, [row["has_second_edit"] for row in train_rows], seed)
    one_step_sufficient_model = _fit_classifier(x_train, [row["one_step_sufficient"] for row in train_rows], seed)
    preferred_order_model = _fit_classifier(x_train, [row["preferred_order"] for row in train_rows], seed)
    script_model = _fit_classifier(x_train, [row["script_signature"] for row in train_rows], seed)
    length_model = _fit_classifier(x_train, [row["script_length"] for row in train_rows], seed)
    invariant_models = {name: _fit_classifier(x_train, [row[name] for row in train_rows], seed) for name in INVARIANT_TARGETS}

    y_next_train = [row["next_edit"] for row in train_rows]
    y_script_train = [row["script_signature"] for row in train_rows]
    y_len_train = [row["script_length"] for row in train_rows]
    y_first_train = [row["first_edit"] for row in train_rows]
    y_second_train = [row["second_edit"] for row in train_rows]
    y_has_second_train = [row["has_second_edit"] for row in train_rows]
    y_one_step_train = [row["one_step_sufficient"] for row in train_rows]
    y_order_train = [row["preferred_order"] for row in train_rows]
    y_next_val = [row["next_edit"] for row in validation_rows]
    y_script_val = [row["script_signature"] for row in validation_rows]
    y_len_val = [row["script_length"] for row in validation_rows]
    y_first_val = [row["first_edit"] for row in validation_rows]
    y_second_val = [row["second_edit"] for row in validation_rows]
    y_has_second_val = [row["has_second_edit"] for row in validation_rows]
    y_one_step_val = [row["one_step_sufficient"] for row in validation_rows]
    y_order_val = [row["preferred_order"] for row in validation_rows]

    train_metrics = {
        "next_edit_accuracy_train": float(accuracy_score(y_next_train, next_edit_model.predict(x_train))),
        "first_edit_accuracy_train": float(accuracy_score(y_first_train, first_edit_model.predict(x_train))),
        "second_edit_accuracy_train": float(accuracy_score(y_second_train, second_edit_model.predict(x_train))),
        "has_second_edit_accuracy_train": float(accuracy_score(y_has_second_train, has_second_edit_model.predict(x_train))),
        "one_step_sufficient_accuracy_train": float(accuracy_score(y_one_step_train, one_step_sufficient_model.predict(x_train))),
        "preferred_order_accuracy_train": float(accuracy_score(y_order_train, preferred_order_model.predict(x_train))),
        "script_exact_match_train": float(accuracy_score(y_script_train, script_model.predict(x_train))),
        "script_length_accuracy_train": float(accuracy_score(y_len_train, length_model.predict(x_train))),
    }
    metrics = {
        "dataset_path": str(dataset_path),
        "train_rows": len(train_rows),
        "validation_rows": len(validation_rows),
        **train_metrics,
        "next_edit_accuracy_validation": _py_float(accuracy_score(y_next_val, next_edit_model.predict(x_val)) if validation_rows else None),
        "first_edit_accuracy_validation": _py_float(accuracy_score(y_first_val, first_edit_model.predict(x_val)) if validation_rows else None),
        "second_edit_accuracy_validation": _py_float(accuracy_score(y_second_val, second_edit_model.predict(x_val)) if validation_rows else None),
        "has_second_edit_accuracy_validation": _py_float(accuracy_score(y_has_second_val, has_second_edit_model.predict(x_val)) if validation_rows else None),
        "one_step_sufficient_accuracy_validation": _py_float(accuracy_score(y_one_step_val, one_step_sufficient_model.predict(x_val)) if validation_rows else None),
        "preferred_order_accuracy_validation": _py_float(accuracy_score(y_order_val, preferred_order_model.predict(x_val)) if validation_rows else None),
        "script_exact_match_validation": _py_float(accuracy_score(y_script_val, script_model.predict(x_val)) if validation_rows else None),
        "script_top3_accuracy_validation": _py_float(_topk_accuracy(script_model, x_val, y_script_val, k=3) if validation_rows else None),
        "script_length_accuracy_validation": _py_float(accuracy_score(y_len_val, length_model.predict(x_val)) if validation_rows else None),
        "invariant_accuracy_validation": {
            name: _py_float(accuracy_score([row[name] for row in validation_rows], model.predict(x_val)) if validation_rows else None)
            for name, model in invariant_models.items()
        },
    }

    run_dir = make_run_dir(script_cfg.get("model_output_dir", "outputs/script_models"), str(script_cfg.get("model_name", "plan7_script_model")))
    predictions: list[dict[str, Any]] = []
    if validation_rows:
        next_preds = next_edit_model.predict(x_val)
        first_preds = first_edit_model.predict(x_val)
        second_preds = second_edit_model.predict(x_val)
        has_second_preds = has_second_edit_model.predict(x_val)
        one_step_preds = one_step_sufficient_model.predict(x_val)
        order_preds = preferred_order_model.predict(x_val)
        script_preds = script_model.predict(x_val)
        length_preds = length_model.predict(x_val)
        script_probs = script_model.predict_proba(x_val) if hasattr(script_model, "predict_proba") else None
        script_classes = list(getattr(script_model, "classes_", []))
        for idx, row in enumerate(validation_rows):
            top_scripts: list[str] = []
            if script_probs is not None and script_classes:
                ranking = sorted(zip(script_classes, script_probs[idx]), key=lambda item: float(item[1]), reverse=True)
                top_scripts = [label for label, _ in ranking[:3]]
            predictions.append(
                {
                    "task_id": row["task_id"],
                    "pair_index": row["pair_index"],
                    "origin": row["origin"],
                    "task_family": row["task_family"],
                    "actual_next_edit": row["next_edit"],
                    "predicted_next_edit": next_preds[idx],
                    "actual_first_edit": row["first_edit"],
                    "predicted_first_edit": first_preds[idx],
                    "actual_second_edit": row["second_edit"],
                    "predicted_second_edit": second_preds[idx],
                    "actual_has_second_edit": row["has_second_edit"],
                    "predicted_has_second_edit": int(has_second_preds[idx]),
                    "actual_one_step_sufficient": row["one_step_sufficient"],
                    "predicted_one_step_sufficient": int(one_step_preds[idx]),
                    "actual_preferred_order": row["preferred_order"],
                    "predicted_preferred_order": order_preds[idx],
                    "actual_script_signature": row["script_signature"],
                    "predicted_script_signature": script_preds[idx],
                    "top3_script_predictions": top_scripts,
                    "actual_script_length": row["script_length"],
                    "predicted_script_length": int(length_preds[idx]),
                    "input_grid": row["input_grid"],
                    "output_grid": row["output_grid"],
                    "script": row["script"],
                    "correspondences": row["correspondences"],
                    "invariants": row["invariants"],
                }
            )

    model_bundle = {
        "vectorizer": vectorizer,
        "next_edit_model": next_edit_model,
        "first_edit_model": first_edit_model,
        "second_edit_model": second_edit_model,
        "has_second_edit_model": has_second_edit_model,
        "one_step_sufficient_model": one_step_sufficient_model,
        "preferred_order_model": preferred_order_model,
        "script_model": script_model,
        "length_model": length_model,
        "invariant_models": invariant_models,
        "feature_columns": FEATURE_COLUMNS,
    }
    with (run_dir / "model.pkl").open("wb") as handle:
        pickle.dump(model_bundle, handle)
    save_yaml(run_dir / "resolved_config.yaml", config)
    write_json(run_dir / "feature_spec.json", {"feature_columns": FEATURE_COLUMNS})
    write_json(run_dir / "metrics.json", metrics)
    write_jsonl(run_dir / "predictions.jsonl", predictions)
    return run_dir
