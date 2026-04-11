#!/usr/bin/env python3
"""
Inspect the exact-consistent rows from a teacher harvest.

Usage:
    python scripts/inspect_exact_rows.py outputs/teacher_harvest/<run>/harvest_rows.jsonl
    python scripts/inspect_exact_rows.py outputs/teacher_harvest/<run>/harvest_rows.jsonl --top-near 20

Prints:
  - All exact rows with key distinguishing features
  - Near subtype breakdown
  - Feature comparison: exact vs each near subtype
  - Teacher source contribution table
  - Operator signatures that only appear in exact rows
  - Tasks where the only exact came from a teacher (not the shell)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _load(path: Path) -> list[dict]:
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _fmt(v: float) -> str:
    return f"{v:.3f}"


def _avg(vals: list[float]) -> str:
    return _fmt(mean(vals)) if vals else "n/a"


def _classify_near_subtype(row: dict) -> str:
    dominant = str(row.get("dominant_failure", "") or "")
    mpc = float(row.get("mean_pair_consistency", 0.0))
    if mpc < 0.5:
        return "not_near"
    if dominant == "color_mismatch":
        return "near_color"
    if dominant in ("partial_local_match", "wrong_parameter"):
        return "near_local"
    if dominant == "composition_order_failure":
        return "near_composition"
    if int(row.get("output_shape_mismatch", 0)) > 0:
        return "near_shape"
    if row.get("repair_label") == "repair_helped":
        return "near_repairable"
    return "near_generic"


# --------------------------------------------------------------------------- #
# main report
# --------------------------------------------------------------------------- #

def report(harvest_path: Path, top_near: int = 10) -> None:
    rows = _load(harvest_path)
    exact_rows = [r for r in rows if r.get("outcome_label") == "exact_consistent"]
    near_rows  = [r for r in rows if r.get("outcome_label") in {
        "near_consistent", "near_color", "near_local", "near_composition",
        "near_shape", "near_repairable", "near_generic",
    }]
    other_rows = [r for r in rows if r not in exact_rows and r not in near_rows]

    print(f"\n{'='*70}")
    print(f"HARVEST FILE: {harvest_path}")
    print(f"Total rows: {len(rows)}")
    print(f"  exact : {len(exact_rows)}")
    print(f"  near  : {len(near_rows)}")
    print(f"  other : {len(other_rows)}")
    print(f"{'='*70}\n")

    # ------------------------------------------------------------------ #
    # 1. Exact rows — full detail
    # ------------------------------------------------------------------ #
    print("── EXACT ROWS ──────────────────────────────────────────────────────")
    for i, row in enumerate(sorted(exact_rows, key=lambda r: float(r.get("proposal_score", 0)), reverse=True), 1):
        src = row.get("teacher_source") or "shell"
        print(
            f"  [{i:02d}] task={row.get('task_id','?')[:20]:20s}  family={row.get('task_family_hint','?'):22s}  "
            f"src={src:20s}  op={row.get('operator_signature','?'):30s}  "
            f"prop={_fmt(float(row.get('proposal_score',0)))}  "
            f"bind={row.get('binding_rule_type','?'):28s}"
        )
    print()

    # ------------------------------------------------------------------ #
    # 2. Near subtype breakdown
    # ------------------------------------------------------------------ #
    print("── NEAR SUBTYPE BREAKDOWN ──────────────────────────────────────────")
    near_subtypes = Counter(_classify_near_subtype(r) for r in near_rows)
    for subtype, count in sorted(near_subtypes.items(), key=lambda x: -x[1]):
        subset = [r for r in near_rows if _classify_near_subtype(r) == subtype]
        mpc_vals = [float(r.get("mean_pair_consistency", 0)) for r in subset]
        ps_vals  = [float(r.get("proposal_score", 0)) for r in subset]
        fam_top  = Counter(r.get("task_family_hint","?") for r in subset).most_common(3)
        print(f"  {subtype:22s}  n={count:4d}  mpc={_avg(mpc_vals)}  ps={_avg(ps_vals)}  "
              f"families={fam_top}")
    print()

    # ------------------------------------------------------------------ #
    # 3. Feature comparison
    # ------------------------------------------------------------------ #
    print("── FEATURE COMPARISON: exact vs near subtypes ──────────────────────")
    KEYS = ["proposal_score", "mean_pair_consistency", "binding_success_fraction",
            "composition_depth", "sharedness", "repair_score_delta"]
    header = f"  {'subtype':22s}" + "".join(f"  {k[:14]:>14s}" for k in KEYS)
    print(header)
    all_groups = [("exact", exact_rows)] + [
        (st, [r for r in near_rows if _classify_near_subtype(r) == st])
        for st in sorted(near_subtypes, key=lambda x: -near_subtypes[x])
    ]
    for label, group_rows in all_groups:
        vals = [
            [float(r.get(k, 0)) for r in group_rows if r.get(k) is not None]
            for k in KEYS
        ]
        line = f"  {label:22s}" + "".join(f"  {_avg(v):>14s}" for v in vals)
        print(line)
    print()

    # ------------------------------------------------------------------ #
    # 4. Teacher contribution
    # ------------------------------------------------------------------ #
    print("── TEACHER SOURCE CONTRIBUTION ─────────────────────────────────────")
    source_exact:  dict[str, int] = Counter(
        (r.get("teacher_source") or "shell") for r in exact_rows
    )
    source_near:   dict[str, int] = Counter(
        (r.get("teacher_source") or "shell") for r in near_rows
    )
    source_total:  dict[str, int] = Counter(
        (r.get("teacher_source") or "shell") for r in rows
    )
    all_sources = sorted(source_total.keys(), key=lambda s: -source_total[s])
    print(f"  {'source':22s}  {'total':>6s}  {'exact':>6s}  {'near':>6s}  {'exact_rate':>10s}")
    for src in all_sources:
        n = source_total[src]
        e = source_exact.get(src, 0)
        ne = source_near.get(src, 0)
        print(f"  {src:22s}  {n:6d}  {e:6d}  {ne:6d}  {e/max(1,n)*100:9.1f}%")
    print()

    # ------------------------------------------------------------------ #
    # 5. Operator signatures unique to exact rows
    # ------------------------------------------------------------------ #
    exact_ops = set(r.get("operator_signature","") for r in exact_rows)
    near_ops  = set(r.get("operator_signature","") for r in near_rows)
    other_ops = set(r.get("operator_signature","") for r in other_rows)
    exact_only_ops = exact_ops - near_ops - other_ops
    print("── OPERATOR SIGNATURES ONLY IN EXACT (not in near or junk) ─────────")
    if exact_only_ops:
        for op in sorted(exact_only_ops):
            count = sum(1 for r in exact_rows if r.get("operator_signature") == op)
            fam = Counter(r.get("task_family_hint","?") for r in exact_rows if r.get("operator_signature") == op).most_common(2)
            print(f"  {op:40s}  n={count}  families={fam}")
    else:
        print("  (none — all exact operator signatures also appear in near/other rows)")
    print()

    # ------------------------------------------------------------------ #
    # 6. Tasks where a teacher provided the ONLY exact row
    # ------------------------------------------------------------------ #
    print("── TASKS WHERE TEACHER PROVIDED EXACT (not the shell) ──────────────")
    teacher_exact = [r for r in exact_rows if r.get("teacher_source") and r.get("teacher_source") != ""]
    task_teacher_exact: dict[str, list] = defaultdict(list)
    for r in teacher_exact:
        task_teacher_exact[r.get("task_id","?")].append(r)
    if task_teacher_exact:
        for task_id, task_rows in sorted(task_teacher_exact.items()):
            for r in task_rows:
                src = r.get("teacher_source","?")
                op  = r.get("operator_signature","?")
                fam = r.get("task_family_hint","?")
                print(f"  task={task_id[:20]:20s}  src={src:20s}  op={op:30s}  family={fam}")
    else:
        print("  (no teacher-only exact rows found)")
    print()

    # ------------------------------------------------------------------ #
    # 7. Top near-repairable rows (closest to exact after repair)
    # ------------------------------------------------------------------ #
    near_repairable = [r for r in near_rows if _classify_near_subtype(r) in {"near_repairable", "near_color"}]
    near_repairable.sort(key=lambda r: float(r.get("best_repair_mean_pair_consistency", 0)), reverse=True)
    print(f"── TOP {top_near} NEAR-REPAIRABLE ROWS (closest to exact after repair) ────")
    for i, row in enumerate(near_repairable[:top_near], 1):
        src = row.get("teacher_source") or "shell"
        print(
            f"  [{i:02d}] task={row.get('task_id','?')[:20]:20s}  "
            f"family={row.get('task_family_hint','?'):22s}  "
            f"src={src:16s}  "
            f"mpc={_fmt(float(row.get('mean_pair_consistency',0)))}  "
            f"best_repair_mpc={_fmt(float(row.get('best_repair_mean_pair_consistency',0)))}  "
            f"op={row.get('operator_signature','?')}"
        )
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect exact rows from a teacher harvest")
    parser.add_argument("harvest_path", type=Path, help="Path to harvest_rows.jsonl or directory containing it")
    parser.add_argument("--top-near", type=int, default=10, help="Number of top near-repairable rows to show")
    args = parser.parse_args()

    path = args.harvest_path
    if path.is_dir():
        path = path / "harvest_rows.jsonl"
    if not path.exists():
        print(f"ERROR: {path} not found", file=sys.stderr)
        sys.exit(1)

    report(path, top_near=args.top_near)


if __name__ == "__main__":
    main()
