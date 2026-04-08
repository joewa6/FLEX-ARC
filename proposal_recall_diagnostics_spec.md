# Proposal Recall Diagnostics Spec

## Purpose

Measure whether `baseline_plus_proposer` emits at least one useful executable candidate for each ARC-style transform family before spending more engineering time on memory or controller changes.

This is not a solve-rate benchmark and not a training run. It is a proposal-recall diagnostic: for a task family, did the candidate engine generate a train-consistent candidate within a bounded top-k proposal budget?

## Current Trigger

The PLAN3 path has removed the immediate degeneracy:

- `baseline_plus_proposer` produces non-fallback candidates.
- `fallback_trace_rate` and `dead_copy_trace_rate` dropped to `0.0` on the first small ARC slice.
- The active PLAN3 continual run has non-fallback proposals and at least one accepted partial-consistency episode.

But solve rate is still poor, and checkpoint train consistency is still near zero. That means the next question is proposal recall by task family, not memory growth.

## Required Output

Add a command:

```bash
flex-arc analysis proposal-recall \
  --config configs/model/baseline_plus_proposer.yaml \
  --dataset arc_agi_1 \
  --split train \
  --limit 200 \
  --output-dir outputs/reports/proposal_recall
```

It must write:

```text
outputs/reports/proposal_recall/
  proposal_recall_summary.json
  proposal_recall_tasks.jsonl
  proposal_recall_candidates.jsonl
  proposal_recall_report.md
```

## Task Families

Classify each task into zero or more heuristic families:

- `recolor_like`
- `crop_like`
- `translate_like`
- `tile_like`
- `reflect_rotate_like`
- `delete_or_isolate_like`
- `constant_fill_like`
- `unknown`

Use train pairs only. Do not inspect public evaluation targets for this diagnostic.

Initial family heuristics:

- `recolor_like`: input/output shapes match and train output palette differs from input palette.
- `crop_like`: any train output shape is smaller than the input shape.
- `translate_like`: input/output shapes match, palettes match, and input differs from output.
- `tile_like`: output dimensions are integer multiples of input dimensions and not the same shape.
- `reflect_rotate_like`: any whole-frame reflect/rotate transform fits all train pairs.
- `delete_or_isolate_like`: output shape matches input and output palette is a strict subset of input palette.
- `constant_fill_like`: output has one color and more than one cell.
- `unknown`: none of the above.

These are imperfect labels. The report should call them heuristic families.

## Candidate Recall Metrics

For each task and for each family, compute:

- `candidate_count`
- `nonfallback_candidate_count`
- `top1_train_consistency`
- `best_train_consistency`
- `top5_recall`: whether any top-5 candidate has exact train consistency `1.0`
- `top10_recall`
- `top20_recall`
- `top50_recall`
- `best_trace_id`
- `best_schema_id`
- `best_candidate_source`
- `best_failure_tag`
- `fallback_candidate_count`
- `dead_copy_candidate_count`
- `shape_mismatch_candidate_count`
- `color_mismatch_candidate_count`
- `wrong_transform_candidate_count`

Recall here means exact train-pair consistency, not test solve.

## Candidate Family Attribution

Each candidate should be tagged with an inferred proposal family:

- `recolor`
- `crop`
- `translate`
- `tile`
- `reflect_rotate`
- `delete_or_isolate`
- `fill`
- `copy`
- `other`

Use trace operator signatures:

- `recolor_mask` or `color_map` -> `recolor`
- `extract_nonzero_bbox` or `crop_object_bbox` -> `crop`
- `translate` or `translate_mask` -> `translate`
- `tile` or `tile_pattern` -> `tile`
- `reflect` or `rotate` -> `reflect_rotate`
- `delete_color` -> `delete_or_isolate`
- `resize_fill` or `fill` -> `fill`
- `copy` -> `copy`

## Summary Report

`proposal_recall_summary.json` must include:

- total tasks
- per-family task counts
- per-family mean candidate count
- per-family mean nonfallback candidate count
- per-family top-k recall for k in `1, 5, 10, 20, 50`
- per-family mean best train consistency
- global fallback candidate rate
- global dead-copy candidate rate
- top failure tags by family
- top best-trace IDs by family

`proposal_recall_report.md` should render the same metrics as readable tables and list the worst task IDs per family.

## Candidate Rows

`proposal_recall_candidates.jsonl` must contain one row per verified candidate:

```json
{
  "task_id": "...",
  "task_family": ["recolor_like"],
  "rank": 1,
  "candidate_id": "...",
  "schema_id": "...",
  "trace_id": "...",
  "candidate_source": "symbolic",
  "proposal_family": "recolor",
  "train_consistency": 1.0,
  "ranking_score": 9.95,
  "failure_tag": null,
  "operator_signature": "recolor_mask",
  "compactness": 1.0
}
```

## Task Rows

`proposal_recall_tasks.jsonl` must contain one row per task:

```json
{
  "task_id": "...",
  "task_family": ["crop_like"],
  "candidate_count": 40,
  "nonfallback_candidate_count": 40,
  "top1_train_consistency": 0.0,
  "best_train_consistency": 0.333333,
  "top5_recall": false,
  "top10_recall": false,
  "top20_recall": true,
  "top50_recall": true,
  "best_schema_id": "crop_nonzero_bbox",
  "best_trace_id": "candidate_crop_component_6_6",
  "best_candidate_source": "symbolic",
  "best_failure_tag": "shape_mismatch"
}
```

## Acceptance Criteria

This diagnostic is implemented when:

- `pytest -q` passes.
- `flex-arc analysis proposal-recall --limit 20` runs.
- all four output files are written.
- diagnostics can show a difference between:
  - no candidates,
  - many wrong candidates,
  - a correct candidate outside top-k,
  - a correct candidate inside top-k.
- the report makes it obvious which family should be implemented next.

## First Use

Run:

```bash
flex-arc analysis proposal-recall \
  --config configs/model/baseline_plus_proposer.yaml \
  --dataset arc_agi_1 \
  --split train \
  --limit 200 \
  --output-dir outputs/reports/proposal_recall_plan3_200
```

Then inspect:

```bash
sed -n '1,240p' outputs/reports/proposal_recall_plan3_200/proposal_recall_report.md
```

## Decision Rule

If a family has low top-50 recall, improve the proposer for that family.

If a family has high top-50 recall but low top-5 recall, improve ranking.

If a family has high top-5 recall but low solve rate, inspect test ambiguity and schema overfitting.

If accepted continual writes mostly come from low-recall families or repeated brittle traces, tighten the write gate before promoting memory.
