# Codex Prompt — Build Figure-Rich FELIX Analysis and Reporting

You are a senior ML research engineer and scientific visualization engineer working **inside the FELIX repository**.

Your task is to build a **figure-rich analysis/reporting layer** that can generate clean, repeatable visualizations for **every major subsystem of FELIX**.

This is not a vague notebook task.
It is an engineering task.

You must implement code, scripts, configs, and example commands that allow the user to generate:

- task grid figures
- hypothesis/proposal visualizations
- falsification and repair diagnostics
- metric curves vs epoch
- family-wise performance plots
- teacher novelty plots
- script-learning plots
- before/after comparison dashboards
- experiment summary reports

The output should make FELIX understandable both as:
1. a live ARC solver
2. a research system evolving through multiple plans (PLAN2, PLAN4, PLAN5, PLAN6, PLAN7)

---

## Main Goal

Build a robust reporting/visualization system that can fill out the whole FELIX architecture with real figures.

The figures should help answer:

- What is FELIX proposing?
- What is FELIX falsifying?
- What is FELIX getting right?
- What is FELIX getting wrong?
- Which subsystem is helping?
- Where is the current bottleneck?
- How do metrics evolve over training?
- How do candidate families and scripts distribute?
- Does teacher novelty actually add anything?
- Does script learning improve live reasoning?

---

## Non-negotiable requirements

1. Use the existing FELIX codebase and output structure.
2. Reuse existing run artifacts wherever possible.
3. Do not replace the current evaluation pipeline.
4. Add reusable plotting/report code, not one-off ad hoc notebooks only.
5. Save all figures to disk in a structured output directory.
6. Support regeneration from any run directory.
7. Keep plots readable and publication-friendly.
8. Use Python and matplotlib only unless there is a strong reason otherwise.
9. Do not rely on seaborn.
10. Every analysis script must have a CLI entry point or script entry point.

---

## What to build

Create a new reporting layer, for example under:

```text
src/flex_arc/visualization/
src/flex_arc/reporting/
scripts/
configs/visualization/
```

Recommended modules:

```text
src/flex_arc/visualization/
  task_grids.py
  metrics_plots.py
  proposal_plots.py
  falsification_plots.py
  repair_plots.py
  teacher_plots.py
  script_plots.py
  architecture_plots.py
  comparison_plots.py
  helpers.py

src/flex_arc/reporting/
  run_report.py
  comparison_report.py
  architecture_report.py
  figure_manifest.py
  html_export.py
```

You may choose slightly different names if they are cleaner, but the structure should cover these functions.

---

## Figure families to support

### 1. Task grid figures
For a given task, produce a compact panel showing:
- train input grids
- train output grids
- test input grid
- predicted output grid
- target output grid if available
- optional difference heatmap

Need:
- clean pixel rendering
- titles and captions
- task id
- hypothesis summary
- solver used
- success/failure badge

Output examples:
- single task figure
- 2x2 or 3xN comparison figure
- before/after repair figure

### 2. Candidate / hypothesis figures
For a given task or run, show:
- top-k candidate hypotheses
- template family
- binding rule type
- source (shell / teacher / script hint / external)
- proposal score
- best train consistency
- exact / near / junk outcome
- compactness/sharedness
- repair attempted or not

Need:
- bar charts
- ranked tables rendered as figures
- optional Sankey-like or flow figure if practical, but keep it simple if not

### 3. Falsification figures
Show:
- failure type histogram
- failure mode by family
- failure mode by source
- first-fail pair distribution
- exact / near / fail split
- cross-example sharedness histogram
- train consistency histogram

### 4. Repair figures
Show:
- repair attempt rate
- repair success rate
- repair type histogram
- repair score delta distribution
- before vs after repair consistency
- family-specific repair usefulness
- near->exact conversions if any

### 5. Training curves
For trainable models:
- loss vs epoch
- accuracy vs epoch
- Brier score vs epoch
- family-specific accuracy vs epoch
- calibration metrics vs epoch
- exact-probability separation plots
- train vs validation comparisons

These should work for:
- prior models
- script models
- future JEPA sidecar if present

### 6. Teacher figures
Show:
- teacher source mix
- raw vs deduped teacher candidates
- non-shell-novel candidate counts
- novelty score histogram
- exact / near / junk by source
- source effectiveness
- family-specific contributions from each teacher
- shell vs teacher comparison plots

### 7. Script-learning figures
Show:
- script family distribution
- one-step vs two-step distribution
- preferred-order confusion matrix
- first-edit confusion matrix
- second-edit confusion matrix
- script exact-match confusion
- crop vs crop->recolor confusion
- order-sensitive examples with grids and script labels

### 8. Comparison figures
For two or more runs:
- headline metrics comparison
- family delta bars
- search steps comparison
- candidate count comparison
- exact recall comparison
- teacher novelty comparison
- prior usage comparison
- script metrics comparison

### 9. Architecture / overview figures
Generate:
- system overview diagram
- plan evolution diagram (PLAN1 -> PLAN7)
- bottleneck summary diagram
- dataflow figure
- “where the model is blocked” figure

---

## Outputs to generate

The user should be able to generate at least:

### A. Single-run report
Input:
- one run directory

Output:
```text
outputs/reports/<run_id>/
  summary.md
  summary.html
  figures/
    task_examples/
    metrics/
    hypotheses/
    falsification/
    repair/
    teachers/
    scripts/
```

### B. Multi-run comparison report
Input:
- two or more run directories

Output:
```text
outputs/reports/<comparison_name>/
  summary.md
  summary.html
  figures/
    headline_metrics.png
    family_deltas.png
    source_mix.png
    training_curves.png
    ...
```

### C. Architecture report
Input:
- repository state / selected run dirs

Output:
```text
outputs/reports/felix_architecture/
  FELIX_architecture_diagram.png
  FELIX_evolution_diagram.png
  subsystem_panels.png
  bottleneck_summary.png
  summary.md
```

---

## Important existing artifacts to support

The plotting system must read existing artifact types where present, such as:
- `metrics.json`
- `summary.json`
- `predictions.jsonl`
- `hypothesis_search.jsonl`
- `hypothesis_ranked.jsonl`
- `prior_usage.jsonl`
- `teacher_harvest/*.jsonl`
- `teacher_report.json`
- `script model metrics.json`
- `script dataset summary.json`
- run reports and comparison bundles already produced in FELIX

Do not assume every file exists in every run.
Implement graceful handling of missing artifacts.

---

## CLI commands to add

Add or extend commands like:

```bash
flex-arc report run --run-dir outputs/runs/<run_id>
flex-arc report compare --run-dirs outputs/runs/<run_a>,outputs/runs/<run_b>
flex-arc report architecture
flex-arc plot task --run-dir outputs/runs/<run_id> --task-id <task_id>
flex-arc plot training --model-dir outputs/script_models/<run_id>
flex-arc plot teacher --run-dir outputs/runs/<run_id>
flex-arc plot scripts --model-dir outputs/script_models/<run_id>
```

The exact names can differ, but the workflow must be clean and obvious.

---

## Figure design rules

1. No tiny unreadable fonts.
2. No cluttered legends.
3. Titles must include run id / variant when helpful.
4. Color usage must be restrained and consistent.
5. Every figure must be understandable when viewed alone.
6. Save figures with filenames that reflect the content.
7. Use deterministic ordering of families and metrics.
8. Use readable axis labels.
9. Avoid plotting 100 useless traces at once.
10. Prefer small multiples over one giant unreadable chart.

---

## Required core plots

The first implementation must include at least these plots:

### Headline
- `headline_metrics.png`
- `headline_metrics.md`

### Families
- `family_deltas.png`
- `family_exact_recall.png`
- `family_consistency.png`

### Search
- `search_steps_histogram.png`
- `candidate_count_histogram.png`
- `junk_rate_by_family.png`

### Hypotheses
- `top_hypotheses_table.png`
- `failure_type_histogram.png`
- `sharedness_histogram.png`

### Repair
- `repair_delta_histogram.png`
- `repair_type_histogram.png`
- `repair_success_by_family.png`

### Teacher
- `teacher_source_mix.png`
- `teacher_novelty_histogram.png`
- `teacher_exact_by_source.png`
- `teacher_raw_vs_dedup.png`

### Script
- `script_family_distribution.png`
- `first_edit_confusion.png`
- `second_edit_confusion.png`
- `preferred_order_confusion.png`
- `one_vs_two_step.png`

### Tasks
- at least 5 representative task panels for each run:
  - solved
  - exact hypothesis but wrong final prediction if possible
  - near-consistent
  - teacher-chosen
  - script-hinted

---

## Notebook support

You may add notebooks, but notebooks are not enough.

Every notebook figure should also be reproducible by script or CLI.

Add one or two canonical notebooks:
- `notebooks/felix_run_analysis.ipynb`
- `notebooks/felix_comparison_analysis.ipynb`

These should call into the reporting modules rather than duplicating logic.

---

## Metrics to expose

Every report should surface, where available:

- exact task solve rate
- exact hypothesis recall
- exact candidate recall
- final test accuracy
- train consistency
- average search steps
- candidate count
- junk hypothesis rate
- repair attempt rate
- repair success rate
- teacher novelty / non-shell-novel count
- script exact match
- first edit accuracy
- second edit accuracy
- preferred order accuracy

If a metric is unavailable for a run, omit or gray it out cleanly.

---

## Recommended implementation order

### Phase 1 — Core loaders
Implement helpers to robustly load:
- run artifacts
- metrics
- hypotheses
- prior usage
- teacher files
- script metrics

### Phase 2 — Core plots
Implement:
- headline metrics
- family deltas
- search/candidate histograms
- failure histograms
- training curves

### Phase 3 — Task panels
Implement grid rendering and per-task comparison panels.

### Phase 4 — Teacher/script plots
Implement novelty/source/script plots.

### Phase 5 — Reports
Generate markdown + HTML summary pages with embedded figure links.

### Phase 6 — Architecture/evolution visuals
Generate static architecture and timeline-style figures.

---

## Testing requirements

Add tests for:
- artifact loading on missing/partial runs
- figure generation without crashing
- deterministic file naming
- HTML/markdown summary generation
- task grid rendering on small toy tasks

Use smoke tests for real run directories if reasonable.

---

## Success criteria

This work is successful if the user can point the system at a run or comparison and immediately see:

- what happened
- where the bottleneck is
- whether teacher helped
- whether script learning helped
- which families are weak
- whether repair helped
- how metrics changed over time
- representative example tasks visually

The result should make FELIX understandable at a glance and useful for debugging research decisions.

---

## Tight implementation instruction

Implement a figure-rich analysis and reporting layer for FELIX that:
1. loads existing run/model/report artifacts
2. generates publication-quality figures for tasks, hypotheses, metrics, teachers, repairs, and scripts
3. supports single-run and multi-run comparison reports
4. supports architecture and evolution diagrams
5. exposes the main research bottlenecks visually
6. is reproducible by CLI, not just notebook
7. is robust to partial/missing artifacts

Deliver:
- file tree changes
- key plotting modules
- CLI commands
- example report outputs
- example commands to regenerate figures
- notes on limitations
