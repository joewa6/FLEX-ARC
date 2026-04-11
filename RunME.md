# FLEX-ARC — RunME

How to run the FLEX-ARC experiment pipelines from scratch.

---

## Prerequisites

```bash
# Create and activate the conda environment (first time only)
conda env create -f environment.yml
conda activate flex-arc
pip install -e .

# Download and prepare the ARC dataset (first time only)
flex-arc data download --dataset arc_agi_1
flex-arc data prepare --dataset arc_agi_1 --validation-fraction 0.1
```

After preparation you will have:
- `data/processed/arc_agi_1/train.jsonl` — 360 tasks
- `data/processed/arc_agi_1/validation.jsonl` — 40 tasks

---

## PLAN7 / PLAN7D bootstrap run

The current PLAN7 slice is a **pairwise edit-script bootstrap with composition and step-count heads**:
- deterministic pairwise script inference
- synthetic script curriculum with exact labels
- script dataset builder
- lightweight multi-head script model
- explicit composition targets:
  - `first_edit`
  - `second_edit`
  - `has_second_edit`
  - `one_step_sufficient`
  - `preferred_order`
  - `script_length`
- script-conditioned shell ranking / repair bias
- shell gating that suppresses two-step script hints when one-step sufficiency is stronger
- notebook analysis for both model behavior and a few real ARC pairs

### 1. Run tests

```bash
conda run -n flex-arc python -m pytest -q
```

### 2. Build a PLAN7 script dataset

Synthetic-only bootstrap run:

```bash
conda run -n flex-arc python -m flex_arc.cli.app \
  script build-dataset \
  --config configs/script/train.yaml \
  script.include_real_pairs=false
```

This writes:

```text
outputs/script_datasets/<run_id>/
  pairs.jsonl
  summary.json
  family_stats.json
  script_stats.json
  resolved_config.yaml
```

### 3. Train the PLAN7 script model

Use the dataset path from the previous command:

```bash
conda run -n flex-arc python -m flex_arc.cli.app \
  script train \
  --config configs/script/train.yaml \
  script.include_real_pairs=false \
  script.dataset_path=outputs/script_datasets/<run_id>/pairs.jsonl
```

This writes:

```text
outputs/script_models/<run_id>/
  model.pkl
  feature_spec.json
  metrics.json
  predictions.jsonl
  resolved_config.yaml
```

### 4. Execute the analysis notebook

The notebook auto-selects the latest `outputs/script_datasets/*` and
`outputs/script_models/*` runs.

```bash
conda run -n flex-arc python -m jupyter nbconvert \
  --to notebook \
  --execute \
  --inplace \
  notebooks/plan7_edit_script_analysis.ipynb
```

The current PLAN7D bootstrap run should look roughly like:
- 160 pair rows from the synthetic curriculum
- balanced coverage across:
  - `recolor`
  - `translate`
  - `crop`
  - `tile`
  - `delete`
  - `crop->recolor`
  - `crop->translate`
  - `delete->recolor`
  - `tile->recolor`
  - `recolor->crop`
- validation:
  - `next_edit_accuracy = 1.0`
  - `first_edit_accuracy = 1.0`
  - `second_edit_accuracy = 0.5294`
  - `has_second_edit_accuracy = 0.5294`
  - `one_step_sufficient_accuracy = 0.5294`
  - `preferred_order_accuracy = 0.5294`
  - `script_exact_match = 0.5294`

The main synthetic confusion in the current run is now:
- `crop` being predicted as `crop->recolor`

Even with that held-out confusion, the live shell now uses both order and step-count signals:
- pure `crop` tasks stay on `extract_nonzero_bbox`
- `crop->recolor` can still surface as `extract_nonzero_bbox -> color_map`
- `recolor->crop` can still surface as `color_map -> extract_nonzero_bbox`

The notebook also includes real ARC pair walkthroughs for:
- `00d62c1b` pair `1` (`recolor`)
- `05f2a901` pair `0` (`translate`)
- `0b148d64` pair `0` (`crop`)

---

## Quickest sanity check

Run the full test suite before doing anything else:

```bash
conda activate flex-arc
python -m pytest -q
```

All tests should pass. The teacher-specific tests are in
`tests/test_teacher_pipeline.py` (23 tests covering registry, serialization,
normalization, canonicalization, dedup, novelty scoring, quota selection,
end-to-end harvest, and distillation).

---

## One-shot experiment (recommended starting point)

The experiment script runs everything in sequence and produces a comparison
report. Run it from the repo root with `conda activate flex-arc` active.

**Smoke run (40 tasks, fast — ~5 min):**

```bash
./scripts/run_plan6_teacher_experiment.sh --smoke
```

**Full run (360 tasks, ~30–60 min depending on hardware):**

```bash
./scripts/run_plan6_teacher_experiment.sh
```

Or in the background with a log:

```bash
nohup ./scripts/run_plan6_teacher_experiment.sh \
  > outputs/experiments/nohup_$(date -u +%Y%m%dT%H%M%SZ).log 2>&1 &
```

The script runs six phases and writes everything to
`outputs/experiments/plan6_teacher_<TIMESTAMP>/`:

```
harvest/                  — teacher harvest rows + novelty artifacts
model/                    — trained prior model
eval_baseline/            — plan6 eval without teacher prior
eval_teacher/             — plan6 eval with teacher prior
teacher_report.json       — source effectiveness report
report.json               — side-by-side metric comparison
run.log                   — full console log
```

The final console output looks like:

```
======================================================================
  PLAN6_TEACHER EXPERIMENT — RESULTS
======================================================================
  Harvest: 4320 rows | exact=87 (2.0%) | near=612
  Exact by source:  {'perspective_teacher': 51, 'program_teacher': 36, 'shell': ...}
  Exact by family:  {'recolor_like': 32, 'crop_like': 18, ...}

  Metric comparison (baseline → teacher | delta):
    exact_task_solve_rate              : 0.3250 → 0.3500  ↑0.0250
    exact_train_pair_consistency_rate  : 0.6800 → 0.7100  ↑0.0300
    final_test_accuracy                : 0.3000 → 0.3250  ↑0.0250

  Family exact-hypothesis recall (baseline → teacher):
    constant_fill_like     : 0.000(  0) → 0.125(  1)  ↑0.125
    crop_like              : 0.200(  4) → 0.350(  7)  ↑0.150
    ...
======================================================================
```

---

## Running phases individually

### Phase 1 — Teacher harvest

Queries teacher adapters on the training set, falsifies every candidate
through the shell, and writes full-schema feature rows.

```bash
# Full training set
flex-arc hypothesis harvest-teachers \
  --config configs/hypothesis/plan6_teacher.yaml

# Debug subset (40 tasks)
flex-arc hypothesis harvest-teachers \
  --config configs/hypothesis/plan6_teacher.yaml \
  data.debug_limit=40
```

Output: `outputs/teacher_harvest/<run_id>/`

Key files:
- `harvest_rows.jsonl` — one row per falsified candidate (full prior-training schema)
- `teacher_candidates_raw.jsonl` — candidates after normalization, before dedup
- `teacher_candidates_deduped.jsonl` — after semantic dedup
- `teacher_candidates_ranked.jsonl` — after novelty scoring and quota selection
- `novelty_summary.jsonl` — per-task novelty records
- `source_mix.jsonl` / `family_mix.jsonl` — source/family counts across stages
- `summary.json` — aggregate stats
- `provenance_summary.json` — source and perspective histograms

---

### Phase 2 — Distillation

Splits harvest rows into `prior_rows.jsonl` (all rows, with survival estimates)
and `imitation_rows.jsonl` (exact/near survivors only).

```bash
flex-arc hypothesis distill-teachers \
  --config configs/hypothesis/plan6_teacher.yaml \
  --harvest-dir outputs/teacher_harvest/<run_id>
```

Output: `outputs/teacher_distill/<run_id>/`

- `prior_rows.jsonl` — rows with `survival_probability`, `exactness_probability`,
  `failure_mode`, `repair_worthiness` for prior training
- `imitation_rows.jsonl` — exact survivors and high-confidence near-survivors
  for future proposer imitation training
- `distill_summary.json` — source effectiveness table

---

### Phase 3 — Train the teacher prior

Trains the multi-head prior on harvest rows. The harvest rows carry the full
feature schema so no translation is needed.

```bash
flex-arc hypothesis train-teacher-prior \
  --config configs/hypothesis/plan6_teacher_train.yaml \
  hypothesis.teacher_harvest_path=outputs/teacher_harvest/<run_id>/harvest_rows.jsonl \
  hypothesis.model_output_dir=outputs/hypothesis_models \
  hypothesis.teacher_prior_model_name=plan6_teacher_prior \
  train.epochs=50 \
  train.lr=0.001
```

Output: `outputs/hypothesis_models/<run_id>/model.pt`

Check `metrics.json` in that directory for training diagnostics:
- `survival_brier_train` / `survival_brier_validation`
- `failure_accuracy_train` / `failure_accuracy_validation`
- `repair_accuracy_train` / `repair_accuracy_validation`
- `train_outcome_histogram` / `validation_outcome_histogram`

---

### Phase 4A — Baseline evaluation (plan6, no teacher prior)

Evaluates the plan6 solver on the frozen 40-task validation set without any
learned prior. Use this as the control.

```bash
flex-arc evaluate \
  --config configs/model/plan6_hypothesis.yaml \
  data.eval_split=validation \
  data.debug_limit=40 \
  run.name=plan6_baseline
```

Output: `outputs/runs/<run_id>/metrics.json`

---

### Phase 4B — Teacher-prior evaluation (plan6 + teacher prior)

Same evaluation with teacher candidates enabled and the newly trained prior
active for ranking and pruning.

```bash
flex-arc evaluate \
  --config configs/model/plan6_teacher_next.yaml \
  data.eval_split=validation \
  data.debug_limit=40 \
  run.name=plan6_teacher_next \
  hypothesis.use_learned_prior=true \
  hypothesis.prior_model_path=outputs/hypothesis_models/<run_id>/model.pt \
  hypothesis.prior_prune_threshold=0.05 \
  hypothesis.prior_junk_threshold=0.9 \
  hypothesis.prior_rank_weight=1.5 \
  hypothesis.prior_min_keep=8
```

Output: `outputs/runs/<run_id>/`

New teacher-specific files in the run directory:
- `teacher_candidates_raw.jsonl`
- `teacher_candidates_deduped.jsonl`
- `teacher_candidates_ranked.jsonl`
- `novelty_summary.json`

---

### Phase 5 — Analysis reports

**Source effectiveness (who produced how many survivors):**

```bash
flex-arc analysis teacher-report \
  --run-dir outputs/teacher_harvest/<run_id>
```

Writes `teacher_report.json` with per-source exact/near/junk rates, score
stats, family-by-source breakdown, and perspective summary.

**Novelty pipeline analysis (dedup/novelty/quota metrics):**

```bash
flex-arc analysis teacher-novelty-report \
  --run-dir outputs/runs/<eval_run_id>
```

Reads `teacher_candidates_raw/deduped/ranked.jsonl` and `novelty_summary.json`
from an eval run. Writes `teacher_novelty_report.json` with:
- raw → deduped → ranked candidate counts
- collapse ratio
- novelty reason histogram
- ranked source and family histograms

**Standard hypothesis report (for any eval run):**

```bash
flex-arc analysis hypothesis-report \
  --run-dir outputs/runs/<run_id>
```

---

## Key config files

| File | Purpose |
|------|---------|
| `configs/model/plan6_teacher_next.yaml` | **Main eval config** — plan6 solver with all teacher features enabled |
| `configs/model/plan6_hypothesis.yaml` | Baseline eval config — plan6 solver, no teacher |
| `configs/hypothesis/plan6_teacher.yaml` | Harvest config — teacher stack, budgets, weak families |
| `configs/hypothesis/plan6_teacher_train.yaml` | Prior training config |
| `configs/hypothesis/base.yaml` | Shared hypothesis defaults |

---

## Key hypothesis config knobs

All live under the `hypothesis:` section (can be overridden on the CLI as
`hypothesis.<key>=<value>`).

### Teacher on/off

| Key | Default | Effect |
|-----|---------|--------|
| `teacher_enabled` | `false` | Master switch — enables teacher candidate generation |
| `canonicalize_teacher_candidates` | `false` | Enables canonical signature computation |
| `teacher_dedup_enabled` | `true` | Semantic dedup across lifted perspectives |
| `teacher_merge_base_proposals` | `true` | Merge shell + teacher candidates before falsification |

### Budgets

| Key | Default | Effect |
|-----|---------|--------|
| `teacher_candidate_budget` | `128` | Max teacher candidates per task passed to falsification |
| `teacher_top_k_per_source` | `48` | Max candidates taken from each teacher source |
| `collect_candidate_budget` | `160` | Total falsification budget (shell + teacher) |
| `max_hypotheses` | `128` | Max hypotheses evaluated by the solver |

### Novelty scoring

| Key | Default | Effect |
|-----|---------|--------|
| `teacher_novelty_threshold` | `0.2` | Candidates below this are low-novelty |
| `teacher_novelty_filter_mode` | `soft` | `soft` allows below-threshold with reserve; `hard` caps them |
| `teacher_novelty_weight` | `2.5` | Weight on novelty score in ranking |
| `teacher_confidence_weight` | `1.0` | Weight on teacher confidence in ranking |
| `teacher_weak_family_bonus` | `0.2` | Bonus for candidates in configured weak families |
| `teacher_redundancy_penalty` | `0.15` | Penalty for candidates with low canonical novelty |
| `teacher_novelty_reserve` | `4` | Min high-novelty slots reserved regardless of confidence |
| `teacher_low_novelty_reserve` | `2` | Max low-novelty slots in `hard` mode |

### Learned prior (applies to eval, not harvest)

| Key | Default | Effect |
|-----|---------|--------|
| `use_learned_prior` | `false` | Enable prior ranking/pruning |
| `prior_model_path` | `""` | Path to `model.pt` |
| `prior_prune_threshold` | `0.0` | Prune candidates with survival probability below this |
| `prior_junk_threshold` | `0.95` | Prune if junk probability exceeds this |
| `prior_rank_weight` | `1.5` | Weight of prior score in hypothesis ranking |
| `prior_min_keep` | `8` | Minimum candidates to keep regardless of pruning |

---

## Teacher sources

Three built-in symbolic teachers are always available. One external slot is
wired but disabled by default.

### perspective_teacher (Teacher A)

Generates broad candidates via color map inference, bbox crop, translate hints,
tile hints, reflect/rotate, subset recolor, and optionally lifts them under
perspective transforms. Primary source for diversity.

Config in `teacher.perspective_teacher`:
- `enabled: true`
- `top_k: 64`
- `allow_perspectives: true`

### program_teacher (Teacher B)

Generates multi-step compositions: crop→recolor, recolor→crop, crop→tile,
translate→recolor, delete→crop. Targets composition_like and weak families.

Config in `teacher.program_teacher`:
- `enabled: true`
- `top_k: 48`
- `allow_library_candidates: true`

### synthetic_teacher (Teacher C)

Generates sampled hypotheses for all six weak families (crop, recolor,
translate, tile, delete, constant fill). Training-data expansion only —
disabled by default for benchmark eval.

Config in `teacher.synthetic_teacher`:
- `enabled: false` (set `true` for dataset building only)
- `weak_family_limit_per_family: 200`

### external_teacher

Reads candidates from a pre-generated JSONL/JSON file or from a subprocess
command. Disabled until pointed at a real external source.

To enable via file:

```yaml
teacher:
  external_teacher:
    enabled: true
    top_k: 32
    candidates_path: "outputs/external_candidates/{task_id}.jsonl"
```

To enable via command:

```yaml
teacher:
  external_teacher:
    enabled: true
    top_k: 32
    command: "python scripts/my_external_proposer.py"
```

The command receives a JSON-serialized `TeacherRequest` on stdin and must
write `TeacherHypothesis` records to stdout as JSON array or JSONL.

Required fields in each record: `template_family`, `template_type`,
`operator_graph`, `binding_rule_type`, `binding_params`,
`composition_depth`, `expected_output_shape_behavior`, `source_perspective`.

---

## Metrics to watch

The primary target from PLAN6_TEACHER_NEXT is:

> **Double exact hypothesis recall for at least one weak family on the frozen
> 40-task validation set without harming reflect/rotate.**

Track in `metrics.json` of any eval run:

| Metric | What it measures |
|--------|-----------------|
| `exact_task_solve_rate` | Fraction of tasks with a fully correct prediction |
| `exact_train_pair_consistency_rate` | Fraction of train pairs exactly matched by best hypothesis |
| `final_test_accuracy` | Grid-exact accuracy on test inputs |

Track per-family exact recall in the `teacher_report.json` and
`teacher_novelty_report.json` produced by the analysis commands.

Track in `novelty_summary.json` (written per eval run and per harvest):

| Key | What it tells you |
|-----|-------------------|
| `collapse_ratio` | Fraction of raw candidates removed by dedup — should be >0.2 |
| `non_shell_novel_ranked` | Candidates in the ranked set with novelty > 0.5 — want this >0 |
| `novelty_reason_histogram` | How many candidates were novel vs. shell duplicates |

If `collapse_ratio` is near zero, teacher and shell are proposing structurally
different things — good. If `non_shell_novel_ranked` is near zero, the teacher
is still mostly duplicating the shell — bad; raise `teacher_novelty_threshold`
or add a more divergent source.

---

## Troubleshooting

**`flex-arc: command not found`**
Run `pip install -e .` inside the `flex-arc` conda environment.

**`FileNotFoundError: train.jsonl`**
Run `flex-arc data download` and `flex-arc data prepare` first.

**Prior training fails with "no rows"**
The harvest path in `hypothesis.teacher_harvest_path` does not exist or is
empty. Run Phase 1 first, then point the path at the generated
`harvest_rows.jsonl`.

**`teacher_enabled` has no effect**
The solver reads this key from `hypothesis.teacher_enabled`. Make sure you are
using `configs/model/plan6_teacher_next.yaml` or `plan6_teacher_hypothesis.yaml`
as your eval config, not `plan6_hypothesis.yaml` (which has no teacher config).

**Novelty scores all near 0**
The shell and teacher are proposing the same operators. Either the task family
is very constrained (expected) or the teacher adapter is returning near-identical
candidates. Check `teacher_candidates_raw.jsonl` for operator diversity.

**`external_teacher` produces no candidates**
`is_available()` returns `false` when both `command` and `candidates_path` are
empty strings. Set at least one of them in the config.
