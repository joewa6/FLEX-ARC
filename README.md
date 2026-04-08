# FLEX-ARC

Object-Centric Adaptive Reasoning via Meta-Controlled Schema Search.

FLEX-ARC is a runnable research scaffold for ARC-AGI experiments. It keeps the first engineering path deliberately simple and reproducible: download data, prepare canonical task files, run object-centric symbolic baselines, evaluate, tune with Optuna, benchmark repeated seeds, and inspect failures. The package also includes explicit extension points for multiple object parses, scene graphs, schema memory, trace memory, feedback control, consistency scoring, and search.

## Install

```bash
conda env create -f environment.yml
conda activate flex-arc
pip install -e .
```

## Data

ARC-AGI-1 is the default dataset. Public evaluation tasks are prepared as `public_evaluation` but are isolated from development by default; development runs use a deterministic split from the public training tasks.

```bash
flex-arc data download --dataset arc_agi_1
flex-arc data prepare --dataset arc_agi_1 --debug-limit 20
```

Optional ARC-AGI-2 support:

```bash
flex-arc data download --dataset arc_agi_2
flex-arc data prepare --dataset arc_agi_2 --debug-limit 20
```

Prepared files are written under `data/processed/<dataset>/`:

```text
train.jsonl
validation.jsonl
public_evaluation.jsonl
manifest.json
```

## Baseline Evaluation

```bash
flex-arc evaluate --config configs/model/hybrid_baseline.yaml data.debug_limit=20
flex-arc evaluate --config configs/model/baseline_plus.yaml data.debug_limit=20 memory.updates_enabled=false
```

Each run writes:

```text
outputs/runs/<run_id>/
  resolved_config.yaml
  metrics.json
  predictions.jsonl
  summary.csv
```

The default baseline selects among:

- copy input
- most common output shape and fill color
- nearest train example by shape and color histogram
- consistent color map
- crop nonzero bounding box

## Training Commands

These commands create real local artifacts and initialize trainable PyTorch components where applicable. They are intentionally lightweight in the first pass.

```bash
flex-arc train perception --config configs/train/perception.yaml
flex-arc train operators --config configs/train/operators.yaml
flex-arc train controller --config configs/train/controller.yaml
```

## Hyperparameter Tuning

```bash
flex-arc tune optuna --config configs/tune/optuna.yaml --n-trials 20
```

The study uses SQLite by default:

```text
outputs/studies/flex_arc_debug.db
outputs/studies/best_config.yaml
```

Tuned parameters include beam width, retrieval top-k, compactness penalty, and number of candidate parses.

## Continual Prior-Building

The continual runner is a diagnostic memory-building loop, not predictor training. It samples ARC training tasks, runs bounded baseline-plus attempts, accepts only gated memory writes, and checkpoints on a frozen validation slice with memory writes disabled.

Small smoke run:

```bash
flex-arc continual build-priors \
  --config configs/continual/prior_build.yaml \
  continual.task_limit=5 \
  continual.episodes=5 \
  continual.attempts_per_task=2 \
  continual.checkpoint_every=0 \
  continual.write_reasoning_memory=false
```

Larger local run:

```bash
flex-arc continual build-priors --config configs/continual/prior_build.yaml
```

Reports:

```bash
flex-arc analysis checkpoint-report --run-dir outputs/continual/runs/<run_id>
flex-arc analysis memory-rollup --memory-output-root outputs/memory
```

## Repeated Benchmarks

```bash
flex-arc benchmark repeated --config configs/base.yaml --seeds 0,1,2 --debug-limit 20
```

Aggregate output:

```text
outputs/reports/repeated_benchmark.csv
```

## Ablations

```bash
flex-arc ablation run --config configs/ablation/no_schema_memory.yaml
flex-arc ablation run --config configs/ablation/no_trace_memory.yaml
flex-arc ablation run --config configs/ablation/no_feedback_controller.yaml
flex-arc ablation run --config configs/ablation/single_parse_only.yaml
flex-arc ablation run --config configs/ablation/handbuilt_proposer.yaml
flex-arc ablation run --config configs/ablation/learned_proposer.yaml
flex-arc ablation run --config configs/ablation/symbolic_only.yaml
flex-arc ablation run --config configs/ablation/no_compactness.yaml
flex-arc ablation run --config configs/ablation/no_repair.yaml
flex-arc ablation run --config configs/ablation/no_memory_updates.yaml
flex-arc ablation run --config configs/ablation/no_uncertainty_switching.yaml
```

## Error Analysis

```bash
flex-arc analysis errors --run outputs/runs/<run_id>
```

This writes `error_summary.json` into the run directory.

The package also includes `flex_arc.evaluation.diagnostics.make_diagnostic_tasks()` for synthetic stress cases covering same-surface/different-rule, same-rule/different-decomposition, and partial trace reuse.

## Repository Map

```text
configs/                 YAML experiment configs and ablations
data/                    Raw, processed, and cache directories
outputs/                 Runs, Optuna studies, and reports
scripts/                 Thin compatibility entry points
src/flex_arc/data/       Canonical ARC task types, download, prepare, loader
src/flex_arc/perception/ Multiple object parse proposal modules
src/flex_arc/scene_graph/ Typed scene graph construction
src/flex_arc/operators/  Executable typed operator library
src/flex_arc/schema/     Schema template memory and retrieval
src/flex_arc/traces/     Explicit trace graph memory and editing
src/flex_arc/controller/ Heuristic and learned feedback controllers
src/flex_arc/consistency/Train-pair consistency engine
src/flex_arc/search/     Beam and best-first search shells
src/flex_arc/evaluation/ Baselines, evaluator, metrics
src/flex_arc/analysis/   Error reports and plotting helpers
src/flex_arc/memory/     Episode stores, schema stats, trace fragments, write gate
src/flex_arc/training/   Train stubs and continual prior-building loop
tests/                   Unit tests
```

## Tests

```bash
pytest
```

## First Week Engineering Roadmap

1. Harden data support across ARC-AGI-1 and ARC-AGI-2 layouts.
2. Expand synthetic task generation for object proposer and operator grounding.
3. Replace the baseline trace proxy with executable trace induction for simple transform families.
4. Add schema induction from solved traces and retrieval-backed beam candidates.
5. Train the learned controller on logged search trajectories.
6. Add diagnostic synthetic subsets for schema seduction, ambiguous fits, and memory interference.
7. Produce a benchmark table comparing baseline and ablation configs on a fixed dev subset.
