#!/usr/bin/env bash
set -euo pipefail

cd /Users/joe/FLEX_ARC

DATASET="${DATASET:-arc_agi_1}"
TASK_LIMIT="${TASK_LIMIT:-400}"
SPLIT="${SPLIT:-train}"
SEEDS="${SEEDS:-0,1,2}"
TRIALS="${TRIALS:-60}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate flex-arc

echo "== FLEX-ARC overnight search-and-diagnose run =="
echo "dataset=${DATASET} task_limit=${TASK_LIMIT} split=${SPLIT} seeds=${SEEDS} trials=${TRIALS}"

python -m compileall -q src tests scripts
pytest -q

flex-arc data download --dataset "${DATASET}"
flex-arc data prepare --dataset "${DATASET}" --debug-limit "${TASK_LIMIT}"

echo "== Job 1/2: broad variant benchmark =="
flex-arc benchmark repeated \
  --seeds "${SEEDS}" \
  --debug-limit "${TASK_LIMIT}" \
  --variants configs/model/hybrid_baseline.yaml,configs/model/baseline_plus.yaml \
  "data.eval_split=${SPLIT}" \
  memory.updates_enabled=false

cp outputs/reports/repeated_benchmark.csv outputs/reports/overnight_broad_benchmark.csv
flex-arc analysis overnight-report \
  --benchmark-csv outputs/reports/overnight_broad_benchmark.csv \
  --output outputs/reports/overnight_broad_report.md

echo "== Job 3: Optuna baseline_plus sweep =="
flex-arc tune optuna \
  --config configs/tune/overnight_baseline_plus.yaml \
  --n-trials "${TRIALS}"

echo "== Job 4: confirm exported best config =="
flex-arc benchmark repeated \
  --config outputs/studies/overnight_best_config.yaml \
  --seeds "${SEEDS}" \
  --debug-limit "${TASK_LIMIT}" \
  "data.eval_split=${SPLIT}" \
  memory.updates_enabled=false

cp outputs/reports/repeated_benchmark.csv outputs/reports/overnight_best_benchmark.csv

echo "== Job 5: generate morning report =="
flex-arc analysis overnight-report \
  --benchmark-csv outputs/reports/overnight_best_benchmark.csv \
  --output outputs/reports/overnight_report.md

echo "Done. Read outputs/reports/overnight_report.md and outputs/reports/overnight_broad_benchmark.csv"
