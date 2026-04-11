#!/usr/bin/env bash
set -euo pipefail

cd /Users/joe/FLEX_ARC

DATASET="${DATASET:-arc_agi_1}"
TASK_LIMIT="${TASK_LIMIT:-400}"
EPISODES="${EPISODES:-500}"
ATTEMPTS="${ATTEMPTS:-16}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-50}"
CHECKPOINT_LIMIT="${CHECKPOINT_LIMIT:-80}"
VALIDATION_LIMIT="${VALIDATION_LIMIT:-80}"
RECALL_LIMIT="${RECALL_LIMIT:-200}"
CANDIDATE_BUDGET="${CANDIDATE_BUDGET:-120}"
MIN_CONSISTENCY="${MIN_CONSISTENCY:-0.25}"
EPISODE_TIMEOUT_SEC="${EPISODE_TIMEOUT_SEC:-120}"
STAMP="${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate flex-arc

LOG_DIR="outputs/library_learning/overnight_logs"
mkdir -p "${LOG_DIR}"

CONTINUAL_OUT="outputs/continual/runs_plan4b_${STAMP}"
MEMORY_OUT="outputs/memory/plan4b_${STAMP}"
REASONING_MEMORY_ROOT="data/cache/memory_plan4b_${STAMP}"
LIBRARY_OUT="outputs/library_learning/runs_plan4b_${STAMP}"
PROMOTION_OUT="outputs/library_learning/promotions_plan4b_${STAMP}"
BASE_RECALL_OUT="outputs/reports/proposal_recall_plan4b_base_${STAMP}"
RECOGNIZER_RECALL_OUT="outputs/reports/proposal_recall_plan4b_recognizer_${STAMP}"

print_section() {
  echo
  echo "== $1 =="
}

print_section "FLEX-ARC PLAN4B overnight library-learning run"
echo "stamp=${STAMP}"
echo "dataset=${DATASET} task_limit=${TASK_LIMIT} episodes=${EPISODES} attempts=${ATTEMPTS}"
echo "episode_timeout_sec=${EPISODE_TIMEOUT_SEC}"
echo "memory_out=${MEMORY_OUT}"
echo "write_reasoning_memory=false"
echo "promotion writes disabled by default"

print_section "Sanity checks"
python -m compileall -q src tests scripts
pytest -q

print_section "Data preparation"
flex-arc data download --dataset "${DATASET}"
flex-arc data prepare --dataset "${DATASET}" --debug-limit "${TASK_LIMIT}"

print_section "Collect train-side episodes without reasoning-memory promotion"
flex-arc continual build-priors \
  --config configs/experiments/plan3_overnight_hybrid.yaml \
  "data.dataset=${DATASET}" \
  "continual.task_limit=${TASK_LIMIT}" \
  "continual.episodes=${EPISODES}" \
  "continual.attempts_per_task=${ATTEMPTS}" \
  "continual.checkpoint_every=${CHECKPOINT_EVERY}" \
  "continual.checkpoint_limit=${CHECKPOINT_LIMIT}" \
  "continual.progress_every=10" \
  "continual.log_episode_start=true" \
  "continual.episode_timeout_sec=${EPISODE_TIMEOUT_SEC}" \
  "continual.output_dir=${CONTINUAL_OUT}" \
  "continual.memory_output_root=${MEMORY_OUT}" \
  "continual.write_reasoning_memory=false" \
  "memory.root=${REASONING_MEMORY_ROOT}" \
  "memory.updates_enabled=false"

EPISODES_PATH="${MEMORY_OUT}/episodes/episodes.jsonl"

print_section "Build mined fragment library and recognition prior"
flex-arc library build-priors \
  --config configs/library/learning.yaml \
  "data.dataset=${DATASET}" \
  "library_learning.episode_paths=${EPISODES_PATH}" \
  "library_learning.output_dir=${LIBRARY_OUT}" \
  "library_learning.min_consistency=${MIN_CONSISTENCY}" \
  "library_learning.include_synthetic=true"

LATEST_LIBRARY_RUN="$(find "${LIBRARY_OUT}" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)"
RECOGNIZER_PATH="${LATEST_LIBRARY_RUN}/recognizer.json"
FRAGMENTS_PATH="${LATEST_LIBRARY_RUN}/fragments.jsonl"

print_section "Run frozen-validation gate with promotion disabled"
flex-arc library gate-promotion \
  --config configs/library/learning.yaml \
  "data.dataset=${DATASET}" \
  "library_learning.recognizer_path=${RECOGNIZER_PATH}" \
  "library_learning.fragments_path=${FRAGMENTS_PATH}" \
  "library_learning.promotion_output_dir=${PROMOTION_OUT}" \
  "library_learning.validation_limit=${VALIDATION_LIMIT}" \
  "library_learning.candidate_budget=${CANDIDATE_BUDGET}" \
  "library_learning.progress_every=20" \
  "library_learning.write_promoted_library=false"

print_section "Run train proposal-recall baseline and recognizer comparison"
flex-arc analysis proposal-recall \
  --config configs/model/baseline_plus_proposer.yaml \
  --dataset "${DATASET}" \
  --split train \
  --limit "${RECALL_LIMIT}" \
  --output-dir "${BASE_RECALL_OUT}" \
  --candidate-budget "${CANDIDATE_BUDGET}" \
  --progress-every 25 \
  memory.updates_enabled=false

flex-arc analysis proposal-recall \
  --config configs/model/baseline_plus_proposer.yaml \
  --dataset "${DATASET}" \
  --split train \
  --limit "${RECALL_LIMIT}" \
  --output-dir "${RECOGNIZER_RECALL_OUT}" \
  --candidate-budget "${CANDIDATE_BUDGET}" \
  --progress-every 25 \
  memory.updates_enabled=false \
  "library.recognizer_path=${RECOGNIZER_PATH}" \
  "library.fragments_path=${FRAGMENTS_PATH}" \
  library.recognizer_weight=0.5

print_section "PLAN4B output summary"
echo "episodes_path=${EPISODES_PATH}"
echo "library_run=${LATEST_LIBRARY_RUN}"
echo "recognizer_path=${RECOGNIZER_PATH}"
echo "fragments_path=${FRAGMENTS_PATH}"
echo "promotion_dir=$(find "${PROMOTION_OUT}" -mindepth 1 -maxdepth 1 -type d | sort | tail -1)"
echo "base_recall=${BASE_RECALL_OUT}/proposal_recall_summary.json"
echo "recognizer_recall=${RECOGNIZER_RECALL_OUT}/proposal_recall_summary.json"
echo "Done. Do not promote unless promotion_summary.json accepted=true with positive held-out delta."
