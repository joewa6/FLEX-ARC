#!/usr/bin/env bash
# PLAN6_TEACHER experiment runner
# Runs: teacher harvest → distill → train prior → eval (baseline vs teacher) → compare
#
# Usage:
#   ./scripts/run_plan6_teacher_experiment.sh            # full run, all 360 train tasks
#   ./scripts/run_plan6_teacher_experiment.sh --smoke    # smoke: 40 tasks, 20 epochs

set -euo pipefail
cd "$(dirname "$0")/.."

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate flex-arc

TIMESTAMP=$(date -u +"%Y%m%dT%H%M%SZ")
SMOKE=0
HARVEST_LIMIT=""
EVAL_LIMIT="40"
PRIOR_EPOCHS="50"
TRAIN_LR="0.001"

for arg in "$@"; do
  case $arg in
    --smoke)
      SMOKE=1
      HARVEST_LIMIT="40"
      PRIOR_EPOCHS="20"
      ;;
  esac
done

RUN_DIR="outputs/experiments/plan6_teacher_${TIMESTAMP}"
mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/run.log"

log() { echo "$*" | tee -a "$LOG"; }

log "================================================"
log "PLAN6_TEACHER experiment — $TIMESTAMP"
log "smoke=$SMOKE  harvest_limit=${HARVEST_LIMIT:-all}  epochs=$PRIOR_EPOCHS"
log "================================================"

# ------------------------------------------------------------------ #
# PHASE 1: Teacher harvest                                             #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 1: Teacher Harvest ==="
log "$(date -u)"

if [ -n "$HARVEST_LIMIT" ]; then
  conda run -n flex-arc flex-arc hypothesis harvest-teachers \
    --config configs/hypothesis/plan6_teacher.yaml \
    "data.debug_limit=$HARVEST_LIMIT" \
    2>&1 | tee -a "$LOG"
else
  conda run -n flex-arc flex-arc hypothesis harvest-teachers \
    --config configs/hypothesis/plan6_teacher.yaml \
    2>&1 | tee -a "$LOG"
fi

HARVEST_DIR=$(ls -td outputs/teacher_harvest/*/ 2>/dev/null | head -1)
HARVEST_ROWS="$HARVEST_DIR/harvest_rows.jsonl"
log "Harvest dir: $HARVEST_DIR"

conda run -n flex-arc python -c "
import json
rows = [json.loads(l) for l in open('$HARVEST_ROWS')]
total = len(rows)
exact = sum(1 for r in rows if r.get('survived_exact'))
near  = sum(1 for r in rows if r.get('survived_near'))
from collections import Counter
by_fam = Counter(r.get('template_family','?') for r in rows if r.get('survived_exact'))
by_src = Counter(r.get('teacher_source','shell') for r in rows if r.get('survived_exact'))
print(f'Harvest: {total} rows  exact={exact} ({100*exact/max(1,total):.1f}%)  near={near}')
print(f'Exact by family: {dict(by_fam.most_common())}')
print(f'Exact by source: {dict(by_src.most_common())}')
" 2>&1 | tee -a "$LOG"

# ------------------------------------------------------------------ #
# PHASE 2: Distill                                                     #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 2: Distill ==="
log "$(date -u)"

conda run -n flex-arc flex-arc hypothesis distill-teachers \
  --config configs/hypothesis/plan6_teacher.yaml \
  --harvest-dir "$HARVEST_DIR" \
  2>&1 | tee -a "$LOG"

# ------------------------------------------------------------------ #
# PHASE 3: Train prior on harvest rows                                 #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 3: Train Teacher Prior ==="
log "$(date -u)"

MODEL_OUTPUT="$RUN_DIR/model"
mkdir -p "$MODEL_OUTPUT"

conda run -n flex-arc flex-arc hypothesis train-teacher-prior \
  --config configs/hypothesis/plan6_teacher_train.yaml \
  "hypothesis.teacher_harvest_path=$HARVEST_ROWS" \
  "hypothesis.model_output_dir=$MODEL_OUTPUT" \
  "hypothesis.teacher_prior_model_name=plan6_teacher_prior" \
  "train.epochs=$PRIOR_EPOCHS" \
  "train.lr=$TRAIN_LR" \
  2>&1 | tee -a "$LOG"

MODEL_RUN_DIR=$(ls -td "$MODEL_OUTPUT"/*/ 2>/dev/null | head -1)
MODEL_PT="${MODEL_RUN_DIR}model.pt"
log "Model: $MODEL_PT"

if [ -f "${MODEL_RUN_DIR}metrics.json" ]; then
  conda run -n flex-arc python -c "
import json
m = json.load(open('${MODEL_RUN_DIR}metrics.json'))
scalar = {k: round(v,4) if isinstance(v,float) else v for k,v in m.items() if not isinstance(v,dict)}
print('Training metrics:', json.dumps(scalar, indent=2))
" 2>&1 | tee -a "$LOG"
fi

# ------------------------------------------------------------------ #
# PHASE 4A: Baseline eval — plan6, no prior                           #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 4A: Baseline Eval (plan6, no prior) ==="
log "$(date -u)"

EVAL_BASELINE="$RUN_DIR/eval_baseline"
mkdir -p "$EVAL_BASELINE"

conda run -n flex-arc flex-arc evaluate \
  --config configs/model/plan6_hypothesis.yaml \
  "data.eval_split=validation" \
  "data.debug_limit=$EVAL_LIMIT" \
  "run.output_dir=$EVAL_BASELINE" \
  "run.name=plan6_baseline" \
  2>&1 | tee -a "$LOG"

BASELINE_RUN=$(ls -td "$EVAL_BASELINE"/*/ 2>/dev/null | head -1)
log "Baseline run: $BASELINE_RUN"

if [ -f "${BASELINE_RUN}metrics.json" ]; then
  conda run -n flex-arc python -c "
import json
m = json.load(open('${BASELINE_RUN}metrics.json'))
keys = ['exact_task_solve_rate','exact_train_pair_consistency_rate','final_test_accuracy']
print('Baseline metrics:')
for k in keys:
    if k in m: print(f'  {k}: {m[k]:.4f}')
" 2>&1 | tee -a "$LOG"
fi

# ------------------------------------------------------------------ #
# PHASE 4B: Teacher-prior eval                                         #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 4B: Teacher Prior Eval ==="
log "$(date -u)"

EVAL_TEACHER="$RUN_DIR/eval_teacher"
mkdir -p "$EVAL_TEACHER"

conda run -n flex-arc flex-arc evaluate \
  --config configs/model/plan6_teacher_hypothesis.yaml \
  "data.eval_split=validation" \
  "data.debug_limit=$EVAL_LIMIT" \
  "run.output_dir=$EVAL_TEACHER" \
  "run.name=plan6_teacher" \
  "hypothesis.use_learned_prior=true" \
  "hypothesis.prior_model_path=$MODEL_PT" \
  "hypothesis.prior_prune_threshold=0.05" \
  "hypothesis.prior_junk_threshold=0.9" \
  "hypothesis.prior_rank_weight=1.5" \
  "hypothesis.prior_min_keep=8" \
  2>&1 | tee -a "$LOG"

TEACHER_RUN=$(ls -td "$EVAL_TEACHER"/*/ 2>/dev/null | head -1)
log "Teacher run: $TEACHER_RUN"

if [ -f "${TEACHER_RUN}metrics.json" ]; then
  conda run -n flex-arc python -c "
import json
m = json.load(open('${TEACHER_RUN}metrics.json'))
keys = ['exact_task_solve_rate','exact_train_pair_consistency_rate','final_test_accuracy']
print('Teacher metrics:')
for k in keys:
    if k in m: print(f'  {k}: {m[k]:.4f}')
" 2>&1 | tee -a "$LOG"
fi

# ------------------------------------------------------------------ #
# PHASE 5: Teacher harvest report                                      #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 5: Teacher Report ==="

conda run -n flex-arc flex-arc analysis teacher-report \
  --run-dir "$HARVEST_DIR" \
  --output "$RUN_DIR/teacher_report.json" \
  2>&1 | tee -a "$LOG"

# ------------------------------------------------------------------ #
# PHASE 6: Comparison report                                           #
# ------------------------------------------------------------------ #
log ""
log "=== PHASE 6: Comparison Report ==="
log "$(date -u)"

REPORT_PY="$RUN_DIR/make_report.py"
cat > "$REPORT_PY" << 'PYEOF'
import json, sys
from pathlib import Path
from collections import defaultdict, Counter

run_dir      = Path(sys.argv[1])
harvest_path = Path(sys.argv[2])
baseline_run = Path(sys.argv[3])
teacher_run  = Path(sys.argv[4])
timestamp    = sys.argv[5]

def load_metrics(p):
    f = p / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}

def family_exact_recall(run_path):
    f = run_path / "search_summary.jsonl"
    if not f.exists():
        return {}
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    fam_exact = defaultdict(int)
    fam_total = defaultdict(int)
    for r in rows:
        fam = r.get("expected_family") or r.get("template_family") or "unknown"
        fam_total[fam] += 1
        if float(r.get("exact_train_consistency", 0)) >= 1.0:
            fam_exact[fam] += 1
    return {f: {"exact": fam_exact[f], "total": fam_total[f],
                "recall": round(fam_exact[f] / max(1, fam_total[f]), 4)}
            for f in sorted(fam_total)}

harvest_rows = []
if harvest_path.exists():
    harvest_rows = [json.loads(l) for l in harvest_path.read_text().splitlines() if l.strip()]

bm = load_metrics(baseline_run)
tm = load_metrics(teacher_run)
key_metrics = ["exact_task_solve_rate", "exact_train_pair_consistency_rate", "final_test_accuracy"]

report = {
    "timestamp": timestamp,
    "harvest_total_rows": len(harvest_rows),
    "harvest_exact_rows": sum(1 for r in harvest_rows if r.get("survived_exact")),
    "harvest_near_rows": sum(1 for r in harvest_rows if r.get("survived_near")),
    "harvest_teacher_exact_by_source": dict(Counter(
        r.get("teacher_source", "shell") for r in harvest_rows if r.get("survived_exact")
    ).most_common()),
    "harvest_exact_by_family": dict(Counter(
        r.get("template_family", "?") for r in harvest_rows if r.get("survived_exact")
    ).most_common()),
    "baseline": {k: bm.get(k) for k in key_metrics},
    "teacher":  {k: tm.get(k) for k in key_metrics},
    "delta":    {k: round((tm.get(k, 0) or 0) - (bm.get(k, 0) or 0), 4) for k in key_metrics},
    "baseline_family_recall": family_exact_recall(baseline_run),
    "teacher_family_recall":  family_exact_recall(teacher_run),
}

out = run_dir / "report.json"
out.write_text(json.dumps(report, indent=2))

W = 55
print()
print("=" * 70)
print("  PLAN6_TEACHER EXPERIMENT — RESULTS")
print("=" * 70)
print(f"  Harvest: {report['harvest_total_rows']} rows | "
      f"exact={report['harvest_exact_rows']} "
      f"({100*report['harvest_exact_rows']/max(1,report['harvest_total_rows']):.1f}%) | "
      f"near={report['harvest_near_rows']}")
print(f"  Exact by source:  {report['harvest_teacher_exact_by_source']}")
print(f"  Exact by family:  {report['harvest_exact_by_family']}")
print()
print("  Metric comparison (baseline → teacher | delta):")
for k in key_metrics:
    b = report["baseline"].get(k)
    t = report["teacher"].get(k)
    d = report["delta"].get(k, 0)
    if b is not None and t is not None:
        arrow = "↑" if d > 0.001 else "↓" if d < -0.001 else "~"
        print(f"    {k:{W}s}: {b:.4f} → {t:.4f}  {arrow}{abs(d):.4f}")
print()
print("  Family exact-hypothesis recall (baseline → teacher):")
all_fams = sorted(set(report["baseline_family_recall"]) | set(report["teacher_family_recall"]))
for fam in all_fams:
    b_r = report["baseline_family_recall"].get(fam, {}).get("recall", 0.0)
    t_r = report["teacher_family_recall"].get(fam, {}).get("recall", 0.0)
    d_r = t_r - b_r
    arrow = "↑" if d_r > 0.01 else "↓" if d_r < -0.01 else "~"
    b_c = report["baseline_family_recall"].get(fam, {}).get("exact", 0)
    t_c = report["teacher_family_recall"].get(fam, {}).get("exact", 0)
    print(f"    {fam:35s}: {b_r:.3f}({b_c:3d}) → {t_r:.3f}({t_c:3d})  {arrow}{abs(d_r):.3f}")
print()
print(f"  Report: {out}")
print("=" * 70)
PYEOF

conda run -n flex-arc python "$REPORT_PY" \
  "$RUN_DIR" "$HARVEST_ROWS" "$BASELINE_RUN" "$TEACHER_RUN" "$TIMESTAMP" \
  2>&1 | tee -a "$LOG"

log ""
log "Experiment complete: $RUN_DIR"
log "$(date -u)"
