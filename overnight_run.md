# FLEX-ARC Overnight Search-And-Diagnose Run

This is an overnight diagnostic protocol, not a training run. It answers:

1. Does `baseline_plus` beat `hybrid_baseline` on a larger local slice?
2. Which schema buckets fail most?
3. Which fallback traces dominate?
4. Which search/trace parameters reduce fallback and improve train consistency?

Do not use the public evaluation split for this run. Keep memory updates off.

## One-Command Run

From `/Users/joe/FLEX_ARC`:

```bash
bash scripts/overnight_run.sh
```

Defaults:

```text
DATASET=arc_agi_1
TASK_LIMIT=400
SPLIT=train
SEEDS=0,1,2
TRIALS=60
```

Override example for a shorter run:

```bash
TASK_LIMIT=200 SEEDS=0,1 TRIALS=40 bash scripts/overnight_run.sh
```

## Manual Commands

Prepare a larger deterministic local pool:

```bash
flex-arc data download --dataset arc_agi_1
flex-arc data prepare --dataset arc_agi_1 --debug-limit 400
```

Run broad baseline comparison:

```bash
flex-arc benchmark repeated \
  --seeds 0,1,2 \
  --debug-limit 400 \
  --variants configs/model/hybrid_baseline.yaml,configs/model/baseline_plus.yaml \
  data.eval_split=train \
  memory.updates_enabled=false
```

Run resumable Optuna sweep:

```bash
flex-arc tune optuna \
  --config configs/tune/overnight_baseline_plus.yaml \
  --n-trials 60
```

Confirm exported best config:

```bash
flex-arc benchmark repeated \
  --config outputs/studies/overnight_best_config.yaml \
  --seeds 0,1,2 \
  --debug-limit 400 \
  data.eval_split=train \
  memory.updates_enabled=false
```

Generate the morning report:

```bash
flex-arc analysis overnight-report \
  --benchmark-csv outputs/reports/repeated_benchmark.csv \
  --output outputs/reports/overnight_report.md
```

## Morning Checklist

Read:

```bash
cat outputs/reports/repeated_benchmark.csv
sed -n '1,240p' outputs/reports/overnight_report.md
cat outputs/studies/overnight_best_config.yaml
```

Decision rules:

- If fallback rate drops and train consistency rises, continue improving the successful trace family.
- If fallback stays high and search steps are high, constrain search and improve trace factories.
- If a single schema bucket dominates failures, implement the next exact-fit trace factory for that bucket.
- If solve rate is flat but train consistency improves, keep trace quality as the focus.

Do not turn on memory updates until the no-memory run has a stable baseline.

