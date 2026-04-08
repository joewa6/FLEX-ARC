# FLEX-ARC Updated Plan

## 1. Current state

The codebase now has a **working research scaffold** and a **real experimental loop**, but it is **not yet** the full adaptive FLEX-ARC reasoner.

What already works:
- reproducible environment and CLI
- ARC-AGI-1 download and canonical preparation
- baseline evaluation loop
- baseline-plus execution path through schemas, traces, search artifacts, and logging
- Optuna-based parameter sweeps with resumable SQLite storage
- repeated benchmark reporting
- passing tests

What does **not** yet work well:
- trace generation is too weak
- candidate search mostly ends in dead `copy` traces
- memory updates are not yet the main engine of improvement
- validation discipline exists, but continual memory writing is not yet fully wired

That diagnosis is consistent with current ARC research: recent progress has come from **refinement loops**, feedback-guided search, and test-time adaptation rather than pure one-shot prediction. It also matches recent memory work showing that **abstracted concepts distilled from rollouts** are more useful than just caching raw solved instances. 

## 2. Strategic shift

We are changing the overnight workflow from:

**parameter sweep only**

into:

**continual prior-building over ARC tasks with strict memory distillation and frozen validation checkpoints**

This means the system will:
1. pick a task from the development pool
2. attempt it multiple times with bounded search
3. keep only distilled, reusable takeaways
4. update priors and memory
5. move on to another task
6. periodically evaluate on a frozen validation slice with memory writes disabled

The system is therefore not being trained as a predictor. It is being improved as a **problem-solving engine** that learns which parses, schemas, and trace fragments are worth trying.

## 3. External grounding

This plan is aligned with the public ARC setup and recent ARC literature:
- ARC-AGI-1 contains **400 public training tasks** intended to expose core priors, and **400 public evaluation tasks** intended for local evaluation; evaluation information should not leak into development. citeturn755656search0turn755656search11
- The ARC Prize 2025 report identifies the **refinement loop** as the defining theme: per-task iterative optimization guided by feedback. citeturn755656search3turn755656search7
- ArcMemo reports that **abstract concepts distilled from rollouts** outperform simple instance-only memory and that **dynamic memory updates** outperform fixed memory under more attempts. citeturn755656search2turn755656search13
- Optuna supports resumable studies and recommends care with reproducibility, especially under pruning and parallel/distributed execution. citeturn755656search1turn755656search5

## 4. Core objective

The immediate engineering objective is:

**Improve the quality of priors over object hypotheses, schema choice, and trace fragments by repeated task-centric search episodes, while protecting a frozen validation slice from contamination.**

This is the key thing to optimize over the next stage.

## 5. Dataset policy

### 5.1 Development pool
Use only the **public ARC-AGI-1 training tasks** for continual prior-building.

Recommended split:
- `train_dev`: 320 tasks
- `train_checkpoint_val`: 80 tasks

If you want to keep the existing 360/40 split for now, that is acceptable for the first iteration. But the medium-term target should be a slightly larger frozen checkpoint slice, because 40 tasks is noisy.

### 5.2 Frozen validation
The checkpoint validation slice must be:
- fixed by seed
- never used for memory writes
- never used to update priors
- only used for evaluation checkpoints

### 5.3 Public evaluation set
The **public evaluation set** remains untouched during this loop and is only used for occasional external sanity checks after major milestones. citeturn755656search0turn755656search11

## 6. New learning loop

## 6.1 High-level loop
For each episode:
1. sample a task from the scheduler
2. generate candidate parses
3. retrieve top-k schemas
4. instantiate traces
5. run bounded search
6. rank best explanation
7. distill memory write candidates
8. update memory if write gate passes
9. move to next task
10. every `M` tasks, run frozen validation checkpoint

## 6.2 Key principle
**Do not store raw search junk.**

The memory should grow by storing distilled structure, not by hoarding failed rollouts.

## 7. Task scheduler

Maintain three pools:
- `unsolved`
- `recently_improved`
- `solved`

Sampling mix:
- 70% from `unsolved`
- 20% from `recently_improved`
- 10% from `solved`

Rationale:
- unsolved tasks drive discovery
- recently improved tasks test whether new priors can finish the job
- solved tasks allow consolidation and fragment extraction

Additional priority signals:
- high schema uncertainty
- high non-fallback candidate rate but still unsolved
- repeated shape-mismatch failure
- repeated wrong-subset failure

## 8. Per-task attempt protocol

For each sampled task:
- set `n_attempts = 12` initially
- each attempt may vary:
  - parse choice
  - schema retrieval ordering
  - trace instantiation
  - bounded search path
  - thresholds where stochasticity is allowed

Within each attempt:
1. generate up to `max_candidate_parses`
2. score each parse
3. retrieve top-k schemas per parse
4. instantiate candidate traces
5. run search over `(parse, schema, trace)` triples
6. score the best explanation
7. collect structured diagnostics

Per-task output should include:
- best explanation found
- best score
- whether it solved the task
- whether it improved over previous best
- dominant failure reason
- candidate trace histogram
- selected schema histogram

## 9. Scoring function

Use a structured task-level score:

`score = w1 * train_consistency + w2 * solve_flag + w3 * compactness_bonus - w4 * dead_copy - w5 * fallback - w6 * special_case_penalty`

Where:
- `train_consistency` is exact across all train pairs
- `solve_flag` is 1 only when the task is fully solved
- `compactness_bonus` rewards shorter, cleaner traces
- `dead_copy` penalizes copy-like traces that add no explanatory value
- `fallback` penalizes schema-to-copy collapse
- `special_case_penalty` penalizes brittle one-off hacks

Initial bias:
- prioritize `train_consistency`
- keep `solve_flag` important but not dominant
- strongly penalize dead-copy behavior

## 10. Memory architecture

There will be three memory stores.

### 10.1 Episodic trace store
Stores only the **best distilled episode record** for a task attempt.

Fields:
- task id
- timestamp
- split
- parse signature
- schema id
- trace graph
- trace fragment list
- score breakdown
- solved flag
- train consistency
- compactness
- dead-copy flag
- fallback flag
- failure tag
- output-shape-mismatch flag

Write only if the write gate passes.

### 10.2 Schema prior store
Aggregated statistics per schema.

Fields:
- schema id
- attempted count
- solved count
- near-miss count
- average consistency
- average compactness
- average dead-copy rate
- average fallback rate
- top failure tags
- top associated trace families

This is how schema ranking improves over time.

### 10.3 Trace fragment store
Stores reusable subgraphs, not whole noisy traces.

Fields:
- fragment id
- fragment graph
- operator sequence signature
- required object conditions
- linked schemas
- usage count
- success count
- average consistency delta
- average compactness contribution
- last seen timestamp

Only promote a fragment if it recurs across multiple tasks or repeatedly improves score.

## 11. Memory write gate

A candidate memory write is accepted only if:

`score_new > score_best + margin`

and all hard gates pass.

### Hard gates
Reject memory write if all are true:
- `dead_copy == 1`
- `solve_flag == 0`

Reject if:
- `train_consistency < min_consistency`
- `trace_length > max_trace_len` and compactness is poor
- source task belongs to frozen validation
- candidate is a one-off fragment with no reuse evidence

Allow write if any of these are true:
- task solved
- train consistency improves by at least `delta_consistency`
- fallback avoided and score improves materially
- non-fallback reusable trace fragment discovered

## 12. What gets stored

Store only:
- best episode per task budget cycle
- abstracted schema stats
- reusable trace fragments
- explicit failure summaries that repeatedly recur

Examples of useful fragment types:
- `select_largest_object -> recolor`
- `crop_bbox_of_non_background_group`
- `translate_matched_object(dx,dy)`
- `extract_motif -> tile_into_frame`

## 13. What gets discarded

Discard:
- raw failed rollouts
- full search trees
- copy traces that do not solve
- full fallback traces unless they materially improve score
- explanations that fit only one train pair
- validation-derived memory writes
- very long traces with poor compactness

This anti-sludge policy is non-negotiable.

## 14. Checkpoint evaluation policy

Every `M = 25` tasks:
1. freeze memory writes
2. evaluate on frozen validation slice
3. save checkpoint report
4. compare against previous checkpoint
5. if metrics degrade materially, rollback the most recent memory batch

### Checkpoint metrics
Track at least:
- exact solve rate
- train consistency rate
- final test accuracy where applicable
- dead-copy rate
- fallback rate
- proportion of tasks with non-fallback candidates
- schema histogram
- selected trace histogram
- trace fragment reuse rate
- average search steps
- average attempts per solved task

## 15. Rollback rule

Rollback the last memory batch if either:
- solve rate drops beyond threshold
- dead-copy rate rises beyond threshold
- fallback rate rises while consistency does not improve

Recommended initial thresholds:
- solve rate drop > 1.0 percentage point
- dead-copy rate rise > 3.0 percentage points
- fallback rise > 3.0 percentage points without consistency gain

## 16. Engineering phases

### Phase A — Infrastructure wiring
Implement:
- `EpisodeRecord`
- `SchemaStats`
- `TraceFragmentRecord`
- memory write gate
- batch checkpoint runner
- rollback support

### Phase B — Continual prior-building runner
Implement a new command, for example:

```bash
flex-arc continual build-priors --config configs/continual/prior_build.yaml
```

This command should:
- sample tasks
- run bounded attempts
- update memory
- checkpoint periodically
- write structured artifacts

### Phase C — Report generation
Add:
- checkpoint report markdown
- trace-fragment leaderboard
- schema leaderboard
- unsolved task bucket report
- rollback summary report

### Phase D — Trace-factory integration
Once the loop is stable, improve trace factories in this order:
1. `object_recolor`
2. `translate_like`
3. `crop_nonzero_bbox`
4. `pattern_fill / tile`

The continual loop should then test whether each new factory improves priors and reduces dead-copy rate.

## 17. File and config updates

### New configs
Add:
- `configs/continual/prior_build.yaml`
- `configs/continual/checkpoint_eval.yaml`
- `configs/continual/memory_policy.yaml`

### New output areas
Add:
- `outputs/continual/runs/`
- `outputs/continual/checkpoints/`
- `outputs/continual/reports/`
- `outputs/memory/episodes/`
- `outputs/memory/schema_stats/`
- `outputs/memory/trace_fragments/`

### New code modules
Add or extend:
- `src/flex_arc/memory/episode_store.py`
- `src/flex_arc/memory/schema_stats.py`
- `src/flex_arc/memory/trace_fragments.py`
- `src/flex_arc/memory/write_gate.py`
- `src/flex_arc/training/continual.py`
- `src/flex_arc/analysis/checkpoint_report.py`
- `src/flex_arc/analysis/memory_rollup.py`

## 18. Overnight run design

The new overnight run is not just Optuna.

It should be:

### Step 1 — Sanity
```bash
python -m compileall -q src tests scripts
pytest -q
```

### Step 2 — Data prep
```bash
flex-arc data download --dataset arc_agi_1
flex-arc data prepare --dataset arc_agi_1 --debug-limit 400
```

### Step 3 — Continual prior-building
Example target:
- train pool only
- 150 sampled task episodes
- 12 attempts per task
- memory writes enabled
- checkpoint every 25 tasks

### Step 4 — Frozen validation checkpoint
Run with:
- memory writes disabled
- fixed validation slice
- same search budget for comparability

### Step 5 — Distillation and pruning
After the run:
- aggregate schema stats
- promote good trace fragments
- prune weak or stale memory entries
- write final report

## 19. Morning questions the run should answer

By the end of an overnight run, the report should answer:
1. Did solve rate improve on frozen validation?
2. Did train consistency improve?
3. Did dead-copy rate decrease?
4. Did non-fallback candidate usage increase?
5. Which schemas improved most?
6. Which trace fragments became reusable?
7. Which failure tags still dominate?
8. Should the next day focus on trace factories, schema ranking, or tighter search?

## 20. Immediate implementation priority

The first code priority is **memory schema and write policy**, not more controller complexity.

Implement next:
1. `EpisodeRecord`
2. `SchemaStats`
3. `TraceFragmentRecord`
4. `write_gate.py`
5. continual runner command
6. checkpoint report

Only after that should the overnight continual build-priors job become the default background run.

## 21. Final operating rule

The project should now follow this cycle:

**implement small capability -> run bounded continual prior-building -> checkpoint on frozen validation -> inspect memory growth -> keep or rollback -> then implement next capability**

That is the correct engineering rhythm for this stage.
