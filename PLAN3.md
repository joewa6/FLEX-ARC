# PLAN3.md — FLEX-ARC Hybrid Integration Plan

## Purpose

This plan is for **Codex to implement** the next major phase of FLEX-ARC.

The current system already has a working scaffold:
- ARC data prep
- baseline and baseline-plus evaluation
- candidate parses / object proposals
- scene graphs
- schema / trace interfaces
- search scaffolding
- overnight benchmark / Optuna / reporting

But scores are still poor because the current solver mostly generates **dead `copy` traces** and weak fallback candidates.

The next phase is **not** to rebuild ARC solving from scratch.

Instead, we will **integrate the strongest already-working public ARC ideas** into the current FLEX-ARC architecture.

---

## Strategic conclusion

### What is already working in public ARC systems

Recent ARC progress strongly suggests that the best practical systems do **not** rely on a single mechanism.
They combine some subset of:
- candidate program / trace generation
- deterministic verification against train pairs
- heavy test-time search / refinement
- task augmentations / alternate perspectives
- synthetic data generation
- concept / library growth from successful solves
- small learned scorers or ranking modules

Relevant anchor points:

1. **ARC Prize 2024 winners report**
   - Jeremy Berman: **53.6% semi-private / 58.5% public**
   - MARA(BARC)+MIT: **47.5% / 62.8%**
   - Ryan Greenblatt: **43% / 42%**
   - The report explicitly says progress was driven by **deep-learning-guided program synthesis** and **test-time training**.

2. **ARC Prize 2025 results**
   - NVARC: **24.03% private ARC-AGI-2**
   - the ARChitects: **16.53%**
   - MindsAI: **12.64%**

3. **Boosting Performance on ARC is a Matter of Perspective**
   - reports **71.6% on the public ARC-AGI evaluation set**
   - uses **task-specific augmentations**, **depth-first search**, and the **LLM as both generator and scorer**

4. **Jeremy Berman’s ARC-AGI approach**
   - generates many candidate solution programs/functions
   - verifies them deterministically on train pairs
   - uses iterative improvement / test-time compute

5. **Eric Pang / DreamCoder-inspired ARC system**
   - uses **LLM-assisted program synthesis**
   - uses an **expanding library of concepts/programs**
   - claims **77.1% on ARC-AGI-1 and 26.0% on ARC-AGI-2** in public reporting

6. **NVARC repo**
   - emphasizes a **multi-stage synthetic data generation** pipeline
   - useful for training priors and scorers offline

7. **Tiny Recursive Model (TRM)**
   - not a full replacement solver for FLEX-ARC
   - useful as inspiration for a **small learned ranking/scoring module** rather than giant models

---

## Core hybrid decision

We will keep the **outer FLEX-ARC architecture**:
- object proposals / multiple parses
- scene graphs
- schema priors
- trace memory
- explicit search
- memory updates / continual prior building

But we will replace the weak inner candidate engine with stronger components inspired by winning systems.

### The new hybrid architecture

**Outer loop remains ours:**
- propose object worlds
- score schemas
- search over candidate explanations
- log and distill memory

**Inner candidate generation becomes imported / adapted from public ARC ideas:**
- program / trace proposal
- deterministic verification
- augmentation / perspective variants
- concept library growth
- optional small learned scoring model

### In one sentence

**Build a FLEX-ARC shell around a stronger candidate-program/trace proposer, deterministic verifier, augmentation layer, and concept-library growth mechanism.**

---

# 1. What to implement next

## Priority 1 — Program / Trace Proposer Layer

### Goal
Replace the current weak trace factory with a much stronger candidate proposal module.

### Why
Right now the bottleneck is clear:
- schema ranking is sometimes plausible
- search exists
- architecture runs
- but candidate traces are weak and mostly collapse to `copy`

So the system needs many more **executable candidate transforms**, not more vague controller logic.

### Implementation target
Add a new subsystem:

`src/flex_arc/proposer/`

with at least these modules:
- `base.py`
- `dsl_program_proposer.py`
- `llm_program_proposer.py`
- `trace_adapter.py`
- `verification.py`
- `ranking.py`

### Two proposer modes

#### A. DSL / symbolic proposer (must implement first)
Generate candidate programs / traces from:
- schema hint
- object summaries
- scene graph
- train pair deltas

This should use:
- typed operator templates
- small parameter search
- object-level hypotheses
- relation-level predicates

Examples:
- select object subset -> recolor
- crop selected bbox -> output
- translate selected object(s) by inferred dx/dy
- extract motif -> tile into output frame
- reflect or rotate selected subset
- fill region with repeated pattern

This is mandatory and should be the first working path.

#### B. LLM-assisted proposer (optional behind flag, but scaffold now)
A second proposer may be added later that calls an LLM to generate Python functions or structured trace JSON.

The interface should exist now, even if initial implementation is stubbed / optional.

Input:
- task JSON
- schema hint
- compact object summary
- candidate parse summary

Output:
- k candidate programs / traces

Important:
- do **not** make the system depend on remote APIs to run basic experiments
- the local DSL proposer must remain the default

### Required output format
Every proposer candidate must compile into a standardized explanation object:

```python
CandidateExplanation(
    parse_id: str,
    schema_id: str,
    trace_graph: TraceGraph,
    source: str,  # symbolic / llm / memory / hybrid
    proposal_score: float,
    metadata: dict,
)
```

---

## Priority 2 — Deterministic Verification Engine

### Goal
Every candidate explanation must be executed and verified against **all** train pairs.

### Why
This is the core practical pattern from strong ARC systems:
- generate many candidates
- verify exactly
- keep only those that really fit

### Implementation target
Extend / replace the current consistency engine with:

`src/flex_arc/proposer/verification.py`

Functions should include:
- `execute_candidate_on_train_pairs(...)`
- `check_exact_train_consistency(...)`
- `score_candidate_explanation(...)`
- `collect_failure_reasons(...)`

### Candidate score should combine
- exact train-pair consistency
- solve flag
- compactness / description-length proxy
- dead-copy penalty
- fallback penalty
- output-shape mismatch penalty
- special-case penalty
- schema prior bonus
- memory reuse bonus (small)

### Required failure tags
At minimum:
- `dead_copy`
- `shape_mismatch`
- `color_mismatch`
- `wrong_subset`
- `wrong_relation`
- `wrong_transform`
- `partial_train_fit`
- `execution_error`
- `fallback_only`

These failure tags must feed both:
- overnight reports
- memory distillation

---

## Priority 3 — Perspective / Augmentation Layer

### Goal
Increase candidate diversity cheaply before search commits to explanations.

### Why
Public ARC systems repeatedly show that alternate “perspectives” help:
- color permutations
- dihedral symmetries
- transformed views
- alternate object orderings or representations

### Implementation target
Add:

`src/flex_arc/augment/`

with:
- `grid_transforms.py`
- `task_perspectives.py`
- `candidate_lifting.py`

### First augmentations to support
1. color renaming / permutation
2. rotation / reflection of grids
3. object-order permutation for summaries
4. alternate background assumptions
5. alternate parse orderings

### How it should work
A task is transformed into a set of alternate perspectives.
The proposer may generate candidates under each perspective.
Candidates are then mapped back to canonical task coordinates before verification.

### Constraints
- Keep this deterministic and debuggable
- Cap expansion size
- Make augmentation budget configurable

Suggested config keys:
- `augment.enabled`
- `augment.max_perspectives`
- `augment.color_permutations`
- `augment.dihedral`
- `augment.background_variants`

---

## Priority 4 — Concept / Program Library Growth

### Goal
When a trace/program works or nearly works repeatedly, distill it into reusable reusable fragments.

### Why
This is the right intersection between:
- your memory/prior-building loop
- DreamCoder-style concept growth
- practical ARC engineering

### Implementation target
Add:

`src/flex_arc/library/`

with:
- `fragments.py`
- `distill.py`
- `reuse.py`
- `stats.py`

### Required behavior
From validated good candidates, extract:
- reusable subgraphs
- common operator patterns
- repeated object-selection motifs
- repeated transform motifs

Examples of reusable fragments:
- `select_largest_object -> recolor`
- `crop_bbox_of_non_background_group`
- `translate_corresponding_object_by_dxdy`
- `extract_repeated_motif -> tile`

### Storage rule
A fragment should only be promoted if it appears in at least `k` strong candidates across distinct tasks.

Suggested default:
- `k = 3`

### What not to store
- raw failed rollouts
- giant full search traces
- dead-copy solutions
- one-off hacks with poor compactness

---

## Priority 5 — Small Learned Scorer (not full learned solver)

### Goal
Use a compact learned model to allocate verification/search budget better.

### Why
Your architecture still benefits from a learned component, but the right place is:
- parse ranking
- schema ranking
- candidate ranking
- trace usefulness scoring

Not direct output prediction.

### Implementation target
Add:

`src/flex_arc/scoring/`

with:
- `candidate_ranker.py`
- `schema_ranker.py`
- `parse_ranker.py`
- `train_ranker.py`

### First version
A simple lightweight scorer may use:
- scene graph features
- operator / trace features
- schema features
- candidate execution metadata

Use something small and cheap, e.g.:
- MLP
- LightGBM/XGBoost-style tabular ranker
- small GNN / graph MLP if already easy to integrate

Do **not** overbuild this.

### Training data
Use search logs and verification results from the continual prior-building loop.

Positive labels:
- solved candidates
- near-solved candidates with high consistency and nontrivial traces

Negative labels:
- dead-copy candidates
- shape mismatch candidates
- partial inconsistent candidates

---

## Priority 6 — Synthetic Task Generator (later, but scaffold now)

### Goal
Generate extra ARC-like tasks for learning priors offline.

### Why
NVARC shows synthetic task generation is useful.
But this is **not** the first bottleneck to solve.
Right now candidate generation is weaker than data coverage.

### Implementation target
Add scaffold only now:

`src/flex_arc/synthetic/`

with:
- `base.py`
- `object_tasks.py`
- `transform_tasks.py`
- `pattern_tasks.py`
- `export.py`

### Scope for this phase
- create a few synthetic families only
- use them for operator grounding or scorer pretraining
- do not let synthetic complexity derail the main integration

---

# 2. Updated overall architecture

## Full architecture after this phase

```text
ARC Task
  -> multiple parses / object worlds
  -> scene graphs
  -> schema hints
  -> perspective / augmentation layer
  -> candidate proposer(s)
      - symbolic DSL proposer
      - optional LLM proposer
      - memory/library proposer
  -> candidate trace/program set
  -> deterministic verifier
  -> ranking / scoring
  -> search loop over (parse, schema, candidate)
  -> best explanation
  -> solve / fail
  -> distilled memory update
  -> frozen validation checkpoint
```

### Design rule
Search is still explicit.
Verification is still exact.
Memory is still distilled.
The proposer just becomes much stronger.

---

# 3. What Codex must build

## New directories

Create these:

```text
src/flex_arc/proposer/
src/flex_arc/augment/
src/flex_arc/library/
src/flex_arc/scoring/
src/flex_arc/synthetic/
configs/proposer/
configs/augment/
configs/library/
configs/scoring/
configs/experiments/
```

---

## New config variants

Add configs for:

### `configs/model/baseline_plus_proposer.yaml`
This becomes the new main variant.

Should include toggles for:
- symbolic proposer enabled
- llm proposer enabled (default false)
- memory proposer enabled
- augment enabled
- library enabled
- learned ranker enabled (default false initially)

### `configs/experiments/plan3_candidate_benchmark.yaml`
For targeted candidate-generation tests.

### `configs/experiments/plan3_overnight_hybrid.yaml`
For a broad overnight run on train tasks with memory updates on and frozen validation checkpoints.

---

# 4. Required implementation phases

## Phase A — Candidate proposer must work end-to-end

### Deliverable
A new evaluation path:

```text
download -> prepare -> baseline_plus_proposer -> verify candidates -> rank -> predict -> report
```

### Minimum candidate families to implement now
1. object recolor
2. crop bbox of selected objects
3. translate-like object displacement
4. reflect / rotate selected objects or whole frame
5. pattern fill / tile
6. object delete / isolate
7. simple object correspondence map

### Success criterion
The new proposer path must sharply reduce:
- `dead_copy_trace_rate`
- fallback-only rate

on a targeted local dev slice.

---

## Phase B — Add perspective layer

### Deliverable
A configurable augmentation wrapper around candidate proposal.

### Success criterion
The candidate pool becomes more diverse **without** exploding runtime uncontrollably.

Metrics to add:
- average candidate count before/after augmentation
- exact train consistency of top candidate
- runtime per task

---

## Phase C — Library growth from successful candidates

### Deliverable
A reusable fragment store with promotion rules and stats.

### Success criterion
At least some future tasks should use promoted fragments rather than only raw proposer templates.

Metrics:
- fragment reuse rate
- solved tasks using promoted fragments
- promoted fragment frequency histogram

---

## Phase D — Add a small learned ranker

### Deliverable
A cheap ranker trained from accumulated search/verification logs.

### Success criterion
Reduce wasted verification budget and improve top-k candidate quality.

Metrics:
- top-1 verified consistency
- top-k solve rate
- candidate verification budget per task

---

# 5. Testing plan

This is critical. Codex must not just add modules. It must implement a **strict test-and-measure cycle**.

## Testing principle

Every added capability must be validated in this order:

1. **unit test** the subsystem
2. **targeted subset test** for the intended behavior
3. **small broad dev run**
4. **repeated-seed comparison**
5. **overnight hybrid run**

Do not jump directly to the last step.

---

## A. Unit tests to add

Add tests for:

### proposer
- candidate generation returns valid explanation objects
- candidate traces compile and execute
- invalid candidates fail gracefully

### verifier
- exact train consistency is correctly detected
- failure tags are correct
- scoring penalizes dead copy and shape mismatch

### augment
- transformed tasks are mapped back correctly
- color permutations remain invertible
- dihedral transforms preserve correct inverse mapping

### library
- fragments are promoted only after threshold `k`
- bad candidates are not promoted
- reuse retrieves valid fragments

### scoring
- ranker loads features correctly
- ranking order is stable and reproducible

All tests must run under `pytest -q`.

---

## B. Targeted test subsets

Create small local subsets for each intended candidate family.

Suggested subsets:
- `recolor_subset.jsonl`
- `crop_subset.jsonl`
- `translate_subset.jsonl`
- `tile_subset.jsonl`
- `reflection_subset.jsonl`

Codex should build a helper:

`flex-arc analysis build-subsets`

that selects tasks by heuristics and writes subset manifests.

### Required targeted metrics
For each subset:
- solve rate
- exact train consistency
- dead-copy rate
- fallback rate
- average candidate count
- best-candidate source histogram

### Required expectation
Each candidate family must beat the previous baseline on its own intended subset before broader integration is considered done.

---

## C. Broad local dev run

After each integration phase, run on a broad prepared train slice, for example 200–360 tasks.

Compare:
- `hybrid_baseline`
- `baseline_plus`
- `baseline_plus_proposer`

Metrics:
- solve rate
- train consistency
- final test accuracy
- dead-copy rate
- fallback rate
- average search steps
- average candidate count
- runtime per task

### Acceptance rule
The new variant does not need to dominate on every metric, but it must show at least one of:
- meaningfully better solve rate
- meaningfully lower dead-copy rate
- meaningfully higher exact train consistency

without absurd runtime blow-up.

---

## D. Repeated benchmark

Once broad dev is stable, run repeated seeds on the new variant.

At minimum:
- seeds `0,1,2`
- memory updates off for clean comparison

This must write a report similar to the current benchmark machinery.

---

## E. Overnight hybrid run

After the new variant is stable enough, run the full overnight job.

### The overnight job should now include
1. sanity checks
2. broad benchmark
3. continual prior-building loop on train tasks
4. periodic frozen validation checkpoints
5. optional Optuna / parameter screening
6. final report

### New key question for overnight runs
Not just:
- does solve rate improve?

But also:
- does dead-copy rate drop?
- do promoted fragments get reused?
- do proposer candidates become more useful over time?
- does validation stay stable?

---

# 6. Continual prior-building update

This new hybrid must be integrated into the **continual prior-building loop**, not just the static evaluator.

## Updated loop

For each task episode:
1. generate multiple parses
2. generate schema hints
3. generate augmented perspectives
4. propose candidate programs / traces from:
   - symbolic proposer
   - memory/library proposer
   - optional LLM proposer
5. verify candidates exactly on train pairs
6. rank candidates
7. keep best explanation
8. update memory only if write gate passes

## Distilled memory records
Continue using the stricter memory approach:
- `EpisodeRecord`
- `SchemaStats`
- `TraceFragmentRecord`

### Additional new memory field
Add `candidate_source_stats`, e.g.:
- symbolic proposer success count
- library proposer success count
- llm proposer success count
- augmentation-assisted success count

---

# 7. Optuna / parameter search for this phase

Continue using Optuna, but tune the right things.

## Add new searchable parameters
- proposer.max_candidates_per_schema
- proposer.max_total_candidates
- proposer.symbolic_depth
- proposer.param_search_budget
- augment.max_perspectives
- augment.color_permutation_budget
- augment.dihedral_enabled
- ranking.dead_copy_penalty
- ranking.shape_mismatch_penalty
- ranking.special_case_penalty
- library.promotion_threshold

## Important constraint
Do **not** treat Optuna as the main engine of progress.
It should tune a working candidate pipeline, not paper over a dead proposer.

---

# 8. Concrete engineering deliverables

Codex must produce real code, not only plans.

## Required files/modules

At minimum implement:

```text
src/flex_arc/proposer/base.py
src/flex_arc/proposer/dsl_program_proposer.py
src/flex_arc/proposer/trace_adapter.py
src/flex_arc/proposer/verification.py
src/flex_arc/proposer/ranking.py
src/flex_arc/augment/grid_transforms.py
src/flex_arc/augment/task_perspectives.py
src/flex_arc/library/fragments.py
src/flex_arc/library/distill.py
src/flex_arc/scoring/candidate_ranker.py
configs/model/baseline_plus_proposer.yaml
configs/experiments/plan3_candidate_benchmark.yaml
configs/experiments/plan3_overnight_hybrid.yaml
tests/test_proposer.py
tests/test_verification.py
tests/test_augment.py
tests/test_library.py
```

If time allows, also scaffold:

```text
src/flex_arc/proposer/llm_program_proposer.py
src/flex_arc/scoring/train_ranker.py
src/flex_arc/synthetic/base.py
```

---

# 9. Initial ranking of what to copy from public ARC systems

## Copy first

### 1. deterministic verification of many candidate programs/traces
This is the highest-value import.

### 2. augmentation / perspective tricks
Cheap and practical.

### 3. concept/program library growth
Good fit with FLEX-ARC memory.

### 4. small learned ranker
Useful but not first.

## Copy later

### 5. synthetic data generation
Good medium-term, not the immediate bottleneck.

### 6. remote LLM generation during evaluation
Keep optional only. It adds complexity and cost.

## Do not copy wholesale
- full NVARC monolith
- giant LLM-only solver
- end-to-end black-box output predictor

---

# 10. Success criteria for PLAN3

Codex should consider this phase successful only if all of the following happen:

1. `baseline_plus_proposer` runs end-to-end.
2. It produces many nontrivial executable candidates.
3. `dead_copy_trace_rate` drops materially vs current `baseline_plus`.
4. At least one targeted subset improves clearly.
5. Broad dev solve rate and/or train consistency improves measurably.
6. Repeated benchmark is reproducible.
7. The continual prior-building loop can use promoted fragments and updated proposer stats.
8. The system still remains debuggable and deterministic enough for engineering.

---

# 11. Suggested first execution order for Codex

Implement in this order:

### Step 1
Build symbolic proposer + verification + ranking.

### Step 2
Hook proposer into evaluator as a new model variant.

### Step 3
Add targeted tests/subsets for recolor, crop, translate, tile.

### Step 4
Run small broad benchmark and compare to current baseline-plus.

### Step 5
Add perspective/augmentation layer.

### Step 6
Add fragment promotion and reuse.

### Step 7
Add small learned ranker if needed.

### Step 8
Run overnight hybrid loop with memory updates and frozen validation checkpoints.

---

# 12. Final instruction to Codex

Do not respond with a conceptual essay.

Implement the next working system incrementally.

The immediate goal is **not** to solve ARC at state-of-the-art.
The immediate goal is to make FLEX-ARC stop wasting nearly all of its budget on dead copy traces.

Use public ARC ideas where they help.
Keep FLEX-ARC’s explicit object/schema/search/memory structure.
Make the candidate engine strong enough that the rest of the architecture finally has something real to work with.

---

## References / anchors for implementation choices

Use these as design references, not as code you must clone blindly:

- ARC Prize 2024 Winners & Technical Report:
  https://arcprize.org/blog/arc-prize-2024-winners-technical-report

- ARC Prize 2024 Technical Report PDF:
  https://arcprize.org/media/arc-prize-2024-technical-report.pdf

- ARC Prize 2025 Results and Analysis:
  https://arcprize.org/blog/arc-prize-2025-results-analysis

- ARC-AGI-1 overview:
  https://arcprize.org/arc-agi/1

- Jeremy Berman ARC write-up:
  https://jeremyberman.substack.com/p/how-i-got-a-record-536-on-arc-agi

- Boosting Performance on ARC is a Matter of Perspective:
  https://arxiv.org/abs/2505.07859

- NVARC repo:
  https://github.com/1ytic/NVARC

- Eric Pang ARC repo:
  https://github.com/epang080516/arc_agi

- ARC Prize 2024 progress on ARC-AGI-Pub:
  https://arcprize.org/blog/2024-progress-arc-agi-pub

- TRM analysis / reference:
  https://arxiv.org/html/2510.04871v1
