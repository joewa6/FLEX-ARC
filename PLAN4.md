# PLAN4.md — Library Growth + Recognition-Guided Proposal Learning

## Purpose

PLAN4 is the next stage of FLEX-ARC after the scaffold, continual prior-building loop, and hybrid candidate-proposer path.

The key finding from PLAN3 is that **ranking is not the main bottleneck**. On the 200-task proposal-recall analysis, exact candidates existed for only a small fraction of tasks, and when they did exist they were already ranked first. That means the next job is **not** to add a fancier scorer first. The next job is to make the system **learn which executable candidates to generate**.

This plan moves FLEX-ARC from:

- hand-extended candidate families
- static proposer heuristics
- narrow benchmark-specific factories

into:

- reusable trace-fragment discovery
- library growth
- learned recognition priors over schemas / fragments / parameters / perspectives
- synthetic curriculum for proposal recall
- frozen-validation-gated promotion

This is the stage where FLEX-ARC should start becoming *its own thing* instead of a weaker copy of public ARC systems.

---

## Core Thesis

We do **not** want to hand-write a million ARC rules.

We want a system that:

1. uses a **small primitive operator basis**,
2. solves or near-solves tasks with explicit search and deterministic verification,
3. **mines repeated reusable trace fragments**,
4. compresses those fragments into a library,
5. trains a **recognition model** to predict what fragments, schemas, parameters, and perspectives are worth trying,
6. uses synthetic tasks and augmentations to broaden those priors,
7. only promotes new priors if they improve **frozen validation proposal recall**.

The main learning target is:

> Increase probability mass on useful executable candidates for a new task.

Not:

> Predict the output grid directly.

---

## What PLAN4 Must Achieve

### Primary objective

Improve **exact candidate recall** on held-out validation tasks.

### Secondary objectives

- improve mean best train consistency,
- improve non-fallback candidate rate,
- improve family-specific proposal recall,
- improve search efficiency at fixed recall,
- improve reuse of learned fragments,
- reduce need for hand-added proposer families.

### Explicit anti-goals

Do **not** make PLAN4 into:

- a giant manual proposer patch list,
- a giant end-to-end direct predictor,
- a scorer-only project,
- a memory-hoarding system,
- a benchmark-contaminating mess.

---

## Research Anchors To Follow

PLAN4 is inspired by:

1. **DreamCoder / library learning**
   - wake: solve tasks with the current library
   - compress: distill repeated substructures into new abstractions
   - sleep: retrain a recognition model so future search finds those abstractions earlier

2. **ARC systems with strong candidate generation + deterministic verification**
   - candidate throughput matters
   - exact execution against train pairs remains the truth criterion

3. **Perspective / augmentation-based ARC systems**
   - reusable fragments should be lifted across equivalent task views

4. **Synthetic data pipelines in stronger ARC systems**
   - training proposal priors on synthetic ARC-like tasks is a practical way to improve recall without contaminating evaluation

PLAN4 should import these strengths while preserving FLEX-ARC’s outer architecture:

- object-centric parses,
- schema memory,
- executable trace memory,
- deterministic verification,
- gated continual prior-building.

---

## High-Level Architecture

PLAN4 adds five tightly connected subsystems:

1. **Fragment Mining**
2. **Library Growth**
3. **Recognition Model**
4. **Synthetic Curriculum**
5. **Validation-Gated Promotion**

The outer loop stays:

```text
parse -> schema hint -> propose candidates -> verify -> rank -> write distilled memory
```

The new learned inner loop becomes:

```text
successful / near-successful traces
    -> fragment mining
    -> fragment templates
    -> recognizer training
    -> biased proposal generation
    -> better candidate recall
```

---

## Scope of PLAN4

### In-scope

- learned proposal priors,
- fragment mining and compression,
- library entries derived from repeated trace structure,
- synthetic task generation for proposal training,
- perspective lifting / canonicalization,
- frozen validation gating,
- proposal-recall-first evaluation.

### Out-of-scope for now

- large-scale LLM code generation as the default path,
- giant model training,
- replacing deterministic verification,
- replacing object-centric state with raw pixel-only modeling,
- benchmarking on public evaluation as the development loop.

---

## Deliverables

Codex must implement the following major additions.

### A. Fragment mining pipeline

New package:

```text
src/flex_arc/library_growth/
```

Files:

```text
src/flex_arc/library_growth/fragment_mining.py
src/flex_arc/library_growth/canonicalize.py
src/flex_arc/library_growth/template_induction.py
src/flex_arc/library_growth/promotion.py
src/flex_arc/library_growth/stats.py
```

Purpose:
- mine repeated trace subgraphs from solved or near-solved traces,
- canonicalize them,
- compute statistics,
- induce reusable templates,
- promote only validated templates.

### B. Recognition model package

New package:

```text
src/flex_arc/recognition/
```

Files:

```text
src/flex_arc/recognition/dataset.py
src/flex_arc/recognition/features.py
src/flex_arc/recognition/model.py
src/flex_arc/recognition/train.py
src/flex_arc/recognition/infer.py
src/flex_arc/recognition/calibration.py
```

Purpose:
- learn priors over candidate fragments, schemas, parameter ranges, and perspectives,
- bias the proposer toward useful executable candidates.

### C. Synthetic curriculum package

New package:

```text
src/flex_arc/synthetic_curriculum/
```

Files:

```text
src/flex_arc/synthetic_curriculum/generate_recolor.py
src/flex_arc/synthetic_curriculum/generate_crop.py
src/flex_arc/synthetic_curriculum/generate_translate.py
src/flex_arc/synthetic_curriculum/generate_tile.py
src/flex_arc/synthetic_curriculum/generate_delete_isolate.py
src/flex_arc/synthetic_curriculum/generate_constant_fill.py
src/flex_arc/synthetic_curriculum/mix.py
```

Purpose:
- generate controlled ARC-like tasks for proposal prior learning,
- cover the weak proposal families identified by PLAN3 diagnostics.

### D. Promotion / rollback package

New package:

```text
src/flex_arc/promotion/
```

Files:

```text
src/flex_arc/promotion/validate.py
src/flex_arc/promotion/promote.py
src/flex_arc/promotion/rollback.py
src/flex_arc/promotion/registry.py
```

Purpose:
- gate new library entries and recognition checkpoints based on frozen validation,
- rollback if metrics degrade.

### E. Configs

New config tree:

```text
configs/plan4/
  base.yaml
  recognition_train.yaml
  synthetic_mix.yaml
  library_growth.yaml
  proposer_with_recognition.yaml
  continual_plan4.yaml
  promotion.yaml
```

---

## The Primitive Basis Must Stay Small

Keep the operator basis small and reusable.

Use the existing operator basis as the starting set:

- select,
- group,
- map / correspond,
- recolor,
- translate,
- reflect,
- rotate,
- crop,
- tile / repeat,
- isolate / delete,
- fill,
- validate.

PLAN4 should **not** expand this basis aggressively.

Instead, it should learn:

- which fragments to try,
- in what order,
- under which schema hints,
- with which parameters,
- under which perspective lifts.

That is the point.

---

## Exact PLAN4 Learning Loop

### Stage 1 — Collect candidate traces

Use the current PLAN3 proposer path to generate and verify candidates.

For each task episode, retain:

- best verified exact candidate if any,
- otherwise the highest-scoring near-solved candidate,
- trace metadata,
- schema hint,
- parse signature,
- parameterization,
- perspective used,
- family label,
- score breakdown,
- failure tag.

Do **not** store the full raw search tree.

### Stage 2 — Mine reusable fragments

From accepted traces, mine subgraphs such as:

- select largest object -> recolor,
- crop bbox of selected object group,
- translate object class by consistent offset,
- extract motif -> tile to target shape,
- isolate object class -> delete distractors.

Subgraphs must be canonicalized so the same idea under different colors / transforms / orderings can be merged.

### Stage 3 — Build fragment templates

A fragment template should contain:

- canonical operator graph,
- parameter placeholders,
- supported schema families,
- compatible task perspectives,
- statistics:
  - number of supporting tasks,
  - solve count,
  - near-solve count,
  - mean consistency,
  - mean compactness,
  - failure modes,
  - family distribution.

### Stage 4 — Train recognizer

Train a model that takes a task representation and predicts:

- top-k schema priors,
- top-k fragment-family priors,
- parameter-range priors,
- perspective priors,
- optional family-level confidence.

The recognizer does **not** predict the final output grid.

It predicts what is worth trying.

### Stage 5 — Bias proposal generation

At inference time:

1. build object-centric task features,
2. run the recognizer,
3. use predicted priors to bias:
   - candidate family order,
   - fragment sampling,
   - parameter search,
   - perspective lifting,
   - candidate budget allocation,
4. verify candidates deterministically,
5. rank as before.

### Stage 6 — Validate and promote

After every training block:

- run frozen validation proposal-recall evaluation,
- compare against current promoted recognizer + library,
- promote only if metrics improve within tolerances,
- otherwise rollback.

---

## Representation Design

### 1. EpisodeRecordV2

Create or extend a record type representing the best distilled artifact from one task attempt block.

Fields:

```python
EpisodeRecordV2 = {
    "task_id": str,
    "dataset": str,
    "split": str,
    "seed": int,
    "parse_signature": str,
    "schema_hint": str,
    "perspective_id": str | None,
    "candidate_family": str,
    "trace_graph": dict,
    "trace_hash": str,
    "fragment_hashes": list[str],
    "exact": bool,
    "train_consistency": float,
    "compactness": float,
    "dead_copy": bool,
    "fallback": bool,
    "proposal_score": float,
    "failure_tag": str | None,
    "score_breakdown": dict,
    "timestamp": str,
}
```

### 2. FragmentTemplateRecord

```python
FragmentTemplateRecord = {
    "fragment_hash": str,
    "canonical_fragment": dict,
    "schema_families": list[str],
    "candidate_families": list[str],
    "perspective_support": list[str],
    "parameter_slots": dict,
    "support_count": int,
    "solve_count": int,
    "near_solve_count": int,
    "mean_consistency": float,
    "mean_compactness": float,
    "failure_modes": dict,
    "promotion_status": str,
    "source_episode_hashes": list[str],
}
```

### 3. RecognitionTrainingExample

```python
RecognitionTrainingExample = {
    "task_id": str,
    "task_features": dict,
    "scene_graph_features": dict,
    "delta_features": dict,
    "shape_features": dict,
    "background_features": dict,
    "target_schema_labels": list[str],
    "target_fragment_labels": list[str],
    "target_parameter_hints": dict,
    "target_perspective_labels": list[str],
}
```

---

## Task Features For The Recognition Model

The recognizer should consume **structured features**, not raw pixels only.

Feature groups:

### Object / parse features
- number of objects,
- connected-component counts,
- color count,
- size distribution,
- bbox statistics,
- object symmetry flags,
- hole / interior counts,
- repeated motif counts.

### Cross-pair delta features
- shape changed or not,
- object count changed or not,
- background color ambiguity,
- color histogram delta,
- per-object displacement candidates,
- crop-likelihood indicators,
- repeated-pattern indicators,
- isolate/delete indicators.

### Scene graph features
- containment counts,
- adjacency density,
- alignment patterns,
- correspondence confidence,
- relation preservation signals.

### Existing proposer features
- existing family proposal counts,
- family-level success on this task,
- candidate-family metadata,
- current schema scores.

Do not make this feature extractor excessively baroque.

---

## Recognition Model Design

### First version

Use a small practical model.

Recommended starting options:

1. gradient boosted trees / XGBoost-style tabular model, or
2. a small MLP over structured task features, or
3. a lightweight graph-conditioned MLP if scene graph features are used more directly.

Start simple.

Do **not** begin with a huge transformer or giant end-to-end neural solver.

### Outputs

The first version should predict:

- schema logits,
- candidate-family logits,
- perspective logits,
- optional parameter-bucket logits.

### Losses

Use multi-label supervision where appropriate:

- binary cross-entropy for fragment-family labels,
- cross-entropy for primary family label,
- optional calibration losses,
- optional focal weighting for rare families.

The target is not “perfect family semantics.”
The target is “improve exact-candidate recall.”

---

## Synthetic Curriculum Design

Synthetic tasks must target the observed weak families.

### Required synthetic families

1. recolor selected subset
2. crop selected object group
3. translate object or object group
4. tile / repeat motif
5. isolate / delete distractor set
6. constant fill with anchor-conditioned rule

### Variation axes

For each generator, vary:

- number of objects,
- distractors,
- color permutations,
- rigid transforms,
- background colors,
- object order,
- object size,
- object overlap / adjacency,
- composition depth,
- presence of irrelevant decoys.

### Output

Each synthetic generator should emit:

- ARC-like train/test pairs,
- metadata describing the true family,
- true fragment-family labels,
- optional canonical trace template.

These synthetic tasks are for recognition/proposal-prior learning, not benchmark scoring.

---

## Perspective Lifting

Use the existing PLAN3 augmentation scaffolds.

For each mined fragment and for synthetic data generation, support lifting across:

- rotations,
- reflections,
- color permutations,
- canonical object ordering,
- canonical background selection.

A fragment template should be represented in canonical form, with lift metadata stored separately.

Goal:
- improve reuse,
- avoid benchmark-literal memorization,
- make recognizer targets broader and more stable.

---

## Frozen Validation Gating

This is mandatory.

PLAN4 must keep a frozen validation slice that is:

- never written to memory,
- never used for synthetic distillation targets,
- only used for checkpointing and promotion decisions.

### Promotion policy

Promote a new recognizer checkpoint or library batch only if it improves at least one of:

- exact candidate recall,
- mean best train consistency,
- family-specific recall on weak families,
- non-fallback candidate rate,
- search efficiency at comparable recall,

without unacceptable degradation in the others.

### Rollback policy

Rollback if:

- exact recall drops beyond tolerance,
- family recall collapses for previously good families,
- dead-copy/fallback behaviour returns,
- search cost explodes with no recall gain.

---

## Metrics

### Primary PLAN4 metrics

1. exact candidate recall
2. mean best train consistency
3. family-specific exact candidate recall
4. non-fallback candidate rate
5. search cost at fixed candidate recall

### Secondary metrics

- solve rate,
- trace-fragment reuse rate,
- schema-family calibration,
- perspective usage distribution,
- promoted-fragment count,
- promoted-checkpoint win rate,
- rollback frequency.

### Important rule

For PLAN4, **proposal recall beats solve rate** as the main development target.

If exact candidates are absent, solve rate cannot scale.

---

## Evaluation Protocol

### 1. Proposal recall benchmark

Continue using:

```bash
flex-arc analysis proposal-recall ...
```

Extend it so it reports:

- recognizer-enabled vs recognizer-disabled,
- promoted library vs raw library,
- family recall deltas,
- candidate-budget sensitivity,
- perspective-enabled vs disabled.

### 2. Family-targeted subsets

Run targeted subsets for:

- recolor,
- crop,
- translate,
- tile,
- isolate/delete,
- constant fill.

The goal is to see whether learned priors lift weak families.

### 3. Frozen validation continual checkpoints

During continual prior-building, every checkpoint must report:

- exact recall,
- mean consistency,
- family recall,
- promoted fragment count,
- search cost.

### 4. Promotion reports

Every promotion attempt must write:

```text
outputs/promotion/<timestamp>/promotion_report.json
outputs/promotion/<timestamp>/promotion_report.md
```

---

## CLI Commands To Add

Codex should add the following commands.

### Library growth

```bash
flex-arc library-growth mine-fragments --run-dir <run_dir> --output-dir <out>
flex-arc library-growth induce-templates --memory-root <memory_root> --output-dir <out>
flex-arc library-growth stats --library-dir <dir>
```

### Synthetic curriculum

```bash
flex-arc synthetic-curriculum generate --config configs/plan4/synthetic_mix.yaml --output-dir <out>
```

### Recognition

```bash
flex-arc recognition build-dataset --memory-root <memory_root> --synthetic-root <synthetic_root> --output <file>
flex-arc recognition train --config configs/plan4/recognition_train.yaml
flex-arc recognition evaluate --config configs/plan4/recognition_train.yaml
```

### Promotion

```bash
flex-arc promotion validate --config configs/plan4/promotion.yaml
flex-arc promotion promote --config configs/plan4/promotion.yaml
flex-arc promotion rollback --promotion-dir <dir>
```

### Continual PLAN4

```bash
flex-arc continual build-priors --config configs/plan4/continual_plan4.yaml
```

The continual runner must support:

- proposer-with-recognition mode,
- library-promotion checkpoints,
- frozen validation gating,
- progress flushing,
- resumability.

---

## Config Behavior

### `configs/plan4/proposer_with_recognition.yaml`

This config should:

- start from `baseline_plus_proposer`,
- enable recognizer priors,
- enable promoted library fragments,
- optionally enable perspective lifting,
- keep deterministic verification.

### `configs/plan4/continual_plan4.yaml`

This config should define:

- tasks per run,
- attempts per task,
- checkpoint frequency,
- memory roots,
- library mining cadence,
- recognizer retrain cadence,
- promotion cadence,
- frozen validation split,
- rollback thresholds.

---

## Incremental Implementation Order

Codex must implement PLAN4 in this order.

### Phase 1 — Infrastructure
- file structure,
- record types,
- CLI commands,
- configs,
- regression tests.

### Phase 2 — Fragment mining
- canonicalize trace graphs,
- mine repeated fragments,
- write template records,
- unit tests on synthetic traces.

### Phase 3 — Recognition dataset
- feature extraction,
- label generation from memory + synthetic tasks,
- train/validation split for recognition.

### Phase 4 — Recognition model v1
- simple MLP or tabular model,
- train/eval scripts,
- checkpoint save/load,
- integration hook into proposer.

### Phase 5 — Synthetic curriculum
- implement weak-family generators,
- integrate into recognition dataset builder,
- test target-family coverage.

### Phase 6 — Validation-gated promotion
- promotion reports,
- checkpoint comparison,
- rollback.

### Phase 7 — Continual integration
- run library growth during continual build-priors,
- retrain recognizer periodically,
- promote only after frozen validation gain.

---

## Acceptance Criteria

PLAN4 is not complete until all of the following are true.

### Engineering acceptance

- new modules are implemented and wired into CLI,
- tests pass,
- end-to-end PLAN4 run is resumable,
- promotion reports are written,
- rollback works.

### Functional acceptance

1. recognizer can bias candidate-family ordering,
2. promoted fragment library can be loaded and used in proposal generation,
3. synthetic curriculum examples can be generated reproducibly,
4. proposal recall reports compare recognizer on/off,
5. frozen validation gating controls promotion.

### Performance acceptance

On a fixed frozen validation slice, demonstrate at least one of:

- improved exact candidate recall over PLAN3,
- improved weak-family recall over PLAN3,
- improved non-fallback candidate efficiency,
- reduced search cost at comparable recall.

No vague claims. Show the delta in artifacts.

---

## Tests To Add

Codex must add tests for:

1. fragment canonicalization merges equivalent traces,
2. repeated fragments are mined correctly,
3. fragment-template promotion gating works,
4. synthetic generators emit valid ARC-like tasks,
5. recognition dataset builds correctly,
6. recognition model can overfit a tiny synthetic batch,
7. proposer uses recognizer priors when enabled,
8. promotion rollback restores previous promoted state,
9. proposal-recall comparison produces stable artifacts.

---

## Artifacts To Write

PLAN4 runs must write artifacts under:

```text
outputs/plan4/
  recognition/
  synthetic/
  promotion/
  proposal_recall/
  library_growth/
```

Minimum required outputs:

```text
outputs/plan4/recognition/<run>/metrics.json
outputs/plan4/recognition/<run>/predictions.jsonl
outputs/plan4/library_growth/<run>/fragment_templates.jsonl
outputs/plan4/promotion/<run>/promotion_report.json
outputs/plan4/proposal_recall/<run>/summary.json
```

---

## Morning-After Questions PLAN4 Should Answer

After an overnight PLAN4 run, we should be able to answer:

1. Did exact candidate recall improve on frozen validation?
2. Which weak families improved most?
3. Which promoted fragments were actually reused?
4. Did the recognizer help recall, search efficiency, or both?
5. Did promotion help, or was rollback triggered?
6. Are we learning reusable abstractions, or just accumulating noise?

If these questions cannot be answered from artifacts, the implementation is incomplete.

---

## Final Instruction To Codex

Implement PLAN4 as an **engineering-first extension** of the current codebase.

Do not rewrite FLEX-ARC from scratch.

Keep:
- current proposer path,
- deterministic verification,
- object-centric features,
- continual memory loop,
- proposal-recall diagnostics.

Add:
- library growth,
- learned recognition priors,
- synthetic curriculum,
- promotion / rollback,
- validation-gated continual learning.

Prioritize a runnable end-to-end path:

```text
collect traces -> mine fragments -> build recognition dataset -> train recognizer -> bias proposer -> run proposal-recall -> validate promotion
```

The first version may be simple, but it must be real, testable, resumable, and artifact-rich.
