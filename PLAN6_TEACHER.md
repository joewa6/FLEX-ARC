# PLAN6_TEACHER — External Teacher Harvesting for FLEX-ARC

## Purpose

PLAN6_TEACHER is the concrete next step after the first PLAN6 integration pass.

The goal is not to guess better with the current internal proposer.

The goal is to:

1. harvest candidate hypotheses from stronger external teachers
2. normalize them into FLEX-ARC's task-level hypothesis schema
3. run them through the existing falsification shell
4. keep survivors and informative near-survivors
5. distill a real prior from those outcomes
6. later train the internal proposer to imitate filtered teacher survivors

This is the shortest path from:

- weak internal proposals
- collapsed prior data
- weak weak-family coverage

to:

- broader exact-candidate recall
- richer weak-family supervision
- a prior that predicts what is worth falsifying first

## Core Recommendation

Use a three-source teacher stack.

### Teacher A — primary proposer

`da-fr/Product-of-Experts-ARC-Paper`

Role:

- primary high-throughput candidate generator
- perspective-aware teacher
- first source for broad candidate sets

Why:

- open
- strong public ARC performance
- already centered on perspective handling and broad candidate search

### Teacher B — program/library teacher

`epang080516/arc_agi`

Role:

- program-chain teacher
- library/concept teacher
- multi-step composition source

Why:

- aligns with FLEX-ARC's long-term architecture
- useful for turning surviving chains into reusable fragments and priors

### Teacher C — synthetic data teacher

`1ytic/NVARC`

Role:

- synthetic weak-family task generation
- training-time coverage expansion

Why:

- current prior dataset is too small and too collapsed
- weak-family supervision needs targeted synthetic expansion

## One-Sentence Goal

Build an external-teacher harvesting pipeline where:

```text
task
-> teacher-friendly serialization
-> multi-source teacher candidate generation
-> typed hypothesis normalization
-> PLAN5/PLAN6 falsification shell
-> survivor / near-survivor logging
-> prior distillation
-> later internal proposer imitation
```

## What To Keep

Keep the current shell:

- pair-delta encoding
- task-level hypothesis formulation
- binding-rule inference
- deterministic execution
- falsification engine
- bounded repair
- compactness/sharedness ranking
- dataset builder
- prior trainer

These remain the decision layer.

Teachers are only candidate suppliers.

## Teacher Integration Principles

### 1. Teachers propose, shell decides

Never trust a teacher directly.

Every teacher proposal must be:

- parsed
- normalized
- type-checked
- executed
- falsified
- optionally repaired
- ranked by shell-native metrics

### 2. Provenance is first-class

Every hypothesis must remember:

- which teacher produced it
- under which perspective
- whether it came from raw teacher output or post-processed repair
- whether it was exact / near / junk

### 3. Distill filtered survivors, not raw teacher output

Do not imitate everything the teacher says.

Imitate:

- exact survivors
- informative near-survivors
- recurring binding patterns
- repairable families

Reject:

- unparseable outputs
- schema-incompatible outputs
- high-volume junk

## Proposed Module Layout

Add:

```text
src/flex_arc/teacher/
  __init__.py
  base.py
  types.py
  registry.py
  teacher_serialize.py
  teacher_normalize.py
  teacher_distill.py
  teacher_harvest.py
  perspective_teacher.py
  program_teacher.py
  synthetic_teacher.py
```

Optional support modules:

```text
src/flex_arc/teacher/prompts/
  perspective_teacher.md
  program_teacher.md

src/flex_arc/teacher/adapters/
  product_of_experts.py
  arc_agi_programs.py
  nvarc_synthetic.py
```

## Responsibilities By Module

### `base.py`

Define the teacher interface.

```python
class TeacherAdapter(Protocol):
    def name(self) -> str: ...
    def generate(self, request: TeacherRequest) -> list[TeacherHypothesis]: ...
```

### `types.py`

Define:

- `TeacherRequest`
- `TeacherHypothesis`
- `TeacherRepairSuggestion`
- `TeacherHarvestRow`
- `TeacherDistillRow`

### `registry.py`

Register available teachers and expose:

- `build_teacher_stack(config)`
- `iter_enabled_teachers(config)`

### `teacher_serialize.py`

Build the canonical teacher request from current FLEX-ARC signals.

### `teacher_normalize.py`

Convert teacher-specific output into shell-typed hypotheses.

Responsibilities:

- parse code/text/json outputs
- validate operator names and params
- normalize binding rules
- reject malformed outputs

### `teacher_harvest.py`

Orchestrate:

1. build request
2. query teachers
3. normalize hypotheses
4. deduplicate
5. pass to shell falsification
6. emit harvest rows

### `perspective_teacher.py`

Adapter wrapper for Teacher A.

Primary use:

- broad task-level candidate generation
- perspective-expanded proposals

### `program_teacher.py`

Adapter wrapper for Teacher B.

Primary use:

- multi-step program chains
- reusable fragments
- library-like hypothesis proposals

### `synthetic_teacher.py`

Adapter wrapper for Teacher C.

Primary use:

- synthetic task generation for training
- weak-family analogues

### `teacher_distill.py`

Build distillation-ready rows from harvested hypotheses.

Outputs:

- prior dataset rows
- imitation dataset rows
- teacher effectiveness summaries

## Canonical Teacher Input

Teachers should not receive only raw grids.

Use a canonical request:

```yaml
TeacherRequest:
  task_id: str
  dataset: str
  split: str
  train_pairs:
    - input: Grid
      output: Grid
  test_inputs:
    - Grid
  pair_delta_rows:
    - pair_index: int
      same_shape: bool
      shape_delta: [int, int]
      changed_fraction: float
      translation_hint: dict | null
      tile_hint: dict | null
      crop_hint: dict | null
      input_component_count: int
      output_component_count: int
  object_summary:
    parse_summary: dict
    scene_summary: dict
  task_family_hint: str
  weak_family_hint: str | null
  output_shape_behavior_hint: str
  perspective_variants:
    - name: str
      transform: dict
      inverse: dict
      task: SerializedTaskView
  candidate_budget: int
  allow_repairs: bool
```

The request should expose the structure the shell already knows:

- pair deltas
- object summaries
- family hints
- perspective variants

This makes teacher output more aligned with your typed schema.

## Canonical Teacher Output Schema

All teacher outputs must be normalized into:

```yaml
TeacherHypothesis:
  source: str
  source_perspective: str
  teacher_hypothesis_id: str
  template_family: str
  template_type: str
  operator_graph:
    nodes:
      - node_id: str
        operator: str
        params: dict
  binding_rule_type: str
  binding_params: dict
  composition_depth: int
  global_or_local: str
  expected_output_shape_behavior: str
  uses_object_correspondence: bool
  uses_subset_selection: bool
  uses_motif_extraction: bool
  confidence: float
  notes: str
  raw_teacher_payload: dict
```

If a teacher emits:

- free-form code
- chain-of-thought
- natural-language rationale

then:

- parse into this schema, or
- reject

No implicit acceptance.

## How Teacher Hypotheses Enter FLEX-ARC

Map `TeacherHypothesis` into the current `HypothesisCandidate`.

Required mapping:

- `source` -> `source_generator`
- `source_perspective` -> `source_perspective`
- `template_family` -> `template_family`
- `binding_params` -> `binding_params`
- `confidence` -> contributes to `proposal_score`
- `raw_teacher_payload` -> `metadata`

The shell should still own:

- hypothesis IDs
- falsification results
- ranking score
- repair history

## Teacher Harvesting Flow

For each task:

1. Encode current shell features
   - pair deltas
   - parse summaries
   - family hints
   - perspective variants

2. Query Teacher A
   - request `k_a` candidates
   - prioritize breadth and perspective diversity

3. Query Teacher B
   - request `k_b` candidates
   - prioritize chains, compositions, reusable fragments

4. Optionally attach Teacher C analogues
   - only for dataset growth / training
   - not benchmark eval

5. Normalize all outputs into `HypothesisCandidate`

6. Deduplicate by:
   - operator signature
   - binding type
   - parameter signature
   - source perspective

7. Pass through PLAN5/PLAN6 falsification shell

8. Label each result:
   - `exact_consistent`
   - `near_consistent`
   - `inconsistent_parse`
   - `inconsistent_binding`
   - `inconsistent_transform`
   - `inconsistent_composition`
   - `inconsistent_output_shape`
   - `junk_hypothesis`
   - `repair_helped`
   - `repair_failed`

9. Write:
   - harvest dataset
   - teacher provenance summary
   - source effectiveness summary

## New Dataset Schemas

### A. Teacher Harvest Dataset

Path:

```text
outputs/teacher_harvest/<run_id>/harvest_rows.jsonl
```

Row schema:

```yaml
TeacherHarvestRow:
  task_id: str
  dataset: str
  split: str
  teacher_source: str
  source_perspective: str
  teacher_hypothesis_id: str
  normalized_hypothesis_id: str
  template_family: str
  template_type: str
  binding_rule_type: str
  binding_params: dict
  proposal_score: float
  teacher_confidence: float
  exact_consistency: float
  mean_pair_consistency: float
  compactness: float
  sharedness: float
  dominant_failure: str
  failure_histogram: dict
  repair_label: str
  repair_score_delta: float
  ranking_score_before_repair: float
  ranking_score_after_repair: float
  candidate_rank_before_falsification: int
  candidate_rank_after_falsification: int
  survived_exact: bool
  survived_near: bool
  raw_teacher_payload: dict
```

### B. Teacher Distillation Dataset

Path:

```text
outputs/teacher_distill/<run_id>/prior_rows.jsonl
outputs/teacher_distill/<run_id>/imitation_rows.jsonl
```

`prior_rows.jsonl` should emphasize:

- survival probability
- exactness probability
- failure mode
- repair-worthiness
- compactness/sharedness

`imitation_rows.jsonl` should contain only:

- exact survivors
- top near-survivors above threshold
- optionally repaired survivors that become exact or clearly informative

## CLI Commands To Add

### Teacher Harvest

```bash
flex-arc hypothesis harvest-teachers \
  --config configs/hypothesis/plan6_teacher.yaml
```

Purpose:

- query teachers
- normalize outputs
- run falsification
- write teacher harvest dataset

### Teacher Evaluation

```bash
flex-arc hypothesis eval-teachers \
  --config configs/model/plan6_teacher_hypothesis.yaml
```

Purpose:

- evaluate teacher-backed proposer on frozen validation

### Teacher Distillation

```bash
flex-arc hypothesis distill-teachers \
  --config configs/hypothesis/plan6_teacher.yaml
```

Purpose:

- build prior/imitation datasets from harvested rows

### Teacher Prior Training

```bash
flex-arc hypothesis train-teacher-prior \
  --config configs/hypothesis/plan6_teacher_train.yaml
```

Purpose:

- train prior on teacher-distilled dataset

### Teacher Analysis

```bash
flex-arc analysis teacher-report \
  --run-dir outputs/teacher_harvest/<run_id>
```

Purpose:

- summarize teacher source effectiveness
- summarize source-by-family gains
- show junk/survivor ratios

## Config Files To Add

Add:

```text
configs/hypothesis/plan6_teacher.yaml
configs/hypothesis/plan6_teacher_train.yaml
configs/model/plan6_teacher_hypothesis.yaml
```

### Suggested `plan6_teacher.yaml`

```yaml
hypothesis:
  teacher_enabled: true
  teacher_candidate_budget: 128
  teacher_top_k_per_source: 48
  teacher_dedup_enabled: true
  synthetic_teacher_for_training_only: true

teacher:
  enabled_sources:
    - perspective_teacher
    - program_teacher
  synthetic_sources:
    - synthetic_teacher
  perspective_teacher:
    enabled: true
    top_k: 64
    allow_perspectives: true
  program_teacher:
    enabled: true
    top_k: 48
    allow_library_candidates: true
  synthetic_teacher:
    enabled: true
    weak_family_limit_per_family: 200
```

## Concrete Phases

### Phase T1 — wire in primary teacher

Integrate `da-fr/Product-of-Experts-ARC-Paper` as the first external teacher.

Implementation:

- add adapter
- build request serializer
- normalize candidate outputs
- route into shell

Acceptance:

- candidate diversity rises
- exact-candidate recall rises on diagnostic subset
- source provenance is recorded correctly

### Phase T2 — add program/library teacher

Integrate `epang080516/arc_agi`.

Implementation:

- add second adapter
- focus on multi-step chains
- focus on reusable fragments and program motifs

Acceptance:

- more multi-step normalized hypotheses
- more near-consistent survivors in weak families
- better composition coverage than Teacher A alone

### Phase T3 — synthetic weak-family expansion

Integrate `1ytic/NVARC` style synthetic generation.

Use it for:

- crop
- subset recolor
- lawful translate
- tile/motif expansion
- delete/isolate
- constant fill

Acceptance:

- larger weak-family dataset
- family histogram less collapsed
- materially more exact / near positives in weak families

### Phase T4 — teacher-distilled prior

Train a prior on teacher-harvested rows.

Predict:

- survival probability
- exactness probability
- failure mode
- repair-worthiness
- compactness/sharedness utility

Acceptance:

- nontrivial pruning without recall collapse
- better weak-family exact hypothesis recall on frozen validation

### Phase T5 — internal proposer imitation

Train internal proposer on filtered teacher survivors.

Acceptance:

- internal proposer recovers part of teacher benefit
- lower reliance on expensive teacher calls
- teacher-disabled evaluation degrades less than before

## Metrics

Do not optimize solve rate first.

Track:

- exact hypothesis recall
- top-k exact hypothesis recall
- weak-family exact recall
- candidate diversity by source
- candidate diversity by family
- binding success rate
- repair success rate
- junk hypothesis rate
- falsification efficiency
- teacher survivor count
- teacher near-survivor count
- imitation coverage of teacher survivor patterns

Primary short-term target:

**double exact hypothesis recall for one weak family on frozen validation without harming reflect/rotate.**

## Immediate Acceptance Criteria

The first implementation should be considered successful if:

1. teacher adapters produce normalized typed hypotheses end to end
2. teacher provenance appears in run artifacts
3. teacher-harvest dataset is materially richer than current Plan6-only dataset
4. one weak family shows a clear exact-recall gain on frozen validation
5. the prior dataset contains many more non-collapsed weak-family positives

## Tight Recommendation

If only one source is integrated first:

1. integrate `da-fr/Product-of-Experts-ARC-Paper`
2. make it the primary teacher proposer
3. wrap it in the current shell
4. measure source-specific gains by family

Then:

1. add `epang080516/arc_agi` for program/library teaching
2. add `1ytic/NVARC` for synthetic weak-family expansion

That sequence is the fastest path to:

- better candidate recall now
- a better prior dataset next
- and an internal proposer that eventually imitates something worth learning from
