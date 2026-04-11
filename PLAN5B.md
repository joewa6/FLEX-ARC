# PLAN5B — Train the Hypothesis Prior from Falsification-Labelled Candidates

## Purpose

PLAN5B is the next engineering slice after the first real PLAN5 falsification path.

PLAN5 gave us a solver with the right unit of reasoning:

```text
task -> pair deltas -> task-level hypotheses -> binding inference -> falsification across all train pairs -> bounded repair -> compactness/sharedness ranking -> best executable hypothesis
```

That is structurally correct.

But the proposer is still mostly deterministic and hand-built. The learned prior is still weak. The next step is therefore:

**train a hypothesis prior on falsification-labelled candidates, not on fragment popularity or family frequency.**

This is the central correction.

The model should learn:

- which candidate hypotheses are worth trying,
- which binding rules are plausible,
- which repairs are worth attempting,
- and which hypotheses are likely to survive cross-example falsification.

Not:

- which fragment is common,
- which family appears often,
- or which transform is globally popular.

---

## Core Thesis

Humans on ARC-like tasks do something closer to this:

1. Propose candidate function `f`
2. Check whether the same explanatory mechanism works on all train pairs
3. Reject it quickly if one example breaks it
4. Prefer compact, shared explanations over local hacks

PLAN5B trains the system on exactly that structure.

The learned target is:

**Given task-level evidence and a candidate hypothesis, predict whether it will survive cross-example falsification, and if not, why it fails.**

---

## Main Deliverable

A new trainable subsystem that builds a dataset of falsification-labelled hypotheses and trains a prior to score:

- hypothesis class plausibility
- binding plausibility
- repair plausibility
- expected cross-example consistency
- expected compactness/sharedness

This prior should then bias PLAN5 search.

---

## High-Level Outcome

After PLAN5B, the system should no longer rely only on deterministic hypothesis enumeration order.

It should instead use a learned prior to:

- rank candidate hypotheses before full execution
- choose which hypotheses get more search budget
- bias which binding rules are tried first
- bias which repairs are attempted first
- reduce junk hypothesis rate
- improve exact hypothesis recall and falsification efficiency

---

## Required New Modules

Add or extend modules along these lines:

```text
src/flex_arc/hypothesis/
  falsification_dataset.py
  prior_features.py
  prior_model.py
  prior_inference.py
  prior_training.py
  prior_metrics.py
  prior_replay.py
```

Optional if useful:

```text
src/flex_arc/hypothesis/
  repair_classifier.py
  binding_classifier.py
```

---

## Data Source for PLAN5B

Use the existing PLAN5 solver to generate falsification-labelled examples.

Each candidate hypothesis already passes through:

- pair-delta encoding
- binding inference
- falsification
- bounded repair
- compactness/sharedness scoring

This means we now have the right supervision source.

### Dataset Unit

The unit is **one candidate hypothesis for one task**, not one task only.

Each record should include:

- task id
- task split
- task family hint
- pair-delta summary features
- object/world summary features
- hypothesis type
- hypothesis structure / composition depth
- binding rule type
- repair attempted or not
- falsification outcome
- compactness
- sharedness
- exact-consistent flag
- near-consistent flag
- failure localisation label
- score after repair
- score before repair

---

## Label Set

This is the most important design piece.

Each candidate should receive one of these main labels:

### Top-level outcome labels

- `exact_consistent`
- `near_consistent`
- `inconsistent_parse`
- `inconsistent_binding`
- `inconsistent_transform`
- `inconsistent_composition`
- `inconsistent_output_shape`
- `junk_hypothesis`

### Secondary labels

- `repair_helped`
- `repair_failed`
- `repair_not_attempted`

### Ranking targets

Continuous targets:

- exact train consistency
- best train consistency
- compactness
- sharedness
- falsification steps used
- number of repaired bindings
- number of failing train pairs
- score delta from repair

These labels are much better than a binary solved/unsolved target.

---

## Feature Design

### A. Task-level evidence features

From pair-delta encoder and scene graph summaries:

- input/output shape change
- object count change
- connected component count change
- color histogram delta
- background color ambiguity
- dominant object class features
- per-pair relation preservation hints
- symmetry hints
- translation hints
- motif repetition hints
- crop salience hints
- delete/isolate hints

### B. Hypothesis structural features

For each candidate hypothesis:

- hypothesis family
- operator sequence length
- operator multiset
- composition depth
- whether it uses binding
- whether it uses subset selection
- whether it changes output shape
- whether it is global vs local
- whether it uses motif extraction
- whether it uses copy/tile/fill
- whether it uses correspondence

### C. Binding features

- binding rule family
- selector type
- number of bound parameters
- per-example binding variance
- whether same binding logic worked on all train pairs
- whether a subset of pairs failed binding only

### D. Falsification features

- failing pair count
- first failing pair index
- failure mode
- mismatch types
- output shape mismatch flag
- partial overlap score
- repair eligibility
- repair effect size

---

## Training Objectives

Do not train one monolithic predictor only.

Use a small multi-head model.

### Head 1 — Survival score
Predict probability that candidate survives cross-example falsification.

Target:
- `exact_consistent` vs rest
- or `exact_consistent + near_consistent` vs rest, depending on curriculum phase

### Head 2 — Failure mode classifier
Predict why the candidate fails.

Classes:
- parse
- binding
- transform
- composition
- output shape
- junk

### Head 3 — Repair-worthiness score
Predict whether attempting repair is likely to improve the candidate.

Target:
- `repair_helped`
- `repair_failed`
- `repair_not_attempted`

### Head 4 — Ranking regression
Predict:
- best train consistency
- sharedness
- compactness-adjusted score

This model does not replace falsification.
It only biases the search.

---

## Model Suggestions

Keep it small and robust first.

### Option A — MLP baseline
Structured feature vector -> MLP -> multi-head outputs

This should be the first implementation.

### Option B — Set encoder / transformer later
If feature richness grows, consider:
- set transformer over pair-level evidence
- small graph encoder over task summary
- concatenation with hypothesis embedding

But do not start there.

First prove the labels and data are useful.

---

## Training Data Generation Pipeline

Add a command like:

```bash
flex-arc hypothesis build-dataset \
  --config configs/hypothesis/train.yaml \
  data.eval_split=train \
  data.debug_limit=200 \
  hypothesis.collect_candidate_budget=120
```

This should:

1. run PLAN5 solver over tasks
2. retain candidate hypotheses before pruning
3. execute falsification
4. save one JSONL row per candidate
5. save summary stats by family and failure type

Output example:

```text
outputs/hypothesis_datasets/<run_id>/
  candidates.jsonl
  summary.json
  family_stats.json
  failure_buckets.json
```

---

## Prior Training Command

Add a command like:

```bash
flex-arc hypothesis train-prior \
  --config configs/hypothesis/train.yaml \
  hypothesis.dataset_path=outputs/hypothesis_datasets/<run_id>/candidates.jsonl
```

Outputs:

```text
outputs/hypothesis_models/<run_id>/
  model.pt
  feature_spec.json
  metrics.json
  calibration.json
```

---

## Inference Integration

Extend PLAN5 solver so it can use the prior to:

- reorder candidate hypotheses before full falsification
- prune very likely junk hypotheses
- prioritise promising binding rules
- prioritise repair on candidates with high repair-worthiness
- reduce search budget on low-value branches

Need a config switch:

```yaml
hypothesis:
  use_learned_prior: true
  prior_model_path: ...
  prior_prune_threshold: ...
  prior_rank_weight: ...
  repair_rank_weight: ...
```

---

## Evaluation Metrics

This is the main success criterion.

### Primary metrics

- exact hypothesis recall
- top-1 exact hypothesis recall
- top-k exact hypothesis recall
- mean best train consistency
- final solve rate
- falsification efficiency
- junk hypothesis rate

### Secondary metrics

- average hypotheses evaluated per task
- average falsification steps per task
- repair attempt rate
- repair success rate
- compactness of winning hypothesis
- cross-example sharedness of winning hypothesis
- failure-mode prediction accuracy
- calibration of survival score

### Family metrics

Track separately for:

- recolor
- crop
- translate
- tile
- delete/isolate
- constant fill
- reflect/rotate

Because weak-family improvement matters more than aggregate cosmetics.

---

## Acceptance Criteria for PLAN5B

The minimum bar is not solve rate first.

A successful first PLAN5B slice should achieve at least one of:

1. improved exact hypothesis recall on frozen validation
2. reduced junk hypothesis rate at same recall
3. reduced falsification steps at same recall
4. improved weak-family recall without harming strong families

A strong first result would be:

- nontrivial reduction in junk hypotheses
- better ordering of promising hypotheses
- measurable gain in exact recall on at least one weak family
- more efficient repair targeting

---

## Experimental Protocol

### Phase 1 — Data collection
- collect 5k–50k falsification-labelled candidate rows
- use train tasks only
- keep validation frozen and write-free

### Phase 2 — Baseline model
- train small MLP
- report head-wise metrics
- inspect calibration and class imbalance

### Phase 3 — Search integration
- rank hypotheses using prior
- compare:
  - PLAN5 without prior
  - PLAN5 with prior ranking only
  - PLAN5 with prior ranking + repair prioritisation

### Phase 4 — Frozen validation gate
Promote prior only if validation improves.

---

## Required Ablations

Add ablations for:

1. no learned prior
2. prior without failure-mode head
3. prior without repair head
4. prior without sharedness/compactness features
5. prior without pair-delta features
6. prior without binding features
7. prior ranking only
8. prior ranking + pruning
9. prior ranking + repair routing

---

## Key Failure Modes to Watch

### 1. Popularity bias
Model learns “common recolor hypotheses are good” rather than predicting survival.

### 2. Family collapse
Model improves strong families only and ignores weak ones.

### 3. Over-pruning
Prior kills rare but correct hypotheses.

### 4. Misleading near-consistency
Model overvalues candidates that almost fit but are structurally wrong.

### 5. Leakage
Validation tasks accidentally influence dataset collection or prior updates.

---

## Logging Requirements

For every evaluation run, save:

- hypothesis ordering before and after prior
- which hypotheses were pruned
- which repairs were attempted due to prior
- survival-score distributions
- failure-mode confusion matrix
- family-wise recall tables

---

## Suggested File Outputs

```text
outputs/runs/<run_id>/
  hypothesis_search.jsonl
  hypothesis_ranked.jsonl
  falsification_summary.json
  repair_summary.json
  prior_usage.json
  metrics.json
```

---

## Tight Codex Instruction

Implement a first robust PLAN5B slice that:

1. builds a falsification-labelled hypothesis dataset from the existing PLAN5 solver
2. trains a small multi-head prior model
3. integrates that model into hypothesis ranking and repair prioritisation
4. evaluates on frozen validation
5. reports exact hypothesis recall, falsification efficiency, junk hypothesis rate, and weak-family performance
6. includes tests, configs, and CLI commands
7. avoids replacing deterministic execution/falsification with neural prediction

The learned model should only guide search.
Execution and final verification must remain explicit and deterministic.

---

## Final Principle

PLAN5B is not about learning to predict outputs.

It is about learning to predict:

**which candidate explanatory functions are worth falsifying first, which are likely salvageable, and which are junk.**
