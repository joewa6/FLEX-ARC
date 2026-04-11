# PLAN7-GOAL — Teach Stepwise Transformation Structure

## Purpose

PLAN7 is the next major shift in FLEX-ARC.

The current system has a real reasoning shell:
- task-level hypotheses
- binding
- falsification across train pairs
- bounded repair
- compactness/sharedness ranking
- teacher harvest and prior learning infrastructure

But it is still missing the thing humans seem to use most naturally:

**decomposition of a transformation into structured intermediate steps.**

Right now the system mostly tries to jump from:
- task representation
to
- candidate function `f`

That is too coarse.

The better move is to explicitly model:

```text
X -> X' = object correspondences + invariants + ordered edit script
```

This is the central goal of PLAN7.

## One-Sentence Goal

Teach the system to represent and predict **what persists, what changes, and which ordered edits explain the change** between input and output pairs, then use those edit scripts as the basis for task-level reasoning.

## Core Thesis

The missing ingredient is not generic RL or more search.

The missing ingredient is **structured decomposition**.

Humans do not usually solve ARC by directly guessing the final output.
They do something closer to:

1. identify entities / objects
2. identify what stays the same
3. identify what changes
4. express the change as a short sequence of edits
5. test whether the same explanatory edit pattern works across all examples

So instead of learning:
- "what family is this?"

PLAN7 should learn:
- "what persisted?"
- "what changed?"
- "what edit explains the change?"
- "what ordered set of edits explains all examples jointly?"

That is much closer to human reasoning.

## What PLAN7 Is Not

PLAN7 is **not**:
- an end-to-end output predictor
- generic reinforcement learning
- gameplay-based exploration
- more family labels
- more weak priors over broad task classes

And PLAN7 is definitely **not**:
- “let’s just reward final exact outputs and hope RL discovers decomposition”

That would be too sparse and too weakly constrained.

## Why RL Is Not the Next Move

ARC gives extremely sparse signal:
- exact or not
- maybe near-consistent

That is not enough for RL to discover meaningful structured edits reliably at this stage.

If you use RL now, the likely outcome is:
- search heuristics
- local exploitation
- accidental reward hacking
- little interpretable structure

The right next target is **delta-to-script**, not gameplay.

## Central Representation

The new intermediate representation should be:

```text
X -> X' =
  object correspondences
+ invariant structure
+ changed structure
+ ordered edit script
```

### This means each train pair should be represented by:

#### 1. Object correspondences
Which objects or object groups in `X` correspond to which objects or groups in `X'`.

#### 2. Invariants
What stayed the same:
- object identity
- colour
- shape
- size
- adjacency
- alignment
- count
- relative position
- symmetry role
- background behaviour

#### 3. Changes
What changed:
- recolour
- deletion
- movement
- extension
- cropping
- tiling
- connection
- reflection / rotation
- composition of multiple edits

#### 4. Ordered edit script
A short sequence of typed edits that explains how to get from `X` to `X'`.

## Primitive Edit Vocabulary

Start with a small but expressive basis.

### Core edits
- `recolor`
- `delete`
- `isolate`
- `move`
- `translate`
- `extend`
- `crop`
- `tile`
- `fill`
- `connect`
- `reflect`
- `rotate`
- `copy`
- `merge`
- `split`

### Selector / binding helpers
- `select_unique`
- `select_largest`
- `select_smallest`
- `select_by_color`
- `select_by_position`
- `select_by_relation`
- `select_by_correspondence`
- `select_background`
- `select_non_background`

### Composition operators
- `then`
- `repeat`
- `apply_to_subset`
- `apply_if`
- `compose_two_step`

The system should not try to learn everything from scratch.
It should use a typed edit vocabulary and learn:
- which edits apply
- in what order
- with what bindings
- under which invariants

## Main Deliverable

Build a system that can infer or pseudo-label pairwise edit scripts and train a model to predict:

- candidate correspondences
- invariant mask / invariant features
- changed-object mask / changed features
- next edit
- full short edit script

This becomes the new substrate for task-level reasoning.

## Main Outcome

After PLAN7, the system should no longer reason only in terms of coarse hypothesis families like:
- recolor-like
- crop-like
- tile-like

Instead it should reason in terms of:
- what stayed the same
- what changed
- what minimal ordered edits explain the change

That is the real bridge toward interpretable and reusable reasoning.

## What PLAN7 Should Add

Add or extend modules along these lines:

```text
src/flex_arc/edit_script/
  types.py
  correspondence.py
  invariants.py
  diff.py
  primitive_edits.py
  script_infer.py
  script_canonicalize.py
  script_dataset.py
  script_model.py
  script_training.py
  script_inference.py
  script_metrics.py
```

Optional:
```text
src/flex_arc/edit_script/
  script_repair.py
  correspondence_ranker.py
  invariants_head.py
```

## PLAN7 Architecture

### 1. Pairwise decomposition layer

For each train pair `X -> X'`:
1. build object hypotheses
2. infer candidate correspondences
3. identify invariants
4. identify changes
5. infer short edit script candidates

This is pair-level reasoning.

### 2. Task-level script consistency layer

Across the whole task:
- compare the pairwise edit scripts
- find a shared script template
- allow lawful per-example bindings
- reject scripts that only work pair-by-pair independently

This keeps the original task-level idea alive:
one shared explanatory mechanism across A, B, C.

### 3. Script-conditioned hypothesis generation

Use the inferred scripts to generate stronger task-level candidates `f`.

Instead of proposing:
- generic family hypotheses

propose:
- task hypotheses built from recurring edit scripts

### 4. Script-aware falsification

Falsification should now evaluate:
- whether the script is correct
- whether the binding is correct
- whether the edit order is correct
- whether invariants were respected

This gives much better failure labels.

## Data and Supervision Strategy

### A. Pseudo-label pairwise scripts

Because ground-truth edit scripts do not exist, infer pseudo-labels using:
- exact simple transforms
- existing typed operators
- teacher-generated candidate traces
- successful or near-successful hypotheses
- deterministic script inference rules

This is a weakly supervised setup.

### B. Use exact and near-exact rows
Use:
- exact rows
- repairable near rows
- high-consistency partial rows

to build script supervision.

### C. Use synthetic tasks
Generate synthetic pairwise tasks with known edit scripts for:
- recolor
- move
- extend
- crop
- tile
- connect
- reflect
- delete/isolate
- 2-step compositions

This is extremely important.
Synthetic script supervision is likely the easiest way to bootstrap the model.

## Targets to Predict

The model should predict at least these:

### 1. Correspondence target
For each input object/group, what output object/group does it correspond to?

### 2. Invariant target
What properties stayed the same?
Examples:
- color invariant
- shape invariant
- size invariant
- position relation invariant
- count invariant

### 3. Changed mask target
Which objects / regions changed?

### 4. Next-edit target
What is the next most likely primitive edit?

### 5. Full short-script target
What short sequence of edits best explains the pair?

Script length can be bounded initially to:
- 1-step
- 2-step
- maybe 3-step later

## Training Objectives

Use a multi-head model.

### Head 1 — correspondence prediction
Predict object-to-object or object-to-group correspondence.

### Head 2 — invariant prediction
Predict which properties stay unchanged.

### Head 3 — next-edit classification
Predict the next edit type.

### Head 4 — short-script prediction
Predict a small edit sequence or ranked candidates.

### Head 5 — repairability / uncertainty
Predict whether the inferred script is likely complete or needs another step.

This model should guide reasoning.
It should not replace deterministic execution.

## Model Suggestions

### Baseline
Start with:
- structured feature vectors from pair-delta and object summaries
- plus script-specific features
- MLP or small transformer heads

### Better option later
A small set/graph encoder over:
- input objects
- output objects
- pairwise relations
- correspondence candidates

But do not start there unless the simpler representation fails.

## How PLAN7 Links to Existing Layers

PLAN7 does not replace PLAN5/PLAN6.
It strengthens them.

### PLAN5 gave:
- task-level `f`
- falsification
- repair
- compactness/sharedness

### PLAN6 gave:
- stronger candidate generation
- teacher path
- prior learning attempts

### PLAN7 should give:
- decomposition substrate
- better candidate structure
- better binding labels
- better repair labels
- better prior data

So PLAN7 is the missing middle layer between:
- raw task representation
and
- full task-level function hypotheses

## Main Workstreams

### Workstream A — Script pseudo-labeling

Build an initial script inference engine from existing exact / near-exact candidates.

Need:
- script extraction from operator traces
- canonicalization of edit order
- invariants extraction
- correspondence proposal

Acceptance:
- can build script rows for a nontrivial number of pairs
- script rows are interpretable
- script families are diverse

### Workstream B — Synthetic script curriculum

Build synthetic pairwise tasks with known scripts.

Need:
- 1-step script generator
- 2-step composition generator
- binding variation
- distractor insertion
- object count variation

Acceptance:
- family-balanced synthetic script data
- script labels are exact and clean
- enough data to train initial model

### Workstream C — Script dataset builder

Add a command like:

```bash
flex-arc script build-dataset --config configs/script/train.yaml
```

Output:
```text
outputs/script_datasets/<run_id>/
  pairs.jsonl
  summary.json
  family_stats.json
  script_stats.json
```

Acceptance:
- dataset has correspondence, invariant, edit, and script labels
- task-level split support
- family-balanced summary

### Workstream D — Script model training

Add a command like:

```bash
flex-arc script train --config configs/script/train.yaml
```

Outputs:
```text
outputs/script_models/<run_id>/
  model.pt
  feature_spec.json
  metrics.json
```

Acceptance:
- meaningful accuracy on synthetic held-out script tasks
- nontrivial transfer to real ARC pairwise data
- better than family-only baseline

### Workstream E — Script-conditioned reasoning

Use script model outputs to improve:
- candidate generation
- binding ordering
- repair ordering
- task-level hypothesis proposal

Acceptance:
- better exact hypothesis recall on at least one weak family
- fewer junk candidates
- clearer failure localisation

## Evaluation Metrics

### Pair-level metrics
- correspondence accuracy
- invariant prediction accuracy
- next-edit accuracy
- short-script exact match
- short-script top-k accuracy

### Task-level metrics
- exact hypothesis recall
- top-k exact hypothesis recall
- mean best train consistency
- repair success rate
- falsification efficiency

### Family metrics
Track separately for:
- recolor
- crop
- translate
- tile
- delete/isolate
- connect/extend
- reflect/rotate
- composition

This is necessary because weak-family improvement matters most.

## Acceptance Criteria

A successful first PLAN7 slice should achieve at least one of:

1. nontrivial pairwise script prediction accuracy on synthetic held-out tasks
2. meaningful correspondence/invariant prediction on real ARC pairwise data
3. better next-edit prediction than family-only guessing
4. improved exact hypothesis recall for at least one weak family when script outputs are used in the shell
5. better repair targeting using script-aware labels

A strong result would be:
- pairwise decomposition that is visibly interpretable
- consistent short-script templates across multiple examples in a task
- measurable weak-family gains without brute-force candidate explosion

## Experimental Protocol

### Phase 7.1 — Synthetic-only bootstrap
Train and validate on clean synthetic script data.

### Phase 7.2 — Mixed synthetic + real pseudo-labels
Train on synthetic plus pseudo-labeled real ARC pairwise rows.

### Phase 7.3 — Script-conditioned shell
Use script outputs to bias PLAN5/PLAN6 hypothesis generation and repair.

### Phase 7.4 — Frozen validation gate
Check if real task-level metrics improve.

## Required Ablations

1. no correspondence head
2. no invariant head
3. next-edit only
4. full short-script head off
5. synthetic-only
6. synthetic + real pseudo-labels
7. script-conditioned proposer off
8. script-conditioned repair off
9. script-conditioned proposer + repair on

These are necessary to see whether decomposition is actually helping.

## Main Risks

### 1. Pseudo-label noise
Real ARC script inference may be messy.

Mitigation:
- use synthetic bootstrap
- weight exact rows more
- keep uncertainty labels

### 2. Edit vocabulary mismatch
Primitive edits may be too weak or too broad.

Mitigation:
- start small
- inspect failure clusters
- refine vocabulary iteratively

### 3. Correspondence ambiguity
Object matching may be unstable.

Mitigation:
- allow top-k correspondences
- uncertainty-aware targets
- group-level correspondence where needed

### 4. Scripts become another coarse family label
Mitigation:
- insist on ordered edits
- explicit invariants
- explicit correspondences

## Final Principle

PLAN7 is about teaching the system to represent transformations as **structured, ordered edits**, not as vague family labels or end-to-end output guesses.

The target is not:
- answer prediction
- or gameplay reward

The target is:

**delta-to-script**

Meaning:
- from before/after evidence
- infer what persisted
- infer what changed
- infer which ordered edits explain the transformation
- and use that structure to build better task-level hypotheses

## Tight Codex Instruction

Implement PLAN7 as the stepwise transformation layer for FLEX-ARC:

1. build pairwise decomposition into correspondences, invariants, and ordered edit scripts
2. infer or pseudo-label edit scripts from exact/near-exact rows and synthetic tasks
3. train a multi-head script model
4. use script outputs to improve candidate generation, binding, and repair in the existing shell
5. evaluate on synthetic held-out scripts and frozen ARC validation
6. keep final execution and falsification explicit and deterministic
7. do not replace reasoning with end-to-end output prediction
8. do not use RL as the first approach

The immediate success target is:

**show that explicit pairwise script decomposition improves at least one weak family or improves repair targeting, while remaining interpretable.**
