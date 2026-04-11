# PLAN6 — From a Strong Shell to a Strong Prior

## Purpose

PLAN6 is the integration plan to turn the current FLEX-ARC shell into a system with a genuinely useful learned prior.

The diagnosis is now clear:

- the outer shell is real and structurally good
- the inner proposal engine is still too weak
- exact candidate / exact hypothesis recall is still the bottleneck
- when exact candidates do exist, ranking is usually already good enough
- the learned prior has been trained on weak, collapsed, low-diversity data
- binding is likely too weak to make shared task-level hypotheses exact

So the next step is **not** more generic architecture work.

The next step is:

**import a stronger high-throughput candidate generator into the current shell, then use the shell to falsify, compress, and learn a genuinely useful prior.**

That means:

- keep the current task-level `f`-hypothesis architecture
- keep deterministic execution and falsification
- keep compactness/sharedness ranking
- keep lawful binding
- replace or augment the weak proposer with stronger candidate generation
- use survivors and near-survivors to build a much better prior dataset

## One-Sentence Goal

Build a hybrid solver where:

1. a strong external/internal generator proposes many candidate task-level functions `f`
2. the current PLAN5 shell falsifies them across all train pairs
3. surviving and near-surviving hypotheses are mined into a high-quality prior dataset
4. a learned prior then predicts **which hypotheses are worth falsifying first**

## Core Thesis

The current project should stop trying to bootstrap a strong prior from a weak proposer.

Instead:

**use stronger candidate generation first, then let the shell decide what survives, then train the prior on that richer supervisory signal.**

This is the same pattern seen in strong ARC systems:
- high-throughput candidate generation
- test-time search/refinement
- deterministic verification
- augmentation/perspective tricks
- synthetic data to broaden the hypothesis space

But FLEX-ARC keeps its own edge:
- task-level `f` hypotheses
- lawful per-example binding
- cross-example falsification
- explicit failure localisation
- compactness/sharedness preference
- library growth from surviving explanations

## What To Keep

Keep all of this:
- pair-delta encoding
- task-level hypothesis formulation
- binding-rule inference
- falsification engine
- bounded repair
- compactness/sharedness ranking
- library/mining infrastructure
- prior dataset pipeline

These are not the problem.

## What To Replace or Add

Add a stronger candidate-generation layer.

This should come from four sources:

### A. Program-synthesis-style candidate generation
Generate executable candidate hypotheses over the existing typed operator basis.

### B. Perspective / augmentation lifting
Before or during candidate generation, create equivalent views of the task:
- color permutations
- rotations/reflections
- canonicalized background assumptions
- object ordering variants
- shape-preserving rewrites
- alternative parse variants

### C. Synthetic weak-family data generation
Generate ARC-like tasks specifically for weak families:
- crop salient subset
- recolor selected subset
- rigid translation with lawful binding
- tile / motif expansion
- delete / isolate
- constant fill conditioned on structure

### D. Learned candidate guidance
Train a learned model that predicts:
- which candidate hypotheses are worth trying first
- which binding rules are plausible
- which repairs are worth attempting
- which candidates are likely junk

## PLAN6 Architecture

### 1. Candidate Generator Layer

```text
task
-> pair deltas / object-world summaries / task perspectives
-> candidate generator
-> many candidate task-level hypotheses f
-> PLAN5 falsification / binding / repair / ranking
```

This generator should have multiple sources:
- symbolic enumerator
- library-backed proposer
- optional external generator
- perspective-expanded generator

### 2. Hypothesis Schema for the Generator

Each candidate `f` should explicitly contain:
- `template_family`
- `operator_graph`
- `binding_rule_type`
- `binding_params`
- `composition_depth`
- `global_or_local`
- `expected_output_shape_behavior`
- `uses_object_correspondence`
- `uses_subset_selection`
- `uses_motif_extraction`
- `source_generator`
- `source_perspective`

### 3. Falsification and Repair Layer

Use the existing PLAN5 shell:
- execute candidate on all train pairs
- infer or apply lawful bindings
- localise failures
- attempt bounded repair
- compute exact consistency, best train consistency, compactness, sharedness, failure mode, repair delta

### 4. Prior Dataset Layer

Build the prior dataset from a **richer candidate stream**.

For each task-candidate pair, store:
- task id
- weak/strong family hint
- pair-delta features
- object/scene summary
- candidate generator source
- hypothesis structure features
- binding rule features
- falsification result
- failure localisation
- repair result
- exact / near / junk label
- compactness
- sharedness
- candidate rank before falsification
- candidate rank after falsification
- perspective/lift metadata

### 5. Learned Prior Layer

Train a multi-head prior to predict:
- survival
- exactness
- failure mode
- repair-worthiness
- compactness/sharedness score

The model predicts **what is worth falsifying first**, not final outputs.

## Main Workstreams

### Workstream A — Stronger Candidate Generation
- typed operator synthesis
- perspective expansion
- weak-family synthetic task factory
- optional external proposer

### Workstream B — Better Binding
- richer binding templates
- cross-example binding consistency scoring
- binding diagnostics

### Workstream C — Prior Dataset Quality
- balanced collection
- rare-positive emphasis
- hard negatives
- de-duplication

### Workstream D — Learned Prior That Actually Helps
- small multi-head baseline
- rank/prune/repair use in search
- confidence gating
- calibration

### Workstream E — Evaluation and Promotion
Primary goal:
**significantly improve exact hypothesis recall on frozen validation.**

Main metrics:
- exact hypothesis recall
- top-1 / top-k exact hypothesis recall
- mean best train consistency
- junk hypothesis rate
- falsification efficiency
- repair success rate
- average hypotheses executed per task
- sharedness of winning hypothesis

Family metrics:
- recolor
- crop
- translate
- tile
- delete/isolate
- constant fill
- reflect/rotate

Acceptance target:
**double exact hypothesis recall for one weak family on frozen validation without hurting reflect/rotate.**

## Proposed Phases

### Phase 6.1 — Strong generator integration
Acceptance:
- mean candidate diversity increases
- weak-family candidate count increases
- exact candidate recall improves on train-side diagnostic subsets

### Phase 6.2 — Better binding
Acceptance:
- more near-consistent -> exact transitions
- fewer wrong-object failures
- better weak-family train consistency

### Phase 6.3 — PLAN6 dataset builder
Acceptance:
- substantially larger dataset
- non-collapsed family histogram
- materially more exact and near-exact positives

### Phase 6.4 — Prior training and search control
Acceptance:
- nontrivial pruning without recall collapse
- lower junk rate
- lower falsification steps at same or better recall

### Phase 6.5 — Frozen validation gate
Acceptance:
- improved exact hypothesis recall on frozen validation
- or same recall with substantially less search
- or improved weak-family recall without harming strong family

## Recommended CLI Additions

```bash
flex-arc candidate build-strong-set --config configs/candidate/strong.yaml
flex-arc candidate synthetic-generate --config configs/synthetic/weak_families.yaml
flex-arc hypothesis build-dataset-v2 --config configs/hypothesis/train_v2.yaml
flex-arc hypothesis train-prior-v2 --config configs/hypothesis/train_v2.yaml
flex-arc hypothesis eval-prior-v2 --config configs/model/plan6_hypothesis.yaml
flex-arc analysis candidate-diversity-report --run-dir outputs/runs/<run_id>
flex-arc analysis binding-report --run-dir outputs/runs/<run_id>
```

## Required Ablations

1. no stronger generator
2. no perspective lifting
3. no synthetic weak-family data
4. no binding upgrade
5. no learned prior
6. prior ranking only
7. prior ranking + pruning
8. prior ranking + repair routing
9. external proposer on/off

## Main Risks

- candidate explosion
- overfitting to synthetic weak families
- binding remains the true blocker
- external proposer becomes expensive and messy

## Final Principle

The shell is not the problem.

The weak proposer is the problem.

So PLAN6 is about this transition:

**from a good falsification shell with weak candidate generation**
to
**a hybrid system where strong candidate generation feeds the shell, and the shell turns those outcomes into a genuinely useful learned prior.**

The learned prior should be trained on:
- candidate survival
- exactness
- failure type
- repair-worthiness
- sharedness / compactness

Not on output prediction.

## Tight Codex Instruction

Implement PLAN6 as the bridge from the existing PLAN5 shell to a real useful prior:

1. add stronger candidate generation sources
2. improve lawful binding
3. collect a richer balanced falsification-labelled dataset
4. train a multi-head prior on candidate survival and repair-worthiness
5. integrate it into ranking/pruning/repair routing
6. evaluate on frozen validation with exact hypothesis recall and weak-family metrics
7. keep execution and falsification explicit and deterministic
8. do not replace the shell with an end-to-end predictor

The immediate success target is:

**materially improve exact hypothesis recall for at least one weak family on frozen validation, without harming the strong family and without relying on raw solve-rate cosmetics.**
