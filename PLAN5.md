# PLAN5 — Hypothesis Generation + Cross-Example Falsification

## Purpose

This plan is the next engineering step for FLEX-ARC.

PLAN1–PLAN4 built:
- a working ARC research scaffold,
- object-centric parsing and scene-graph machinery,
- baseline-plus and proposer-based candidate generation,
- continual prior-building and distilled memory writes,
- library learning, fragment mining, recognizer training, and frozen-validation-gated promotion.

The key result from PLAN4B is decisive:
- the mechanics work,
- the validation gate works,
- the recognizer does not improve held-out exact proposal recall,
- candidate absence remains the main bottleneck.

So PLAN5 changes the centre of the system.

The goal is no longer:
- “learn popular fragments”, or
- “improve generic family priors”.

The new goal is:

> Learn to propose candidate functions `f` from the whole set of demonstrations, then falsify them across all train pairs.

Formally, for train examples:
- `A -> A'`
- `B -> B'`
- `C -> C'`

we want to find structured candidate hypotheses `f` such that:
- `f(A) = A'`
- `f(B) = B'`
- `f(C) = C'`

using the same explanatory mechanism, then apply that same mechanism to the test input `D` to predict `D'`.

This is the key human advantage on ARC:
- propose patterns from before/after changes,
- build a candidate explanation,
- falsify it immediately across the other examples,
- keep only compact shared explanations.

PLAN5 turns that into a real, testable engineering system.

---

## Core thesis

The system should learn to generate and rank **candidate functions** for the whole task, not just fragments or family labels.

A candidate function has:
1. a **shared explanation template**,
2. a **binding rule** that maps each example’s input to the parameters needed to instantiate that template,
3. an executable typed operator graph,
4. a falsification score computed across all train pairs,
5. a compactness score.

The key decision rule is:

> Prefer hypotheses that are globally consistent across demonstrations, compact, recoverable by local revision, and transferable to the held-out test input.

This is not ordinary supervised output prediction.
It is consistency-driven adaptive inference.

---

## What must be built

Implement a full PLAN5 slice around:
- pair-delta encoding,
- cross-example hypothesis proposal,
- binding-rule inference,
- cross-example falsification,
- hypothesis repair,
- compactness-aware ranking,
- robust metrics and reporting.

This must be integrated into the existing repository rather than replacing it.

The system must remain:
- object-centric,
- explicit in execution,
- testable,
- deterministic where practical,
- benchmark-hygienic,
- compatible with current configs, continual loops, and proposal-recall tooling.

---

## Non-negotiable constraints

1. Do **not** discard the current object/schema/trace architecture.
2. Do **not** turn this into pure direct output prediction.
3. Do **not** train a generic end-to-end grid predictor as the main solution path.
4. Do **not** rely on raw RL reward over final solve/no-solve as the primary training formulation.
5. Do **not** make the system depend on an external LLM API.
6. Do **not** allow validation tasks to write back into train/library memory.
7. Do **not** break current proposer-based runs, analysis, continual memory, or promotion-gate workflows.

---

## Design principles

### Principle 1 — Whole-task hypothesis, not pair-local patching
Candidate hypotheses must be proposed for the entire task, not separately per train pair.

### Principle 2 — Shared explanation with lawful bindings
A hypothesis may use different per-example parameter values, but those values must be produced by the same binding-rule type across examples.

Allowed:
- “select the unique non-background connected component, extract its mask, tile into an expanded frame”

Not allowed:
- one example uses recolor,
- one uses crop,
- one uses tile,
- then call that the same hypothesis because they all happen to fit.

### Principle 3 — Falsification is central
Every candidate function must be tested across all train pairs.
A hypothesis that fails one example is either:
- rejected,
- or minimally repaired and re-tested.

### Principle 4 — Learned proposal, explicit execution
Learned modules should help propose and score hypotheses, not replace deterministic execution and falsification.

### Principle 5 — Metrics over mechanics
The new path must have clear measurable gains:
- exact candidate recall,
- best train consistency,
- falsification efficiency,
- reduction in junk hypotheses,
- family coverage.

---

## PLAN5 architecture

### Module 1 — Pair-delta encoder

Add:
- `src/flex_arc/hypothesis/pair_delta_encoder.py`

Purpose:
Represent each train pair `X -> X'` as structured evidence about what changed.

Input:
- input grid,
- output grid,
- object worlds,
- scene graphs,
- correspondences,
- current schema hints if available.

Output:
A structured delta representation with fields such as:
- output shape change,
- object count changes,
- candidate correspondence stats,
- preserved vs changed colours,
- preserved vs changed geometry,
- position/translation hints,
- crop/expand hints,
- repetition/tile hints,
- delete/isolate hints,
- foreground/background behaviour,
- object-level relation deltas.

Requirements:
- deterministic feature extraction where possible,
- serializable to JSONL,
- robust to missing correspondences,
- reusable for both training and inference.

### Module 2 — Cross-example hypothesis proposer

Add:
- `src/flex_arc/hypothesis/hypothesis_proposer.py`

Purpose:
Take all train-pair deltas together and propose **task-level candidate functions**.

Input:
- set of train-pair delta records,
- scene summaries,
- library fragments,
- optional recognizer outputs,
- optional schema priors.

Output:
A ranked list of hypothesis objects.

Each hypothesis should include:
- `hypothesis_id`
- `template_type`
- `binding_rule_type`
- `operator_graph`
- `source_fragments`
- `proposal_score`
- `expected_family`
- `supporting_evidence`

Candidate template types should include at least:
- global color permutation,
- subset recolor,
- crop salient region,
- isolate/delete distractors,
- rigid translation,
- reflect/rotate,
- motif extraction + tile/fill,
- constant fill conditioned on anchor structure,
- simple composition of two primitive steps.

Important:
These are **candidate explanatory templates**, not final handcrafted rule families. Use existing fragments and traces where possible.

### Module 3 — Binding-rule inferer

Add:
- `src/flex_arc/hypothesis/binding_rule_inferer.py`

Purpose:
Infer how a shared template binds its per-example parameters.

Examples of bindings:
- select the unique non-background component,
- select the largest component,
- select the topmost coloured object,
- use the dominant foreground colour,
- anchor to object centroid,
- infer target frame from output size delta,
- infer tile period from object bbox.

Output:
For each candidate hypothesis:
- per-example bindings,
- binding-rule confidence,
- binding-rule failure diagnostics.

Requirements:
- bindings must be derived using one shared rule type across examples,
- avoid per-example hack parameters when possible,
- expose diagnostics showing whether failure is caused by binding mismatch.

### Module 4 — Falsification engine

Add:
- `src/flex_arc/hypothesis/falsification_engine.py`

Purpose:
Execute candidate hypotheses across all train pairs and adjudicate consistency.

For each candidate hypothesis:
1. bind parameters for each example,
2. execute the operator graph,
3. compare prediction to target,
4. compute train-set consistency,
5. localize failure.

Failure labels should include:
- `parse_failure`
- `correspondence_failure`
- `binding_failure`
- `wrong_transform_class`
- `wrong_parameter`
- `shape_mismatch`
- `partial_local_match`
- `composition_order_failure`
- `unknown_failure`

Outputs:
- exact consistency flag,
- pairwise consistency breakdown,
- global falsification score,
- failure localization summary,
- minimal repair suggestions if applicable.

### Module 5 — Hypothesis repair

Add:
- `src/flex_arc/hypothesis/hypothesis_repair.py`

Purpose:
For promising but falsified hypotheses, apply bounded local repairs rather than regenerating from scratch.

Allowed repairs:
- swap one fragment,
- adjust binding-rule type,
- change one operator parameter,
- swap one operator node within the same typed family,
- reorder two adjacent operator steps,
- change candidate parse selection.

Requirements:
- bounded repair budget,
- no unlimited brute force,
- each repair must be logged,
- repaired hypotheses must be re-falsified from scratch.

### Module 6 — Compactness ranker

Add:
- `src/flex_arc/hypothesis/compactness_ranker.py`

Purpose:
Among surviving or near-surviving hypotheses, prefer compact shared explanations.

Scoring terms should include:
- exact consistency,
- mean pair consistency,
- compactness / description-length proxy,
- number of free parameters,
- number of per-example exceptions,
- number of repair steps,
- operator graph length,
- fragment reuse bonus,
- anti-copy penalty,
- anti-fallback penalty.

Important:
Exact train consistency dominates.
Compactness is a tiebreaker / secondary ranking pressure, not a substitute for consistency.

### Module 7 — PLAN5 inference path

Add:
- `src/flex_arc/hypothesis/plan5_solver.py`

Purpose:
Provide a full solver path that:
1. builds pair deltas,
2. proposes candidate hypotheses,
3. infers bindings,
4. falsifies them across train examples,
5. repairs where useful,
6. ranks survivors,
7. applies the best surviving hypothesis to the test input.

This solver should integrate with current evaluation harnesses.

---

## Repository additions

Add or extend the following:

### Source files
- `src/flex_arc/hypothesis/__init__.py`
- `src/flex_arc/hypothesis/types.py`
- `src/flex_arc/hypothesis/pair_delta_encoder.py`
- `src/flex_arc/hypothesis/hypothesis_proposer.py`
- `src/flex_arc/hypothesis/binding_rule_inferer.py`
- `src/flex_arc/hypothesis/falsification_engine.py`
- `src/flex_arc/hypothesis/hypothesis_repair.py`
- `src/flex_arc/hypothesis/compactness_ranker.py`
- `src/flex_arc/hypothesis/plan5_solver.py`
- `src/flex_arc/analysis/hypothesis_eval.py`
- `src/flex_arc/analysis/hypothesis_error_buckets.py`
- `src/flex_arc/training/plan5_dataset.py`
- `src/flex_arc/training/plan5_training.py`

### Configs
- `configs/model/plan5_hypothesis.yaml`
- `configs/hypothesis/base.yaml`
- `configs/hypothesis/train.yaml`
- `configs/hypothesis/eval.yaml`
- `configs/hypothesis/ablation_no_repair.yaml`
- `configs/hypothesis/ablation_no_binding.yaml`
- `configs/hypothesis/ablation_no_cross_example.yaml`

### Tests
- `tests/test_pair_delta_encoder.py`
- `tests/test_hypothesis_proposer.py`
- `tests/test_binding_rule_inferer.py`
- `tests/test_falsification_engine.py`
- `tests/test_hypothesis_repair.py`
- `tests/test_plan5_solver_smoke.py`

### CLI extensions
Extend CLI with commands like:
- `flex-arc hypothesis build-deltas`
- `flex-arc hypothesis eval`
- `flex-arc hypothesis train-prior`
- `flex-arc analysis hypothesis-report`

---

## Training target

The training target for learned components is **not direct output prediction**.

Train the learned proposal/prior components to estimate:

> Which candidate hypotheses are most likely to survive cross-example falsification across the whole train set?

The target should favour:
1. globally consistent hypotheses,
2. compact hypotheses,
3. hypotheses recoverable by small repairs,
4. hypotheses transferable to the test input.

Learned modules should output priors over:
- template types,
- fragment families,
- binding-rule types,
- parameter ranges,
- repair actions.

---

## Data for PLAN5 training

### Source 1 — Existing train-task traces
Use current continual/library outputs to collect:
- exact-consistent hypotheses,
- near-consistent hypotheses,
- falsified hypotheses,
- repairable hypotheses.

### Source 2 — Candidate-level supervision
For each task, label candidates as:
- `exact_consistent`
- `near_consistent`
- `inconsistent_parse`
- `inconsistent_binding`
- `inconsistent_transform`
- `inconsistent_parameter`
- `inconsistent_composition`

This is more useful than task solve/no-solve alone.

### Source 3 — Synthetic tasks
Generate synthetic ARC-like tasks focused on weak families:
- crop,
- recolor of selected subsets,
- translation,
- tile/fill,
- delete/isolate,
- constant fill.

Synthetic tasks should be used to create additional pair-delta and hypothesis labels.

Important:
Synthetic tasks must not contaminate evaluation.
They are training support only.

---

## Evaluation metrics

### Primary metrics
1. `exact_candidate_rate`
   - fraction of tasks where at least one exact globally consistent hypothesis exists.

2. `top_1_exact_hypothesis_recall`
   - fraction where the best-ranked hypothesis is exact.

3. `mean_best_train_consistency`
   - mean best train-set consistency over all tasks.

4. `solve_rate`
   - exact final solve rate on the chosen split.

### Secondary metrics
5. `mean_hypotheses_per_task`
6. `mean_falsification_steps_per_task`
7. `mean_repair_attempts_per_task`
8. `fraction_repaired_to_exact`
9. `fragment_reuse_rate`
10. `binding_rule_success_rate`
11. `schema/template family coverage`

### Diagnostic metrics
12. `failure_type_histogram`
13. `family_specific_exact_recall`
14. `family_specific_best_consistency`
15. `junk_hypothesis_rate`
16. `copy_like_hypothesis_rate`
17. `validation_promotion_accept_rate`

### New critical metric
18. `cross_example_sharedness_score`

This should capture whether the same explanation template + lawful binding rule is truly shared across train pairs.

---

## Acceptance criteria for initial PLAN5 slice

The first implemented slice does **not** need to be state of the art.
It does need to be real.

Minimum criteria:
1. a working end-to-end hypothesis path exists,
2. candidate hypotheses are proposed from all train pairs jointly,
3. falsification runs across all train pairs,
4. failure localization is logged,
5. bounded repair works,
6. metrics and reports are written cleanly,
7. tests pass,
8. current baseline workflows remain functional.

Desired quantitative criteria on a development slice:
- exact candidate rate >= current PLAN4 baseline,
- mean best train consistency > current PLAN4 baseline,
- lower junk-hypothesis rate than naive proposer explosion,
- meaningful failure localization on >90% of falsified hypotheses.

Stretch criteria:
- improved exact candidate recall on at least one weak family,
- reduced search waste without harming current strong families,
- some repaired hypotheses converting near-consistent -> exact-consistent.

---

## Ablations required

Implement and test:
1. no repair
2. no cross-example proposal (pair-local only)
3. no binding-rule inference
4. no compactness prior
5. no fragment reuse
6. no synthetic support examples
7. no object-centric features (reduced pair-delta encoder)

These ablations should show whether the new path is actually doing what it claims.

---

## Reporting requirements

Add reports that show:
- exact-hit tasks,
- near-hit tasks,
- repair-success cases,
- failure buckets by type,
- family-specific recall,
- examples where a single shared hypothesis explains all train pairs,
- examples where pair-local heuristics fit individually but fail jointly,
- examples where local repair restores global consistency.

Save machine-readable outputs and human-readable markdown summaries.

---

## Engineering sequence

Implement in this order:

### Step 1
Add pair-delta encoder + tests.

### Step 2
Add task-level hypothesis types + proposer + smoke tests.

### Step 3
Add binding-rule inferer + falsification engine + reports.

### Step 4
Add bounded repair + compactness ranker.

### Step 5
Integrate into a PLAN5 solver path and evaluation harness.

### Step 6
Add candidate-level training dataset builder and first learned prior.

### Step 7
Run quantitative comparison against PLAN4 proposer baseline.

Do not jump straight to fancy learned training before the falsification engine works.

---

## Codex implementation instruction

You are implementing PLAN5 inside the current FLEX-ARC repository.

Your task is to produce a real, testable, incremental implementation of:
- pair-delta encoding,
- task-level hypothesis proposal,
- binding-rule inference,
- cross-example falsification,
- bounded repair,
- compactness-aware ranking,
- evaluation/analysis tooling.

Follow these rules:
- preserve current working paths,
- write modular, typed Python,
- prefer deterministic execution when possible,
- integrate with existing CLI/config structure,
- add tests at each step,
- write reports and metrics artifacts,
- keep benchmark hygiene,
- do not handwave.

Start with a minimal but runnable end-to-end slice:

`task -> pair deltas -> task-level hypotheses -> falsification -> ranking -> best hypothesis -> prediction`

Then extend it with repair and learned priors.

Deliver:
1. file tree changes,
2. key file contents,
3. config files,
4. tests,
5. CLI commands,
6. example commands to run,
7. a short note on current limitations.

