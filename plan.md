# FLEX-ARC Engineering Plan

## 1. What exists now

We have a **working research scaffold** and a **baseline experiment loop**.

Current end-to-end path:

```text
download ARC -> prepare canonical JSONL -> run hybrid symbolic baseline -> log metrics/predictions -> tune simple hyperparams -> repeated benchmark -> error summary
```

This is useful because it gives us a reproducible harness. It is **not** yet the full adaptive reasoner.

What is real already:
- reproducible env and packaging
- CLI commands
- data prep and canonical JSONL
- deterministic baseline solver set
- evaluation loop with metrics and predictions
- handcrafted multi-parse object proposer
- basic scene-graph extraction
- operator library scaffold
- Optuna loop
- repeated benchmark CSV
- passing tests

What is still mostly interface / stub:
- learned proposer training
- schema memory used for solving
- trace memory used for solving
- controller used for solving
- consistency engine driving search
- search over `(parse, schema, trace)`
- feedback-driven revision loop
- memory updates from solved tasks

So the project is at the correct place for engineering: **the harness exists; intelligence does not yet exist**.

---

## 2. Immediate objective

Turn the scaffold into a system that can progressively become a real FLEX-ARC solver without breaking the experiment loop.

The rule is simple:

> **Every new capability must land behind a runnable test and a measurable experiment.**

No large speculative refactors. No architecture theatre. No giant branch that “will work once everything is connected”.

---

## 3. Core engineering principle

The build loop is:

```text
state current baseline -> choose one missing capability -> add the smallest useful implementation -> write tests -> run targeted eval -> inspect failures -> iterate
```

And the solver loop we are trying to build is:

```text
candidate parses -> scene graphs -> candidate schemas -> candidate traces -> consistency test across train pairs -> failure localisation -> revise -> stop when one compact explanation survives
```

These are different loops.
- The **engineering loop** improves the codebase.
- The **solver loop** improves the model’s explanation for a task.

Do not mix them.

---

## 4. Ground truth roadmap

### Phase A — Lock down the harness
Goal: make the current baseline loop reliable enough that later solver upgrades are measurable.

Deliverables:
- stable `environment.yml`
- stable CLI commands
- deterministic data prep
- snapshot configs per run
- metrics schema frozen
- benchmark script stable
- smoke test covering the full path

Acceptance:
- one command creates env
- one command prepares data
- one command runs baseline eval
- one command runs a 2-seed repeated benchmark
- one command launches Optuna on debug subset
- tests all pass

### Phase B — Make perception useful, not decorative
Goal: candidate parses must matter to predictions.

Deliverables:
- object proposer returns multiple parse hypotheses in a standard format
- scene graphs created for each parse
- evaluator logs parse statistics per task
- first parse-aware baseline that uses parse-derived features to choose between candidate baseline solvers

Acceptance:
- evaluator output shows different parse candidates per task
- at least one baseline decision depends on parse features
- regression tests protect parse format

### Phase C — Introduce a real consistency engine
Goal: scoring is no longer just “did baseline work”; it becomes “which hypothesis explains all train pairs best”.

Deliverables:
- consistency scorer for train-pair coverage
- compactness proxy
- tie-breaking logic
- failure localisation codes

Acceptance:
- every candidate explanation gets a score object
- score object is logged
- failing tasks classify the dominant failure reason

### Phase D — Introduce schema memory as retrieval, not fantasy
Goal: schemas affect candidate generation.

Deliverables:
- explicit schema data structure
- schema encoder from scene-graph summaries
- retrieval over schema memory
- baseline schema library with hand-built prototypes

Acceptance:
- retrieval returns top-k schemas with scores
- ablation `no_schema_memory` changes behavior
- schema retrieval stats appear in metrics

### Phase E — Introduce trace memory as executable subgraphs
Goal: past solutions can bias current candidate traces.

Deliverables:
- typed operator graph representation
- trace store with embeddings + explicit graph
- retrieval API
- simple subsequence reuse

Acceptance:
- trace memory can retrieve prior traces
- retrieved trace affects candidate ranking
- ablation `no_trace_memory` changes behavior

### Phase F — Search over `(parse, schema, trace)`
Goal: prediction is produced by explicit search, not baseline heuristic selection.

Deliverables:
- candidate state object
- beam / best-first search
- expansion operators
- stop conditions

Acceptance:
- evaluator prediction path uses search module
- logged search steps > 1 on nontrivial tasks
- `average_search_steps` is real, not placeholder

### Phase G — Feedback-driven revision
Goal: the model can repair a wrong guess instead of just trying unrelated alternatives.

Deliverables:
- revision policy
- parse switch
- schema switch
- trace patch
- parameter patch

Acceptance:
- search log shows revision operations
- metrics expose switch frequencies from actual behavior
- at least one synthetic benchmark requires revision to solve

### Phase H — Memory updates
Goal: solved tasks improve future performance.

Deliverables:
- episodic trace writeback
- schema abstraction update
- retrieval prior update
- memory versioning

Acceptance:
- two-pass experiment on same corpus shows changed memory state
- update-disabled ablation differs from update-enabled run

---

## 5. Test cycle: the actual working method

This is the key section.

### 5.1 Rule for any new function
Every new function must satisfy this sequence:

```text
1. define exact input/output contract
2. write a failing unit test for the contract
3. implement the smallest working version
4. run the narrow test file
5. run full test suite
6. run one debug evaluation on small data
7. inspect outputs/artifacts
8. only then widen scope
```

Example:

If adding `score_candidate_explanation(...)`:
- first write tests that define score fields
- then implement a minimal version using train-pair exact match + penalty term
- then run evaluator on `debug_limit=5`
- check score JSON and failure modes
- only after that add compactness refinements

### 5.2 Rule for any new module
For any major module, build in this order:

```text
contract -> unit test -> stub -> integration hook -> debug experiment -> ablation -> benchmark
```

This avoids the classic mistake where a “module exists” but nothing uses it.

### 5.3 Rule for any new model
For any learned model:

```text
1. create fixed small dataset or synthetic task subset
2. verify tensor shapes and forward pass
3. overfit on tiny batch
4. save checkpoint
5. restore checkpoint
6. integrate into one real evaluation path
7. compare against current baseline on debug subset
```

If it cannot overfit a tiny batch, stop. The model is not ready.

### 5.4 Rule for any new search capability
For search additions:

```text
1. add one tiny synthetic task that specifically needs the new search move
2. ensure baseline without move fails
3. ensure new move fixes that task
4. log exact decision path
5. only then run on ARC debug split
```

If the move has no targeted win condition, it is probably cargo cult.

---

## 6. Daily engineering loop

Use this daily loop.

### Morning loop
```text
1. pick one missing capability
2. define acceptance test
3. implement smallest slice
4. run local targeted tests
```

### Midday loop
```text
5. run debug evaluation
6. inspect metrics, predictions, and failures
7. patch obvious bugs
```

### Evening loop
```text
8. run repeated benchmark or Optuna on debug subset
9. compare against previous artifact
10. write short note: what changed, what improved, what broke
```

One capability per cycle is enough.

---

## 7. Experiment ladder

Never jump straight to full validation.

### Level 0 — Unit tests
Purpose: confirm local correctness.

Examples:
- grid transform correctness
- object proposal shape and typing
- scene graph node/edge counts
- schema retrieval API contract
- trace graph serialisation

### Level 1 — Synthetic microtasks
Purpose: isolate one reasoning capability.

Examples:
- recolor only selected object
- reflect bounding box of salient object
- choose between two parses
- revise from wrong schema to right one

### Level 2 — ARC debug subset
Purpose: fast integration test.

Examples:
- `debug_limit=5` or `debug_limit=20`
- run after almost every meaningful change

### Level 3 — Repeated benchmark
Purpose: detect variance and regression.

Examples:
- 2 to 5 seeds
- baseline vs new variant
- compare means and failure classes

### Level 4 — Optuna or param screening
Purpose: tune only after logic works.

Examples:
- search beam width
- compactness penalty
- retrieval top-k
- uncertainty threshold
- parse cap

### Level 5 — Full validation sweep
Purpose: only after the candidate path is stable.

Do not use full sweeps to discover basic bugs.

---

## 8. Testing matrix by subsystem

### 8.1 Data subsystem
Tests:
- deterministic split
- canonical JSONL schema
- SHA256 metadata generation
- debug subset selection
- public eval isolation

Integration checks:
- prepared files exist
- task counts stable
- no train/eval leakage

### 8.2 Perception subsystem
Tests:
- each proposer returns valid parse list
- parse has required fields
- masks or object sets are non-empty when expected
- multiple parses allowed

Integration checks:
- parse summaries logged in evaluator
- parse-aware baseline changes decisions on at least one fixture

### 8.3 Scene graph subsystem
Tests:
- graph construction is deterministic
- object properties computed correctly on known toy grids
- relation extraction behaves on fixtures

Integration checks:
- graph summaries appear in run artifacts

### 8.4 Operators subsystem
Tests:
- every operator has deterministic fixture tests
- composition of simple operators works
- serialization / deserialization is stable

Integration checks:
- candidate traces can execute end-to-end

### 8.5 Schema subsystem
Tests:
- schema object serializes
- retrieval API returns ranked outputs
- hand-built schema prototypes match expected task summaries

Integration checks:
- `no_schema_memory` ablation actually changes retrieved candidates

### 8.6 Trace subsystem
Tests:
- trace graph structure valid
- subsequence splice works on toy examples
- latent embedding retrieval returns stable results given fixed seed

Integration checks:
- trace reuse stats in metrics become non-zero on designed tasks

### 8.7 Controller subsystem
Tests:
- action space valid
- invalid action guarded
- revision policy returns legal state transitions

Integration checks:
- search log contains actual controller decisions

### 8.8 Consistency subsystem
Tests:
- exact train-pair consistency calculation correct
- compactness score monotonic on simple fixtures
- failure localisation codes stable

Integration checks:
- candidate ranking depends on consistency score, not only baseline name

### 8.9 Search subsystem
Tests:
- expansion produces valid child states
- duplicate state handling works
- stop conditions work

Integration checks:
- evaluator prediction path calls search
- search stats reflect real behavior

---

## 9. The first real milestone: baseline-plus

Before trying to build the full adaptive reasoner, build a **baseline-plus** system.

Definition:
- still simple
- still mostly deterministic
- but now prediction depends on parse-aware features + consistency scoring + simple schema priors

This is the bridge between scaffold and intelligence.

### Baseline-plus should do:
1. generate multiple parse hypotheses
2. generate a small number of candidate schema labels from hand-built rules
3. generate a small number of candidate baseline traces
4. score them by train consistency + compactness
5. choose the best candidate

No fancy learned controller yet.
No memory learning yet.
But the architecture path becomes real.

That should be the next serious target.

---

## 10. Param screening and HPO

Use Optuna only after the logic path is real.

### Tune only meaningful parameters
Good early candidates:
- `beam_width`
- `retrieval_top_k`
- `compactness_penalty`
- `uncertainty_threshold`
- `max_candidate_parses`
- `schema_score_temperature`
- `trace_score_temperature`

Bad early candidates:
- giant latent sizes for stub models
- parameters for modules not yet used in inference

### HPO workflow
```text
1. freeze code for a short tuning cycle
2. run Optuna on debug subset
3. inspect top trials
4. export best config
5. rerun best config on repeated benchmark
6. only then compare to baseline
```

Do not treat Optuna as a substitute for reasoning about the model.

---

## 11. Robustness rules

### Rule 1
No module may exist only as an interface for more than one milestone.

### Rule 2
Every ablation must change behavior, not just config files.

### Rule 3
Metrics must reflect real behavior, not placeholders.

### Rule 4
Predictions must always be reproducible from saved config + saved code + saved data split.

### Rule 5
Any new model path must degrade gracefully to baseline when unavailable.

### Rule 6
Never delete failing examples from the benchmark; isolate them and annotate them.

### Rule 7
Keep a small permanent stress set of known hard cases.

---

## 12. Data usage policy

Use the data in layers.

### Layer 1 — tiny debug subset
For rapid loops.

### Layer 2 — curated dev set
For repeated benchmarks.

### Layer 3 — synthetic stress tasks
For targeted capability tests.

### Layer 4 — larger validation split
For milestone evaluation.

### Layer 5 — public evaluation split
For final checks only.

Do not contaminate development by constantly peeking at the evaluation split.

---

## 13. Artifact policy

Every run should produce:
- config snapshot
- metrics JSON
- predictions JSONL or JSON
- search summary if search used
- error summary
- run log

Every benchmark should produce:
- aggregate CSV
- per-run references
- variant label
- seed

Every tuning cycle should produce:
- Optuna study DB
- per-trial config snapshot
- exported best config

This is already partly in place. Keep it strict.

---

## 14. Concrete next 10 tasks

### Task 1
Freeze metrics schema and remove placeholder values where possible.

### Task 2
Write an integration smoke test covering:

```text
prepare -> evaluate -> benchmark -> analysis
```

### Task 3
Upgrade evaluator so parse summaries become first-class logged artifacts.

### Task 4
Implement `CandidateExplanation` dataclass:
- parse id
- schema id
- trace id
- consistency score
- compactness score
- failure reason
- final prediction

### Task 5
Implement minimal consistency engine and route baseline candidates through it.

### Task 6
Create 5–10 synthetic tasks for:
- parse ambiguity
- schema ambiguity
- revision necessity
- trace reuse

### Task 7
Implement first hand-built schema library and schema retrieval.

### Task 8
Implement explicit trace graph object for current baselines.

### Task 9
Implement baseline-plus search over a tiny candidate set.

### Task 10
Run repeated benchmark comparing:
- current baseline
- baseline-plus

That is the shortest path from scaffold to real architecture.

---

## 15. Definition of done by milestone

### Done for baseline harness
- one-command reproducible run
- stable outputs
- passing tests

### Done for baseline-plus
- parse-aware candidate explanations
- consistency engine in charge
- schema priors affect ranking

### Done for first real FLEX-ARC solver
- search over `(parse, schema, trace)`
- revision loop active
- metrics reflect actual parse/schema/trace switches

### Done for adaptive version
- memory updates alter later retrieval
- trace reuse measurable
- revision solves tasks that single-pass search cannot

---

## 16. What not to do

Do not:
- build a huge learned model before the search path is real
- tune dead parameters
- keep placeholder metrics indefinitely
- claim controller behavior before controller decisions matter
- claim memory helps before retrieval changes predictions
- use ARC full runs to debug tensor shape errors

---

## 17. Short execution summary

The project is in a good place.

We do **not** need a grand rewrite.
We need disciplined incremental engineering.

The next real target is:

```text
baseline scaffold -> baseline-plus with parse-aware candidate explanations and consistency scoring -> explicit search -> revision -> memory updates
```

That is the build path.

And the rule for the whole project is:

> **every new idea must become a tested module, a wired integration path, and a measured benchmark delta**

