# PLAN6_TEACHER_NEXT — Novelty-Driven Teacher Integration for Exact-Recall Gains

## Purpose

PLAN6_TEACHER proved that the runtime teacher path is mechanically working:

- teacher candidates are being generated
- teacher candidates are winning many tasks by provenance
- candidate count increases
- falsification budget is being used

But the result was still flat on the clean 40-task validation comparison:

- solve rate unchanged
- exact hypothesis recall unchanged
- weak-family recall unchanged
- best mean pair consistency effectively unchanged

So the diagnosis is now sharper:

**the current teacher path increases search volume more than semantic novelty.**

The next step is therefore **not** more teacher search.
It is:

**novelty pressure + canonical dedup + truly external candidate sources**

The goal is to make the teacher contribute hypotheses that the shell would not have generated on its own.

## One-Sentence Goal

Turn the teacher from a redundant candidate multiplier into a genuine source of new task-level functions `f` that improve exact hypothesis recall in at least one weak family on frozen validation.

## Core Diagnosis

The current teacher stack is too close to the shell’s existing proposal space.

That means:
- more candidates are being generated
- different source labels are appearing
- but not enough **new executable hypothesis structure** is entering the pool

So PLAN6_TEACHER_NEXT must enforce three things:

1. remove semantic duplicates
2. measure novelty relative to shell proposals
3. add at least one truly external proposer source

## Main Deliverables

Build a novelty-aware teacher pipeline that:

1. canonicalizes and deduplicates teacher candidates across lifted perspectives
2. filters teacher candidates against shell-generated hypotheses for semantic novelty
3. adds one real external proposal source
4. prioritizes teacher hypotheses that are genuinely novel and structurally promising
5. evaluates whether novelty translates into exact recall gains

## New Required Modules

Add or extend modules along these lines:

```text
src/flex_arc/teacher/
  novelty.py
  canonicalize.py
  dedup.py
  source_registry.py
  external_adapter.py
  quota.py
  teacher_metrics.py
```

Possible support modules:

```text
src/flex_arc/hypothesis/
  signature.py
  graph_hash.py
  delta_signature.py
```

## Core Principle

A teacher should be a **proposal source of new hypotheses**, not a relabelled mirror of the shell.

So every teacher candidate must pass through:

1. canonicalization
2. deduplication
3. novelty scoring against shell proposals
4. budget/quota selection
5. falsification

If it fails novelty pressure, it should not consume full search budget.

## Phase T-N1 — Canonicalization Across Perspectives

### Problem
Teacher candidates from rotated/reflected/color-permuted views may map back to equivalent hypotheses.

This creates fake diversity.

### Solution
Define a canonical representation for each candidate hypothesis that normalizes away irrelevant perspective differences where possible.

Canonical form should include:
- template family
- operator graph signature
- operator multiset
- composition depth
- binding rule type
- shape-change behavior
- motif/tile/crop/delete flags
- correspondence usage
- normalized source perspective marker
- canonical parameter structure where possible

### Output
Each hypothesis gets:
- `canonical_signature`
- `canonical_family`
- `canonical_binding_signature`

### Acceptance
On teacher evaluation runs:
- duplicate rate can be quantified
- candidate count after dedup falls materially
- semantic diversity score improves

## Phase T-N2 — Semantic Deduplication

### Problem
Exact string or provenance differences are not enough.
Different teacher paths may produce effectively the same candidate.

### Solution
Deduplicate on a hierarchy:

1. exact canonical signature match
2. same operator graph + same binding type + same output-shape behavior
3. same predicted delta signature
4. same template family + same parameterized action + same target subset signature

Keep:
- the highest-confidence representative
- or the shortest / most compact one

Record:
- how many were collapsed
- which sources collapsed into which representative

### Metrics
- raw teacher candidate count
- deduped teacher candidate count
- collapse ratio by source
- collapse ratio by family
- collapse ratio by perspective

### Acceptance
- large reduction in redundant teacher candidates
- no drop in exact hypothesis recall on diagnostic tasks

## Phase T-N3 — Novelty Filter Against Shell Proposals

### Problem
Teacher hypotheses are often too close to shell-generated hypotheses.

### Solution
For each task:
1. generate shell proposal set
2. generate teacher proposal set
3. compute novelty of each teacher candidate relative to shell set

Novelty should be computed on:
- canonical operator graph signature
- binding signature
- template family
- predicted delta signature
- composition depth
- object-subset selection pattern

Novelty score should combine:
- graph novelty
- binding novelty
- delta novelty
- family novelty penalty/bonus
- perspective novelty penalty if equivalent to shell candidate

### Output
Each teacher candidate gets:
- `novelty_score`
- `nearest_shell_signature`
- `novelty_reason`

### Filter Modes
- hard reject below threshold
- soft downweight below threshold
- reserve a small budget for low-novelty but high-confidence teacher candidates

### Acceptance
- non-shell-novel teacher candidates are explicitly counted
- teacher budget shifts toward genuinely new candidates
- same candidate budget yields higher semantic diversity

## Phase T-N4 — Source Quotas and Budgeting

### Problem
A noisy teacher source can flood the pool.

### Solution
Add per-source and per-family quotas.

Example budgeting:
- shell proposals: fixed base quota
- teacher_perspective: capped quota
- teacher_program: capped quota
- teacher_external: reserved quota
- novelty reserve: always keep some highest-novelty candidates

Also add per-family caps so easy families do not dominate.

### Acceptance
- candidate pool stays bounded
- weak-family candidates get protected budget
- exact recall is not diluted by source flooding

## Phase T-N5 — Real External Proposer Integration

### Problem
Current teacher adapters are still too close to the internal symbolic proposer.

### Solution
Integrate at least one truly external source.

Priority options:

### Option A — Program/code synthesis proposer
Generate typed operator chains or executable DSL/code candidates from task examples.

Use it for:
- multi-step compositions
- unusual binding chains
- nontrivial weak-family proposals

### Option B — Public high-performing ARC proposer
Wrap an open external ARC generator as a candidate source and map outputs back into your internal hypothesis schema.

### Option C — Learned sequence generator
A small learned model that proposes operator graphs conditioned on pair deltas and family hints.

For first implementation, Option A or B is preferred.

### Required output contract
External candidates must be parsed into:

```text
TeacherHypothesis:
  source
  template_family
  operator_graph
  binding_rule_type
  binding_params
  composition_depth
  expected_output_shape_behavior
  source_perspective
  external_confidence
```

If external output cannot be mapped into this schema, reject or sandbox it.

### Acceptance
- external teacher contributes non-shell-novel hypotheses
- weak-family candidate diversity increases
- at least some exact or near-exact hypotheses come from external source

## Phase T-N6 — Novelty-Aware Ranking Before Falsification

### Problem
Even after novelty filtering, budget can still be wasted.

### Solution
Add a pre-falsification ranking score:

```text
teacher_pre_score =
  w1 * novelty_score
+ w2 * source_confidence
+ w3 * prior_survival_score
+ w4 * weak_family_bonus
- w5 * redundancy_penalty
```

This score only decides which candidates get falsified first.
Final truth still comes from deterministic falsification.

### Acceptance
- fewer junk hypotheses enter full falsification
- falsification steps per exact/near-exact candidate improve
- search budget shifts toward more promising teacher hypotheses

## Phase T-N7 — Teacher Outcome Harvesting

### Purpose
Novel teacher candidates that survive or nearly survive are the real value.

Store for each teacher candidate:
- novelty score
- exact/near/junk outcome
- failure mode
- repair delta
- sharedness
- compactness
- whether shell had a close equivalent
- whether external source outperformed shell equivalent

This becomes the next high-value dataset for prior learning.

### Acceptance
- teacher-harvest dataset contains meaningful non-shell-novel survivors
- can identify which source actually adds value

## Evaluation Metrics

### Primary metrics
- exact hypothesis recall
- top-1 exact hypothesis recall
- top-k exact hypothesis recall
- weak-family exact recall
- mean best train consistency
- falsification efficiency

### Teacher-specific metrics
- raw teacher candidates/task
- deduped teacher candidates/task
- non-shell-novel teacher candidates/task
- exact hits from teacher-only novelty set
- near-consistent hits from teacher-only novelty set
- novelty distribution by source
- collapse ratio by source
- external-source contribution rate

### Efficiency metrics
- falsification steps/task
- hypotheses evaluated/task
- exact hits per 100 falsified candidates
- near-consistent hits per 100 falsified candidates

### Family metrics
Track separately for:
- recolor
- crop
- translate
- tile
- delete/isolate
- constant fill
- reflect/rotate

Because the whole point is to improve weak families, not just inflate global counts.

## Acceptance Criteria

A successful PLAN6_TEACHER_NEXT slice should achieve at least one of:

1. increased non-shell-novel candidate count with stable total budget
2. reduced redundant teacher candidate rate
3. improved exact hypothesis recall for at least one weak family
4. improved mean best train consistency at fixed budget
5. more efficient falsification (same recall with fewer steps)

A strong result would be:
- nontrivial weak-family recall gain
- teacher exact/near-exact hits that are absent from shell proposals
- clear evidence that an external source adds real novelty

## Experimental Protocol

### Phase 1 — Canonicalize and dedup
Run teacher eval on the same 40-task validation slice.
Compare:
- before dedup
- after dedup

### Phase 2 — Novelty filter against shell
Compare:
- shell only
- shell + teacher no novelty filter
- shell + teacher novelty filter

### Phase 3 — Source quotas
Add per-source and per-family quotas.
Check whether weak-family diversity improves.

### Phase 4 — External source on/off
Run:
- shell only
- shell + symbolic teacher
- shell + external teacher
- shell + symbolic + external teacher

### Phase 5 — Frozen validation gate
Keep only configurations that improve weak-family recall or efficiency.

## Required Ablations

1. no canonicalization
2. no dedup
3. no novelty filter
4. novelty score but no hard threshold
5. hard threshold but no quota
6. quotas only
7. external teacher off
8. external teacher on
9. external teacher on + novelty filter
10. external teacher on + novelty filter + quotas

## Logging Requirements

For each run, save:

```text
outputs/runs/<run_id>/
  teacher_candidates_raw.jsonl
  teacher_candidates_deduped.jsonl
  teacher_candidates_ranked.jsonl
  novelty_summary.json
  source_mix.json
  family_mix.json
  falsification_summary.json
  metrics.json
```

Need easy report generation for:
- duplicate collapse
- novelty distribution
- source contribution
- weak-family changes
- exact/near hits by source

## Suggested CLI Additions

```bash
flex-arc teacher canonicalize --config configs/teacher/next.yaml
flex-arc teacher dedup --config configs/teacher/next.yaml
flex-arc teacher eval-novelty --config configs/teacher/next.yaml
flex-arc teacher compare-sources --config configs/teacher/next.yaml
flex-arc analysis teacher-novelty-report --run-dir outputs/runs/<run_id>
```

Optional:
```bash
flex-arc teacher external-propose --config configs/teacher/external.yaml
```

## Suggested Config Layout

```text
configs/
  teacher/
    next.yaml
    novelty.yaml
    quotas.yaml
    external.yaml
  model/
    plan6_teacher_next.yaml
```

Config toggles should include:
- use_teacher
- use_external_teacher
- canonicalize_teacher_candidates
- dedup_teacher_candidates
- teacher_novelty_threshold
- teacher_source_quotas
- teacher_family_quotas
- teacher_budget
- teacher_external_budget
- novelty_weight
- redundancy_penalty

## Key Risks

### 1. Over-deduplication
True novelty may be accidentally collapsed.

Mitigation:
- tiered dedup
- audit logs
- keep a reserve of borderline cases

### 2. Novelty without usefulness
Candidates may be different but still junk.

Mitigation:
- novelty is necessary, not sufficient
- keep prior/confidence and compactness in pre-score

### 3. External source incompatibility
External candidates may not map cleanly to internal schema.

Mitigation:
- strict schema contract
- reject unsupported outputs
- keep provenance logs

### 4. Budget blow-up
Teacher novelty may still flood search.

Mitigation:
- quotas
- ranking
- hard novelty threshold
- fixed falsification budget

## Final Principle

Teacher integration only helps if the teacher contributes **new semantic hypotheses**, not just more candidates.

So the teacher path must be judged by:
- novelty
- weak-family contribution
- exact/near-exact hypothesis contribution
- falsification efficiency

Not by raw candidate count.

## Tight Codex Instruction

Implement PLAN6_TEACHER_NEXT as a novelty-driven teacher integration layer:

1. canonicalize teacher hypotheses
2. deduplicate them across perspectives and sources
3. score teacher novelty against shell proposals
4. add quotas and budget control
5. integrate at least one truly external proposal source
6. rank teacher candidates by novelty-aware pre-score
7. evaluate on frozen validation with weak-family and efficiency metrics
8. keep final execution and falsification explicit and deterministic

The immediate success target is:

**teacher candidates should become fewer but more semantically diverse, and should improve exact or near-exact recall for at least one weak family at fixed or lower falsification budget.**
