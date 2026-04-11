# PLAN7-JEPA-SIDEQUEST — Latent Compatibility for Edit Scripts

## Purpose

This is a **side quest**, not the main branch.

The main branch remains:
- better hypothesis generation
- better lawful binding
- better stepwise decomposition
- stronger script-conditioned reasoning on real ARC tasks

This side quest asks a narrower question:

> Can a JEPA-like latent compatibility model help rank candidate edit scripts, choose whether a second step is needed, and improve repair targeting?

This is **not** a proposal to replace:
- explicit edit scripts
- deterministic execution
- cross-example falsification
- the current PLAN5/PLAN6/PLAN7 shell

It is a proposal to add a small learned compatibility module on top of the new PLAN7 substrate.

---

## Why this is worth trying

The current project now has a better substrate than before:

- pairwise decomposition
- correspondences
- invariants
- ordered edit scripts
- script-conditioned hints in the shell

That means we finally have something structured enough to embed.

A raw JEPA over input and output grids would be too vague and likely collapse into:
- soft answer prediction
- superficial visual similarity
- non-interpretable scores

But a JEPA-like model over:
- pairwise transformation structure
- candidate edit scripts
- script-step compatibility

could be useful.

The idea is:

- encode the **true transformation pattern** seen in `X -> X'`
- encode a **candidate script** or partial script
- learn a latent compatibility score
- use that score as a prior for:
  - candidate ordering
  - second-step gating
  - repair prioritisation
  - script retrieval

This is the only version that is worth trying now.

---

## Core Thesis

The useful JEPA-style question is **not**:

> Does the predicted output embedding match the target output embedding?

That is too close to soft answer prediction.

The useful question is:

> Does this candidate script induce the same latent transformation pattern as the training examples?

So the object of learning is not:
- final grid similarity

but:
- **transformation compatibility**

That is much more aligned with the current project.

---

## What this module should do

It should answer questions like:

- does this candidate script look compatible with the pairwise delta pattern?
- does this task likely require one step or two?
- is `crop -> recolor` more plausible than `crop` alone?
- is this repair direction moving toward the same latent transformation manifold?
- are two tasks using the same underlying edit logic even if the concrete objects differ?

This is what a latent compatibility scorer could be good at.

---

## What this module should not do

It should **not**:
- predict final outputs directly
- replace explicit scripts
- replace hypothesis falsification
- replace lawful binding
- replace deterministic execution
- become the main solver
- become a giant pretraining project

It is only a **prior/scorer sidecar**.

---

## Relationship to the main architecture

The current architecture should stay:

```text
task
-> pair deltas
-> candidate scripts / hypotheses
-> binding
-> execution
-> falsification across train pairs
-> repair
-> ranking
-> prediction
```

The JEPA-like sidecar should sit here:

```text
task
-> pair deltas
-> candidate scripts / hypotheses
-> JEPA-like compatibility scorer
-> reorder / gate / repair-prioritise
-> binding
-> execution
-> falsification
```

So it is a **pre-falsification scorer**, not a replacement for falsification.

---

## Representation to embed

We should not start from raw grids.

We should start from the structured objects already being built.

There are three useful representational objects:

### 1. Pairwise delta representation
A structured representation of `X -> X'`, including:
- object correspondences
- invariant features
- changed-object mask
- output shape change
- primitive edit hints
- local structure changes
- relation changes

### 2. Candidate script representation
A structured representation of the candidate edit script:
- first edit
- second edit if present
- script length
- selector / binding structure
- affected object type
- output shape behaviour
- whether it preserves colour, shape, position, etc.

### 3. Partial script / repair representation
A structured representation of:
- current script
- proposed repair
- delta between them

This would let the model score whether a repair is likely to help.

---

## Core idea in one sentence

Treat a candidate script as a latent action trajectory and train a scorer to detect whether it lands on the same transformation manifold as the true pairwise task deltas.

---

## Side Quest Goals

### Goal 1
Improve **script ranking** before execution.

### Goal 2
Improve **single-step vs two-step gating**.

### Goal 3
Improve **repair targeting**.

### Goal 4
Enable **script retrieval**:
- similar transformation patterns across tasks
- useful priors over edit scripts

---

## Expected gains

If this works, the most realistic gains are:

- fewer useless second-step proposals
- fewer junk script-conditioned hypotheses
- better order preference (`crop -> recolor` vs `recolor -> crop`)
- better repair selection
- better weak-family ordering before full falsification

If it does **not** improve one of those, it is not worth keeping.

---

## Implementation Scope

This should be a **small, well-bounded prototype**.

### Add these modules

```text
src/flex_arc/edit_script/
  jepa_dataset.py
  jepa_features.py
  jepa_model.py
  jepa_training.py
  jepa_inference.py
  jepa_metrics.py
  jepa_visualize.py
```

Optional helper modules:
```text
src/flex_arc/edit_script/
  jepa_retrieval.py
  jepa_tsne.py
  jepa_probe.py
```

### Add configs

```text
configs/script/jepa_train.yaml
configs/script/jepa_eval.yaml
configs/script/jepa_ablation_no_delta.yaml
configs/script/jepa_ablation_no_script.yaml
configs/script/jepa_ablation_no_pair_context.yaml
```

### Add CLI commands

```bash
flex-arc script train-jepa --config configs/script/jepa_train.yaml
flex-arc script eval-jepa --config configs/script/jepa_eval.yaml
flex-arc script plot-jepa --run-dir outputs/script_models/<run_id>
```

---

## Learning Setup

## Inputs

### Anchor
A pairwise delta representation from a real `X -> X'` example.

### Positive
A candidate script or gold/pseudo-gold script that actually explains the transformation well.

### Negative
A candidate script that is:
- wrong-family
- wrong-order
- wrong-binding
- over-composed
- under-composed
- junk but superficially similar

This is where the current PLAN7 script dataset is useful.

---

## Training target

Do **not** train against final output grids.

Train a compatibility objective like:

- high score for `(pair_delta, compatible_script)`
- low score for `(pair_delta, incompatible_script)`

Possible objectives:
- InfoNCE / contrastive loss
- binary compatibility loss
- margin ranking loss

Start simple.

### Recommended first objective
Binary compatibility + ranking loss.

Why:
- easier to debug
- easier to calibrate
- compatible with current metrics

---

## Minimal Model Design

Start with something small.

### Encoder A — pair delta encoder
Input:
- pairwise delta features
- object/invariant summaries
- changed-mask summaries

Output:
- latent vector `z_delta`

### Encoder B — script encoder
Input:
- script structure
- first edit / second edit
- selector/binding features
- output shape behaviour
- script length

Output:
- latent vector `z_script`

### Compatibility scorer
Compute:
- cosine similarity
- or MLP over `[z_delta, z_script, |z_delta-z_script|]`

Output:
- `compatibility_score`
- optional `needs_second_step_score`
- optional `repair_likelihood_score`

---

## Data Sources

### Source 1 — Synthetic script tasks
Use current synthetic script curriculum.
This is the cleanest place to start.

### Source 2 — Pseudo-labelled real ARC pair rows
From PLAN7:
- inferred scripts
- near misses
- order-sensitive cases
- shell-generated script hints

### Source 3 — Repair traces
Use:
- before repair
- after repair
- whether repair helped

This is ideal for a repair-worthiness auxiliary target.

---

## Specific Training Heads

The sidecar can have multiple outputs.

### Head 1 — compatibility
Does this script match the pairwise transformation?

### Head 2 — has_second_step
Should a second step exist?

### Head 3 — preferred_order
If two-step, which order is better?

### Head 4 — repair_helpfulness
Would a repair move this script toward the true transformation?

This fits the current bottlenecks very well.

---

## Concrete Implementation Phases

## Phase S1 — Dataset construction
Build a dataset of:
- `(pair_delta, script)` pairs
- labels:
  - compatible / incompatible
  - has_second_step
  - preferred_order
  - repair_helpful

Output:
```text
outputs/script_datasets/<run_id>/
  jepa_pairs.jsonl
  jepa_summary.json
```

### Acceptance
- balanced positives/negatives
- includes single-step and two-step scripts
- includes hard negatives:
  - crop vs crop->recolor
  - recolor->crop vs crop->recolor
  - right family, wrong order
  - right first step, wrong second step

---

## Phase S2 — Small model
Train a compact compatibility model.

Output:
```text
outputs/script_models/<run_id>/
  jepa_model.pt
  metrics.json
  embeddings.npz
```

### Acceptance
- compatibility accuracy above trivial baseline
- has_second_step better than family-only baseline
- preferred_order better than random
- repair_helpfulness nontrivial

---

## Phase S3 — Ranking integration
Use the scorer inside the shell to:
- reorder script candidates
- downweight implausible two-step scripts
- prioritise plausible repairs

### Acceptance
- reduced junk script-conditioned candidates
- improved script ordering
- better one-step vs two-step gating

---

## Phase S4 — Visualisation
This part matters.

Plot:
- latent spaces
- script family clusters
- order-confusion pairs
- exact vs near vs junk
- repair-success vs repair-failure

This is the easiest way to see whether the latent is meaningful.

---

## Metrics

## Core metrics
- compatibility accuracy
- AUROC for compatible vs incompatible
- has_second_step accuracy
- preferred_order accuracy
- repair_helpfulness accuracy

## Downstream shell metrics
- script exact match
- weak-family ordering improvement
- reduced false two-step promotion
- repair targeting precision
- exact hypothesis recall change
- average search steps change

---

## Plots to generate

These are essential.

### Plot 1 — Compatibility score histogram
Compare:
- exact scripts
- near scripts
- wrong-order scripts
- junk scripts

Goal:
see whether the latent separates them.

### Plot 2 — t-SNE/UMAP of latent space
Color by:
- script family
- exact / near / junk
- one-step / two-step
- preferred order

Goal:
see whether the latent captures real transformation structure.

### Plot 3 — One-step vs two-step confusion matrix
Especially:
- crop
- crop->recolor
- recolor->crop
- tile
- tile->recolor

Goal:
see whether the sidecar helps composition gating.

### Plot 4 — Repair helpfulness calibration
Predicted helpfulness vs actual repair success.

Goal:
see whether the model should route repair.

### Plot 5 — Shell-level ablation bars
Compare:
- no JEPA sidecar
- JEPA ranking only
- JEPA ranking + second-step gating
- JEPA ranking + repair guidance

Metrics:
- script exact match
- exact hypothesis recall
- average search steps
- junk rate

---

## How to interpret success

This side quest is a success if it does **one** of these:

1. reduces false promotion of two-step scripts
2. improves preferred-order selection
3. improves repair targeting
4. improves weak-family candidate ordering
5. reduces search waste at fixed recall

It does **not** need to improve solve rate immediately.

---

## How to interpret failure

Kill it if:
- embeddings do not separate exact/near/junk at all
- compatibility scores are flat
- has_second_step remains useless
- shell ordering does not change
- it adds complexity without reducing search waste

---

## Main risks

### Risk 1 — It becomes soft answer prediction
Avoid by never training on raw output embedding match.

### Risk 2 — It duplicates the existing script classifier
Avoid by training specifically on **compatibility between pair delta and script**, not just script label prediction.

### Risk 3 — Latent space looks nice but does nothing
Avoid by requiring shell-level ablations.

### Risk 4 — Synthetic-only success does not transfer
Avoid by mixing in pseudo-labelled real ARC pairs early.

---

## Relationship to main line

This is a side quest because it should stay small.

Main line:
- better hypothesis generation
- better binding
- better script decomposition

Side quest:
- learn a latent compatibility prior over scripts

If it helps, fold it in.
If it does not, kill it.

---

## Tight Codex Instruction

Implement a JEPA-like latent compatibility sidecar for PLAN7:

1. build `(pair_delta, script)` compatibility dataset
2. train a small dual-encoder or compact scorer
3. predict compatibility, second-step necessity, preferred order, and repair helpfulness
4. integrate scores into script candidate ranking and gating
5. produce visualisations of the latent space and compatibility separation
6. evaluate downstream effect on script ordering, two-step gating, repair targeting, and weak-family performance
7. do not replace deterministic execution or falsification
8. do not train against final output grids

The immediate success target is:

**show that the sidecar improves one-step vs two-step discrimination or repair targeting on held-out script tasks, and ideally improves weak-family shell ordering without adding large search cost.**
