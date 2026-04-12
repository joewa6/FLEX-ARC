# FELIX Architecture Overview

## Short version

FELIX is a layered ARC reasoning system.

### Online inference path
1. Load task pairs and test input
2. Build object / parse / scene / pair-delta representations
3. Propose task-level hypotheses and/or edit-script hints
4. Bind parameters lawfully across train pairs
5. Execute candidate traces / scripts
6. Falsify across all train pairs
7. Attempt bounded repairs
8. Rank by consistency + compactness/sharedness
9. Apply the best surviving explanation to the test input

### Training / improvement loops
- **PLAN2:** continual prior-building with memory writes and rollback
- **PLAN4:** library learning, fragment mining, recognizer, promotion gate
- **PLAN6:** teacher harvest, distillation, teacher prior, novelty analysis
- **PLAN7:** edit-script learning for correspondences, invariants, and ordered edits

## What it is trying to be
A hybrid between:
- symbolic search / execution
- neural priors / ranking
- memory and library growth
- stepwise transformation learning

## Current bottlenecks
- exact hypothesis generation on held-out tasks
- lawful binding quality
- teacher novelty
- turning script learning into measurable gains in live solving
