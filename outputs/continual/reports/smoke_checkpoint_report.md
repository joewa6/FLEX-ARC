# FLEX-ARC Continual Checkpoint Report

## Summary
| episodes | accepted_writes | solved_writes | dead_copy_rate | fallback_rate | checkpoints |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0 | 0.0000 | 1.0000 | 1 |

## Episode Outcomes
| task_id | accepted | reason | score | consistency | schema | trace | failure |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 007bbfb7 | False | below_min_consistency | -0.250 | 0.000 | pattern_fill | pattern_fill_fallback_copy | output_shape_mismatch |

## Schema Leaderboard
| schema | attempted | solved | near_miss | avg_consistency | dead_copy_rate | fallback_rate |
| --- | --- | --- | --- | --- | --- | --- |

## Trace Fragment Leaderboard
| fragment | signature | usage | success | avg_delta | linked_schemas |
| --- | --- | --- | --- | --- | --- |

## Frozen Validation Checkpoints
| episode | checkpoint_dir | accepted_batch_size | rollback | reason | solve_rate | dead_copy_rate |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | outputs/continual/runs_smoke/20260408T084618Z_prior_build_c89a8482/checkpoints/20260408T084618Z_checkpoint_0001_85ec3b80 | 0 | False | first_checkpoint | 0.0 | 0.0 |

