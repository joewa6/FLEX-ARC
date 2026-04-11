# Proposal Recall Diagnostics

This report measures whether the proposer emits at least one train-consistent executable candidate, not final ARC solve rate.

## Overall

- Tasks: 2
- Candidates: 28
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates per task: 14.00

Top-k exact recall:
- top-1: 0.0000
- top-5: 0.0000
- top-10: 0.0000
- top-20: 0.0000
- top-50: 0.0000

Status counts:
- no_exact_candidate: 2

Candidate family counts:
- recolor_like: 20
- crop_like: 8

## By Task Family

### delete_or_isolate_like
- Tasks: 1
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 20.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 1}
- Dominant failure tags: {'color_mismatch': 72, 'wrong_transform': 8}

### tile_like
- Tasks: 1
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 8.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 1}
- Dominant failure tags: {'shape_mismatch': 32}

## First Tasks With No Exact Candidate

- 09629e4f family=delete_or_isolate_like best=0.000 best_trace=first_pair_recolor_0_to_2 failures={'color_mismatch': 72, 'wrong_transform': 8}
- 10fcaaa3 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 32}
