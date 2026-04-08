# Proposal Recall Diagnostics

This report measures whether the proposer emits at least one train-consistent executable candidate, not final ARC solve rate.

## Overall

- Tasks: 10
- Candidates: 724
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0333
- Mean candidates per task: 72.40

Top-k exact recall:
- top-1: 0.0000
- top-5: 0.0000
- top-10: 0.0000
- top-20: 0.0000
- top-50: 0.0000

Status counts:
- no_exact_candidate: 9
- partial_only: 1

Candidate family counts:
- reflect_rotate_like: 115
- recolor_like: 210
- crop_like: 136
- translate_like: 220
- delete_or_isolate_like: 43

## By Task Family

### crop_like
- Tasks: 1
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.3333
- Mean candidates: 80.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'partial_only': 1}
- Dominant failure tags: {'shape_mismatch': 199, 'color_mismatch': 25, 'wrong_transform': 13}

### delete_or_isolate_like
- Tasks: 2
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 80.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 2}
- Dominant failure tags: {'color_mismatch': 342, 'wrong_transform': 58}

### recolor_like
- Tasks: 3
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 54.67
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 3}
- Dominant failure tags: {'color_mismatch': 328, 'shape_mismatch': 92}

### translate_like
- Tasks: 4
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 80.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 4}
- Dominant failure tags: {'wrong_transform': 561, 'color_mismatch': 305, 'shape_mismatch': 94}

## First Tasks With No Exact Candidate

- 045e512c family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 192, 'color_mismatch': 24, 'shape_mismatch': 24}
- 05269061 family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 210, 'wrong_transform': 30}
- 150deff5 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 96, 'shape_mismatch': 48}
- 1c786137 family=crop_like best=0.333 best_trace=candidate_crop_bbox_4_5_10_13 failures={'shape_mismatch': 199, 'color_mismatch': 25, 'wrong_transform': 13}
- 1caeab9d family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 72, 'color_mismatch': 134, 'shape_mismatch': 34}
- 1f876c06 family=translate_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'wrong_transform': 138, 'color_mismatch': 90, 'shape_mismatch': 12}
- 272f95fa family=recolor_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'color_mismatch': 124, 'shape_mismatch': 20}
- 2bee17df family=recolor_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'color_mismatch': 108, 'shape_mismatch': 24}
- 2dd70a9a family=translate_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'wrong_transform': 159, 'color_mismatch': 57, 'shape_mismatch': 24}
- 321b1fc6 family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 132, 'wrong_transform': 28}
