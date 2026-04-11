# Proposal Recall Diagnostics

This report measures whether the proposer emits at least one train-consistent executable candidate, not final ARC solve rate.

## Overall

- Tasks: 40
- Candidates: 3124
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0308
- Mean candidates per task: 78.10

Top-k exact recall:
- top-1: 0.0000
- top-5: 0.0000
- top-10: 0.0000
- top-20: 0.0000
- top-50: 0.0000

Status counts:
- no_exact_candidate: 37
- partial_only: 3

Candidate family counts:
- reflect_rotate_like: 477
- recolor_like: 614
- crop_like: 778
- translate_like: 1087
- delete_or_isolate_like: 168

## By Task Family

### crop_like
- Tasks: 7
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.1762
- Mean candidates: 70.29
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'partial_only': 3, 'no_exact_candidate': 4}
- Dominant failure tags: {'shape_mismatch': 1244, 'color_mismatch': 524, 'wrong_transform': 16}

### delete_or_isolate_like
- Tasks: 4
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 106.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 4}
- Dominant failure tags: {'color_mismatch': 848, 'wrong_transform': 212, 'shape_mismatch': 16}

### recolor_like
- Tasks: 11
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 61.09
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 11}
- Dominant failure tags: {'color_mismatch': 1804, 'shape_mismatch': 508}

### tile_like
- Tasks: 6
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 16.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 6}
- Dominant failure tags: {'shape_mismatch': 336}

### translate_like
- Tasks: 12
- Exact candidate rate: 0.0000
- Mean best train consistency: 0.0000
- Mean candidates: 120.00
- Top-k exact recall: 1=0.0000, 5=0.0000, 10=0.0000, 20=0.0000, 50=0.0000
- Status counts: {'no_exact_candidate': 12}
- Dominant failure tags: {'wrong_transform': 2794, 'color_mismatch': 1031, 'shape_mismatch': 495}

## First Tasks With No Exact Candidate

- 045e512c family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 288, 'color_mismatch': 36, 'shape_mismatch': 36}
- 05269061 family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 318, 'wrong_transform': 42}
- 150deff5 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 96, 'shape_mismatch': 48}
- 1c786137 family=crop_like best=0.333 best_trace=candidate_crop_bbox_4_5_10_13 failures={'shape_mismatch': 252, 'color_mismatch': 28, 'wrong_transform': 16}
- 1caeab9d family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 105, 'color_mismatch': 204, 'shape_mismatch': 51}
- 1f876c06 family=translate_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'wrong_transform': 197, 'color_mismatch': 145, 'shape_mismatch': 18}
- 272f95fa family=recolor_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'color_mismatch': 124, 'shape_mismatch': 20}
- 2bee17df family=recolor_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'color_mismatch': 108, 'shape_mismatch': 24}
- 2dd70a9a family=translate_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'wrong_transform': 239, 'color_mismatch': 85, 'shape_mismatch': 36}
- 321b1fc6 family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 198, 'wrong_transform': 42}
- 32597951 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 200, 'shape_mismatch': 28}
- 444801d8 family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 272, 'color_mismatch': 52, 'shape_mismatch': 36}
- 4c4377d9 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 64}
- 54d82841 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 88, 'shape_mismatch': 32}
- 5614dbcf family=crop_like best=0.000 best_trace=candidate_crop_component_7_8 failures={'color_mismatch': 76, 'shape_mismatch': 84}
- 67a423a3 family=recolor_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'color_mismatch': 208, 'shape_mismatch': 44}
- 6855a6e4 family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 288, 'color_mismatch': 36, 'shape_mismatch': 36}
- 6e19193c family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 208, 'color_mismatch': 16, 'shape_mismatch': 16}
- 746b3537 family=crop_like best=0.400 best_trace=candidate_crop_bbox_0_0_3_1 failures={'shape_mismatch': 100}
- 794b24be family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 416, 'shape_mismatch': 64}
- 7e0986d6 family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 104, 'wrong_transform': 32, 'shape_mismatch': 16}
- 8be77c9e family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 48}
- 8d5021e8 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 24}
- 928ad970 family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 274, 'color_mismatch': 24, 'shape_mismatch': 62}
- 97999447 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 116, 'shape_mismatch': 64}
- 9aec4887 family=crop_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 112, 'color_mismatch': 92}
- a3df8b1e family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 172, 'color_mismatch': 132, 'shape_mismatch': 56}
- a68b268e family=crop_like best=0.000 best_trace=candidate_crop_bbox_0_0_4_4 failures={'color_mismatch': 264, 'shape_mismatch': 312}
- b527c5c6 family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 375, 'color_mismatch': 48, 'shape_mismatch': 57}
- b91ae062 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 80}
- be94b721 family=crop_like best=0.500 best_trace=candidate_crop_bbox_1_1_5_4 failures={'shape_mismatch': 296, 'color_mismatch': 44}
- c3e719e8 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 60}
- c59eb873 family=tile_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 60}
- ce9e57f2 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 132, 'shape_mismatch': 84}
- db3e9e38 family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 60, 'shape_mismatch': 36}
- dbc1a6ce family=recolor_like best=0.000 best_trace=candidate_reflect_horizontal failures={'color_mismatch': 256, 'shape_mismatch': 64}
- ddf7fa4f family=delete_or_isolate_like best=0.000 best_trace=candidate_delete_color_0 failures={'color_mismatch': 228, 'wrong_transform': 96}
- eb5a1d5d family=crop_like best=0.000 best_trace=candidate_crop_nonzero_bg_0 failures={'shape_mismatch': 88, 'color_mismatch': 20}
- f15e1fac family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 100, 'color_mismatch': 220, 'shape_mismatch': 40}
- f1cefba8 family=translate_like best=0.000 best_trace=candidate_reflect_horizontal failures={'wrong_transform': 276, 'color_mismatch': 33, 'shape_mismatch': 51}
