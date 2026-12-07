# BlueBot Walk V10: held-out comparison (SIMULATION ONLY; physical trials are reviewed separately)

Fresh V10_FINAL seeds: 2 x 2 mass placements per grip; 16 episodes per policy; every attempted episode counted. Pi profile: 10 s from rest, 0 -> 0.025 m/s at 0.010 m/s^2 (219 mm commanded), no push. Common scorecard (score10), independent of the training rewards.

## Chosen checkpoints (dev seeds, low + normal grip)

- V10-A: checkpoint_0k (= V9-D) (dev score10 0.701)
- V10-B: checkpoint_0k (= V9-D) (dev score10 0.701)
- V10-C: checkpoint_0k (= V9-D) (dev score10 0.701)
- V10-D: checkpoint_0k (= V9-D) (dev score10 0.701)
- V10-E: checkpoint_0k (= V9-D) (dev score10 0.701)

## low+normal

| metric | V9D | V8C | V10-A | V10-B | V10-C | V10-D | V10-E |
|---|---|---|---|---|---|---|---|
| score10 | 0.841 | 0.745 | 0.841 | 0.841 | 0.841 | 0.841 | 0.841 |
| travel_m | 510 mm | 531 mm | 510 mm | 510 mm | 510 mm | 510 mm | 510 mm |
| cmd_m | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm |
| xt_peak_m | 37 mm | 46 mm | 37 mm | 37 mm | 37 mm | 37 mm | 37 mm |
| xt_final_abs_m | 13 mm | 25 mm | 13 mm | 13 mm | 13 mm | 13 mm | 13 mm |
| head_max_deg | 4.9 deg | 5.0 deg | 4.9 deg | 4.9 deg | 4.9 deg | 4.9 deg | 4.9 deg |
| head_end_deg | 3.3 deg | 3.0 deg | 3.3 deg | 3.3 deg | 3.3 deg | 3.3 deg | 3.3 deg |
| slip_rate | 13.5 mm/s | 15.8 mm/s | 13.5 mm/s | 13.5 mm/s | 13.5 mm/s | 13.5 mm/s | 13.5 mm/s |
| drag_share | 0.087 | 0.089 | 0.087 | 0.087 | 0.087 | 0.087 | 0.087 |
| gap_med_mm_L | 18.5 mm | 22.7 mm | 18.5 mm | 18.5 mm | 18.5 mm | 18.5 mm | 18.5 mm |
| gap_med_mm_R | 8.6 mm | 6.6 mm | 8.6 mm | 8.6 mm | 8.6 mm | 8.6 mm | 8.6 mm |
| hip_med_mm_L | 32.7 mm | 41.1 mm | 32.7 mm | 32.7 mm | 32.7 mm | 32.7 mm | 32.7 mm |
| hip_med_mm_R | 34.1 mm | 40.9 mm | 34.1 mm | 34.1 mm | 34.1 mm | 34.1 mm | 34.1 mm |
| width_med_mm_L | 97.2 mm | 117.1 mm | 97.2 mm | 97.2 mm | 97.2 mm | 97.2 mm | 97.2 mm |
| width_med_mm_R | 96.1 mm | 115.9 mm | 96.1 mm | 96.1 mm | 96.1 mm | 96.1 mm | 96.1 mm |
| through_rate_L | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| through_rate_R | 0.947 | 0.862 | 0.947 | 0.947 | 0.947 | 0.947 | 0.947 |
| bilateral | 0.947 | 0.862 | 0.947 | 0.947 | 0.947 | 0.947 | 0.947 |
| swing_med_mm_L | 26.7 mm | 29.5 mm | 26.7 mm | 26.7 mm | 26.7 mm | 26.7 mm | 26.7 mm |
| swing_med_mm_R | 25.8 mm | 27.4 mm | 25.8 mm | 25.8 mm | 25.8 mm | 25.8 mm | 25.8 mm |
| first_two | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| loop_frac | 0.365 | 0.378 | 0.365 | 0.365 | 0.365 | 0.365 | 0.365 |
| rev_per_swing | 0.234 | 0.303 | 0.234 | 0.234 | 0.234 | 0.234 | 0.234 |
| stopped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exposure_s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s |
| ret_success | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completed / attempted | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 | 8 / 8 |
| exposure (total s) | 80 | 80 | 80 | 80 | 80 | 80 | 80 |

walking stops: V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}
return to crouch failures (separate): V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}

## vlow

| metric | V9D | V8C | V10-A | V10-B | V10-C | V10-D | V10-E |
|---|---|---|---|---|---|---|---|
| score10 | 0.747 | 0.617 | 0.747 | 0.747 | 0.747 | 0.747 | 0.747 |
| travel_m | 499 mm | 456 mm | 499 mm | 499 mm | 499 mm | 499 mm | 499 mm |
| cmd_m | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm |
| xt_peak_m | 61 mm | 75 mm | 61 mm | 61 mm | 61 mm | 61 mm | 61 mm |
| xt_final_abs_m | 36 mm | 58 mm | 36 mm | 36 mm | 36 mm | 36 mm | 36 mm |
| head_max_deg | 5.5 deg | 5.6 deg | 5.5 deg | 5.5 deg | 5.5 deg | 5.5 deg | 5.5 deg |
| head_end_deg | 2.7 deg | 2.5 deg | 2.7 deg | 2.7 deg | 2.7 deg | 2.7 deg | 2.7 deg |
| slip_rate | 23.4 mm/s | 29.7 mm/s | 23.4 mm/s | 23.4 mm/s | 23.4 mm/s | 23.4 mm/s | 23.4 mm/s |
| drag_share | 0.101 | 0.119 | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 |
| gap_med_mm_L | 18.4 mm | 21.4 mm | 18.4 mm | 18.4 mm | 18.4 mm | 18.4 mm | 18.4 mm |
| gap_med_mm_R | 7.2 mm | 5.2 mm | 7.2 mm | 7.2 mm | 7.2 mm | 7.2 mm | 7.2 mm |
| hip_med_mm_L | 32.3 mm | 41.0 mm | 32.3 mm | 32.3 mm | 32.3 mm | 32.3 mm | 32.3 mm |
| hip_med_mm_R | 33.7 mm | 40.7 mm | 33.7 mm | 33.7 mm | 33.7 mm | 33.7 mm | 33.7 mm |
| width_med_mm_L | 98.2 mm | 119.1 mm | 98.2 mm | 98.2 mm | 98.2 mm | 98.2 mm | 98.2 mm |
| width_med_mm_R | 97.3 mm | 116.8 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm |
| through_rate_L | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| through_rate_R | 0.882 | 0.750 | 0.882 | 0.882 | 0.882 | 0.882 | 0.882 |
| bilateral | 0.882 | 0.750 | 0.882 | 0.882 | 0.882 | 0.882 | 0.882 |
| swing_med_mm_L | 26.0 mm | 26.1 mm | 26.0 mm | 26.0 mm | 26.0 mm | 26.0 mm | 26.0 mm |
| swing_med_mm_R | 25.7 mm | 24.2 mm | 25.7 mm | 25.7 mm | 25.7 mm | 25.7 mm | 25.7 mm |
| first_two | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| loop_frac | 0.433 | 0.540 | 0.433 | 0.433 | 0.433 | 0.433 | 0.433 |
| rev_per_swing | 0.238 | 0.355 | 0.238 | 0.238 | 0.238 | 0.238 | 0.238 |
| stopped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exposure_s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s |
| ret_success | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completed / attempted | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| exposure (total s) | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

walking stops: V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}
return to crouch failures (separate): V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}

## low

| metric | V9D | V8C | V10-A | V10-B | V10-C | V10-D | V10-E |
|---|---|---|---|---|---|---|---|
| score10 | 0.820 | 0.735 | 0.820 | 0.820 | 0.820 | 0.820 | 0.820 |
| travel_m | 508 mm | 521 mm | 508 mm | 508 mm | 508 mm | 508 mm | 508 mm |
| cmd_m | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm |
| xt_peak_m | 41 mm | 43 mm | 41 mm | 41 mm | 41 mm | 41 mm | 41 mm |
| xt_final_abs_m | 19 mm | 19 mm | 19 mm | 19 mm | 19 mm | 19 mm | 19 mm |
| head_max_deg | 4.8 deg | 5.1 deg | 4.8 deg | 4.8 deg | 4.8 deg | 4.8 deg | 4.8 deg |
| head_end_deg | 2.9 deg | 2.9 deg | 2.9 deg | 2.9 deg | 2.9 deg | 2.9 deg | 2.9 deg |
| slip_rate | 15.0 mm/s | 16.6 mm/s | 15.0 mm/s | 15.0 mm/s | 15.0 mm/s | 15.0 mm/s | 15.0 mm/s |
| drag_share | 0.101 | 0.100 | 0.101 | 0.101 | 0.101 | 0.101 | 0.101 |
| gap_med_mm_L | 18.2 mm | 22.1 mm | 18.2 mm | 18.2 mm | 18.2 mm | 18.2 mm | 18.2 mm |
| gap_med_mm_R | 8.5 mm | 7.0 mm | 8.5 mm | 8.5 mm | 8.5 mm | 8.5 mm | 8.5 mm |
| hip_med_mm_L | 32.3 mm | 40.9 mm | 32.3 mm | 32.3 mm | 32.3 mm | 32.3 mm | 32.3 mm |
| hip_med_mm_R | 33.7 mm | 40.5 mm | 33.7 mm | 33.7 mm | 33.7 mm | 33.7 mm | 33.7 mm |
| width_med_mm_L | 97.3 mm | 117.1 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm |
| width_med_mm_R | 96.3 mm | 115.8 mm | 96.3 mm | 96.3 mm | 96.3 mm | 96.3 mm | 96.3 mm |
| through_rate_L | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| through_rate_R | 0.921 | 0.816 | 0.921 | 0.921 | 0.921 | 0.921 | 0.921 |
| bilateral | 0.921 | 0.816 | 0.921 | 0.921 | 0.921 | 0.921 | 0.921 |
| swing_med_mm_L | 26.8 mm | 29.0 mm | 26.8 mm | 26.8 mm | 26.8 mm | 26.8 mm | 26.8 mm |
| swing_med_mm_R | 25.5 mm | 27.0 mm | 25.5 mm | 25.5 mm | 25.5 mm | 25.5 mm | 25.5 mm |
| first_two | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| loop_frac | 0.428 | 0.447 | 0.428 | 0.428 | 0.428 | 0.428 | 0.428 |
| rev_per_swing | 0.263 | 0.309 | 0.263 | 0.263 | 0.263 | 0.263 | 0.263 |
| stopped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exposure_s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s |
| ret_success | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completed / attempted | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| exposure (total s) | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

walking stops: V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}
return to crouch failures (separate): V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}

## normal

| metric | V9D | V8C | V10-A | V10-B | V10-C | V10-D | V10-E |
|---|---|---|---|---|---|---|---|
| score10 | 0.863 | 0.754 | 0.863 | 0.863 | 0.863 | 0.863 | 0.863 |
| travel_m | 513 mm | 541 mm | 513 mm | 513 mm | 513 mm | 513 mm | 513 mm |
| cmd_m | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm |
| xt_peak_m | 34 mm | 48 mm | 34 mm | 34 mm | 34 mm | 34 mm | 34 mm |
| xt_final_abs_m | 8 mm | 30 mm | 8 mm | 8 mm | 8 mm | 8 mm | 8 mm |
| head_max_deg | 5.0 deg | 4.9 deg | 5.0 deg | 5.0 deg | 5.0 deg | 5.0 deg | 5.0 deg |
| head_end_deg | 3.7 deg | 3.0 deg | 3.7 deg | 3.7 deg | 3.7 deg | 3.7 deg | 3.7 deg |
| slip_rate | 12.1 mm/s | 15.1 mm/s | 12.1 mm/s | 12.1 mm/s | 12.1 mm/s | 12.1 mm/s | 12.1 mm/s |
| drag_share | 0.073 | 0.078 | 0.073 | 0.073 | 0.073 | 0.073 | 0.073 |
| gap_med_mm_L | 18.9 mm | 23.3 mm | 18.9 mm | 18.9 mm | 18.9 mm | 18.9 mm | 18.9 mm |
| gap_med_mm_R | 8.7 mm | 6.3 mm | 8.7 mm | 8.7 mm | 8.7 mm | 8.7 mm | 8.7 mm |
| hip_med_mm_L | 33.1 mm | 41.3 mm | 33.1 mm | 33.1 mm | 33.1 mm | 33.1 mm | 33.1 mm |
| hip_med_mm_R | 34.6 mm | 41.3 mm | 34.6 mm | 34.6 mm | 34.6 mm | 34.6 mm | 34.6 mm |
| width_med_mm_L | 97.2 mm | 117.2 mm | 97.2 mm | 97.2 mm | 97.2 mm | 97.2 mm | 97.2 mm |
| width_med_mm_R | 95.8 mm | 116.0 mm | 95.8 mm | 95.8 mm | 95.8 mm | 95.8 mm | 95.8 mm |
| through_rate_L | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| through_rate_R | 0.974 | 0.908 | 0.974 | 0.974 | 0.974 | 0.974 | 0.974 |
| bilateral | 0.974 | 0.908 | 0.974 | 0.974 | 0.974 | 0.974 | 0.974 |
| swing_med_mm_L | 26.7 mm | 29.9 mm | 26.7 mm | 26.7 mm | 26.7 mm | 26.7 mm | 26.7 mm |
| swing_med_mm_R | 26.1 mm | 27.8 mm | 26.1 mm | 26.1 mm | 26.1 mm | 26.1 mm | 26.1 mm |
| first_two | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| loop_frac | 0.303 | 0.309 | 0.303 | 0.303 | 0.303 | 0.303 | 0.303 |
| rev_per_swing | 0.204 | 0.296 | 0.204 | 0.204 | 0.204 | 0.204 | 0.204 |
| stopped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exposure_s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s |
| ret_success | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completed / attempted | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| exposure (total s) | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

walking stops: V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}
return to crouch failures (separate): V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}

## high

| metric | V9D | V8C | V10-A | V10-B | V10-C | V10-D | V10-E |
|---|---|---|---|---|---|---|---|
| score10 | 0.863 | 0.721 | 0.863 | 0.863 | 0.863 | 0.863 | 0.863 |
| travel_m | 473 mm | 442 mm | 473 mm | 473 mm | 473 mm | 473 mm | 473 mm |
| cmd_m | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm | 219 mm |
| xt_peak_m | 29 mm | 56 mm | 29 mm | 29 mm | 29 mm | 29 mm | 29 mm |
| xt_final_abs_m | 4 mm | 40 mm | 4 mm | 4 mm | 4 mm | 4 mm | 4 mm |
| head_max_deg | 4.7 deg | 5.3 deg | 4.7 deg | 4.7 deg | 4.7 deg | 4.7 deg | 4.7 deg |
| head_end_deg | 3.3 deg | 2.7 deg | 3.3 deg | 3.3 deg | 3.3 deg | 3.3 deg | 3.3 deg |
| slip_rate | 16.0 mm/s | 19.8 mm/s | 16.0 mm/s | 16.0 mm/s | 16.0 mm/s | 16.0 mm/s | 16.0 mm/s |
| drag_share | 0.065 | 0.088 | 0.065 | 0.065 | 0.065 | 0.065 | 0.065 |
| gap_med_mm_L | 17.5 mm | 21.0 mm | 17.5 mm | 17.5 mm | 17.5 mm | 17.5 mm | 17.5 mm |
| gap_med_mm_R | 8.1 mm | 4.8 mm | 8.1 mm | 8.1 mm | 8.1 mm | 8.1 mm | 8.1 mm |
| hip_med_mm_L | 35.1 mm | 43.0 mm | 35.1 mm | 35.1 mm | 35.1 mm | 35.1 mm | 35.1 mm |
| hip_med_mm_R | 35.7 mm | 41.8 mm | 35.7 mm | 35.7 mm | 35.7 mm | 35.7 mm | 35.7 mm |
| width_med_mm_L | 98.8 mm | 121.5 mm | 98.8 mm | 98.8 mm | 98.8 mm | 98.8 mm | 98.8 mm |
| width_med_mm_R | 97.3 mm | 119.0 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm | 97.3 mm |
| through_rate_L | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| through_rate_R | 1.000 | 0.908 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| bilateral | 1.000 | 0.908 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| swing_med_mm_L | 24.8 mm | 24.7 mm | 24.8 mm | 24.8 mm | 24.8 mm | 24.8 mm | 24.8 mm |
| swing_med_mm_R | 24.5 mm | 23.2 mm | 24.5 mm | 24.5 mm | 24.5 mm | 24.5 mm | 24.5 mm |
| first_two | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| loop_frac | 0.236 | 0.428 | 0.236 | 0.236 | 0.236 | 0.236 | 0.236 |
| rev_per_swing | 0.210 | 0.428 | 0.210 | 0.210 | 0.210 | 0.210 | 0.210 |
| stopped | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exposure_s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s | 10.00 s |
| ret_success | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| completed / attempted | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 | 4 / 4 |
| exposure (total s) | 40 | 40 | 40 | 40 | 40 | 40 | 40 |

walking stops: V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}
return to crouch failures (separate): V9D {}; V8C {}; V10-A {}; V10-B {}; V10-C {}; V10-D {}; V10-E {}

## Matched comparisons (paired mean [95 % interval], low + normal grip)

- **V10-A - V9D** (common reward changes): score10 0.000 [0.000, 0.000], travel_m 0 mm [0 mm, 0 mm], xt_peak_m 0 mm [0 mm, 0 mm], xt_final_abs_m 0 mm [0 mm, 0 mm], slip_rate 0.0 mm/s [0.0 mm/s, 0.0 mm/s], bilateral 0.000 [0.000, 0.000], gap_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], gap_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], first_two 0.000 [0.000, 0.000], stopped 0.000 [0.000, 0.000]
- **V10-B - V10-A** (friction): score10 0.000 [0.000, 0.000], travel_m 0 mm [0 mm, 0 mm], xt_peak_m 0 mm [0 mm, 0 mm], xt_final_abs_m 0 mm [0 mm, 0 mm], slip_rate 0.0 mm/s [0.0 mm/s, 0.0 mm/s], bilateral 0.000 [0.000, 0.000], gap_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], gap_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], first_two 0.000 [0.000, 0.000], stopped 0.000 [0.000, 0.000]
- **V10-C - V10-B** (target 32 vs 16 mm): score10 0.000 [0.000, 0.000], travel_m 0 mm [0 mm, 0 mm], xt_peak_m 0 mm [0 mm, 0 mm], xt_final_abs_m 0 mm [0 mm, 0 mm], slip_rate 0.0 mm/s [0.0 mm/s, 0.0 mm/s], bilateral 0.000 [0.000, 0.000], gap_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], gap_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], first_two 0.000 [0.000, 0.000], stopped 0.000 [0.000, 0.000]
- **V10-D - V10-B** (target 64 vs 16 mm): score10 0.000 [0.000, 0.000], travel_m 0 mm [0 mm, 0 mm], xt_peak_m 0 mm [0 mm, 0 mm], xt_final_abs_m 0 mm [0 mm, 0 mm], slip_rate 0.0 mm/s [0.0 mm/s, 0.0 mm/s], bilateral 0.000 [0.000, 0.000], gap_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], gap_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], first_two 0.000 [0.000, 0.000], stopped 0.000 [0.000, 0.000]
- **V10-E - V10-B** (target 128 vs 16 mm): score10 0.000 [0.000, 0.000], travel_m 0 mm [0 mm, 0 mm], xt_peak_m 0 mm [0 mm, 0 mm], xt_final_abs_m 0 mm [0 mm, 0 mm], slip_rate 0.0 mm/s [0.0 mm/s, 0.0 mm/s], bilateral 0.000 [0.000, 0.000], gap_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], gap_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_L 0.0 mm [0.0 mm, 0.0 mm], hip_med_mm_R 0.0 mm [0.0 mm, 0.0 mm], first_two 0.000 [0.000, 0.000], stopped 0.000 [0.000, 0.000]

## Parquet-trial ranking (frozen rule, shared low + normal episodes)

- rule: {"pool": "shared low- and normal-grip held-out episodes (paired vs V9-D)", "gates": ["walking-stop rate <= V9-D + 0.03 in low and in normal grip", "retained forward progress: mean travel >= 0.9 x V9-D travel AND >= the commanded 219 mm", "sideways drift not worse: paired mean change of xt_peak <= 0 and of |xt_final| <= 0", "loaded-foot slip not worse: paired mean change of slip_rate <= +1 mm/s", "bilateral step-through: weaker-foot through_rate >= 0.8"], "order": "among candidates passing every gate, the larger paired score10 gain over V9-D (95 % interval reported); ties within 0.01 -> smaller cross-track", "none": "if no candidate passes, V9-D stays first for the parquet trial (a held-out comparison may favor the parent)"}
- **first: V9D**; order: ['V9D']

Videos (fixed selection rule): {"policy": "V9D", "representative": {"grip": "normal", "seed": 13600000, "placement": "v7_shell", "score10": 0.8022021829850612, "xt_final_abs_m": 0.004657195394434886, "weaker_through": 0.9473684210526315}, "failure": {"grip": "low", "seed": 13600000, "placement": "v7_cad", "score10": 0.7366475773304967, "xt_final_abs_m": 0.021325255995389914, "weaker_through": 0.8421052631578947}}

Simulation only. Parquet and mat friction are unmeasured; physical trials decide.
