# BlueBot Walk V23 - high step, more reliable / stable / straight (SIMULATION ONLY)

Plan: `experiments/walk_v23/PLAN_V23.md`. Physical baseline unchanged unless recommended below: `v19_sess_t17p50`.

## Pre-registered acceptance (written before training)

Under every Pi protection on FINAL seeds at the arm's primary command: toe apex (worse foot) >= 28 mm, mean ankle swing lift >= 15 mm, mean step length >= 22 mm (V13: toe 24-25 mm, ankle 13.4 mm; V21: toe 33-36 mm, ankle 17.6 mm, step 31 mm).

## Arms

| arm | idea | target pattern | command | parent | start level |
|---|---|---|---|---|---|
| A | finish the V22 road: V21 height (38 mm), fastest Pi-feasible timing at that height | lift 38 mm, period 1.08 s, swing 0.45, stride x1.0 (1.85 steps/s) | 0.025 (70%), 0.02 (30%) | `v22_final_39155k.zip` | 0.50 |
| B | meet in the middle: 31 mm reference lift, 0.92 s period (2.17 steps / s) | lift 31 mm, period 0.92 s, swing 0.45, stride x1.0 (2.17 steps/s) | 0.025 (100%) | `v21_48750k.zip` | 0.00 |
| C | slow and steady: 28 mm reference lift, 0.84 s period, 0.02 m/s, stride x0.8, balance / straightness x2 | lift 28 mm, period 0.84 s, swing 0.45, stride x0.8 (2.38 steps/s) | 0.02 (100%) | `v21_48750k.zip` | 0.00 |

## Training (curriculum level c: 0 = V21 timing and relaxed stops, 1 = target pattern under every Pi protection)

- **A**: 10,000,000 steps; final level 0.65; levels: 0.5 @ 0.1M, 0.55 @ 0.2M, 0.6 @ 0.3M, 0.65 @ 1.3M; last window: completion 0.45, at-level completion 0.41, worse-foot toe apex 40.3 mm, stops {'target jump > 0.12 rad': 2, 'heading': 34, 'gyro': 4, 'broke': 2, 'tilt': 179}
- **B**: 10,000,000 steps; final level 0.4; levels: 0.0 @ 0.1M, 0.05 @ 0.2M, 0.1 @ 0.3M, 0.15 @ 0.4M, 0.2 @ 2.8M, 0.25 @ 4.6M, 0.3 @ 6.8M, 0.35 @ 8.1M, 0.4 @ 9.9M; last window: completion 0.52, at-level completion 0.43, worse-foot toe apex 34.2 mm, stops {'heading': 14, 'tilt': 176, 'gyro': 1, 'broke': 1}
- **C**: 23,923,002 steps; final level 0.75; levels: 0.0 @ 0.1M, 0.05 @ 0.2M, 0.1 @ 0.3M, 0.15 @ 0.4M, 0.2 @ 0.6M, 0.25 @ 1.4M, 0.3 @ 2.7M, 0.35 @ 5.3M, 0.4 @ 6.5M, 0.45 @ 8.5M, 0.5 @ 9.5M, 0.55 @ 11.5M, 0.6 @ 13.7M, 0.65 @ 15.5M, 0.7 @ 18.4M, 0.75 @ 22.5M; last window: completion 0.53, at-level completion 0.45, worse-foot toe apex 38.0 mm, stops {'heading': 24, 'gyro': 11, 'tilt': 155}

## DEV selection

- A: `V23A_3500k` (top level 0.65) sha256 `75e32b3b5771e1f3`; accepted on DEV: none. no checkpoint met the acceptance on DEV; the best-completing one is carried to FINAL
- B: `V23B_10000k` (top level 0.4) sha256 `c89184c239bfc038`; accepted on DEV: none. no checkpoint met the acceptance on DEV; the best-completing one is carried to FINAL
- C: `V23C_22500k` (top level 0.75) sha256 `b81ba81753b4a417`; accepted on DEV: ['V23C_22500k', 'V23C_23500k', 'V23C_final']. 

## FINAL comparison (fresh held-out seeds, 160 starts per row: 40 seeds x parquet-like / mat-like x 2 cover placements; every Pi protection; every attempt counted; "retains" = the V23 acceptance)

| condition | cmd | completed (worse surface) | stops: launch / later | main stop reasons | speed after ramp (m/s) | lateral drift cm/m (median) | abs heading err at end (deg) | failed runs: dist / abs drift | toe apex L / R (mm) | ankle swing lift (mm) | step L / R (mm) | retains V21 step | joint step > 0.12 rad | impacts > 3 BW | ankle commanded / achieved (deg) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V13_own | 0.025 | 156/160 (77/80 parquet) | 2 / 2 | heading 3, gyro 1 | 0.096 | 11.2 | 4.7 | 0.43 m / 7.9 cm | 24 / 24 | 13.3 | 22 / 25 | no | 0 (max 6.5 deg) | 0 | left -19.7..-1.0 / -19.4..-0.1; right -19.6..-4.6 / -20.4..-3.5 |
| V21_R0 | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | target jump > 0.12 rad 153, tilt 4, gyro 3 | - | - | - | 0.01 m / 3.7 cm | - / - | - | - / - | no | 154 (max 9.1 deg) | 19 | left -19.7..-0.8 / -17.3..1.4; right -19.7..-1.3 / -21.1..-0.7 |
| V22_rerun | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 122, gyro 38 | - | - | - | -0.02 m / 1.5 cm | - / - | - | - / - | no | 0 (max 5.8 deg) | 0 | left -18.7..-1.6 / -17.9..-2.2; right -18.5..-5.3 / -19.3..-4.6 |
| V23A | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 83, gyro 77 | - | - | - | -0.01 m / 1.2 cm | - / - | - | - / - | no | 0 (max 6.0 deg) | 0 | left -19.2..-2.3 / -19.6..-3.1; right -18.1..-5.4 / -19.2..-3.0 |
| V23B | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 134, gyro 19, heading 7 | - | - | - | 0.02 m / 1.9 cm | - / - | - | - / - | no | 0 (max 6.1 deg) | 0 | left -19.7..-1.0 / -18.7..-1.2; right -19.7..-4.8 / -21.8..-2.4 |
| V23C | 0.025 | 0/160 (0/80 parquet) | 160 / 0 | tilt 136, gyro 22, heading 2 | - | - | - | 0.02 m / 1.5 cm | 29 / 41 | 18.4 | 26 / 28 | yes | 0 (max 5.9 deg) | 3 | left -19.7..-0.1 / -19.9..0.7; right -19.7..-2.6 / -22.0..-0.1 |
| V13_own | 0.02 | 158/160 (78/80 parquet) | 2 / 0 | heading 2 | 0.093 | 11.1 | 5.0 | 0.10 m / 3.9 cm | 24 / 23 | 13.3 | 22 / 25 | no | 0 (max 6.4 deg) | 1 | left -19.7..-1.0 / -19.4..-0.1; right -19.6..-4.6 / -20.4..-3.5 |
| V21_R0 | 0.02 | 0/160 (0/80 parquet) | 160 / 0 | target jump > 0.12 rad 153, tilt 4, gyro 3 | - | - | - | 0.01 m / 3.7 cm | - / - | - | - / - | no | 154 (max 9.1 deg) | 19 | left -19.7..-0.8 / -17.3..1.4; right -19.7..-1.3 / -21.1..-0.7 |
| V22_rerun | 0.02 | 0/160 (0/80 parquet) | 160 / 0 | tilt 122, gyro 38 | - | - | - | -0.02 m / 1.5 cm | - / - | - | - / - | no | 0 (max 5.8 deg) | 0 | left -18.7..-1.6 / -17.9..-2.2; right -18.5..-5.3 / -19.3..-4.6 |
| V23A | 0.02 | 0/160 (0/80 parquet) | 160 / 0 | tilt 83, gyro 77 | - | - | - | -0.01 m / 1.2 cm | - / - | - | - / - | no | 0 (max 6.0 deg) | 0 | left -19.2..-2.3 / -19.6..-3.1; right -18.1..-5.4 / -19.2..-3.0 |
| V23B | 0.02 | 0/160 (0/80 parquet) | 160 / 0 | tilt 134, gyro 19, heading 7 | - | - | - | 0.02 m / 1.9 cm | - / - | - | - / - | no | 0 (max 6.1 deg) | 0 | left -19.7..-1.0 / -18.7..-1.2; right -19.7..-4.8 / -21.8..-2.4 |
| V23C | 0.02 | 0/160 (0/80 parquet) | 160 / 0 | tilt 136, gyro 22, heading 2 | - | - | - | 0.02 m / 1.5 cm | 29 / 41 | 18.4 | 26 / 28 | yes | 0 (max 5.9 deg) | 3 | left -19.7..-0.1 / -19.9..0.7; right -19.7..-2.6 / -22.0..-0.1 |

Recommendation by the fixed rule: **none - keep v19_sess_t17p50 as the physical baseline** (eligible: []).

## Clips

- `experiments/walk_v23/runs/v23_20261208/clips/side_24500000.mp4` (side, seed 24500000): V13 own pattern: completed, V22 rerun: STOP tilt, V23 A (1.08 s, 38 mm): STOP tilt, V23 B (0.92 s, 31 mm): STOP gyro, V23 C (0.84 s, 28 mm): STOP tilt
- `experiments/walk_v23/runs/v23_20261208/clips/top_24500000.mp4` (top, seed 24500000): V13 own pattern: completed, V22 rerun: STOP tilt, V23 A (1.08 s, 38 mm): STOP tilt, V23 B (0.92 s, 31 mm): STOP gyro, V23 C (0.84 s, 28 mm): STOP tilt
- `experiments/walk_v23/runs/v23_20261208/clips/side_24500001.mp4` (side, seed 24500001): V13 own pattern: completed, V22 rerun: STOP tilt, V23 A (1.08 s, 38 mm): STOP gyro, V23 B (0.92 s, 31 mm): STOP tilt, V23 C (0.84 s, 28 mm): STOP tilt
- `experiments/walk_v23/runs/v23_20261208/clips/top_24500001.mp4` (top, seed 24500001): V13 own pattern: completed, V22 rerun: STOP tilt, V23 A (1.08 s, 38 mm): STOP gyro, V23 B (0.92 s, 31 mm): STOP tilt, V23 C (0.84 s, 28 mm): STOP tilt
- `experiments/walk_v23/runs/v23_20261208/clips_0p02/side_24500002.mp4` (side, seed 24500002): V13 own pattern: completed, V22 rerun: STOP gyro, V23 A (1.08 s, 38 mm): STOP tilt, V23 B (0.92 s, 31 mm): STOP tilt, V23 C (0.84 s, 28 mm): STOP tilt
- `experiments/walk_v23/runs/v23_20261208/clips_0p02/top_24500002.mp4` (top, seed 24500002): V13 own pattern: completed, V22 rerun: STOP gyro, V23 A (1.08 s, 38 mm): STOP tilt, V23 B (0.92 s, 31 mm): STOP tilt, V23 C (0.84 s, 28 mm): STOP tilt
