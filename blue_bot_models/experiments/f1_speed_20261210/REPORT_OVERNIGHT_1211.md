# Overnight 12-10 / 12-11: v36 vs v38 vs v40 (SIMULATION ONLY)

Written 2026-12-11 01:54. Every check: the same 32 starts per robot (normal robot + weak-right robot = right hip roll x0.45, like the real robot), 30 s walks, Pi command 0.025 m/s, Pi protections on. Drift = |sideways at 30 s| / distance, median of the completed walks.

- v36 = v35 with the foot / torso direction terms x the automatic weight
- v38 = v37 (v36 + distance 3d + 0.2d^2) + stronger direction terms
- v40 = v36 (22.4M) + stop charge (capped 5000) + launch limits (first 10 cm: tilt > 11 deg, spin > 1.5 rad/s, heading > 8 deg) + twist > 1 rad/s

## Final, all three at the same step: 26.4M

| model | robot | completed | drift cm per m | sideways 30 s cm | foot direction deg | crab deg | >13 deg s/walk | stops (gyro / heading / tilt / other) | stopped in first 10 cm |
|---|---|---|---|---|---|---|---|---|---|
| v36 22.4M (baseline of v40) | normal | 12/32 | 4.9 | 14.4 | 4.5 | +1.6 | 1.93 | 7 / 3 / 8 / 2 | 7 |
| v36 22.4M (baseline of v40) | weak-right | 20/32 | 8.5 | 23.5 | 3.8 | -5.3 | 3.90 | 3 / 3 / 5 / 1 | 6 |
| v36 26.4M | normal | 16/32 | 3.1 | 9.3 | 4.1 | +1.9 | 2.62 | 6 / 0 / 7 / 3 | 4 |
| v36 26.4M | weak-right | 15/32 | 9.2 | 25.9 | 4.3 | -5.9 | 2.54 | 2 / 7 / 3 / 5 | 7 |
| v38 26.4M | normal | 15/32 | 3.2 | 9.5 | 4.3 | +1.6 | 2.17 | 6 / 3 / 5 / 3 | 6 |
| v38 26.4M | weak-right | 21/32 | 14.7 | 37.5 | 4.8 | -6.5 | 2.35 | 4 / 4 / 1 / 2 | 6 |
| v40 26.4M | normal | 19/32 | 3.1 | 8.6 | 4.6 | +2.3 | 3.59 | 6 / 0 / 4 / 3 | 5 |
| v40 26.4M | weak-right | 21/32 | 8.9 | 23.4 | 5.1 | -6.3 | 2.48 | 4 / 3 / 2 / 2 | 7 |

## Stops eliminated (both robots, 64 walks)

| model | all stops | twist stops (gyro + heading) | tilt stops | stopped in first 10 cm |
|---|---|---|---|---|
| v36 22.4M (baseline of v40) | 32 | 16 | 13 | 13 |
| v36 26.4M | 33 | 15 | 10 | 11 |
| v38 26.4M | 28 | 17 | 6 | 12 |
| v40 26.4M | 24 | 13 | 6 | 12 |

## Every check of the night (steps, drift normal / weak-right, completed, >13 deg s/walk)

| steps | model | drift cm per m | completed | >13 deg | stops |
|---|---|---|---|---|---|
| 15.6M | v36 | 4.3 / 13.4 | 20 / 18 of 32 | 1.76 / 1.08 | - |
| 17.6M | v37 | 4.4 / 14.3 | 19 / 20 of 32 | 1.67 / 1.06 | - |
| 20.4M | v36 | 4.7 / 8.6 | 17 / 20 of 32 | 2.90 / 2.54 | - |
| 20.4M | v38 | 3.6 / 15.3 | 22 / 21 of 32 | 1.77 / 1.14 | - |
| 22.4M | v36 | 4.9 / 8.5 | 12 / 20 of 32 | 1.93 / 3.90 | 32 |
| 22.8M | v38 | 4.3 / 14.5 | 19 / 19 of 32 | 1.95 / 1.58 | - |
| 24.4M | v36 | 3.7 / 8.9 | 13 / 19 of 32 | 2.45 / 3.27 | 32 |
| 24.4M | v38 | 4.1 / 14.0 | 17 / 21 of 32 | 2.14 / 1.97 | 26 |
| 26.4M | v36 | 3.1 / 9.2 | 16 / 15 of 32 | 2.62 / 2.54 | 33 |
| 26.4M | v38 | 3.2 / 14.7 | 15 / 21 of 32 | 2.17 / 2.35 | 28 |
| 26.4M | v40 | 3.1 / 8.9 | 19 / 21 of 32 | 3.59 / 2.48 | 24 |
| 26.8M | v38 | 4.6 / 12.1 | 15 / 19 of 32 | 2.27 / 2.13 | 30 |

## Videos

- all 32 test walks per robot, paths: experiments/videos_20261209/out/final_26400k_all_walks.mp4
- one start, normal robot (views, map, direction arrows, slow-motion launch): experiments/videos_20261209/out/final_26400k_nominal_parquet.mp4
- one start, weak-right robot: experiments/videos_20261209/out/final_26400k_weakR_parquet.mp4
