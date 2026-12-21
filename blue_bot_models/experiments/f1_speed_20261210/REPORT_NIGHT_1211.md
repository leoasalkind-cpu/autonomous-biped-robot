# Night 12-11: final ranking (SIMULATION ONLY)

Written 2026-12-11 08:11. Each model: its best-scoring checkpoint from the night's checks, re-tested on 64 starts per robot (normal robot + weak-right robot = right hip roll x0.45, like the real robot), 30 s walks, Pi command 0.025 m/s, Pi protections on.

Score (lower = better) = mean drift cm per m + 0.25 x stops per 64 walks + mean s per walk above 13 deg + 0.5 x mean |foot + torso direction| deg.

| rank | model | steps | score | drift cm per m (normal / weak-right) | completed of 64 (normal / weak-right) | stops (normal / weak-right) | >13 deg s per walk | foot / torso direction deg | sideways 30 s cm |
|---|---|---|---|---|---|---|---|---|---|
| 1 | v41.2 | 40.8M | 15.5 | 3.1 / 5.6 | 51 / 48 | {'heading': 3, 'gyro': 5, 'target jump > 0.12 rad': 1, 'tilt (Pi rule)': 4} / {'gyro': 3, 'ended': 5, 'tilt (Pi rule)': 4, 'heading': 4} | 3.33 / 3.42 | 4.5 / 3.8 | 9.5 / 16.6 |
| 2 | v40 | 38.8M | 17.0 | 2.5 / 7.6 | 47 / 49 | {'heading': 5, 'gyro': 7, 'tilt (Pi rule)': 4, 'target jump > 0.12 rad': 1} / {'gyro': 4, 'ended': 4, 'tilt (Pi rule)': 3, 'heading': 3, 'target jump > 0.12 rad': 1} | 3.29 / 3.63 | 4.9 / 4.0 | 8.0 / 18.2 |
| 3 | v41.1 | 44.8M | 17.3 | 3.5 / 6.2 | 45 / 47 | {'tilt (Pi rule)': 10, 'gyro': 6, 'ended': 3} / {'tilt (Pi rule)': 6, 'ended': 5, 'heading': 4, 'target jump > 0.12 rad': 2} | 4.25 / 3.79 | 4.4 / 3.6 | 10.6 / 18.6 |
| 4 | v41.3 | 42.8M | 19.0 | 4.1 / 5.7 | 39 / 49 | {'gyro': 6, 'tilt (Pi rule)': 12, 'ended': 5, 'target jump > 0.12 rad': 1, 'heading': 1} / {'heading': 6, 'gyro': 3, 'ended': 2, 'tilt (Pi rule)': 4} | 4.20 / 5.26 | 4.8 / 4.0 | 13.7 / 17.7 |
| 5 | v38 | 20.4M | 20.2 | 3.9 / 12.6 | 46 / 44 | {'tilt (Pi rule)': 5, 'gyro': 7, 'heading': 4, 'ended': 1, 'target jump > 0.12 rad': 1} / {'heading': 8, 'gyro': 3, 'ended': 5, 'target jump > 0.12 rad': 3, 'tilt (Pi rule)': 1} | 1.82 / 1.32 | 6.1 / 5.1 | 10.9 / 32.6 |
| 6 | v36 | 20.4M | 21.0 | 4.6 / 10.1 | 39 / 47 | {'gyro': 9, 'tilt (Pi rule)': 8, 'ended': 2, 'heading': 5, 'target jump > 0.12 rad': 1} / {'heading': 6, 'gyro': 5, 'tilt (Pi rule)': 2, 'ended': 4} | 3.18 / 2.98 | 5.7 / 4.9 | 12.6 / 30.5 |
| 7 | v37 | 17.6M | 21.7 | 4.4 / 14.0 | 47 / 45 | {'heading': 6, 'gyro': 4, 'target jump > 0.12 rad': 1, 'tilt (Pi rule)': 2, 'ended': 4} / {'tilt (Pi rule)': 2, 'gyro': 3, 'target jump > 0.12 rad': 2, 'heading': 8, 'ended': 4} | 1.97 / 1.33 | 6.7 / 5.9 | 12.2 / 32.9 |
| 8 | v34 | 13.6M | 25.6 | 5.7 / 16.1 | 42 / 40 | {'tilt (Pi rule)': 5, 'heading': 13, 'ended': 2, 'gyro': 1, 'target jump > 0.12 rad': 1} / {'tilt (Pi rule)': 3, 'heading': 14, 'ended': 5, 'gyro': 2} | 1.98 / 1.30 | 7.6 / 6.9 | 15.1 / 42.2 |

## What each model is

- **v34**: v33 + hip roll at home (before the foot / torso direction terms)
- **v36**: v35 + foot / torso direction terms x weight
- **v37**: v36 + distance 3d + 0.2d^2 (feet + torso)
- **v38**: v37 + stronger foot / torso direction
- **v40**: v36 + stop charge (capped), launch limits (first 10 cm: tilt, spin, heading), torso twist > 1 rad/s
- **v41.1**: v40 + stay-on-the-line distance costs STRONGER (feet 0.6 d^2, torso 0.3 d^2, x weight)
- **v41.2**: v40 + distance costs felt from the FIRST CM (feet 1.5 d + 0.2 d^2, torso 1.5 d + 0.1 d^2, x weight)
- **v41.3**: v40 + BOTH (feet 3 d + 0.6 d^2, torso 3 d + 0.3 d^2, x weight)

## The night

- v40 trained alone from 02:15; stopped 04:24 at 38840180 steps; checks [(26400, 18.07), (26800, 19.8), (30800, 22.12), (34800, 20.73), (38800, 17.94)]
- v41 variants trained: ['v41.1', 'v41.2', 'v41.3'], each from v40 38800
- every check: experiments/f1_speed_20261210/COMPARE_V35.md, log overnight_1211.log

## v40 as the agent's walker: v19_sess_v40_38800k (sha256 54b72b805730)

Simulated agent sequence, whole sequence ok (walk 10 s -> Stop_and_Stand -> hold -> Walk_Forward -> Stop_and_Stand -> hold):
- v40 38.8M: nominal 24/32, weakR 22/32
- v19_sess_w6000k (agent today): nominal 26/32, weakR 23/32
- Pi session parity test (tests/session_vs_sim.py) exit 0 (0 = pass); details AGENT_V40.md

## Videos (top 3)

- night_top3_all_walks.mp4
- night_top3_nominal_parquet.mp4
- night_top3_weakR_parquet.mp4
