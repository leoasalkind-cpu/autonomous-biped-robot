# 12-11 day run: v41.4 (tilt) and the F1.10+ speed ladder (SIMULATION ONLY)

Written 2026-12-11 16:32. Each row: DEV x64 per robot (normal + weak-right hip roll x0.45), 30 s walks, Pi rules, 1.839 kg, at the model's own walking command.

v41.4 success: not reached; stages succeeded: []

| model | steps | command | time above 13 deg s/walk (normal / weak-right) | drift cm per m (normal / weak-right) | completed of 64 | steady speed m/s | foot + torso direction deg |
|---|---|---|---|---|---|---|---|
| v41.2 | 40.8M | 0.02500 | 3.33 / 3.42 | 3.1 / 5.6 | 51 / 48 | 0.109 / 0.099 | 8.3 |
| v41.4 | 60.8M | 0.02500 | 0.39 / 0.40 | 3.9 / 11.3 | 48 / 43 | 0.102 / 0.091 | 8.9 |

Every check: day_1211_checks.json; log day_1211.log.
