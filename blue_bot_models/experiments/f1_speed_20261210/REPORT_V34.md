# v34 - hip roll at home on touchdown + per-foot start lines + straight stepping, stronger penalty + distance from the green line (SIMULATION ONLY)

Updated 2026-12-10 17:21. Parent v31_strait_feet_13514k. Eval: DEV x16 per robot, 30 s, Pi command 0.025 m/s. Target (user 12:52): drift <= 1 cm sideways per 1 m forward (median |sideways at 30 s| / forward distance) and |footprint line| <= 1 deg, completions >= 75 %, >13 deg <= 0.3 s/walk.

best: /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/v13_line_20261209/runs/v34/checkpoints/ln_7501k.zip

| eval | at | checkpoint | robot | completed | early stops | foot from its start line cm per m | drift cm per m | footprint line abs med deg | sideways 30 s abs med cm | sideways signed med cm | >13 deg s/walk | speed m/s | target met |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 15:21 | v31_strait_feet_13514k.zip | nominal | 11/16 | 4 | 6.7 | 6.5 | 3.7 | 16.2 | +8.8 | 0.14 | 0.073 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 0 | 15:21 | v31_strait_feet_13514k.zip | weakR | 10/16 | 5 | 9.2 | 9.0 | 7.9 | 17.5 | -17.5 | 0.16 | 0.072 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 1 | 17:21 | ln_7501k.zip | nominal | 8/16 | 5 | 5.5 | 5.6 | 4.1 | 14.9 | -2.4 | 0.61 | 0.090 | no: nominal: completed 8/16; nominal: above 13 deg 0.61 s/walk; nominal: drift 5.6 cm per m; nominal: footprint li |
| 1 | 17:21 | ln_7501k.zip | weakR | 8/16 | 4 | 10.1 | 9.9 | 5.5 | 26.4 | -26.4 | 0.46 | 0.082 | no: nominal: completed 8/16; nominal: above 13 deg 0.61 s/walk; nominal: drift 5.6 cm per m; nominal: footprint li |
