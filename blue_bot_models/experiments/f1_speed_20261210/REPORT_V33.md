# v33 - per-foot start lines + straight stepping, stronger penalty + distance from the green line (SIMULATION ONLY)

Updated 2026-12-10 17:46. Parent v31_strait_feet_13514k. Eval: DEV x16 per robot, 30 s, Pi command 0.025 m/s. Target (user 12:52): drift <= 1 cm sideways per 1 m forward (median |sideways at 30 s| / forward distance) and |footprint line| <= 1 deg, completions >= 75 %, >13 deg <= 0.3 s/walk.

best: /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/v13_line_20261209/runs/v33/checkpoints/ln_6838k.zip

| eval | at | checkpoint | robot | completed | early stops | foot from its start line cm per m | drift cm per m | footprint line abs med deg | sideways 30 s abs med cm | sideways signed med cm | >13 deg s/walk | speed m/s | target met |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 13:32 | v31_strait_feet_13514k.zip | nominal | 11/16 | 4 | 6.7 | 6.5 | 3.7 | 16.2 | +8.8 | 0.14 | 0.073 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 0 | 13:32 | v31_strait_feet_13514k.zip | weakR | 10/16 | 5 | 9.2 | 9.0 | 7.9 | 17.5 | -17.5 | 0.16 | 0.072 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 1 | 15:33 | ln_6838k.zip | nominal | 8/16 | 4 | 7.4 | 6.9 | 4.7 | 19.1 | -2.9 | 1.30 | 0.092 | no: nominal: completed 8/16; nominal: above 13 deg 1.30 s/walk; nominal: drift 6.9 cm per m; nominal: footprint li |
| 1 | 15:33 | ln_6838k.zip | weakR | 8/16 | 4 | 5.6 | 5.6 | 4.1 | 13.7 | -12.7 | 0.99 | 0.086 | no: nominal: completed 8/16; nominal: above 13 deg 1.30 s/walk; nominal: drift 6.9 cm per m; nominal: footprint li |
| 2 | 17:46 | ln_9604k.zip | nominal | 9/16 | 3 | 7.2 | 6.5 | 3.6 | 16.7 | -8.7 | 1.93 | 0.092 | no: nominal: completed 9/16; nominal: above 13 deg 1.93 s/walk; nominal: drift 6.5 cm per m; nominal: footprint li |
| 2 | 17:46 | ln_9604k.zip | weakR | 9/16 | 5 | 8.7 | 7.8 | 5.1 | 16.5 | -16.5 | 1.59 | 0.084 | no: nominal: completed 9/16; nominal: above 13 deg 1.93 s/walk; nominal: drift 6.5 cm per m; nominal: footprint li |
