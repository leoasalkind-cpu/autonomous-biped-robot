# v32 - straight stepping, stronger penalty + distance from the green line (SIMULATION ONLY)

Updated 2026-12-10 17:46. Parent v31_strait_feet_13514k. Eval: DEV x16 per robot, 30 s, Pi command 0.025 m/s. Target (user 12:52): drift <= 1 cm sideways per 1 m forward (median |sideways at 30 s| / forward distance) and |footprint line| <= 1 deg, completions >= 75 %, >13 deg <= 0.3 s/walk.

best: /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123/experiments/v13_line_20261209/runs/v32/checkpoints/ln_7320k.zip

| eval | at | checkpoint | robot | completed | early stops | drift cm per m | footprint line abs med deg | sideways 30 s abs med cm | sideways signed med cm | >13 deg s/walk | speed m/s | target met |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 13:22 | v31_strait_feet_13514k.zip | nominal | 11/16 | 4 | 6.5 | 3.7 | 16.2 | +8.8 | 0.14 | 0.073 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 0 | 13:22 | v31_strait_feet_13514k.zip | weakR | 10/16 | 5 | 9.0 | 7.9 | 17.5 | -17.5 | 0.16 | 0.072 | no: nominal: completed 11/16; nominal: drift 6.5 cm per m; nominal: footprint line 3.7 deg; weakR: completed 10/16 |
| 1 | 15:23 | ln_7320k.zip | nominal | 10/16 | 4 | 3.3 | 3.3 | 7.8 | +7.0 | 0.73 | 0.084 | no: nominal: completed 10/16; nominal: above 13 deg 0.73 s/walk; nominal: drift 3.3 cm per m; nominal: footprint l |
| 1 | 15:23 | ln_7320k.zip | weakR | 8/16 | 3 | 10.1 | 6.6 | 23.9 | -23.9 | 0.68 | 0.087 | no: nominal: completed 10/16; nominal: above 13 deg 0.73 s/walk; nominal: drift 3.3 cm per m; nominal: footprint l |
| 2 | 17:46 | ln_9601k.zip | nominal | 9/16 | 5 | 4.0 | 2.9 | 11.5 | +0.1 | 1.55 | 0.094 | no: nominal: completed 9/16; nominal: above 13 deg 1.55 s/walk; nominal: drift 4.0 cm per m; nominal: footprint li |
| 2 | 17:46 | ln_9601k.zip | weakR | 9/16 | 3 | 9.6 | 4.1 | 29.2 | -29.2 | 1.45 | 0.090 | no: nominal: completed 9/16; nominal: above 13 deg 1.55 s/walk; nominal: drift 4.0 cm per m; nominal: footprint li |
