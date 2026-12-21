# v31.2 - straight stepping, stronger penalty + distance from the green line (SIMULATION ONLY)

Updated 2026-12-10 12:18. Parent v31_strait_feet_13514k. Eval: DEV x16 per robot, 30 s, Pi command 0.025 m/s. Target: |sideways at 30 s| <= 5 cm and |footprint line| <= 2 deg (medians), completions >= 75 %, >13 deg <= 0.3 s/walk.

best: None

| eval | at | checkpoint | robot | completed | early stops | footprint line abs med deg | sideways 30 s abs med cm | sideways signed med cm | >13 deg s/walk | speed m/s | target met |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 12:18 | v31_strait_feet_13514k.zip | nominal | 11/16 | 4 | 3.7 | 16.2 | +8.8 | 0.14 | 0.073 | no: nominal: completed 11/16; nominal: sideways at 30 s 16.2 cm; nominal: footprint line 3.7 deg; weakR: completed |
| 0 | 12:18 | v31_strait_feet_13514k.zip | weakR | 10/16 | 5 | 7.9 | 17.5 | -17.5 | 0.16 | 0.072 | no: nominal: completed 11/16; nominal: sideways at 30 s 16.2 cm; nominal: footprint line 3.7 deg; weakR: completed |
