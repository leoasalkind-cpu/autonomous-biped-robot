# V62 preparation for the physical test (12-12, simulation + export only)

| model | bundle | sha256 | export parity |
|---|---|---|---|
| v62_1_pitch_13 | v19_sess_v62_1_pitch_13_6858k | 0799ebd7140d | 2.8e-07 |
| v62_2_pitch_14 | v19_sess_v62_2_pitch_14_5036k | ba006292d997 | 2.9e-07 |

## Stopping capabilities: session launch check (parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| v62_1_pitch_13 (g0_6858k) | nominal | 31/32 | 29 | 29/30 | 29/32 |
| v62_1_pitch_13 (g0_6858k) | weakR | 27/32 | 26 | 26/26 | 26/32 |
| v62_2_pitch_14 (g1_5036k) | nominal | 29/32 | 28 | 28/28 | 27/32 |
| v62_2_pitch_14 (g1_5036k) | weakR | 29/32 | 29 | 28/29 | 27/32 |
| V60.2 parent g1_2162k | nominal | 30/32 | 28 | 28/30 | 27/32 |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 26/27 | 26/32 |
