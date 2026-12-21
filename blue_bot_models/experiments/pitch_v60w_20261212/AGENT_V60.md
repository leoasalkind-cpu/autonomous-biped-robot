# V60 preparation for the physical test (12-12, simulation + export only)

| model | bundle | sha256 | export parity |
|---|---|---|---|
| v60_7_pitch_6_13 | v19_sess_v60_7_pitch_6_13_2025k | 4333a83dfeef | 2.7e-07 |
| v60_8_pitch_8_13 | v19_sess_v60_8_pitch_8_13_1000k | 9e5c2b1d70db | 3.2e-07 |
| v60_9_pitch_10_13 | v19_sess_v60_9_pitch_10_13_1454k | 0c2d5e6a86aa | 2.8e-07 |

## Stopping capabilities: session launch check (parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| v60_7_pitch_6_13 (g0_2025k) | nominal | 25/32 | 24 | 24/24 | 24/32 |
| v60_7_pitch_6_13 (g0_2025k) | weakR | 26/32 | 24 | 23/24 | 23/32 |
| v60_8_pitch_8_13 (g0_1000k) | nominal | 27/32 | 26 | 26/26 | 26/32 |
| v60_8_pitch_8_13 (g0_1000k) | weakR | 26/32 | 24 | 24/24 | 24/32 |
| v60_9_pitch_10_13 (g1_1454k) | nominal | 25/32 | 23 | 23/23 | 23/32 |
| v60_9_pitch_10_13 (g1_1454k) | weakR | 27/32 | 25 | 25/25 | 25/32 |
| parent w6000k checkpoint_6000k | nominal | 27/32 | 26 | 26/26 | 26/32 |
| parent w6000k checkpoint_6000k | weakR | 26/32 | 24 | 23/24 | 23/32 |
