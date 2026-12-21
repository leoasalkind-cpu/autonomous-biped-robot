# V60 preparation for the physical test (12-12, simulation + export only)

| model | bundle | sha256 | export parity |
|---|---|---|---|
| v60_2_pitch_8_13 | v19_sess_v60_2_pitch_8_13_2162k | e4fa0854a114 | 2.8e-07 |
| v60_3_pitch_10_13 | v19_sess_v60_3_pitch_10_13_3104k | 3af4be56bf66 | 2.8e-07 |
| v60_5_pitch_8_13 | v19_sess_v60_5_pitch_8_13_1400k | c1e8ec6384e3 | 3.1e-07 |
| v60_6_pitch_10_13 | v19_sess_v60_6_pitch_10_13_2200k | 4feac58f6773 | 2.9e-07 |

## Stopping capabilities: session launch check (parquet, 32 starts per robot)

| walker | robot | first launch ok (5 s) | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| v60_2_pitch_8_13 (g1_2162k) | nominal | 30/32 | 28 | 28/30 | 27/32 |
| v60_2_pitch_8_13 (g1_2162k) | weakR | 28/32 | 27 | 26/27 | 26/32 |
| v60_3_pitch_10_13 (g0_3104k) | nominal | 30/32 | 28 | 28/28 | 28/32 |
| v60_3_pitch_10_13 (g0_3104k) | weakR | 29/32 | 28 | 28/28 | 28/32 |
| v60_5_pitch_8_13 (g0_1400k) | nominal | 29/32 | 26 | 23/26 | 23/32 |
| v60_5_pitch_8_13 (g0_1400k) | weakR | 29/32 | 27 | 24/27 | 24/32 |
| v60_6_pitch_10_13 (g0_2200k) | nominal | 27/32 | 26 | 26/26 | 26/32 |
| v60_6_pitch_10_13 (g0_2200k) | weakR | 26/32 | 26 | 24/26 | 24/32 |
| parent v50_8 g0_7200k | nominal | 31/32 | 28 | 28/29 | 27/32 |
| parent v50_8 g0_7200k | weakR | 28/32 | 27 | 26/27 | 26/32 |
| parent v41.2 ln_40800k | nominal | 28/32 | 27 | 24/27 | 24/32 |
| parent v41.2 ln_40800k | weakR | 27/32 | 26 | 25/26 | 25/32 |
