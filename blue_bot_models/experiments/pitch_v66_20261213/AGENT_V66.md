# V66 preparation for the physical test (12-13, simulation + export only)

Both models are exported regardless of the simulation result (standing rule).

| model | bundle | which checkpoint | sha256 | export parity |
|---|---|---|---|---|
| V66.1 (v66_1_band_8_12) | v19_sess_v66_1_band_8_12_1000k | selected (beat V60.2 in selection) | e9aae6bebdb4 | 3.0e-07 |
| V66.2 (v66_2_band_8_12_strong) | v19_sess_v66_2_band_8_12_strong_1000k | best trained checkpoint (none replaced V60.2 in selection) | 4ee9f192a803 | 2.6e-07 |

## Stop_and_Stand and walking restart: session check on rug (32 starts per robot) - walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V66.1 (g0_1000k) | nominal | 29/32 | 29 | 28/29 | 27/32 |
| V66.2 (g0_1000k) | nominal | 29/32 | 29 | 28/29 | 27/32 |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 29/30 | 28/32 |
| V63.1 g0_5200k | nominal | 29/32 | 29 | 29/29 | 28/32 |

## Stop_and_Stand and walking restart: session check on parquet (32 starts per robot) - launch 5 s, walk, stop, hold, restart, stop, hold

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V66.1 (g0_1000k) | nominal | 29/32 | 27 | 27/28 | 27/32 |
| V66.1 (g0_1000k) | weakR | 27/32 | 27 | 26/27 | 26/32 |
| V66.2 (g0_1000k) | nominal | 31/32 | 30 | 29/31 | 29/32 |
| V66.2 (g0_1000k) | weakR | 27/32 | 27 | 27/27 | 27/32 |
| V60.2 parent g1_2162k | nominal | 30/32 | 28 | 28/30 | 27/32 |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 26/27 | 26/32 |
| V63.1 g0_5200k | nominal | 30/32 | 27 | 27/29 | 26/32 |
| V63.1 g0_5200k | weakR | 28/32 | 27 | 26/27 | 25/32 |
