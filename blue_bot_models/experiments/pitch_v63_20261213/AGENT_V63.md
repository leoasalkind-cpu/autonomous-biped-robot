# V63 preparation for the physical test (12-13, simulation + export only)

Both models are exported regardless of the simulation result (standing rule).

| model | bundle | which checkpoint | sha256 | export parity |
|---|---|---|---|---|
| V63.1 (v63_1_pitch_10) | v19_sess_v63_1_pitch_10_5200k | selected (beat V60.2 in selection) | 80d7845ab403 | 2.8e-07 |
| V63.2 (v63_2_pitch_11) | v19_sess_v63_2_pitch_11_5427k | selected (beat V60.2 in selection) | 75936f9406e2 | 3.2e-07 |

## Stop_and_Stand and walking restart: session check on rug (32 starts per robot) - walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V63.1 (g0_5200k) | nominal | 29/32 | 29 | 29/29 | 28/32 |
| V63.2 (g0_5427k) | nominal | 29/32 | 29 | 28/29 | 27/32 |
| V60.2 parent g1_2162k | nominal | 30/32 | 30 | 29/30 | 28/32 |
| V62.1 g0_6858k | nominal | 29/32 | 29 | 28/29 | 27/32 |
| V62.2 g1_5036k | nominal | 28/32 | 28 | 27/28 | 25/32 |

## Stop_and_Stand and walking restart: session check on parquet (32 starts per robot) - launch 5 s, walk, stop, hold, restart, stop, hold

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V63.1 (g0_5200k) | nominal | 30/32 | 27 | 27/29 | 26/32 |
| V63.1 (g0_5200k) | weakR | 28/32 | 27 | 26/27 | 25/32 |
| V63.2 (g0_5427k) | nominal | 29/32 | 26 | 26/27 | 26/32 |
| V63.2 (g0_5427k) | weakR | 29/32 | 28 | 27/28 | 27/32 |
| V60.2 parent g1_2162k | nominal | 30/32 | 28 | 28/30 | 27/32 |
| V60.2 parent g1_2162k | weakR | 28/32 | 27 | 26/27 | 26/32 |
| V62.1 g0_6858k | nominal | 31/32 | 29 | 29/30 | 29/32 |
| V62.1 g0_6858k | weakR | 27/32 | 26 | 26/26 | 26/32 |
| V62.2 g1_5036k | nominal | 29/32 | 28 | 28/28 | 27/32 |
| V62.2 g1_5036k | weakR | 29/32 | 29 | 28/29 | 27/32 |
