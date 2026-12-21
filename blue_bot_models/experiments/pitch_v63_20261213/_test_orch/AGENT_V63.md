# V63 preparation for the physical test (12-13, simulation + export only)

Both models are exported regardless of the simulation result (standing rule).

| model | bundle | which checkpoint | sha256 | export parity |
|---|---|---|---|---|
| V63.1 (v63_1_pitch_10) | v19_sess_v63_1_pitch_10_32k | selected (beat V60.2 in selection) | 82af132822c1 | 2.8e-07 |
| V63.2 (v63_2_pitch_11) | v19_sess_v63_2_pitch_11_147k | best trained checkpoint (none replaced V60.2 in selection) | 39543b09abdc | 3.0e-07 |

## Stop_and_Stand and walking restart: session check on rug (2 starts per robot) - walk 10 s, stop, hold 3 s, restart 5 s, stop, hold 2 s

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V63.1 (g1_32k) | nominal | 2/2 | 2 | 2/2 | 2/2 |
| V63.2 (g0_147k) | nominal | 2/2 | 2 | 2/2 | 2/2 |
| V60.2 parent g1_2162k | nominal | 2/2 | 2 | 2/2 | 2/2 |
| V62.1 g0_6858k | nominal | 2/2 | 2 | 2/2 | 2/2 |
| V62.2 g1_5036k | nominal | 1/2 | 1 | 1/1 | 1/2 |

## Stop_and_Stand and walking restart: session check on parquet (2 starts per robot) - launch 5 s, walk, stop, hold, restart, stop, hold

| walker | robot | first walk ok | stopped + standing | restart ok of reached | whole sequence |
|---|---|---|---|---|---|
| V63.1 (g1_32k) | nominal | 2/2 | 1 | 1/2 | 0/2 |
| V63.1 (g1_32k) | weakR | 1/2 | 1 | 1/1 | 1/2 |
| V63.2 (g0_147k) | nominal | 1/2 | 1 | 1/1 | 1/2 |
| V63.2 (g0_147k) | weakR | 1/2 | 1 | 1/1 | 1/2 |
| V60.2 parent g1_2162k | nominal | 2/2 | 1 | 1/2 | 0/2 |
| V60.2 parent g1_2162k | weakR | 1/2 | 1 | 1/1 | 1/2 |
| V62.1 g0_6858k | nominal | 2/2 | 2 | 2/2 | 2/2 |
| V62.1 g0_6858k | weakR | 1/2 | 1 | 1/1 | 1/2 |
| V62.2 g1_5036k | nominal | 1/2 | 1 | 1/1 | 1/2 |
| V62.2 g1_5036k | weakR | 1/2 | 1 | 1/1 | 1/2 |
