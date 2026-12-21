# V131 tables: parent vs each strategy's best and final (simulation)

Standing start, 12 s, real-servo timing, trained speed governor. Each test ran on the ranking seeds (12,000,000; the bests were picked on these, which flatters them) and on fresh seeds (13,000,000; not used for picking). **Combined below = both sets.** Bests = the corrected ranking over all 4M checkpoints (`final_selection_all.md`). 4000k / 8000k are from before the 02:25 shared change (soft floor in 60 % of episodes, mu 0.9-2.2; after: 40 %, mu 0.9-2.0).

## Combined (ranking + fresh seeds)

| Walker | Hard floor mu 1.0 / 1.5 / 2.0 (of 192 each) | Hard total (of 576) | Soft mild / rug soft / rug thick (of 192 each) | Soft total (of 576) | Weak right hip (of 96) | Disturbance test, full runs (of 288) | Disturbances survived | Trips survived | Falls in first 2 s (hard) | End speed hard / rug (m/s sim) | Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parent `v130_b_20000k` | 170 / 178 / 167 | 515 | 173 / 96 / 13 | 282 | 88 | 128 | 76 % | 64 % | 15 | 0.412 / 0.336 | 0.620 |
| `v131_steps_24000k` **best** | 137 / 172 / 185 | 494 | 178 / 126 / 31 | 335 | 86 | 146 | 81 % | 70 % | 18 | 0.434 / 0.382 | 0.660 |
| `v131_steps_final_29430k` (final) | 134 / 168 / 170 | 472 | 172 / 125 / 17 | 314 | 84 | 136 | 79 % | 71 % | 38 | 0.399 / 0.347 | 0.625 |
| `v131_calm_8000k` **best** | 123 / 172 / 179 | 474 | 182 / 160 / 25 | 367 | 78 | 136 | 78 % | 73 % | 26 | 0.446 / 0.384 | 0.652 |
| `v131_calm_final_29408k` (final) | 136 / 166 / 177 | 479 | 177 / 137 / 5 | 319 | 83 | 142 | 80 % | 75 % | 30 | 0.425 / 0.380 | 0.636 |
| `v131_smooth_4000k` **best** | 154 / 175 / 187 | 516 | 189 / 166 / 42 | 397 | 85 | 146 | 79 % | 68 % | 20 | 0.358 / 0.327 | 0.706 |
| `v131_smooth_final_29556k` (final) | 141 / 176 / 173 | 490 | 175 / 141 / 64 | 380 | 86 | 123 | 75 % | 64 % | 12 | 0.332 / 0.302 | 0.661 |

The disturbance test is a push of 0.24 m/s at 3 s, a toe trip at 6 s, and a slip or leg sag at 9 s, at mu 1.5. Score = 0.25 hard + 0.35 soft + 0.10 weak + 0.30 disturbance (full-run shares of the combined runs).

## How the soft-floor runs ended (combined, all three soft floors, 576 runs each)

| Walker | Finished | Tip-over (tilt stop) | Breakage stop (hard impact or overloaded joint) | Hard-floor stops: tilt / breakage (of 576) | Impact p99 hard (body weights) |
|---|---|---|---|---|---|
| parent `v130_b_20000k` | 282 | 242 | 52 | 29 / 32 | 2.03 |
| `v131_steps_24000k` **best** | 335 | 193 | 48 | 12 / 70 | 2.05 |
| `v131_steps_final_29430k` (final) | 314 | 191 | 71 | 17 / 87 | 2.13 |
| `v131_calm_8000k` **best** | 367 | 176 | 33 | 18 / 84 | 2.04 |
| `v131_calm_final_29408k` (final) | 319 | 204 | 53 | 16 / 81 | 2.01 |
| `v131_smooth_4000k` **best** | 397 | 153 | 26 | 17 / 43 | 2.02 |
| `v131_smooth_final_29556k` (final) | 380 | 180 | 16 | 63 / 23 | 1.94 |

## Each set separately

| Walker | Set | Hard 1.0 / 1.5 / 2.0 (of 96) | Soft mild / rug soft / rug thick (of 96) | Weak (of 48) | Disturbance test |
|---|---|---|---|---|---|
| parent `v130_b_20000k` | rank | 81 / 86 / 82 | 84 / 41 / 2 | 41 | 42 of 96 |
| parent `v130_b_20000k` | fresh | 89 / 92 / 85 | 89 / 55 / 11 | 47 | 86 of 192 |
| `v131_steps_24000k` **best** | rank | 70 / 87 / 90 | 88 / 60 / 18 | 44 | 45 of 96 |
| `v131_steps_24000k` **best** | fresh | 67 / 85 / 95 | 90 / 66 / 13 | 42 | 101 of 192 |
| `v131_steps_final_29430k` (final) | rank | 61 / 81 / 81 | 86 / 57 / 9 | 40 | 40 of 96 |
| `v131_steps_final_29430k` (final) | fresh | 73 / 87 / 89 | 86 / 68 / 8 | 44 | 96 of 192 |
| `v131_calm_8000k` **best** | rank | 56 / 85 / 87 | 89 / 77 / 10 | 41 | 48 of 96 |
| `v131_calm_8000k` **best** | fresh | 67 / 87 / 92 | 93 / 83 / 15 | 37 | 88 of 192 |
| `v131_calm_final_29408k` (final) | rank | 68 / 83 / 84 | 89 / 66 / 2 | 39 | 41 of 96 |
| `v131_calm_final_29408k` (final) | fresh | 68 / 83 / 93 | 88 / 71 / 3 | 44 | 101 of 192 |
| `v131_smooth_4000k` **best** | rank | 77 / 88 / 94 | 96 / 82 / 17 | 42 | 51 of 96 |
| `v131_smooth_4000k` **best** | fresh | 77 / 87 / 93 | 93 / 84 / 25 | 43 | 95 of 192 |
| `v131_smooth_final_29556k` (final) | rank | 70 / 90 / 85 | 86 / 68 / 22 | 42 | 45 of 96 |
| `v131_smooth_final_29556k` (final) | fresh | 71 / 86 / 88 | 89 / 73 / 42 | 44 | 78 of 192 |
