# turn_90_v1 post-training review (simulation only)

Evaluation only: nothing was trained. T90_FINAL was not read, and the integrity check afterwards was ALL MATCH.

- **Tool:** `t90/review_runs.py`.
- **Replay seeds:** T90_DEV offset 600, booked in the ledger as "post-training review". This gives 20 seeds × 6 cells × L/R at ±90°, and 10 seeds × 6 cells × L/R at ±45° and ±15°. Every checkpoint ran the same pairs in the same worker.
- **Reward audit seeds:** T90_TRAIN, worker ids 33–39. Training used workers 0–6.
- **Raw data:** `P90_replay.json`, `C90_replay.json` (plus their `_rows.json` files), `P90_reward.json`, `C90_reward.json`.

## Checkpoints compared

No trained checkpoint was eligible in either branch, so there is no "best eligible trained" checkpoint. The nearest-eligible checkpoint is the one with a single violation and the higher success.

| Role | P90 | C90 |
|---|---|---|
| Step 0 (selected) | p90_0k | c90_0k |
| Raw-best trained (selection re-evaluation) | p90_200k | c90_700k |
| Nearest-eligible trained | p90_100k | c90_300k |
| Last checkpoint | p90_3000k | c90_2000k |

## Why each lost to step 0 (selection: T90_SELECT offset 100, 80 turns at ±90°)

**p90_200k**
- Success 58/80, a tie with step 0.
- Ineligible on two counts:
  - ±90° stops: 14 > 13.6 (step 0's 12 + 0.02 × 80).
  - 15° success: 31/40 < 32/40 (step 0's 36/40 − 0.10).
- Had it been eligible, the tie-break on fewer ±90° stops (14 vs 12) would still have chosen step 0.

**p90_100k**
- Success 55/80.
- One violation: ±90° stops 14 > 13.6.

**c90_700k**
- Success 46/80, one more than step 0.
- Ineligible on three counts:
  - ±90° stops: 9 > 8.6.
  - 15° success: 19/40 < 20/40.
  - 15° stops: 5 > 3.

**c90_300k**
- Success 44/80.
- One violation: 15° success 19/40 < 20/40.

## Matched DEV replay

The ±90° pairs give 172 standable turns per checkpoint, 86 per direction. The other 68 of the 240 starts were not standable, and they are the same starts for every checkpoint.

**P90**

| Checkpoint | ±90° success L / R | ±90° stops | 45° success / stops (86) | 15° success / stops (86) |
|---|---|---|---|---|
| p90_0k | 58 / 60 (69 %) | 19 | 60 / 8 | 58 / 6 |
| p90_200k | 57 / 58 | 18 | 59 / 7 | 59 / 6 |
| p90_100k | 59 / 61 | 18 | 61 / 7 | 59 / 6 |
| p90_3000k | 54 / 53 | 26 | 59 / 10 | 54 / 10 |

**C90**

| Checkpoint | ±90° success L / R | ±90° stops | 45° success / stops (86) | 15° success / stops (86) |
|---|---|---|---|---|
| c90_0k | 47 / 45 (53 %) | 20 | 47 / 5 | 38 / 6 |
| c90_700k | 45 / 36 | 16 | 41 / 4 | 42 / 6 |
| c90_300k | 42 / 39 | 16 | 42 / 2 | 44 / 5 |
| c90_2000k | 40 / 37 | 23 | 44 / 7 | 39 / 4 |

**Where the outcome changed, step 0 → trained, paired at ±90°**
- **P90 (p90_200k):**
  - 13 turns went success → hold fail, and 9 went hold fail → success. Nearly every flip is at the 5 s hold, from foot slide.
  - At the braking point the heading was 85.7° vs 85.0° and the rate 0.5°/s in both.
  - The heading error at HOLD_HOME was +0.2° vs +0.1°, and the median turn time 28.8 s vs 28.3 s.
- **C90 (c90_700k):**
  - 20 turns went success → heading miss, and 9 went heading miss → success. The losses are in the braking phase.
  - Braking starts at about 89.3° in both, but the rotation rate there rose from 15.1°/s to 17.8°/s.
  - Misses are marginal: the median is 3.3° off, split between overshoot (17 → 21) and undershoot (26 → 33).

**Determinism and identical-input check**
- Step 0 run twice gave identical results on 12 of 12 pairs in each branch.
- Recomputing step 0 on its own recorded inputs differed by 0.0.

## Different actions on identical recorded inputs

Units are residual action units; the residual bound is K = 0.3. The ±90° step-0 episodes gave 273k learner calls for P90 and 102k for C90.

| | Mean \|Δ\| vs step 0 | Step-0 residual mean \|·\| | Calls differing > 0.01 | Max \|Δ\| |
|---|---|---|---|---|
| p90_200k | 0.0075 (21 % of residual) | 0.035 | 95 % | 0.05 |
| p90_100k | 0.0050 | | 59 % | 0.03 |
| p90_3000k | 0.033 (≈ whole residual) | | 100 % | 0.19 |
| c90_700k | 0.015 (45 %) | 0.034 | 100 % | 0.09 |
| c90_300k | 0.0098 | | 99 % | 0.06 |
| c90_2000k | 0.026 | | 100 % | 0.16 |

- The difference is the same size in the start, sustain and brake phases.
- The C90 steering channel barely changed (Δ ≈ 0).
- **Closed loop:** joint targets first separate by more than 0.5° in the start phase, at a median of 1.6 s for P90 and 0.06 s for C90. Headings first separate by more than 1° at a median of 3.1 s (P90) and 0.8 s (C90).

## Reward audit (training environment, deterministic actions)

Return at ±90°, by outcome:

| | Success | Protective stop | Shaping per tick |
|---|---|---|---|
| P90 step 0 | −1115 (1496 ticks) | −406 (598 ticks) | −0.69 |
| P90 3000k | −969 | −290 | −0.56 |
| C90 step 0 | −332 (532 ticks) | −207 (260 ticks) | −0.63 |
| C90 2000k | −192 | −158 | −0.37 |

- A protective stop always returns more than a success. The whole terminal term for a success averages only +1 (P90) and +6.5 (C90), against −100 for a stop and about −0.6 per tick for carrying on.
- Training improved the return by cutting the per-tick costs, not by succeeding more:
  - P90 training-log return went from −996 to −620 while training success fell from 0.78 to 0.64 and the unsafe rate rose from 0.13 to 0.19.

## Why both plateau stops fired at half budget

- **When each best was set:**
  - P90's best gate was gate 2 (200k): 20/28, against 16/28 at step 0.
  - C90's best gate was gate 3 (300k): 12/28, against 11/28.
- **Why nothing beat it:** a new best had to be strictly higher. p90_2300k tied at 20/28 and did not reset the counter.
- **The stop condition:** "15 gates since the best" was met from gate 17 (P90) and gate 18 (C90). The only thing holding it back was the "after 50 % of budget" floor, so the stop fired at the first gate past half: 3,000,004 steps and 2,000,005 steps. Each gate lands slightly past the 100k mark because a rollout is 7 × 1,024 = 7,168 steps.
- **The early bests were noise:**
  - One gate is 28 turns, so one standard error is about ±9 points.
  - Neither best held up on fresh seeds: p90_200k scored 58/80, the same as step 0, and c90_300k scored 44/80, against 45/80 for step 0.
