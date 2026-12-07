# Confirming BOTH, and a later distance backstop (simulation only, evaluation only)

**Setup**
- Nothing was trained or deployed. T90_FINAL was not read. Policies (c91_0k arc, p90 pivot) frozen. Hardware profile: the existing baseline.
- **Code:** `t91/brake_confirm.py`, `t91/brake_confirm_media.py` (reuses `lead_odo_probe` / `lead_odo_videos`). No frozen file was edited.

**Order of work:**
1. Decision rule frozen: `decision_rule.json`, sha256 `5611f0bc…`.
2. Integrity: `integrity.json`. BOTH reproduced the lead_odo_probe BOTH outcomes exactly on 18 already-booked turns. Calibration hash unchanged (`f2f25e88…`).
3. Backstop variant screened and frozen on fresh T91_DEV offset 220: `screen.json`.
4. Confirmation on fresh offset 310:
   - 40 seeds per cell × 6 cells × left / right at ±90°: 386 standable attempts per version;
   - 20 per cell at ±45° and ±15°: 194 each.
   - Identical seeds for all versions; early stops counted.

## Is the distance backstop a safety limit? No, it is a completion rule
- **Where it lives:** `extra_m` (default 0.15 m) is a turn_90_v1 arc-controller setting (`t90_controllers.py:44`). It only sets the walking goal distance to the commanded distance + `extra_m` (`:61`), "so a turn that cannot reach the heading still stops".
- **What the safety layer checks:** tilt 15°, rotation rate, the 20° heading stop, fall, impact, the watchdog, joint limits, the ankle floor and stall-lag. None of these read it.
- **No floor limit:** the plant has no floor-distance limit. The 5 m `max_distance_m` is a command-acceptance limit.
- **What I changed:** only `extra_m`, bounded to at most 0.35 m. Every safety limit is unchanged.

**Screen** (offset 220, 190 attempts each at ±90°; rule fixed in advance):

| | BOTH (0.15 m) | 0.25 m | 0.35 m |
|---|---|---|---|
| Success / stops | 137 / 27 | 132 / 28 | 131 / 28 |
| Braking: heading / backstop | 58 / 107 | 154 / 10 | 161 / 3 |
| Pivots | 177 | 120 | 124 |
| Eligible | – | yes | no: success below 137 − 5.7 |

→ **Frozen: BOTH_X = BOTH with `extra_m` 0.25 m.** It allows at most 10 cm more walking, by odometry, before the backstop.

## Results at ±90° (primary)
| | BASE L / R | BOTH L / R | BOTH_X L / R |
|---|---|---|---|
| **Success** (of 193 each) | 124 / 132 (**256**) | 140 / 130 (**270**) | 132 / 135 (**267**) |
| **Protective stops** | 37 / 41 (**78**) | 29 / 26 (**55**) | 30 / 26 (**56**) |
| – walking / stopping / correction (wait, hold: 0) | 28/6/3 · 34/6/1 | 25/1/3 · 20/4/2 | 27/1/2 · 20/4/2 |
| Heading misses / hold failures | 23 / 9 · 10 / 10 | 12 / 12 · 20 / 17 | 17 / 14 · 21 / 11 |
| **Why braking fired: heading / backstop / none (stopped first)** | 159/6/28 · 153/6/34 | 68/100/25 · 72/101/20 | 155/11/27 · 160/13/20 |
| Heading at braking, median | 89.4° · 89.4° | 86.7° · 86.5° | 89.1° · 89.4° |
| Arc covered at braking | 71 % · 71 % | 94 % · 89 % | 99 % · 93 % |
| Endpoint error before → after correction (all turns) | 133 → 135 · 129 → 129 mm | 88 → 91 · 89 → 90 mm | 93 → 97 · 90 → 92 mm |
| Endpoint error before → after, turns where the correction fired | 152 → 157 · 149 → 146 mm | 86 → 98 · 102 → 117 mm | 89 → 96 · 100 → 110 mm |
| Corrections fired / physical pivots | 47/140 · 36/105 | 61/189 · 66/198 | 49/158 · 58/184 |
| **Scan-ready** (end of the qualifying 5 s hold), median / p90 | 16.8 / 24.4 · 16.9 / 23.5 s | 18.1 / 29.9 · 18.1 / 29.2 s | 18.4 / 26.0 · 18.5 / 29.6 s |
| Floor space: torso + feet bounding box / swept area, median | 973 / 1291 · 1025 / 1287 cm² | 1444 / 1536 · 1490 / 1535 cm² | 1512 / 1575 · 1524 / 1584 cm² |
| Clearance radius from the start, median / p90 | 442 / 519 · 440 / 525 mm | 539 / 632 · 546 / 638 mm | 545 / 644 · 553 / 645 mm |
| \|final heading error\|, median / p95 | 0.98 / 3.79 · 1.36 / 3.16° | 1.08 / 3.38 · 1.24 / 4.12° | 1.08 / 3.66 · 1.37 / 4.21° |

**Where the time goes** (`time_space.png`; median for successful turns, seconds from the command):

| | Walk until braking | + stopping | + wait / correction | + 5 s hold = scan-ready | Pivots per success | Scan-ready: untriggered / triggered |
|---|---|---|---|---|---|---|
| BASE | 7.5 | 3.1 | 1.2 | 5.0 → **16.8** | 0.64 | 16.6 / 23.4 |
| BOTH | 9.1 | 3.0 | 1.0 | 5.0 → **18.1** | 1.06 | 18.1 / 25.0 |
| BOTH_X | 9.3 | 3.0 | 1.1 | 5.0 → **18.5** | 0.91 | 18.4 / 26.0 |

- **BOTH's extra 1.3 s over BASE is all walking.** It walks about 90 % of the arc instead of 71 %.
- **The space follows the same pattern.** BOTH uses about 45 % more bounding-box area and about 100 mm more clearance radius than BASE, because it actually goes round the corner instead of cutting it.

**Paired at ±90°** (gained / lost; left, right, pooled):

| | Successes | p | Stops removed / added | Pivots fewer / more | Scan-ready faster / slower | Coverage at braking | Endpoint reduction |
|---|---|---|---|---|---|---|---|
| BASE → BOTH | 34/18 · 24/26 · **58/44** | 0.10 | **37 / 14 (p = 0.0009)** | 54 / 99 | 32 / 179 (median −1.5 s) | **+0.20** | **41 mm** |
| BOTH → BOTH_X | 5/13 · 14/9 · **19/22** | 0.73 | 1 / 2 | 49 / 35 (p = 0.078) | 33 / 109 (median 0.0 s) | +0.02 | 0 mm |

**Regression checks at ±45° and ±15°** (194 attempts each):

| | ±45° BASE / BOTH / BOTH_X | ±15° BASE / BOTH / BOTH_X |
|---|---|---|
| Success | 147 / **161** / 162 | 155 / **168** / 167 |
| Stops | 17 / 13 / 13 | 19 / 9 / 9 |
| Braking on backstop | 15 / 22 / 10 | 3 / 3 / 1 |
| Endpoint after correction, median | 64 / 61 / 63 mm | 29 / 29 / 29 mm |
| Pivots | 164 / 186 / 176 | 133 / 188 / 185 |
| Scan-ready, median | 13.9 / 14.8 / 14.8 s | 10.7 / 10.9 / 10.9 s |
| Paired BASE → BOTH (gained / lost) | 23 / 9 (p = 0.01) | 20 / 7 (p = 0.01); stops 11 / 1 (p = 0.003) |
| Paired BOTH → BOTH_X | 2 / 1 | 0 / 1 |

At ±45° and ±15° the backstop rarely binds, so BOTH_X behaves like BOTH.

## Decision 1: did the original BOTH result replicate? REPLICATED (frozen rule)
| Test | Result | |
|---|---|---|
| R1 net successes ≥ 1 | +14 (58 / 44; p = 0.10, not significant on its own, as before) | pass |
| R2 fewer stops, p ≤ 0.05 | 55 vs 78; paired 37 / 14, p = 0.0009 | pass |
| R3 endpoint ≥ 20 mm better, coverage ≥ +0.10 | 90 vs 132 mm; +0.20 | pass |
| R4 neither direction 5 % worse | left +16, right −2 | pass |
| R5 ±45° / ±15° no regression | +14 / +13 successes, fewer stops | pass |

- **The original run's pattern repeats on fresh seeds.** BOTH has fewer protective stops (significant), a much better endpoint and arc coverage, and a non-significant success gain.
- **The costs replicate too:**
  - more corrections and pivots (387 vs 245 at ±90°);
  - scan-ready about 1.3 s later;
  - about 45 % more floor space and about 100 mm more clearance radius.
- **BOTH again mostly brakes on the backstop:** 201 of 341 braked turns.

## Decision 2: does the later backstop improve on BOTH? No: KEEP_BOTH (frozen rule)
| Test | Result | |
|---|---|---|
| S1 fewer pivots, p ≤ 0.05 | 342 vs 387; paired 49 fewer / 35 more, p = 0.078 | **fail** |
| S2 scan-ready ≥ 0.5 s sooner, p ≤ 0.05 | median paired change 0.0 s; faster in 33, slower in 109 | **fail** |
| G1 success | 267 vs 270 (19 / 22) | pass |
| G2 endpoint | 94 vs 90 mm | pass |
| G3 clearance | 548 / 645 vs 542 / 636 mm | pass |
| G4 stops | 56 vs 55 | pass |
| G5 direction | left −8, right +5 (limit 9.65) | pass |
| G6 ±45° / ±15° | 162 / 167 vs 161 / 168 | pass |

**What the later backstop does:**
- It does what it was designed to do: heading braking goes from 140 to 315 of 339 braked turns, and the heading at braking is 89.2° instead of 86.6°.
- That cuts corrections (107 vs 127) and pivots (342 vs 387).
- But the robot walks about 0.25 s longer before braking, which uses up the saved correction time. Median scan-ready is 18.5 vs 18.1 s.
- Successes are flat, and left turns lose 8.
- It is safe (every guard passes) but does not meet the frozen bar.

## Videos (`videos/<case>/`): BOTH (orange) vs BOTH_X (blue), one clock
Both cases were picked by the frozen rule.

**Each video shows:**
- **Motion video:**
  - front and side views
  - equal-scale top-down map: requested 30 cm circle, raw and smoothed torso paths, feet
  - marks: O first departure, B braking, D final touchdown, T trigger, H HOLD_HOME, **S scan-ready**
  - heading: true, Pi estimate and commanded
  - distance: walked vs odometry vs the distance the plan uses
  - distance from the circle
  - contact lanes, and an event lane with every pivot P1…Pn
- **Joints video:** all eight joints, target dashed vs measured solid.
- **Speed:** full speed, then quarter speed around the first braking start.
- **CSVs:** one per version.

| Case | BOTH | BOTH_X | Watch |
|---|---|---|---|
| `helps`: grip_low 700002324, right 90°. Pool: 19 gains, 14 of them backstop → heading braking | Backstop braking at 9.10 s with the heading short. Trigger at 13.1 s, **2 pivots**, **hold failure** (slid), +2.3° | Heading braking at 9.82 s, **no correction**, **success** +1.0°, scan-ready at 18.9 s, endpoint 30 mm (BOTH 74 mm) | t = 9.1–9.8 s: BOTH stops while BOTH_X keeps walking until the heading arrives |
| `hurts`: nominal 700000311, right 90°. Pool: 22 losses (heading miss 16, hold failure 5, walking stop 1) | Backstop braking at 9.10 s, success −0.8°, no correction, scan-ready 18.1 s, endpoint 39 mm | Heading braking at 9.82 s, then turns on to **+3.3°**. **Heading miss**: the Pi estimate read inside ±3°, so no correction fired. Endpoint 92 mm | The extra 0.7 s of walking carries the robot past the target heading |

**CSV caveat:** the odometry column shows the arc controller's odometry until the arc settles. During a correction it shows the pivot controller's own odometry, which restarts at 0.

## Recommendations
1. **BOTH replicated** on fresh seeds under the frozen rule:
   - significantly fewer protective stops;
   - about 40 mm better endpoint;
   - about 90 % of the arc covered;
   - no regression at ±45° / ±15°, where it is also better.

   It costs about 1.3 s to scan-ready, more corrections, and about 45 % more floor space. Of these three versions it remains the best candidate.
2. **The later backstop does not improve on BOTH.**
   - It makes heading braking the normal case and cuts pivots by about 12 %.
   - Neither primary test passes: pivots p = 0.08, scan-ready not sooner.
   - Keep BOTH with the original 0.15 m backstop.
3. **Physical deployment waits** until the real robot's odometry-vs-distance relation has been measured. The calibration is fitted to simulation only.
