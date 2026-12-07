# C91 postmortem: c91_200k vs c91_0k (simulation only; evaluation and replay only)

**What was not touched:**
- Nothing was trained, and T90_FINAL was not read.
- The checkpoints are frozen and hash-checked: c91_200k matches its selection record.
- The controller is unchanged, the hardware profile is the existing baseline, and scoring follows the original rules.
- Existing models, logs and videos are untouched.

**Tools:** `t91/postmortem_c91.py` and `t91/postmortem_video.py`. Data: `pairs.json`, `changed.json`, `summary.json`, `after_brake_rotation.json`, `regression_45_15.json`.

## 1. Matched outcomes, reconstructed
`results/C91_confirmation.json` saved only summary counts, not per-turn rows. I therefore re-ran the **same T91_CONFIRM pairs** with both frozen checkpoints:
- Offset 0; 30 seeds per cell at ±90° and 10 per cell at ±45° and ±15°.
- Every pair is matched on physics cell, seed and direction.

The simulator is deterministic, so this is a reproduction of the original episodes, not a fresh development replay. It matches the record exactly:
- 316 scored ±90° turns (44 non-standable starts excluded).
- Step 0: 152 successes (left 75, right 77). C91: 149 (left 74, right 75).
- **34 gained, 37 lost.**
- Every 45° and 15° per-direction count also matches.

**Gains** (34: 15 left, 19 right). Step-0 failure → C91 success:

| Step-0 failure (deciding criterion) | Left | Right | Deciding phase |
|---|---|---|---|
| Heading miss, undershoot | 7 | 8 | slowing 9, before braking 3, touchdown→hold 2, mixed 1 |
| Heading miss, overshoot | 4 | 4 | slowing 6, before braking 2 |
| Hold failure, foot slide | 2 | 3 | slide began before hold entry, 5 |
| Protective stop: heading 3, gyro 2, tilt 1 | 2 | 4 | before braking 4, touchdown→hold 2 |

**Losses** (37: 16 left, 21 right). Step-0 success → C91 failure:

| C91 failure (deciding criterion) | Left | Right | Deciding phase |
|---|---|---|---|
| Heading miss, overshoot | 3 | 7 | slowing 7, before braking 2, touchdown→hold 1 |
| Heading miss, undershoot | 8 | 2 | slowing 6, touchdown→hold 4 |
| Hold failure: slide 9, yaw 1, tilt 1 | 4 | 7 | all 11 mixed: the slide began before hold entry |
| Protective stop, tilt | 1 | 5 | before braking 4, touchdown→hold 2 |

**How the deciding phase is assigned:**
- **Heading misses:** I split the final error into four parts: the error at braking start, the turn from braking to the final touchdown, the turn from touchdown to HOLD_HOME, and the hold yaw. The deciding phase is the part that pushed the failed run furthest past 3° relative to the run that succeeded.
- **Mixed:** two phases contributed within 25% of each other.
- **Hold failures:** labelled "mixed" when the planted foot had already slid at least 1 mm between touchdown and hold entry.

**First meaningful difference.** In all 71 changed pairs, the trajectories first separate **before braking**:
- The separation shows as torso position more than 5 mm apart, heading more than 1° apart, or tilt more than 1° apart.
- The result is still decided later, mostly during slowing.

**Joint response order** (same clock, 1° thresholds):

| | Gains | Losses |
|---|---|---|
| Body motion first (servo targets still within 1°) | 25 | 19 |
| Joint angle diverged while the targets were within 1° | 6 | 15 |
| Servo target diverged first | 2 | 3 |
| Cannot separate (within one tick) | 1 | 0 |

- **What this means:** the policies' sub-degree target differences accumulate through contact dynamics. A changed command rarely leads.
- **Traces cannot separate** servo lag from a load difference when the targets are still within 1°.
- **First joints to exceed 1° of target difference:** hip pitch (36 cases) and ankle (23).

## 2. Braking, landing and hold
Each controller is aligned to the turn command, with its own marks: braking start, final touchdown, HOLD_HOME and the end of the 5 s hold.

**Paired medians, C91 minus step 0:**

| | Gains | Losses |
|---|---|---|
| Heading error at braking | +0.15° | +0.02° |
| Rotation rate at braking | −0.8°/s | −0.8°/s |
| Turned from braking to touchdown | +0.03° | +0.49° |
| Turned from braking to hold | +0.41° | +0.41° |
| Final error | +0.83° | +0.19° |
| Slide from touchdown | +0.5 mm | +0.7 mm |
| Torso drift from touchdown | +0.8 mm | +0.4 mm |
| Braking time | −0.02 s | +0.02 s |
| Hold entry time | −0.02 s | +0.00 s |

**The changed turns are marginal.** Step-0 gains ended at a median of −3.1°, and C91 losses at +0.2°. Differences under 1° move them across the 3° line.

**After braking, the heading keeps changing by several degrees in both directions.** All ±90° turns:

| Controller, direction | Turn after braking (p10 / p50 / p90) | SD | Rotated back > 2° | Carried on > 2° | Correlation with rate at braking |
|---|---|---|---|---|---|
| Step 0, left | −4.2 / +0.3 / +3.1° | 3.0 | 30 | 25 | −0.15 |
| Step 0, right | −2.9 / +0.5 / +3.5° | 2.9 | 21 | 30 | +0.02 |
| C91, left | −4.1 / +0.3 / +2.7° | 2.7 | 34 | 24 | +0.02 |
| C91, right | −3.4 / +0.8 / +4.3° | 3.2 | 20 | 37 | −0.02 |

- By contrast, the error at braking has an SD of only 1.7–1.8°, and the final error 2.9–3.4°.
- The rotation rate at braking does not predict the after-braking turn, which is why rate-aware braking failed earlier.
- **Overshoot and undershoot, all ±90° turns** (step 0 → C91):
  - Overshoot misses: right 17 → 22, left 13 → 9.
  - Undershoot misses: left 31 → 30, right 21 → 18.

**Landing:**
- Final-touchdown foot placement differs between the two controllers by a median of 30 mm (p90 94 mm) on changed pairs. The paths had already separated.
- Stance width is unchanged (−2 to −3 mm).
- In both controllers the planted feet slide 4–6 mm from the final touchdown (median), mostly before hold entry, and the torso drifts about 13 mm from touchdown.
- **Hold failures are near-threshold:** the scored slide in the failed run is 3.2–4.8 mm against the 3 mm limit, and it is the tail of a slide that began at touchdown. Tracking slide from touchdown shows no landing improvement in C91: median +0.5 to +0.7 mm worse.

## 3. Videos
Each case is in `videos/<case>/`. There are two synchronized MP4s, both played at full speed followed by a quarter-speed replay from 1 s before to 1.5 s after the watch time:
- `_motion.mp4`: both robots, front and side views, the top-down arc, heading, rotation rate, and feet and torso.
- `_joints.mp4`: all eight joints, target dashed and actual solid, with the first relevant joint outlined.

Each case also has two CSVs, one per controller. Units are in the column names; `pi_` columns are Pi-observable signals and `sim_` columns are simulation-only. A `case.json` records seed, cell, direction, outcomes and marks. The cases come from the most common pattern in each direction:

| Case | Physics, seed, turn | Step 0 → C91 | Watch | What changes first |
|---|---|---|---|---|
| `gain_left` | rand, 702001004, left 90° | heading miss −3.7° → success −2.8° | **t = 7.5 s** | Step 0 starts braking at 7.46 s, 2.2° short, then rotates back 1.7° while stepping to a stop. C91 walks 0.3 s longer and loses only 0.2° after braking. |
| `gain_right` | grip_high, 702003022, right 90° | heading miss −6.9° → success −2.5° | **t = 7.6 s** | Step 0 brakes at 7.58 s at 13°/s and then rotates back 4.4° before touchdown. C91 keeps walking slowly until 9.04 s, brakes at 4.5°/s and loses 0.3°. |
| `loss_left` | grip_low, 702002011, left 90° | success −2.6° → heading miss −5.2° | **t = 7.0 s** | Step 0 brakes at 6.88 s already 0.5° past the target and rotates back 3.2°. C91 brakes at 7.42 s, 1.3° past and still turning at 15°/s, then rotates back 6.1°. |
| `loss_right` | nominal, 702000004, right 90° | success +1.2° → heading miss +4.3° | **t = 7.8 s** | Both brake at about 7.75 s. C91 is 1.3° past the target at 25°/s and carries 2.9° further, against 0.9° for step 0. |

**Watch time:** on the shared clock, the first moment after the earlier braking onset when the heading difference between the controllers has changed by more than 0.5° from its value at that onset.
- The quarter-speed replay is centred on it.
- The earlier, sub-threshold body divergence (always before braking) is recorded in `case.json` as `t_body_sep`.

**Map caveat (corrected after the stop-phase probe):** the top-down map is zoomed to the actual paths. An earlier version of this note said the "30 cm arc" controller ends only about 10 cm from its start. That was wrong as a general statement: it came from the `loss_left` grip_low case, which ended at (95, 5) mm. Across 178 baseline ±90° turns (`results/stop_probe/arc_geometry.json`), the median displacement is 329 mm against a 424 mm chord, and the median endpoint error is 124 mm.

These four cases show the heading pattern, which is the most common one. The other common loss pattern is 9 slide hold failures; it is in `changed.json` but has no video.

## 4. The 15°/45° regression check
The rule as implemented (`t91_select.py`) is `regression_45_15_ok = all(trained[A]['both'].success_rate >= step0[A]['both'].success_rate - 0.05 for A in (45, 15))`.
- It **pools left and right**.
- It tests success rate only. There is no stop criterion at 45° or 15° in the confirmation.

| Angle | Direction | Metric | Step 0 | C91 | Denominator | Threshold | Pass |
|---|---|---|---|---|---|---|---|
| 15° | **pooled (tested)** | success rate | 50/100 = 0.50 | 43/100 = 0.43 | 100 | ≥ 0.50 − 0.05 = 0.45 | **FAIL** |
| 15° | left (contributes) | success | 25/50 | 22/50 | 50 | not tested separately | — |
| 15° | right (contributes) | success | 25/50 | 21/50 | 50 | not tested separately | — |
| 45° | pooled (tested) | success rate | 48/100 = 0.48 | 53/100 = 0.53 | 100 | ≥ 0.43 | pass |
| 45° | left / right | success | 24/50, 24/50 | 25/50, 28/50 | 50 | not tested separately | — |

**What drove the 15° failure** (pooled 43 vs 50):
- Matched 15° pairs: 9 successes lost, 2 gained.
  - Left: 4 successes became heading misses.
  - Right: 2 became heading misses, 2 slide hold failures and 1 a stop.
- Totals at 15°, step 0 → C91: stops 5 → 7, heading misses 33 → 37, hold failures 12 → 13.

## Verdict
- **Gains:** mostly step-0 heading misses that were only just over 3°. They were rescued because C91's heading changed differently while stepping to a stop: 15 of 34 decided during slowing, 23 of 34 heading misses overall.
- **Losses:** the same mechanism in reverse:
  - 20 C91 heading misses: right turns carried on past the target, and left turns rotated back.
  - 11 near-threshold slide hold failures whose slide began at touchdown.
  - 6 tilt stops, 5 of them on right turns.
- **Net effect:** C91 changed which marginal turns pass, not how accurate the stop is. The after-braking heading change keeps the same spread (SD 2.7–3.2° vs 2.9–3.0°). Every changed pair diverged before braking through sub-degree command differences, so a 3° tolerance makes outcomes sensitive to small perturbations.
- **Supported follow-up: evaluation only, policy frozen.** A stop-phase heading probe:
  - Vary the post-braking step-in-place (`inplace_s` 1.0 → 0 / 0.3 / 0.6, with and without the fade).
  - Measure the after-braking heading change and its SD, left and right, on fresh development seeds.
  - That phase adds most of the error, and nothing measured at braking predicts it.
