# Early turning on the 30 cm arc at ±90°: heading lead, odometry, or both? (simulation only, evaluation only)

**Setup**
- Nothing was trained or deployed. T90_FINAL was not read. Hardware profile: the existing baseline. No frozen file was edited.
- **Reference:** c91_0k, the turn_90_v2 C90 arc controller at 0.30 m, and the multi-step correction (= R30 of `results/radius_probe`).
- **Code:** `t91/lead_odo_probe.py`, `t91/lead_odo_plots.py`, `t91/lead_odo_videos.py`.
- **Order of work:**
  1. Decision rule frozen: `decision_rule.json`, sha256 `6d431255…`.
  2. Integrity check: `integrity.json`. BASE reproduced radius_probe R30 exactly on 18 already-booked turns. CAL with a = 1, b = 0 reproduced BASE exactly on 6.
  3. Calibration fitted and frozen on fresh T91_DEV offset 880: `calibration.json`.
  4. Comparison on fresh offset 900, 40 seeds per cell × 6 cells × left/right. 402 scored attempts per version, early stops included, identical seeds for all four versions.

| Version | Heading plan (the walker's heading target) | Everything else |
|---|---|---|
| **BASE** | (odometry + **80 mm**) / R | reference |
| **LEAD** | (odometry + **30 mm**) / R. 30 mm is taken from the earlier lookahead probe, where it was the only lead passing all three tests at 45°; no new screening | identical |
| **CAL** | (**s_cal** + 80 mm) / R, with s_cal = 0.757 × odometry + 37 mm | identical; braking, its odometry gate and backstop, and the policy's odometry input keep **raw** odometry |
| **BOTH** | (s_cal + 30 mm) / R | identical |

All four use only Pi signals: the Pi's odometry (its own integral of the speed command × 1.19), a constant lead, and a fixed linear function. Walking speed, braking rule, step in place, correction and all protective limits are unchanged.

## 1. Measured before changing anything (BASE): `measure_baseline.png`
The same picture appears on the calibration block (204 turns) and the comparison block (402 turns). Medians below are from the comparison block.

| BASE, median | at the first sustained departure from the arc | at braking start |
|---|---|---|
| Time from the command | 2.8 s | 7.75 s |
| Arc covered (torso angle about the intended centre) | 15 % | 72 % |
| Pi odometry s | 66 mm | 439 mm |
| Actually walked (smoothed torso path length) s_act | 97 mm | 358 mm |
| **Odometry bias s − s_act** | **−26 mm (−32 %): underestimates** | **+73 mm (+20 %): overestimates** |
| Commanded heading / measured heading | 28.3° / 22.0° | 95.5° (incl. 5° overdrive) / 89.1° |
| Heading the arc prescribes for the distance walked (s_act / R) | 18.6° | 68.3° |
| Plan excess over that heading: lead part / odometry part | **+15.3° / −5.0°** | plan capped at 90° (315 of 352) |

**What this shows**
- **Already off the arc at the departure, the odometry is not overestimating.**
  - Early in the walk the Pi's odometry reads low: the commanded speed ramps up over 5 s, but the walker moves faster than the command at first.
  - The heading plan runs ahead of the arc only because of the 80 mm lead: +15.3°, partly offset by −5° from the low odometry. The measured heading follows the plan and is already 4° past the arc heading when the path leaves the circle, curving inside.
- **The overestimate starts later.** The odometry bias crosses zero at about 20 cm of odometry and reaches about +20 % (+73 mm) by braking (bottom row of the plot).
- **Why only 72 % of the arc is covered at braking:**
  - The plan reaches 90° once odometry + 80 mm = the 471 mm arc, i.e. at odometry 391 mm.
  - At that moment the torso has actually walked a median 334 mm.
  - So 137 mm of the arc are skipped: **80 mm from the lead and about 57 mm from the odometry overestimate.** Braking then follows the heading, not the position.

**Calibration** (fitted on offset 880 BASE turns, 14,762 walking samples, then frozen):
- Fit: s_act = 0.757 s + 37 mm. Residual 31 mm RMS, against 46 mm for raw odometry.
- Out of sample (offset 900): 33 mm against 47 mm. Refitting there gives 0.760 s + 38 mm.
- The calibration corrects both ends of the walk: it raises the low early estimate and lowers the high late one.

## 2–3. Comparison (fresh offset 900, 402 matched attempts per version)
| | BASE L / R | LEAD L / R | CAL L / R | BOTH L / R |
|---|---|---|---|---|
| **Success** (of 201 each) | 131 / 145 (**276**) | 141 / 131 (**272**) | 143 / 131 (**274**) | 142 / 150 (**292**) |
| **Protective stops** | 31 / 32 (63) | 28 / 33 (61) | 31 / 40 (71) | 25 / 21 (**46**) |
| – walking | 24 / 26 | 22 / 28 | 25 / 36 | 17 / 16 |
| – stopping | 2 / 3 | 4 / 4 | 2 / 3 | 2 / 3 |
| – wait / hold | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| – correction | 5 / 3 | 2 / 1 | 4 / 1 | 6 / 2 |
| Heading misses / hold failures | 27 / 12 · 13 / 11 | 15 / 17 · 19 / 18 | 16 / 11 · 16 / 14 | 19 / 15 · 12 / 18 |
| Path error before braking (RMS from the circle), median | 40 / 37 mm | 26 / 29 mm | 44 / 37 mm | 30 / 28 mm |
| Arc covered at braking, median | 72 / 71 % | 75 / 72 % | 90 / 91 % | 91 / 90 % |
| First sustained departure, at arc fraction | 16 / 14 % | 18 / 18 % | 12 / 11 % | 19 / 15 % |
| Endpoint error at HOLD_HOME, median | 136 / 141 mm | 112 / 122 mm | 111 / 103 mm | **90 / 91 mm** |
| \|final heading error\|, median / p95 | 1.36 / 3.83 · 1.29 / 3.40° | 1.34 / 3.39 · 1.29 / 3.53° | 1.31 / 3.61 · 1.15 / 3.57° | 1.36 / 3.58 · 1.28 / 3.30° |

**Pooled:**

| | BASE | LEAD | CAL | BOTH |
|---|---|---|---|---|
| Median HOLD_HOME position (target 300, 300 mm) | (211, 244) | (247, 240) | (234, 309) | (280, 303) |
| Signed distance from the circle at 25 / 50 / 75 % of the arc | −18 / −46 / −69 mm | +1 / −11 / −29 mm | −28 / −53 / −68 mm | −8 / −17 / −24 mm |
| Correction triggers | 91 | 97 | 94 | **145** |
| Floor space, median (torso + feet bounding box) | 1018 cm² | 1120 cm² | 1300 cm² | **1464 cm²** |
| Time to the end of the 5 s hold, median / p95 | 16.9 / 30.4 s | 17.5 / 30.2 s | 17.8 / 31.9 s | 18.1 / 32.6 s |
| Walking stops: median time after the command | 5.4 s | 5.8 s | **1.5 s** | 5.1 s |
| Stop reasons: tilt / gyro / heading / other | 41 / 13 / 8 / 1 | 33 / 13 / 15 / 0 | 32 / 22 / 17 / 0 | 27 / 10 / 9 / 0 |
| Among turns that did not stop: success / path error / arc covered / endpoint | 276 of 339 / 39 mm / 72 % / 138 mm | 272 of 341 / 27 mm / 74 % / 115 mm | 274 of 331 / 44 mm / 90 % / 109 mm | 292 of 356 / 29 mm / 91 % / 90 mm |

**Paired against BASE** (same seed, cell and direction):

| | Successes gained / lost | p (change better) | Stops removed / added | Path error reduction (median, pairs that both braked) | Coverage increase | Endpoint reduction |
|---|---|---|---|---|---|---|
| LEAD | 39 / 43 | 0.71 | 19 / 17 | **11 mm** | +0.03 | 19 mm |
| CAL | 50 / 52 | 0.62 | 23 / 31 | **−5 mm** (worse) | **+0.16** | 19 mm |
| BOTH | 52 / 36 | 0.055 | **28 / 11 (p = 0.005)** | 8 mm | **+0.17** | 39 mm |

### Frozen rule
| | G geometry (≥ 5 mm and ≥ +0.05 coverage, endpoint ≤ BASE + 10 mm) | R1 success not worse | R2 stops ≤ BASE + 8 | R3 neither direction 5 % worse | |
|---|---|---|---|---|---|
| LEAD | fail (coverage +0.03) | pass | pass | **fail** (right 131 vs 145) | not adopted |
| CAL | fail (path error 5 mm worse) | pass | pass | **fail** (right 131 vs 145) | not adopted |
| BOTH | pass | pass (+16) | pass (46 vs 63) | pass | **ADOPT** |

→ **Decision under the rule: BOTH.**

**Which explanation, under the frozen rule: NEITHER.**
- M1 (odometry overestimates at the departure by ≥ 10 %): **false**. It underestimates by 32 % in both directions.
- I_lead (LEAD alone adds ≥ 0.05 arc coverage at braking): **false**, +0.03.
- I_odometry: CAL adds +0.16 coverage, but it needs M1, so **false**.

The rule tested each cause at the stage of the walk where it doesn't act. The lead was judged by coverage at braking, a late measure; the odometry bias was judged at the departure, an early one. The paired results show each cause clearly at its own stage (next section).

### What the evidence supports: both, at different stages of the walk
This reading goes beyond the frozen rule.
- **The early inside cut is the 80 mm lead.** The departure measurement above shows it, and so does the intervention:
  - LEAD alone moves the path back onto the circle for most of the walk: −18 / −46 / −69 mm at 25 / 50 / 75 % becomes +1 / −11 / −29 mm.
  - Path error falls by 11 mm (paired median), and the departure moves later (15 % → 18 % of the arc).
  - What LEAD alone does not fix is how much of the arc is covered before braking (+3 %), because the odometry overestimate still finishes the heading early.
- **The short arc, and the late sideways leg, are the odometry overestimate.**
  - CAL alone raises coverage at braking from 72 % to 90 % and ends 19 mm closer.
  - But its fitted offset (+37 mm) acts as extra early lead. Its very first heading step is 22° instead of 15°, so the early cut gets worse (departure at 11 %, path error +5 mm).
  - It also produces early walking stops (median 1.5 s after the command; 34 added against 23 removed).
- **Together the two corrections are complementary.**
  - BOTH's effective lead starts at 67 mm and shrinks as the walk goes on.
  - Its plan rate is 0.757 × that of BASE: about 12°/s at cruise instead of 16°/s, inside the walker's measured 11–14°/s.
  - It stays near the circle (−8 / −17 / −24 mm), covers 90 % of the arc, ends at (280, 303) mm against (211, 244), and has fewer walking stops (33 vs 50).
  - The lower demanded yaw rate is a plausible reason for the fewer stops; I have not tested it separately.

### Important caveat on BOTH: it brakes mostly on the odometry backstop
- Inferred from the odometry at braking:
  - The backstop fires at an odometry of about 552 mm (commanded distance 441 mm + 150 mm, minus the stopping lead).
  - BOTH's plan only reaches 90° at an odometry of about 534 mm.
- BOTH braked at the backstop in **259 of 369** turns, against 24 of 352 for BASE, 47 for LEAD and 60 for CAL.
- In those turns:
  - the heading at braking is about 83° instead of 89°;
  - the stop adds about +4.6°;
  - the correction then fixes the rest: 145 triggers vs 91, p95 time 32.6 s vs 30.4 s, hold failures 33 vs 23.
- So BOTH's better position comes partly from becoming, in effect, a "walk the distance, then correct the heading" turn. The braking logic is unchanged, but which of its two triggers fires has changed.
- BOTH also uses 44 % more floor space than BASE, because it really walks the arc instead of cutting it.
- The calibration is fitted to the simulated plant. On the real robot, s_act needs external measurement to refit.

## 4. Videos (`videos/<case>/`): BASE (orange) vs BOTH (violet), one clock
- **Motion video:**
  - front and side views
  - equal-scale top-down map with the requested 30 cm circle, raw and smoothed torso paths, feet, and marks **O** (first sustained departure) and **B** (braking), plus D / T / H
  - heading: true, Pi estimate and commanded
  - **distance:** actually walked vs Pi odometry vs the distance the plan uses
  - distance from the circle
  - foot contact lanes and an event lane with every pivot
- **Joints video:** all eight joints, target dashed vs measured solid, with O and B marked.
- **Speed:** full speed, then quarter speed around the earlier of the two departures.
- **CSVs:** each adds the walked distance, odometry, plan distance, commanded heading, phase, and departure / braking events.

| Case (picked by the frozen rule) | BASE | BOTH | First sustained departure (O), BASE / BOTH | Braking (B), BASE / BOTH |
|---|---|---|---|---|
| `representative`: soft 700005929, left 90°. Closest to the medians of 294 matched non-stopped turns | success −1.6°, no correction. Path error 42 mm, 72 % of the arc covered, ends at (166, 257) mm, 141 mm from target | success −2.6°, no correction. Path error 27 mm, 82 % covered, ends at (211, 278) mm, 91 mm from target | 4.92 s / 5.28 s | 8.48 s / 9.10 s (backstop) |
| `failure`: nominal 700000913, right 90°. Pool: 36 turns BASE won and BOTH lost (heading miss 19, hold failure 12, walking stop 4, correction stop 1); this is the heading-miss case at that category's median time | success +2.2°. Path error 54 mm, ends 96 mm from target | **heading miss +3.9°** (overturned). Path error 22 mm, ends only **31 mm** from target; no correction fired | 3.08 s / 3.82 s | 8.42 s / 9.10 s (backstop) |

- **The failure case shows BOTH's trade.** It walks the arc well, but it brakes at the odometry backstop while still turning. The heading then carries on past the target during the stop. The correction did not trigger, because the Pi's estimate read inside ±3° (an estimate miss of about 1°), so the turn ended outside the band.
- **In both cases the paths are identical until about 1 s.** BOTH's smaller initial heading step (12.8° against 15.3°) then keeps it nearer the circle.
- **Quarter-speed window:** 1 s before to 1.5 s after the earlier departure (BASE in both cases). The joint targets of the two versions are nearly indistinguishable there; the difference is in the heading target, not in the gait.

## Recommendation
**The evidence supports both explanations, acting at different stages of the walk.** The frozen explanation rule returns NEITHER because it was badly aimed (see above).
- The **8 cm lead** causes the early inside cut. The odometry is *under*estimating at that point.
- The **odometry overestimate** builds up after about 20 cm and reaches about +20 % by braking. That, with the lead, is why heading-based braking fires with only 72 % of the arc walked.

**On adopting a change:**
- The frozen decision rule adopts **BOTH**: +16 successes (52 / 36, p = 0.055), 17 fewer protective stops (paired 28 / 11, p = 0.005), endpoint error 90 vs 138 mm, path error 30 vs 38 mm, 90 % vs 72 % of the arc covered.
- LEAD and CAL alone are not adopted. Each fails geometry, and each loses 14 successes on right turns.
- **I recommend keeping BASE as the reference for now, and treating BOTH as the candidate to confirm rather than adopting it outright.** Two things the rule did not anticipate:
  1. BOTH brakes on the odometry backstop in 70 % of turns, so its heading is then fixed by the correction (+54 triggers, longer tail, more hold failures).
  2. Its success gain is not significant on its own.
- **Its fewer stops are significant.** That part is a real reliability gain.
- **A sensible next evaluation-only step:** a confirmation run of BOTH on fresh seeds, with the backstop moved so that heading-based braking stays primary (or with braking by position, chosen and frozen beforehand), together with a hardware odometry measurement before any calibration is trusted on the robot.

## Correction (added after results/brake_confirm)
- **Backstop share:** BOTH braked on the distance backstop in **240** of 369 turns (65 %), not 259 (70 %). LEAD: 45, CAL: 56, BASE: 22.
- **Why the earlier count was wrong:** it was inferred from odometry ≥ 545 mm. The controller's own braking events (recorded in `results/brake_confirm`) show that:
  - backstop braking always happens at exactly 552 mm;
  - heading braking can fire as late as 548 mm, so the earlier threshold counted some heading brakes as backstop.
- The recount uses odometry within 1.5 mm of 552 mm. The conclusion is unchanged.
