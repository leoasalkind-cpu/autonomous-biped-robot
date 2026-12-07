# 20 cm vs 30 cm arc at ±90° (simulation only, evaluation only)

**Setup**
- Nothing was trained; no step-cap experiment was run. T90_FINAL was not read. Hardware profile: the existing baseline.
- **Seeds:** fresh T91_DEV offset 840, booked in the ledger. 40 seeds per physics cell × 6 cells × left and right, identical across versions: 402 scored attempts per version, early stops included.
- **Code:** `t91/radius_probe.py`, `t91/radius_videos.py`.
- **Comparison rule:** `comparison_rule.json`, frozen before the first episode (sha256 stored in `summary.json`).

| Version | Weights | Radius | Everything else |
|---|---|---|---|
| **R30** (reference) | c91_0k (byte-identical to C2 arc_C2_1500k) | 0.30 m | turn_90_v2 C90 arc controller (braking, 1.0 s step in place, fade), wait 1.0 s, multi-step correction |
| **R20** | the same c91_0k | 0.20 m | identical: the radius is the only change |
| **B2_20**, labelled separately | B2 arc_B2_850k (different weights, trained at 20 cm) | 0.20 m | identical |

**Caveat on R20:** the arc policy receives `R/0.3` as an input, and the c91_0k/C2 weights only ever saw 1.0. B2_20 is the control for that: its weights were trained at 20 cm.

## Verdict under the frozen rule: KEEP 30 cm
| Rule | R30 | R20 | Result |
|---|---|---|---|
| P1: R20 more successes (paired) | 283 / 402 | 234 / 402 | **fail**: R20 gained 38, lost 87 (one-sided p = 7e-6 in favour of R30) |
| P2: R20 stops ≤ R30 + 8 | 61 | 118 | **fail** |
| P3: R20 follows its own circle at least as closely | 34 mm RMS | 28 mm RMS | pass, but see §2: in proportion to radius it is no better |
| → | | | **KEEP_30cm** (R30 significantly better, and P2 fails) |

B2_20, labelled separately: 225 / 402, 107 stops; against R30 it gained 36 and lost 94. Weights trained at 20 cm do no better than R20, so the 20 cm deficit is not an artefact of running the 30 cm weights at an unfamiliar radius.

## 1. The whole maneuver, left and right separately
| | R30 left | R30 right | R20 left | R20 right | B2_20 left | B2_20 right |
|---|---|---|---|---|---|---|
| **Success (of 201)** | **142** | **141** | 122 | 112 | 110 | 115 |
| Protective stops | 29 | 32 | 53 | 65 | 52 | 55 |
| – while walking (before braking) | 22 | 23 | **46** | **60** | 46 | 50 |
| – stopping (braking to arc settled) | 6 | 3 | 3 | 4 | 3 | 3 |
| – wait | 0 | 0 | 0 | 0 | 0 | 0 |
| – correction | 1 | 6 | 4 | 1 | 3 | 2 |
| – hold | 0 | 0 | 0 | 0 | 0 | 0 |
| Heading misses / hold failures | 20 / 10 | 19 / 9 | 16 / 10 | 9 / 15 | 24 / 15 | 16 / 15 |
| \|final heading error\|, median / p95 | 1.26 / 3.37° | 1.43 / 3.48° | 1.25 / 3.85° | 1.24 / 3.17° | 1.31 / 3.50° | 1.47 / 3.42° |
| Endpoint error vs **own** target, median | 127 mm | 135 mm | 93 mm | 99 mm | 98 mm | 108 mm |
| Floor space, torso + feet bounding box, median | 1007 cm² | 989 cm² | 620 cm² | 614 cm² | 641 cm² | 603 cm² |

**Pooled:**
- **Stop reasons, R30 / R20:** tilt 31 / 61, heading 11 / 31, gyro 18 / 25.
- **Walking stops come early at 20 cm:** median 2.2 s after the command, against 5.2 s at 30 cm.
- **Paired:** 76 turns stopped at 20 cm that did not stop at 30 cm; 19 the other way.
- **Physics cells:** the stop increase is spread across all six cells (successes R30 → R20):

  | Cell | Successes | Walking stops |
  |---|---|---|
  | nominal | 71 → 69 | 1 → 8 |
  | rand | 52 → 42 | 1 → 13 |
  | grip_low | 35 → 25 | 10 → 21 |
  | grip_high | 46 → 33 | 16 → 29 |
  | stiff_slow | 38 → 31 | 16 → 23 |
  | soft | 41 → 34 | 1 → 12 |

- **Turns that don't stop succeed equally often:** R30 283/341 (83 %), R20 234/284 (82 %). The 20 cm deficit is almost entirely protective stops while walking.
- **What 20 cm does buy:** 38 % less floor space (618 vs 993 cm² median), a smaller endpoint error in millimetres (97 vs 131 mm; relative to radius 0.49 R vs 0.44 R), and 1.6 s less time (15.3 vs 16.9 s median).

## 2. The walking path before braking
Torso path in the start frame, smoothed over one gait cycle (0.52 s), right turns mirrored, equal-scale axes: **`paths_equal_scale.png`**. It shows every run with braking, final touchdown, trigger and HOLD_HOME marked, the requested circle, and the median path to braking.

| Path metric (median) | R30 | R20 | B2_20 |
|---|---|---|---|
| RMS distance from own circle before braking | 34 mm (0.11 R) | 28 mm (0.14 R) | 33 mm |
| Signed mean / most inside / most outside | −18 / −63 / +6 mm | −15 / −42 / +6 mm | −22 / −60 / +5 mm |
| Distance from circle at 25 / 50 / 75 % of the arc | −16 / −42 / −61 mm | −17 / −35 / −55 mm | −21 / −45 / −59 mm |
| Leaves the circle (> 20 mm for ≥ 0.5 s) | 375 of 392, **77 % inside** | 331 of 356, **79 % inside** | 361 of 380, 83 % inside |
| … at what point (arc fraction / time / heading) | **17 %** / 3.1 s / 24° | **17 %** / 2.4 s / 30° | 16 % / 2.3 s / 27° |
| Turn completed at braking: heading / position along the arc | **99 % / 72 %** | **99 % / 73 %** | 99 % / 74 % |
| Circle fit meaningful (residual ≤ 5 mm, sweep ≥ 30°) | 309 / 392 | 270 / 356 | 272 / 380 |
| **Fitted radius**, all fits (meaningful only) | **200 mm (206)**, = 0.67 R | **129 mm (137)**, = 0.64 R | 127 mm (132) |
| Fitted radius, first half / second half of the walk | 113 / 162 mm | 52 / 86 mm | 49 / 89 mm |

**What this shows**

- **Neither radius fits the gait better in proportion.** Both walk a circle about two-thirds the requested size. They leave it at the same point (17 % of the arc), mostly on the inside, and their median paths have the same shape scaled down. 20 cm is only "closer" in millimetres because everything is smaller.
- **The heading finishes before the position.** At braking the heading has completed 99 % of the turn, but the torso has covered only about 72 % of the arc.
  - **Early part of the walk:** the curvature is tight (fitted 113 mm at 30 cm, 52 mm at 20 cm), so the path cuts inside.
  - **Late part:** the curve opens out (162 mm / 86 mm), and the robot walks nearly straight along its new heading, which is sideways in the start frame. This is the "cuts inside, then travels sideways" pattern seen in helped_90.
- **A single fitted radius is only partly meaningful.** The fit passes the frozen test (residual ≤ 5 mm, sweep ≥ 30°) in 79 % of 30 cm turns and 76 % of 20 cm turns. But the second half's fitted radius is a median 1.4× (30 cm) and 1.6× (20 cm) the first half's, so the path is a tightening-then-opening curve rather than a circle.
- **Likely mechanism, from the controller code (not separately tested here):**
  - The walker's heading target is `h_plan = (s + lead_m) / R` with `lead_m` = 8 cm, so it asks for 15° of turn (30 cm) or 23° (20 cm) before the robot has moved.
  - Braking triggers on heading, so the turn ends when the heading arrives, whatever the position.
  - At 20 cm the same schedule demands about 20°/s of yaw at walking speed, against the 11–14°/s the walker produces (`dev_steer_probe`). That fits the early heading and tilt stops.

**Where the remaining error enters** (medians, R30 / R20):
- **Position:** builds up during the walk. Distance from the circle is −65 / −53 mm at braking and −69 / −58 mm at HOLD_HOME.
  - After braking the torso moves about 35 mm to the final touchdown, and 8 mm more to HOLD_HOME when there is no correction.
  - A correction moves it about 44 mm between braking and the trigger, then about 28 mm during the pivot.
- **Heading:** the walking path does not create it.
  - |error| at braking is 1.2 / 1.3°, after which the robot turns another +0.9 / +0.7° to the final touchdown.
  - Untriggered turns change by only −0.1° from touchdown to HOLD_HOME.
  - On triggered turns the correction removes about 3°.
  - The heading error still enters during stopping, as in the earlier stop-phase probe, and is the same at both radii.

## 3. Videos (`videos/<case>/`)
- **Colours:** orange = 30 cm, blue = 20 cm, same weights, one clock.
- **Motion video:**
  - front and side views
  - equal-scale top-down map with both requested circles, raw and smoothed torso paths, feet (filled = loaded), and marks B braking / D final touchdown / T trigger / H HOLD_HOME
  - heading, true vs Pi estimate
  - smoothed distance from each run's own circle, with the ±20 mm band
  - foot contact lanes, and an event lane with every pivot P1…Pn
- **Joints video:** all eight joints, target dashed vs measured solid.
- **Quarter-speed replay:** from 1 s before to 1.5 s after the first clear divergence between the radii (true heading more than 2° apart, or smoothed torso more than 20 mm apart). The timestamp is in the header and `case.json`, and is marked as an event in both CSVs.
- **CSVs:** add the smoothed torso position, the distance from the run's own circle, and the controller phase.

| Case | 30 cm | 20 cm | First clear divergence between radii | Leaves own circle (> 20 mm), 30 / 20 cm |
|---|---|---|---|---|
| `helped_90` (grip_high 700003806, right 90°) | success +0.1°, 6 pivots; braking at (245, 441) mm, ends at (122, 455) mm, endpoint error 236 mm | success +0.4°, 6 pivots; braking at (150, 332) mm, endpoint error 249 mm | **t = 0.84 s** (heading 2.1° apart, torso 5 mm) | 1.38 s inside, at 11 % of the arc / 1.36 s inside, at 16 % |
| `representative` (nominal 700000845, right 90°; closest to the medians of 239 pairs) | success +1.7°, no correction; endpoint error 48 mm | success +0.2°, no correction; endpoint error 95 mm | **t = 0.62 s** (heading 2.5° apart, torso 4 mm) | 2.60 s inside, at 18 % / 2.00 s inside, at 22 % |

- **The radii separate in heading first, within the first second.** The heading target differs from the first tick (8 cm lead / R). The paths themselves leave their own circles 0.5–2 s later, both on the inside.
- **helped_90 is not typical.** Its RMS distance from the circle is 49 mm at 30 cm, against a median of 34 mm. Its large sideways travel is already present at braking (y = 441 mm against 300 mm for the arc's end), and the six correction pivots add more.
- **In the representative case** both radii cut inside, then walk the last part nearly straight along the final heading.

## Recommendation: keep 30 cm; neither radius explains the motion
- **Don't pursue 20 cm.**
  - Under the frozen rule it loses 49 net successes, nearly all to protective stops early in the walk (106 vs 45), in both directions and all six physics cells.
  - Weights trained at 20 cm (B2) do no better.
  - Its real advantages are a smaller footprint and about 1.6 s less time.
- **Keep 30 cm as the reference.** The path problem you saw is not a radius mismatch:
  - both radii walk about two-thirds of the requested radius, with the same early inside cut at 17 % of the arc and the same late sideways leg;
  - the heading completes at about 72 % of the arc position.

  That points at the arc controller's heading schedule (heading lead and heading-based braking) and odometry, not at the circle size. If you want to pursue the path shape, the next evaluation-only step would be to vary `lead_m` and the distance calibration at 30 cm with the policy frozen; that would need its own frozen rule.
- **The heading error that decides success** still enters after braking and does not depend on the radius. The multi-step correction stays the reference at both radii.
