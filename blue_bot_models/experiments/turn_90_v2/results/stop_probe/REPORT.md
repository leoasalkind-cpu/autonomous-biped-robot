# Stop-phase probe on the frozen c91_0k arc controller (simulation only, evaluation only)

**Setup:**
- Baseline: c91_0k, which is c90_0k plus the unchanged turn_90_v1 C90 controller, under the existing hardware profile.
- Nothing was trained, and no hardware assumption changed.
- T90_FINAL was not read.
- Seeds:
  - Screen: T91_DEV offset 500 (20 seeds per cell at ±90°, 6 at ±45° and ±15°).
  - Second block: T91_DEV offset 600 (30 per cell at ±90°, 10 at ±45° and ±15°).
  - Both blocks are fresh and booked in `results/dev_seed_ledger.json`.
- Code: `t91/stop_probe.py`, `t91/stop_geometry.py`, `t91/stop_videos.py`.

## 1. What changed, and the same-braking-state check
Only stop_and_stand_v1's sequence after braking starts was changed:
- **Step-in-place:** `inplace_s` 0, 0.3, 0.6 or 1.0 s (1.0 s is the current value).
- **Fade:** the existing 0.6 s amplitude fade from the next double-support crossing, or "no fade" (`fade_s` 0.02 s: amplitude cut within one tick).
- **`fade_after_brake`:** only matters when the step-in-place is 0 s. True (current) means the fade waits until speed is zero; False lets it start during braking.
  - For step-in-place above 0 the two settings are identical by construction. I checked this on 24 matched pairs, and full episodes were identical in all 24, so these combinations were not run separately.
- **Variant count:** 10, including the exact current controller as the reference.

**Same braking state:**
- In every scored attempt, the full simulator state (`qpos`) of every variant is identical to the reference through the braking-start tick, or through the protective stop if that comes first.
- Screen: 358 of 358 scored attempts per variant. Second block: 516 of 516.
- The only mismatches (7 of 384 per variant in the screen) are non-standable starts, which are excluded from scoring.
- So every later difference comes from the stop sequence.

## 2. Screen results
Counts cover all scored attempts, including early stops. There are 214 scored ±90° attempts per variant (107 per direction) and 72 at each of ±45° and ±15°.

| Variant | ±90° success L / R | ±90° stops | Misses (under / over) | Slide hold fails | Rotation braking→hold, SD | \|final error\| p95 | Slide from touchdown, median | 45° success / stops | 15° success / stops |
|---|---|---|---|---|---|---|---|---|---|
| **current: in-place 1.0 s, fade** | **57 / 60** | 36 | 24 / 19 | 18 | 2.60° | 5.85° | 4.31 mm | 37 / 9 | **45** / 1 |
| in-place 0.6 s, fade | 56 / 53 | 37 | 29 / 22 | 17 | 3.00° | 6.43° | 3.90 mm | 34 / 9 | 38 / 1 |
| in-place 0.3 s, fade | 54 / 51 | 37 | 21 / 36 | 15 | 2.75° | 7.42° | 4.26 mm | 43 / 9 | 35 / 1 |
| in-place 0, fade after stop | 48 / 39 | 36 | 24 / 32 | 35 | 2.80° | 6.96° | 5.07 mm | 28 / 8 | 33 / 1 |
| in-place 0, fade during braking | 45 / 34 | 36 | 22 / 44 | 33 | 2.82° | 8.44° | 5.95 mm | 24 / 8 | 29 / 1 |
| in-place 1.0 s, no fade | 28 / 46 | **68** | 19 / 44 | 9 | 2.92° | 6.97° | 4.32 mm | 28 / 18 | 34 / 8 |
| in-place 0.6 s, no fade | 38 / 39 | **76** | 24 / 30 | 7 | 3.88° | 8.48° | 3.54 mm | 27 / 22 | 32 / 18 |
| in-place 0.3 s, no fade | 38 / 46 | **75** | 25 / 20 | 10 | 3.40° | 8.20° | 3.18 mm | 28 / 27 | 25 / 28 |
| in-place 0, no fade, after stop | 31 / 32 | **66** | 8 / 60 | 17 | 3.29° | 11.26° | 4.67 mm | 26 / 16 | 21 / 25 |
| in-place 0, no fade, during braking | 40 / 28 | **64** | 13 / 56 | 13 | 3.05° | 8.41° | 4.81 mm | 29 / 16 | 20 / 10 |

- **The current sequence has the most ±90° successes**, the smallest rotation spread and the smallest p95 error.
- **Removing the fade** doubles or triples protective stops at every angle.
- **Shorter step-in-place** makes overshoot misses more common, and lowers 15° success to 29–38 against 45.
- **Selection rule** (fixed before the screen): confirm the eligible variant with the most ±90° successes.
  - Eligible means: ±90° stops at most reference + 2; 45° and 15° success at least reference − 3, and stops at most reference + 1; median slide from touchdown at most reference + 0.5 mm.
  - A variant counts as promising if it gains at least 5 successes at ±90° or reduces the rotation SD by at least 20 %.
  - **No variant was eligible, and none was promising.** The two fade variants failed only the 15° check.

## 3. Heading predictability: the stop sequence is not where the spread comes from
Headings are in degrees toward the commanded direction (positive = farther in that direction, negative = rotated back). The table covers attempts that reached HOLD_HOME. Stopped attempts are counted in the success and stop columns above, not here.

Each cell shows median / IQR / SD, in degrees.

| Block, variant, direction | n | At braking | At final touchdown | At hold entry | Braking → touchdown | Touchdown → hold | Rotated back > 2° / carried on > 2° |
|---|---|---|---|---|---|---|---|
| Screen, current, left | 90 | 89.5 / 1.8 / 3.0 | 89.8 / 3.1 / 3.5 | 89.6 / 3.6 / 3.7 | +0.34 / 1.9 / 2.4 | −0.02 / 0.8 / 1.3 | 16 / 18 |
| Screen, current, right | 88 | 89.6 / 2.2 / 1.9 | 90.7 / 3.1 / 2.6 | 90.5 / 3.5 / 2.6 | +1.08 / 2.6 / 2.5 | −0.11 / 0.6 / 1.1 | 11 / 29 |
| Screen, in-place 0, fade after stop, left | 90 | 89.5 / 1.8 / 3.0 | 90.4 / 3.8 / 4.0 | 90.0 / 3.6 / 3.5 | +1.15 / 2.5 / 2.4 | −0.30 / 0.8 / 1.6 | 13 / 28 |
| Second block, current, left | 136 | 89.1 / 2.2 / 2.6 | 89.4 / 3.4 / 3.0 | 89.5 / 3.8 / 3.2 | +0.65 / 2.2 / 2.5 | −0.16 / 0.8 / 0.9 | 18 / 31 |
| Second block, current, right | 130 | 89.6 / 2.5 / 2.7 | 90.1 / 3.5 / 3.4 | 89.8 / 3.9 / 3.5 | +0.77 / 3.5 / 2.9 | −0.15 / 1.0 / 1.2 | 27 / 38 |
| Second block, 0.6 s, left | 136 | 89.1 / 2.2 / 2.6 | 89.6 / 3.9 / 3.3 | 89.1 / 3.6 / 3.3 | +0.57 / 2.6 / 2.5 | −0.19 / 0.9 / 1.5 | 22 / 31 |
| Second block, 0.6 s, right | 130 | 89.6 / 2.5 / 2.7 | 90.1 / 3.8 / 3.6 | 90.1 / 4.3 / 3.6 | +1.00 / 3.0 / 2.9 | −0.20 / 0.9 / 1.4 | 24 / 37 |

**Where the spread comes from:**
- The spread added after braking happens **between braking start and the final touchdown** (SD 2.4–2.9°), during the deceleration steps.
- Touchdown → hold adds only about 1°.
- That braking-phase spread is the same with no step-in-place at all (SD 2.4–2.6°), with no fade, and with the fade during braking. The stop sequence after deceleration does not cause it.

**Correlates** (446 baseline ±90° attempts, both blocks):
- The rotation from braking to touchdown is unrelated to the true heading error at braking (r = −0.07), the sensed error (−0.05) and the rotation rate (−0.08).
- It does depend strongly on physics: SD 3.7° on low grip and 3.6° on stiff/slow servos (80 ms dead time), against 1.3° on nominal.
- That points to foot slip and actuator lag during the last strides. Nothing measured at braking predicts it.

## 4. Second fresh block: strongest variant vs baseline
No variant was eligible. As an independent check of the "retain" decision, the strongest screen variant (in-place 0.6 s, fade) was compared with the baseline on 308 scored ±90° attempts and 104 at each of ±45° and ±15°.

| | Baseline | In-place 0.6 s, fade | Paired (gained / lost, one-sided p) |
|---|---|---|---|
| ±90° success, L / R | 77 / 71 (148) | 81 / 79 (160) | 37 / 25, p = 0.08 |
| ±90° stops | 42 | 42 | |
| ±90° misses (under / over) | 57 / 32 | 54 / 34 | 22 → success, 22 ← success (heading misses swap evenly) |
| ±90° slide hold failures | 29 | 18 | 15 hold failures → success |
| Rotation braking→hold, SD | 2.98° | 3.07° | |
| \|final error\| p95 | 6.17° | 6.90° | |
| Slide from touchdown, median | 4.26 mm | 4.38 mm | |
| 45° success / stops | 56 / 9 (of 104) | 57 / 8 | 12 / 11 |
| 15° success / stops | **55** / 11 (of 104) | **53** / 11 | 6 / 8 |

- **The two blocks disagree.** In the screen, 0.6 s scored 109 vs 117; here it scores 160 vs 148. **Pooled: 269 vs 265 of 522.**
- **Where the second-block gain comes from:** entirely from the scored hold landing at a different moment (slide hold failures 29 → 18), not from a better landing (slide since touchdown is unchanged) or better heading (worse p95).
- **15°:** 53 vs 55 of 104 (C91's floor problem was 43 / 100).
- **Stops:** unchanged.

## 5. Arc geometry
See `arc_geometry.png` and `arc_geometry.json`. Coordinates are in the start frame in mm (x = initial forward, y = robot left), for the baseline's ±90° attempts in the screen.

| | Intended | Actual: median (p10–p90) |
|---|---|---|
| Path length | 471 mm | raw torso 1,408 mm (includes the per-step lateral sway); gait-averaged 419 (333–491) mm |
| Straight-line displacement | 424 mm | **329 (243–390) mm** |
| End point | (300, ±300) mm | endpoint error **124 (69–241) mm**; 58 of 178 within 100 mm |
| Controller odometry (its own commanded travel) at braking | — | 421 mm |
| Gait-averaged travel / displacement at braking | — | 358 mm / 301 mm |

**Correction:** the "about 10 cm displacement" in the postmortem was wrong as a general statement. It came from one grip_low case that ended at (95, 5) mm. Only 5 of 178 turns end within 150 mm of the start. The postmortem note is corrected.

**Why the arc falls short:**
1. Braking is triggered by heading (sensed heading reaching target − 2°, median true heading 89.5° at braking), not by distance. At that point the controller's own commanded travel is 421 mm, short of the 471 mm arc.
2. The robot actually covers about 85 % of the commanded travel (358 of 421 mm, gait-averaged).
3. It stops after about 60 mm more.

**Endpoint accuracy is separate from heading success:** median endpoint error is 120 mm for successes, 137 mm for heading misses and 118 mm for hold failures. The success metric does not score the end point.

## 6. Videos
See `videos/<case>/`. Each case has two synchronized MP4s:
- `_motion.mp4`: both robots, front and side views, top-down path, heading, rate, feet and torso.
- `_joints.mp4`: all eight servo targets (dashed) against simulated angles (solid).

Both videos show the baseline in blue and the 0.6 s variant in orange, marked with braking (purple), final touchdown (teal), HOLD_HOME (green) and stops (red), with a quarter-speed replay around the watch time. Each case also has CSVs: `pi_` = Pi-observable, `sim_` = simulation only. The seeds are from the second block.

| Case | Episode | Baseline → variant | Watch | What to look for |
|---|---|---|---|---|
| `rotate_back` | rand, 700001624, left 90° | miss −5.3° → miss −9.9° | **t = 6.9 s** | Both brake at 6.86 s at 88.4°; during the deceleration steps the baseline rotates back 4.1° before touchdown, and the variant ends 8.3° back. |
| `carry_past` | soft, 700005608, right 90° | miss +5.5° → miss +3.8° | **t = 7.3 s** | Both brake at 7.30 s already 2.0° past the target and keep turning in the commanded direction: +2.5° by touchdown for the baseline and +1.5° for the variant. |
| `slide_fail` | rand, 700001606, right 90° | slide hold failure 4.4 mm → success 0.4 mm | **t = 9.3 s** | The baseline's planted foot slides 7.6 mm from its final touchdown at 9.12 s; 4.4 mm of that falls inside the scored hold. The variant touches down 0.56 s earlier (8.56 s), slides 4.3 mm, and enters HOLD_HOME 1.62 s after touchdown instead of 1.46 s, so almost none of its slide (0.4 mm) falls inside its scored hold. |

## Decision: investigate a different mechanism
Retain the current stop sequence, and adopt none of the variants. The evidence:
1. **No variant passed the screen.** All were worse at ±90° on the screen block. Removing the fade roughly doubled protective stops, and every shorter step-in-place regressed at 15°.
2. **The strongest variant's second-block gain didn't replicate across blocks:** pooled 269 vs 265 of 522. It came from scored-hold timing, not from heading accuracy (p95 worse) or landing (slide from touchdown unchanged).
3. **The heading spread forms during the deceleration strides**, from braking to the final touchdown. It is unchanged by any step-in-place or fade setting, unrelated to anything measured at braking, and largest on low grip and slow servos.

**The mechanism to investigate next** is a post-stop heading correction that uses the signal the Pi already has. Once the robot has stopped, if the sensed heading error is above about 1.5°, make a small in-place pivot correction like A1's pivot steps.
- **Why it can work:** sensing error at hold entry has an SD of about 1°, far below the 3–3.5° execution spread that a correction would remove.
- **Test plan:** evaluation only, on fresh development seeds, against this baseline.
