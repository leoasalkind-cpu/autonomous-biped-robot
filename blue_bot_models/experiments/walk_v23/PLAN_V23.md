# BlueBot Walk V23 — overnight plan (SIMULATION ONLY, Mac)

Goal: keep a relatively high step (clearly above V13) while raising reliability, stability and straightness under every Pi protection.

## Facts this plan is built on (measured 2026-12-08)

- Servo no-load speed 5.8 rad/s = 6.6 deg per 20 ms tick; the Pi faults at 0.12 rad = 6.88 deg / tick. V21's reference asks up to 14 deg / tick
  (knee) — the hardware cannot follow it at any training effort. A high step needs a longer swing; a lower step allows a faster cadence.
- Fastest Pi-feasible pattern (reference <= 6.0 deg / tick, 0.9 deg margin; `results/feasible_sweep23.json`):

  | reference lift | swing fraction | period | swing | cadence |
  |---|---|---|---|---|
  | 38 mm (V21) | 0.45 | 1.08 s | 0.49 s | 1.85 steps/s |
  | 31 mm | 0.45 | 0.92 s | 0.41 s | 2.17 steps/s |
  | 28 mm | 0.45 | 0.84 s | 0.38 s | 2.38 steps/s |
  | 25 mm | 0.45 | 0.76 s | 0.34 s | 2.63 steps/s |
  | V21 today | 0.40 | 0.51 s | 0.20 s | 3.90 steps/s (14 deg / tick) |

- Walking speed does NOT change the joint-rate limit (0.02 vs 0.025 m/s: same deg / tick); it helps balance (shorter, slower strides).
- V22 lessons: (1) every stop must pay the stack's full terminal charge (fixed); (2) hard Pi limits from tick 1 teach "high step = death";
  a gradual curriculum keeps the height (V22 rerun: 33-35 mm toe apex held at level 0.2), but progress was slow toward R1 (1.15 s).

## Common to all three arms

- Parent: V21 best 48,750k (sha 7d63e5f3…), except arm A (V22-rerun's latest checkpoint).
- env_v22 with the stop-charge fix and the gentle curriculum (timing + every stop threshold move together, level c 0 -> 1); evaluation always
  at c = 1 = every Pi protection (tilt 15 deg, rotation 3 rad/s, heading 20 deg, joint lag 6 deg / 0.6 s, target step 0.12 rad), measured ankle
  calibration ∩ powered window, 1.76 kg, 50 Hz, impacts logged separately.
- Height is never penalised; only swings below the arm's floor cost a little. Straightness anchored to the start pose (lateral and heading
  separately), launch (0-3 s) and sustained scored separately.
- 3 arms x 3 parallel environments (9 cores), 9 h, checkpoints every 500k, resumable; then DEV selection, FINAL (fresh seeds, 160 starts per
  row, both surfaces x both cover placements), clips, report — same pipeline as V22.

## Pre-registered acceptance (written before training; "slightly lower than V21, never V13")

| metric (FINAL, Pi limits) | V13 | V21 | V23 must reach |
|---|---|---|---|
| toe apex, worse foot | 24-25 mm | 33-36 mm | >= 28 mm |
| ankle swing lift | 13.4 mm | 17.6 mm | >= 15 mm |
| step length | 17 / 30 mm | 31 mm | >= 22 mm mean |

Among arms that pass: worse-surface completion first, then lateral drift (cm/m), then heading error. If none passes, V13 / v19_sess_t17p50 stay.

## Arm A — "Finish the V22 road" (highest step, slowest rhythm)

- Resume from the V22 rerun's last checkpoint (keeps its curriculum progress and its ~35 mm step).
- Target pattern: lift 38 mm, period 1.08 s, swing 0.45 (1.85 steps/s) — the fastest Pi-feasible timing at full V21 height (V22 aimed at 1.15 s).
- Curriculum promotion eased: completion >= 0.5 (was 0.6), worse-foot toe apex >= 28 mm (was 29.4).
- Command 0.025 m/s (70 %) / 0.02 m/s (30 %).
- Bet: with more time and a slightly closer target, the V22 path reaches the full Pi limits with V21's height.

## Arm B — "Meet in the middle" (slightly lower step, moderate slowdown) — expected best

- Fresh from V21 best. Target pattern: lift 31 mm, period 0.92 s, swing 0.45 (2.17 steps/s, swing 0.41 s) — Pi-feasible by construction,
  and about half the timing distance from V21 that V22 had to travel (0.51 -> 0.92 s instead of -> 1.15 s).
- Curriculum interpolates lift 38 -> 31 mm together with timing and stop thresholds.
- Command 0.025 m/s; straightness weights x1.5 once the level passes 0.5.
- Bet: a small, deliberate height cut buys a much shorter road to the Pi limits; toe apex should stay around 30 mm (V13: 25).

## Arm C — "Slow and steady" (lower speed, stability first)

- Fresh from V21 best. Target pattern: lift 28 mm, period 0.84 s, swing 0.45 (2.38 steps/s).
- Command 0.02 m/s only (shorter strides: stride gain x0.8); lateral-offset, heading and torso pitch / roll terms x2 (from level 0).
  Launch ramp unchanged (the Pi's 0.01 m/s^2 profile; at 0.02 m/s it already reaches speed in 2 s).
- Bet: the most reliable and straightest walker, with the step still clearly above V13 (toe apex target >= 28 mm).

## Launch

`experiments/walk_v23/launch_v23_tonight.sh` waits for 2026-12-08 22:00 AND the end of the V22 rerun pipeline, then runs
`v23/supervisor23.py --run experiments/walk_v23/runs/v23_20261208 --hours 9`. Code: `v23/{common23,env_v23,train23,supervisor23,report23,
preflight23,feasible_sweep23}.py`; env_v22 weights made per-instance (behaviour-identical for V22).

## Timeline (once launched)

- 0:00 preflight (parent hashes, pattern sweep, stop-charge and curriculum checks per arm, thresholds written to `results/preregistration.json`).
- 0:10 - 9:10 training (3 arms in parallel). Status: `experiments/walk_v23/runs/<run>/status.json` (per-arm level, completion, toe apex).
- 9:10 - 10:30 DEV selection, FINAL comparison (V13 own, V21 original, V22 rerun best, V23 A / B / C), matched side and top-down clips,
  `REPORT_V23.md` with one table and a recommendation on a motion-disabled Pi rehearsal.

Not changed on the Pi; nothing deployed. Each pattern would later need its reference parameters set on the Pi (ref_override), as for V21.
