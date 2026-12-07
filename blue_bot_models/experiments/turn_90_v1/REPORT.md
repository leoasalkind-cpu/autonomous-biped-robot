# turn_90_v1: turn left or right 90° from rest (simulation only)

**The command:** `turn_left(90)` or `turn_right(90)` from a settled HOLD_HOME. The robot must finish facing the requested heading, then stand still in HOLD_HOME until a fresh motion command arrives.

**Status (2026-11-28):**
- Baseline evaluated.
- Controller changes probed and fixed.
- Both training runs prepared and preflighted: **TURN_90 PREFLIGHT OK (9/9)**.
- **Neither training run has been started.**
- T90_FINAL is unused and locked until both new checkpoints are fixed.

Nothing has run on the physical robot.

## Launch
```bash
cd /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123 && nohup caffeinate -dims /bin/zsh experiments/turn_90_v1/run_turn90.sh > experiments/turn_90_v1/runs/turn90.log 2>&1 &
```
**Order of work:**
1. P90: the pivot, from A1.
2. C90: the 30 cm arc, from C2.
3. For each finished run, selection on T90_SELECT, then the matched nominal and difficult 90° videos and CSVs.

**Where things go:**
- Logs: `runs/logs/`
- Runs: `runs/P90`, `runs/C90`
- Selected candidates: `candidates/P90`, `candidates/C90`
- Videos: `results/motion_videos/`

**Monitor:** `tail -F experiments/turn_90_v1/runs/turn90.log experiments/turn_90_v1/runs/logs/*.train.log`

**Why `caffeinate -dims`:** `-d` keeps the display awake. During Phase 2, the A2 nominal video took 6.5 hours to render, while every other video took seconds. That pattern fits the offscreen renderer stalling while the display slept.

## 1. Baseline: the existing A1, B2 and C2 at ±90°

**Setup:**
- Selected checkpoints, each with its own registered controller.
- Matched fresh T90_DEV pairs (offset 0): 6 physics conditions × 20 seeds × left/right, 720 episodes in all.
- Every episode is traced read-only (`baseline.py`; `results/baseline_90.json`, `results/baseline_90_heading.png`).

**Success** means all of these on the same episode:
- no protective stop;
- reached HOLD_HOME within 3° of the target (true yaw);
- the full 5 s stillness check passes: yaw ≤ 0.5°, torso ≤ 5 mm, foot slide ≤ 3 mm, both feet loaded ≥ 99 %, no lift-off, tilt ≤ 3°, stayed in HOLD_HOME, no extra motion start.

Protective stops count as failures. Non-standable starts are excluded and counted.

| | A1 left | A1 right | B2 left | B2 right | C2 left | C2 right |
|---|---|---|---|---|---|---|
| standable turns (excluded starts) | 99 (21) | 99 (21) | 99 (21) | 99 (21) | 99 (21) | 99 (21) |
| **success** (HOLD_HOME within 3° + full 5 s check) | **33 (33 %)** | **36 (36 %)** | **21 (21 %)** | **24 (24 %)** | **34 (34 %)** | **27 (27 %)** |
| 95 % interval | 25–43 % | 28–46 % | 14–30 % | 17–34 % | 26–44 % | 19–37 % |
| protective stops | 43 (heading 33, tilt 10) | 44 (heading 33, tilt 11) | 26 (tilt 13, gyro 12, heading 1) | 22 (gyro 10, tilt 7, heading 5) | 14 (tilt 11, gyro 2, heading 1) | 14 (tilt 7, gyro 4, heading 3) |
| reached HOLD_HOME but > 3° off | 1 | 4 | 47 | 51 | 47 | 54 |
| within 3° but failed the 5 s check | 22 (slide 22, drift 1, yaw 1) | 15 (slide 14, drift 1, yaw 1) | 5 (slide 5) | 2 (slide 2) | 4 (slide 3, yaw 1) | 4 (slide 3, yaw 1) |
| heading error median / p95 abs (°) | -0.2 / 2.4 | 0.3 / 3.7 | -3.6 / 19.7 | 4.1 / 21.9 | -2.8 / 13.9 | 3.8 / 13.4 |
| turn time median / p95 (s) | 31.9 / 58.2 | 36.8 / 86.6 | 7.8 / 8.1 | 7.8 / 8.0 | 9.6 / 9.9 | 9.6 / 9.8 |
| command → end of qualifying hold, median / p95 (s) | 37.0 / 61.3 | 40.0 / 91.6 | 12.8 / 13.1 | 12.8 / 13.0 | 14.6 / 15.0 | 14.6 / 14.7 |
| overshoot p95 (°) | 7.4 | 5.1 | 3.6 | 3.0 | 7.6 | 5.8 |
| foot slip during the turn, median / p95 (mm) | 199 / 516 | 234 / 625 | 55 / 128 | 55 / 128 | 68 / 181 | 67 / 184 |
| foot slide in the hold, p95 (mm; limit 3) | 7.7 | 8.3 | 6.9 | 9.7 | 6.6 | 5.1 |
| swept floor area median / p95 (cm²) | 702 / 1131 | 762 / 1396 | 909 / 1051 | 950 / 1098 | 1184 / 1382 | 1217 / 1429 |
| clearance radius p95 (mm) | 418 | 535 | 387 | 395 | 515 | 523 |
| arc endpoint error median / p95 (mm) | n/a (pivot) | n/a (pivot) | 114 / 196 | 102 / 215 | 154 / 295 | 136 / 291 |

**Where each failed turn first went wrong.** This comes from the traced episodes:
- **Stops:** the phase where the run of warning signals leading into the stop began.
- **Heading misses:** "sustain" if the heading was already more than 3° off when braking began; "brake" if braking or settling moved it out.
- **Getting started:** the first 1 s, which is the trained walking ramp, or the pivot's first step.
- **Braking for the pivot:** its final approach, from the first step with a below-maximum stroke through the settle.


| first went wrong (failures) | A1 left | A1 right | B2 left | B2 right | C2 left | C2 right |
|---|---|---|---|---|---|---|
| start | 9 (stop 9) | 8 (stop 8) | 23 (stop 23) | 22 (stop 22) | 14 (stop 14) | 14 (stop 14) |
| sustain | 34 (stop 33, heading miss 1) | 40 (stop 36, heading miss 4) | 46 (heading miss 43, stop 3) | 48 (heading miss 48) | 40 (heading miss 40) | 47 (heading miss 47) |
| brake | 1 (stop 1) | 0 | 4 (heading miss 4) | 3 (heading miss 3) | 7 (heading miss 7) | 7 (heading miss 7) |
| hold | 22 (hold fail 22) | 15 (hold fail 15) | 5 (hold fail 5) | 2 (hold fail 2) | 4 (hold fail 4) | 4 (hold fail 4) |


**Heading and rotation rate when braking starts and when HOLD_HOME begins.** Rate is true yaw averaged over one gait cycle (0.51 s). A pivot's "braking" is the start of its final-approach step, measured while it stands between steps, which is why its rate there is about 0.

| heading (°) and rotation rate (°/s), median [5–95 %] | A1 left | A1 right | B2 left | B2 right | C2 left | C2 right |
|---|---|---|---|---|---|---|
| braking starts: heading | 84.7 [80.0, 91.6] | 84.5 [80.7, 89.8] | 79.2 [61.5, 89.9] | 78.9 [53.9, 88.8] | 82.9 [66.4, 90.4] | 81.4 [68.9, 89.0] |
| braking starts: rate | 0.8 [-0.5, 2.2] | 0.5 [-0.6, 1.4] | 24.4 [6.5, 40.1] | 22.3 [7.7, 37.4] | 12.0 [-1.6, 22.3] | 10.0 [-0.4, 25.8] |
| braking starts: t (s) | 23.5 | 29.4 | 5.4 | 5.4 | 7.3 | 7.3 |
| settle starts (pivot): heading | 89.8 [87.6, 91.8] | 89.6 [86.4, 91.9] | – | – | – | – |
| settle starts (pivot): rate | 0.5 [-1.1, 1.7] | 0.2 [-1.2, 1.2] | – | – | – | – |
| HOLD_HOME begins: heading | 89.8 [88.0, 91.9] | 89.7 [86.3, 92.2] | 86.4 [70.3, 93.2] | 85.9 [68.1, 91.6] | 87.2 [76.1, 95.8] | 86.2 [76.6, 93.3] |
| HOLD_HOME begins: rate | 0.2 [-0.2, 0.4] | 0.1 [-0.3, 0.3] | -0.1 [-0.4, 0.2] | -0.1 [-0.5, 0.1] | -0.1 [-0.3, 0.2] | -0.1 [-0.4, 0.2] |

![baseline headings](results/baseline_90_heading.png)

### What the traces show
**A1 (pivot):**
- **The main failure is the turn outrunning its own heading guard, not a joint problem.** 66 of 198 turns end in the 20° heading protective stop, partway through the turn.
- **Why it happens:** the turn averages about 5.7°/s, while the guard's commanded heading advances at the fixed `plan_rate_dps` = 4°/s. The gap grows by a few degrees every step until it reaches 20°. At 15° and 45° the gap never got that far.
- **What the joint traces show at those stops:** normal commands. The first warning is "heading off the commanded heading > 10°", in 56 of the 66.
- **Next failure, foot slide in the hold:** 37 of 198 turns end within 3° but fail the hold check, 36 of them on foot slide (p95 7.7–8.3 mm).
- **Then tilt stops in the first step:** 21. The joint tracking error passes 6° on the hip pitch or knee during the return step.
- **Slow tail:** turn time tracks the number of steps (correlation 0.999; median 13 steps, up to 33). In soft conditions the return step takes back about as much as a small pivot gains, so near the target the steps make no net progress until the 84 s turn timeout.

**B2 and C2 (arcs):**
- **The main failure is sustaining rotation:**
  - B2 ends more than 3° off in 98 of 198 turns, C2 in 101.
  - Odometry triggers braking at a heading of 79° (B2) or 82° (C2), while still turning at 22–24°/s (B2) or 10–12°/s (C2).
  - Braking adds about 5° (median 4.8–6°, spread 1.5–13°), and that amount barely correlates with the rate (r = 0.17).
- **Start-of-walk stops are next:**
  - All 28 C2 stops and 45 of the 48 B2 stops begin in the first second.
  - The first signal is a joint tracking error above 6° on the hip roll or hip pitch about 0.3 s after the command, as the step in heading target meets the first weight transfer. Phase 2 saw this same mechanism at 45°.
- **The joint commands themselves look reasonable in the sustain phase.** The heading misses come from the plan's timing, not from bad joint motion.

### Videos (`results/motion_videos/<cand>_<case>/`: mp4 + trace CSV + review.json)
The same two cases are used for every candidate (`results/motion_cases_90.json`):
- **Nominal:** nominal conditions, seed 500000000, `turn_left(90)`.
- **Difficult:** the worst of the 5 randomised conditions × 2 directions in the baseline, scored by stops plus peak tilt: grip_low, seed 500002018, `turn_right(90)`.

| | nominal | difficult |
|---|---|---|
| A1 | HOLD_HOME, 1.9° off, about 24 s | tilt stop; first trouble 1.72 s, right-knee tracking error (first return step) |
| B2 | HOLD_HOME, 2.5° short | tilt stop; first trouble 0.28 s, left hip-pitch tracking error (walk onset) |
| C2 | HOLD_HOME, 4.8° short (a heading miss) | tilt stop; first trouble 0.28 s, right hip-roll tracking error (walk onset) |

The launcher adds P90 and C90 on the same two cases after selection.

## 2. Training changes, chosen from the baseline evidence (T90_DEV probes, each change alone, then combined)

**Probe setup:**
- Parent policies are unchanged; only the controller differs.
- Single-change probes and tuning used offset 200; the combination was confirmed on fresh offset 300; 15°/45° regression on offset 400.
- n = 10 seeds per condition, roughly 100 standable turns per row.
- All changes are pure NumPy and Pi-portable (`t90/t90_controllers.py`). Every new setting defaults to the parent's exact behaviour, checked episode for episode in preflight Q4.

### P90: pivot in place, from A1
| fresh offset 300 (104 turns) | success (L/R) | stops | heading misses | hold fails | \|err\| p95 | overshoot p95 | turn s median / p95 |
|---|---|---|---|---|---|---|---|
| A1 | 38 (22/16) | 47 | 2 | 17 | 2.6 | 4.7 | 32.6 / 85.6 |
| pacing alone | 61 (35/26) | 19 | 2 | 22 | 2.5 | 6.9 | 30.7 / 84.3 |
| pacing + return step 0.6/0.4 | 64 (31/33) | 17 | 6 | 17 | 3.7 | 8.3 | 32.6 / 85.0 |
| **pacing + net step gain + settle 1.0 s (chosen)** | **71 (38/33)** | 20 | 1 | 12 | 2.5 | 6.1 | 30.7 / 57.2 |
| all four | 67 (33/34) | 19 | 2 | 16 | 2.4 | 7.1 | 33.6 / 66.3 |

Single changes on offset 200, A1 = 45/98 successes with 37 stops:
- pacing: 69 successes, 11 stops;
- return step: 60, 25 stops;
- settle hold: 49, with fewer hold failures;
- net step gain: 48, with turn time p95 cut from 68 to 62 s.

**Chosen changes:**
- **Pacing (`pace_guard`):** the next step waits on the stand controller until the guard's commanded heading has caught up with the measured turn.
  - This targets the dominant failure, the heading stops.
  - The guard, its 4°/s rate, its 8° lead and the 20° stop rule are all unchanged. The robot is simply paced so it never outruns them.
  - It never waits after an overshoot. The first version did, and that cost some turns up to the timeout; this was found and fixed in the probes.
  - The median turn time is unchanged.
- **Net step gain (`k_net`):** strokes are sized from the net turn of the whole step, including what the return step adds or takes back. This targets the slow tail.
- **Settle hold 1.0 s:** A1's own parameter, raised from 0.5 s. This targets foot slide in the hold.
- **Dropped:** A2's return step (fade 0.6 s, blend 0.4 s). It added nothing once pacing was in.

### C90: arc R 0.30 m, from C2
| fresh offset 300 (104 turns) | success (L/R) | stops | heading misses | hold fails | \|err\| p95 | overshoot p95 | turn s median / p95 |
|---|---|---|---|---|---|---|---|
| C2 | 26 (14/12) | 17 | 56 | 5 | 16.0 | 5.8 | 9.6 / 10.0 |
| **C90 controller (chosen)** | **50 (26/24)** | 20 | 21 | 13 | 5.4 | 7.9 | 10.6 / 12.1 |

Single changes and tuning on offset 200, C2 = 34/98:
- braking on predicted heading: 44 at τ = 0.3 s, 32 at 0.5 s, 13 at 0.7 s;
- braking at target − 2°: 49;
- step in place 1.0 s: 44;
- combinations: 44–54.

**Chosen changes:**
- **Brake on heading:** braking starts when the IMU heading reaches target − 2°. Odometry is kept only as a backstop, 0.15 m beyond the arc's commanded distance.
- **Steering overdrive of 5°:** while still walking with the plan at the target, the walker's heading target leads the target by 5°. Near the end the walker otherwise eases off and creeps short. The overdrive is removed when braking starts.
- **Step in place 1.0 s after braking:** stop_and_stand_v1's own `inplace_s`, raised from 0.3 s, with the heading target exactly at the target. This lets the walker trim the last degrees.
- **Why these:** all three target the dominant failure, finishing short.
- **Left to learning:** start-of-walk stops. Phase 2 showed that delaying the onset doubles stops.
- **Unchanged:** the guard and the 20° heading stop.
- **Cost:** overshoot p95 rises by 2–5°, and clearance p95 by about 40 mm.

**B2 is not trained.** It stays the frozen 20 cm comparison.

**Both runs get the same reward change.**
- The parent's 2 s post-hold reward only ever penalised torso drift, never foot slide, and foot slide is the hold failure that matters.
- The post-hold is now 5 s and scored like the success check: a foot-slide penalty of 10 × min(slide / 3 mm, 4), plus a +10 bonus when the episode would pass the success test.
- Each branch otherwise keeps its parent's reward, PPO settings, learner and observations.

**Regression at 15° and 45° (offset 400, parent policy, controller only):**

| | 15° success | 45° success |
|---|---|---|
| P90's controller vs A1 | 43 vs 35 of 60 | 40 vs 34 of 60 |
| C90's controller vs C2 | 32 vs 34 | 28 vs 28 |

C90's overshoot p95 at 15° rises from 8 to 11–12°.

## 3. Training design (`t90/t90_train.py`, `t90/t90_settings.py`)

**Independent trainable copies:**
- `parents/P90/` holds A1's SB3 checkpoint and `parents/C90/` holds C2's: weights, log-std and optimiser state.
- Each copy is byte-identical to the turn_compare_v1 original.
- Training loads the copy. The originals and all of turn_compare_v1 are hash-checked at every checkpoint.

**What stays frozen:**
- The walker: the V06-B3-A base, startup and cruise policies and their normalisation. They are read-only arrays, hash-checked in every worker.
- stop_and_stand_v1's stand controller.
- No VecNormalize.
- Trainable parameters are the learner only: P90 136,721, C90 136,595.

**90° is the main goal from the first rollout:**
- Each worker draws from a shuffled 40-episode deck: 24 × 90°, 10 × 45°, 6 × 15°, half left and half right at each angle.
- 90° is exact. 45° and 15° are jittered × U(0.8, 1.2) as before.
- There is no curriculum.

**Gates:**
- At step 0 (the parent policy with the new controller) and every 100K steps.
- Matched T90_SELECT pairs at offset 0: ±90° with 3 seeds × 6 conditions × left/right, plus ±45° and ±15° with 2 seeds.
- The success metric, stops, clearance, and time from the command to the end of the qualifying hold.

**Stopping rules:**
1. The budget: P90 6M steps, C90 4M steps. The pivot's episodes are about 3 times longer, so both runs see thousands of 90° turns.
2. **Success:** ±90° gate success ≥ 95 % with no stop at 3 consecutive gates, and 45° and 15° no worse than step 0.
3. **Plateau:** after half the budget, no new best ±90° gate success for 15 gates (1.5M steps).
4. **Collapse:** ±90° stop rate at least 15 points above step 0 at 3 consecutive gates.
5. Any failed assertion aborts the run. Without a DONE.json, the launcher skips that run's selection and videos.

**Selection (`t90/select_t90.py`, fixed in advance):**
1. Shortlist: the top 6 gate checkpoints by combined ±90° success, plus step 0.
2. Re-evaluate on fresh T90_SELECT pairs at offset 100: ±90° with 8 seeds per condition, 45° and 15° with 4.
3. Eligible checkpoints must meet all of these:
   - ±90° stop rate ≤ step 0's + 0.02;
   - clearance p95 ≤ step 0's + 20 mm;
   - 45° and 15° success ≥ step 0's − 0.10, and stops ≤ step 0's + 1;
   - the worse direction within 0.15 of the combined rate.
4. Choose the highest combined ±90° success. Ties go to fewer stops, then the shorter median time from the command to the end of the qualifying hold.

Because the controller changes are measured at step 0, the selection report separates **learning** (checkpoint vs step 0) from the **controller change** (step 0 vs the parent; see Q5 below).

## 4. Preflight (`t90/t90_preflight.py` → `results/t90_preflight.json`): 9/9 PASS
| | check | result |
|---|---|---|
| Q1 | integrity | 362 protected files, 995 turn_compare_v1 files (code, candidates A1–C2, every checkpoint, records), 8 parent copies, 7 frozen turn_90_v1 code files: all match |
| Q2 | parent hashes | copies = originals. A1 `tip_pilot_3003k.zip` ff1fa4ee…, `.actor.npz` 9339f09f… (as in HANDOFF); C2 `arc_C2_1500k` as registered. B2 untouched |
| Q3 | safety | tilt 15°, rotation 3 rad/s and heading 20° unchanged. No setting touches a guard, limit, ankle or stall parameter (plan_rate_dps and lead_max_deg are not set) |
| Q4 | equivalence | with defaults, the turn_90_v1 controllers reproduce A1 and C2 episodes exactly (8 of 8, at 15°, 45° and 90°) |
| Q5 | step zero | step-0 policy state bit-identical to the parent (max diff 0.0); actor vs parent export 1e-7; trainable parameters = learner only; checkpoint reload torch = NumPy 1e-7; step-0 checkpoint reloads to the parent 1e-7; policy moves after 2 rollouts; stop rules exercised |
| Q6 | Pi-portable | importing t90_controllers loads no simulator module |
| Q7 | seeds | T90_DEV 500M, T90_SELECT 501M, T90_FINAL 502M, T90_TRAIN 510–590M: disjoint from each other and from everything earlier (all < 400M). Gates at SELECT offset 0–2, selection at 100–107, training P90 510–550M and C90 550–590M. T90_FINAL is never booked or used |
| Q8 | angle mix | deck exactly 12/12/5/5/3/3 per 40 episodes |
| Q9 | launcher | executable; `zsh -n` OK; dry run of the same script and command form completed (`results/launcher_dry_run.json`) |

**Intentional step-zero change (Q5).** This is the controller change measured separately from learning: the parent policy with the parent controller vs the same policy with the new controller, on fresh T90_DEV pairs at offset 500, 66 turns per angle (`results/step0_controller_effect.json`).

| | ±90° success | ±90° stops | 45° | 15° | ±90° turn s median / p95 |
|---|---|---|---|---|---|
| A1, parent controller | 23 | 21 | 35 | 45 | 30.0 / 75.8 |
| A1 + P90 controller | 52 | 5 | 53 | 52 | 29.8 / 49.5 |
| C2, parent controller | 21 | 11 | 25 | 33 | 9.6 / 9.8 |
| C2 + C90 controller | 28 | 13 | 40 | 42 | 10.8 / 12.1 |

C90's step-zero gain at 90° is smaller on these seeds (21 → 28) than on the probe seeds (26 → 50 of 104). Its overshoot p95 is 11.2° against 6.6°.

## 5. Runtime (measured on this Mac mini, 7 workers)
| | training | gate | selection |
|---|---|---|---|
| P90 | 1,680 steps/s → 6M ≈ 60 min | 20 s × 60 gates ≈ 20 min | 7 × 49 s ≈ 6 min |
| C90 | 980 steps/s → 4M ≈ 70 min | 12 s × 40 gates ≈ 8 min | 7 × 30 s ≈ 4 min |

Add integrity hashing at each checkpoint and four videos (under 1 min each). **The full run takes about 3 h, and less if a success or plateau stop triggers.**

## Uncertain / caveats
- **Sample sizes:** probe differences of about 5 successes in 100 are within noise. The C90 controller's step-zero gain varied between seed sets (+7 to +24 of about 100).
- **IMU error:** the success metric uses true yaw, while the controllers see the modelled IMU (±2 % scale, drift). At 90°, the scale error alone can be 1.8°, a large share of the 3° tolerance.
- **Pacing changes when steps start, not how they're made.** Pivot tilt stops in the first return step (about 10 %) are left to learning.
- **C90 trades overshoot and clearance for heading accuracy:** overshoot p95 rises by 2–5°, and clearance p95 by about 40 mm. Start-of-walk stops (about 14 %) are left to learning.
- **The hold reward change was not tested before training.** It applies to both branches, so only their comparison with each other stays clean.
- **B2 can't keep up at 90° without changes:** it would need 20°/s of yaw while walking.
- Everything is simulation. The servo model drives the start-of-walk lag, the return-step tilt and the hold creep.
