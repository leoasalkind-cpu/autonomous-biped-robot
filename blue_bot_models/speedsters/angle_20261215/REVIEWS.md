# SPEEDSTERS EXACT ANGLE (12-15, simulation only): decision log

**Request (user 12-15 ~13:25):** "train the next round of 80's and 100's for the rest of today: 8 hours, to stay at the exact angle [of] the best
v101 w1 (11.5 in real life ...). penalizes shifting away from this angle extremely. eval every 3 hours to see if you can make improvements
(you can choose the parents ... i think the best are 82a w1 and 102 w1?)"

**The angle:** 11.5 deg IMU pitch on the robot is the median of the held V101 w1 rug walk on 12-14; it swayed slowly between 8.4 and 13.3.
Script: speedsters/phys_angle_20261214.py.

**Parents:** these are the night-2 checkpoints that beat the w1 ones on the 68-walk held-out final. Nothing from night 2 has been rug-tested yet.

| parent | final score | rug finished | steady cm/s | why |
|---|---|---|---|---|
| V82A final g0_76034k | 158.0 | 0.92 | 10.83 | user's 82a pick; w1 scored 148.9; w2 scored 158.6 but leans less (rug true 10.15 vs 10.65) |
| V82B final g0_75949k | 152.8 | 1.00 | 10.28 | most forward lean of the 80s (rug IMU 11.6) |
| V102 final g0_66476k | 86.4 | 0.67 | 20.09 | user's 102 pick; w1 scored 73.5 with falls 0.31 vs 0.24 |
| V103 final g0_58603k | 76.8 | 0.62 | 21.66 | V100 line (V102 w1 73.5 is lower) |

**Sim targets** (IMU frame) = 11.5 minus each lineage's measured real-minus-sim rug gap:
- precise V80/V81 line: gap -3.1, target 14.6;
- V101 line: gap +3.5, target 8.0;
- V100 line: gap +4.7, target 6.8.

**New cost PX** (speed.px_cost):
- Charged per tick on the IMU pitch averaged over one gait cycle (26 ticks). The stride's own rocking averages out; drift and slow swings do not.
- Shape: e = |mean - T|, g = (e / 0.5)^2 up to 3 deg, then linear. It is never flat, unlike pitch80's cap at about 2.9 deg.
- Precise arms (V83a / V83b): 10 x lam x g, with the backward side x2. That is 80 lam at 1 deg behind and 320 lam at 2 deg behind, on top of pitch80.
- Runners (V104 / V105): 0.5 x g raw, both sides alike. That is 2 per tick at 1 deg and 8 at 2 deg; income is about 5 per tick.
- A runner stop also pays the mean PX rate for the rest of the walk, capped at 3000, so falling never escapes the angle cost.

**Smoke test** (deterministic parents, 3 walks each):
- V83a/b sat 1.3-2.2 deg behind their current targets: px 85-231 raw per tick, pitch80 45-133.
- The runners on the rug were within about 0.5 deg: px about 1 per tick.
- On hard floors the runners lean 2-3 deg more: px 11-15 per tick. This is the main thing the runners must learn.

**Ramp:**
- Precise T starts at the parents' targets, 12.5 (V83a) and 13.5 (V83b).
- Every 20 min T steps +0.25 toward 14.6, only while the next T is within 1.5 deg of the trained IMU lean (T_LEAD).
- Night 2 lagged about 2 deg; in the smoke test PX was about 2.5x pitch80.

**Other settings:**
- All four arms: JUMP_STOP on.
- Runner speed floors ratchet every 30 min, starting from the parents' final floors.
- Everything else is the parents' night-2 final cfg.

**Windows and scoring:**
- Windows every 3 h: 16:38 and 19:38. Final at the 21:37 deadline, then bundles for every checkpoint and a Desktop zip.
- Score = family score + 150 x share within 1 deg of the target (already part of the precise score) - 20 x |mean pitch - target| - 20 x in-walk pitch sd.

**Launch:** 13:37:55. Controller PID 15633 under caffeinate (15634); trainers 15637-15640 with 6 envs each.

**At the windows I will:**
- compare each arm with its parent (angle, falls, speed, lift);
- run frames_check for the rug IMU lean;
- adjust the cfg by hot reload;
- roll an arm back if it collapses.

If rug logs from the night-2 finals arrive today, the gaps and targets get recalibrated mid-run.

## 13:57: V83a and V105 held; their compute goes to the imitation run

**User 12-15 ~13:55:** imitate the real held V101 w1 walk. Keep one of V83a/b and one of V104/105; change the other two to imitation arms.

**First 20 min of training:**

| arm | IMU lean | completed | notes |
|---|---|---|---|
| V83b | 11.7-11.9, steady | 0.89-0.94 | |
| V83a | 10.9 -> 10.5, drifting back | 0.77-0.86 | |
| V104 | 8.5-9.1 (target 8.0) | 0.42 -> 0.59 | |
| V105 | about 8.0 (target 6.8) | 0.30-0.43 | 24 Pi target-step stops per 100 walks while learning JUMP_STOP |

**Kept:** V83b and V104.

**Held** through control.json (stop, then status 'held'). Their final checkpoints are still evaluated and bundled:
- V83a: g0_76599k;
- V105: g0_59155k.

**Imitation run:** imit_20261215 (orchestrate_imit.py, PID 16674): V106 and V107, deadline 21:52.

## 15:52: run ends early at 17:38 (sprint)

**User 12-15 15:38:** "in 2 hours eval todays models and then pick the best and fastest to train alone for 2 hours to reach 25 cm/s in real life."

What changes for this run:
- At 17:38 speedsters/sprint_20261215/orchestrate_sprint.py (PID 21300) stops this run's training arms through control.json (ids `sprint_stop_<arm>_1215`).
- It then ends this controller and runs this run's own FINAL right away (same seeds and score; bundles deferred).
- This run's later windows and deadline are cancelled.
- The pick continues alone as V108. Decision log: sprint_20261215/REVIEWS.md.

## Window 1 (16:44; 32 held-out walks: rug 16, parquet 8, friction 8)

| model | score | good | falls | steady cm/s | rug steady | harness pitch | lift mm |
|---|---|---|---|---|---|---|---|
| V83B w1 g0_80800k | 38.1 | 0.81 | 0.12 | 10.4 | 9.9 | 11.6 | 6.8 |
| V82B final (parent) | 63.8 | 0.91 | 0.06 | 10.4 | 10.1 | 11.9 | 7.0 |
| V83A g0_76599k (held 13:57) | 1.5 | 0.72 | 0.19 | 10.7 | 10.5 | 11.1 | 7.8 |
| V82A final (parent) | 18.6 | 0.75 | 0.16 | 10.7 | 10.5 | 11.4 | 7.6 |
| V104 w1 g0_71200k | 51.2 | 0.53 | 0.34 | 20.8 | 20.1 | 8.4 | 4.6 |
| V102 final (parent) | 62.0 | 0.56 | 0.34 | 19.7 | 19.1 | 8.4 | 4.6 |
| V105 g0_59155k (held 13:57) | 18.0 | 0.50 | 0.44 | 21.8 | 21.4 | 8.4 | 4.9 |
| V103 final (parent) | 18.3 | 0.44 | 0.38 | 22.0 | 21.5 | 8.3 | 4.6 |

- V83B is below its parent: falls 0.06 -> 0.12, and its lean did not move toward 14.6. The extreme angle cost did not buy more lean in 3 h; the 15:44 probe showed the parent falling forward once it leaned 14.5.
- V104 is +1.1 cm/s at the same falls and pitch; its score is lower on the share within 1 deg of 8.0.

No change: this run stops at 17:38 (sprint). Its FINAL evaluates both the w1 and the latest checkpoints, with the parents as refs.
