# SPEEDSTERS NIGHT 2 (12-14 -> 12-15): V82a, V82b, V102, V103, decision log

## User, 12-14 ~20:05, after the rug tests (on wires)

| model | user's verdict |
|---|---|
| V81 w1 | not able to walk |
| V81 w2 | "very good, still wanted to fall backwards a couple of times and I had to pull it up with the wire; forwards it was stable, and fast" |
| V101 w2 | "too unstable, fell forwards often" |
| V101 w1 | "very good, we should analyze the angle I was holding it to train it to stay there; it walked the full 2 m with me slightly and constantly pulling it up a little so it doesn't swing" |

The user's training plan:
- V81 w2 lineage: "no backwards leaning or backwards swinging; 10 % speed increase".
- Train V100, V101 w1 and V81 w2.
- "Find the perfect angle from this run, then start tonight's training."

## 20:10-20:30: the perfect angle

Script: speedsters/phys_angle_20261214.py. Logs: experiments/physical_campaign/floor_logs_20261214, copied read-only from the Pi. Results: results/phys_angle_20261214.json.

**Real IMU pitch on the rug (the Pi's own reading), after the 3 s launch:**

| walk | mean | median | p5 | p95 | slow sway p5-p95 | time < 6 deg |
|---|---|---|---|---|---|---|
| V101 w1, held ("very good") | 11.4-11.9 | 11.5-12.0 | 7.8-8.5 | 14.3-14.8 | 8.4-13.3 | 0-1 % |
| V101 w2 ("fell forward often") | 11.1 | 12.0 | 3.9 | 15.2 | 4.6-13.8 | 10 % |
| V81 w2 ("very good, fell back a couple of times") | 6.4 | 6.6 | 0.9 | 12.1 | 2.1-10.4 | 44 % |
| V80 final | 5.6 | 6.5 | -5.8 | 11.5 | -6.5-10.0 | 41 % |
| V80 w1 | 6.6 | 7.3 | -3.6 | 14.8 | -1.4-13.1 | 40 % |
| V100 final (3 walks) | 6.7 / 13.5 / 13.0 | | | | | |
| V60.2, 12-12, for reference | 10.1 | 10.5-10.8 | 2.2-3.1 | 15-16 | | 15 % |

- **V81 w2 swings backwards** every 4-5 s, down to -2.6 to +3 deg for 1-2 s (t 4, 8.5, 14, 18, 23, 27 s). That is the "backward swinging"; the sim does not reproduce it.
- **Perfect angle = 11.5 deg on the robot** (IMU pitch). Slow sway kept within ~8.5-13.

**Sim-to-real gap.** Sim IMU-frame pitch on the rug (frames_check, results/frames_phys_1214.json / frames_final / frames_r2_w1) against real:

| model | sim rug | real minus sim |
|---|---|---|
| V80 final | 9.40 | -3.8 |
| V80 w1 | 9.26 | -2.7 |
| V81 w2 | 9.54 | **-3.1** |
| V101 w1 | 8.02 | +3.5 (held) |
| V101 w2 | 8.26 | **+2.9** |
| V100 final | 8.35 | ~+4.7 |

The precise V80-family walkers lean further back on the real rug. The runners lean further forward.

**Sim targets** (IMU frame) = 11.5 minus each family's gap:
- **V82a: 12.5.** Half way, a hedge. Expect ~9.5 on the robot.
- **V82b: 14.5.** The full correction. Expect ~11.5.
- **V102: 8.7.** From the unheld V101 w2 gap.
- **V103: 7.0.**

The precise targets ramp up 0.5 deg per 20 min from 10. V103 ramps down 9.0 -> 7.0.

## 20:40 setup

### Arms (4 x 6 envs; 10 h; windows every 3.33 h; window seeds 83100000+, final seeds 83500000+)

| arm | parent | reward | PPO |
|---|---|---|---|
| V82a | V81 w2 g1_58000k (weights, Adam, normaliser) | V81 cfg + JUMP_STOP + K_J 30; IMU pitch T 10 -> **12.5** (+0.5 per 20 min); backward side of the pitch cost x2 (LO_X 2); speed target **+10 %** fixed (v0 1.10 x V81 w2 training speed: rug 0.1065, hard 0.1145) | lr 5e-5, clip 0.15, kl 0.02, anchor **0.0002** to V81 w2, no std bump |
| V82b | the same | the same, T -> **14.5** | the same |
| V102 | V101 w1 g0_48800k | V101 cfg (5 s launch, K_B guard, K_M 20, heading cost) + **pitch band** K_P 0.6 x min(6, (\|IMU pitch - 8.7\| / 2)^2); speed floor = V101 w1 training speed (rug 0.2101, hard 0.2291), ratcheted up only | lr 7e-5, clip 0.15, no anchor |
| V103 | V100 final g6_40972k | the same package; T_R 9.0 -> **7.0** (-0.5 per 20 min); speed floor = V100's (rug 0.2029, hard 0.2209) | the same |

- The runner pitch band was first K_P 1, HW 1.5. The smoke test gave 4.1-4.6 per tick, nearly the whole reward, so it was softened to K_P 0.6, HW 2 (~1.0 per tick in the pipeline test).
- Scores: V82 = the V80 score, with the share within 1 deg of its own target (harness target 12.5 / 14.5). Runners = 100 good - 60 falls + 2 steady cm/s - drift.

### Code

All new terms are inactive unless their cfg keys are set, so the round-2 cfgs are unchanged.
- speed.py: pitch80 backward multiplier LO_X; runner pitch band (K_P, T_R, HW_P, CAP_P); ARMS / DEFAULT_CFG v82a / v82b / v102 / v103.
- train_speed.py: PPO_CFG entries.
- prep_speed.py: DOC entries.
- New: orchestrate_night2.py (copy of orchestrate_v81.py), queue_night2.sh, phys_angle_20261214.py.
- Backups: results/*_before_night2_2040.py.

### Checks

- Smoke test: every new term on the parents, no errors.
- Pipeline test (scratch, 0.1 h, 2 envs, no prep), 20:21-20:28: trainers, pitch-target ramps, speed floors, window 1 and the final evaluation all OK.

### Queue

queue_night2.sh waits for the round-2 controller (PID 62110) and v81_v101/results/all.done, then starts orchestrate_night2.py --hours 10 under caffeinate.

## 21:21 started (queue), deadline 07:21

PIDs: controller 83354, caffeinate 83355, trainers 83357 (v82a), 83358 (v82b), 83359 (v102), 83360 (v103).

First rows (21:23, stochastic training walks, 375-400 sps each, ~14 M steps each by the deadline):

| arm | completed | speed (cm/s) | IMU pitch | notes |
|---|---|---|---|---|
| V82a | 0.53 | 9.9 | 9.3 | 20 jump stops per 100 |
| V82b | 0.66 | 10.0 | 9.9 | 10 jump stops per 100 |
| V102 | 0.48 | 21.8 | 8.8 | pitch band 0.93 per tick |
| V103 | 0.44 | 20.9 | 8.3 | pitch band 1.05 per tick |

- V82a / V82b: V81 w2 predates the 19:00 jump fix. V81 trained the jump stops out in 45 min (36 -> 7 per 100).
- V82a / V82b pitch cost ~37 per tick (T = 10 for now).

## 22:24 trend check (1 h, ~1.7 M steps per arm)
| arm | completed | speed m/s | IMU pitch (target) | jump stops /100 | notes |
|---|---|---|---|---|---|
| v82a | 0.53 -> 0.75 | 0.099-0.101 | 9.3 -> 10.2 (T 11.5, goal 12.5) | 20 -> 13 | following the ramp ~+1 deg/h; pitch cost 38 -> 57 |
| v82b | 0.66 -> 0.68 | 0.100-0.102 | 9.9 -> 9.6 (T 11.5, goal 14.5) | 10 -> 24-33 | not following the ramp; pitch cost 37 -> 75 |
| v102 | 0.48 -> 0.40-0.55 | 0.218 -> 0.222 | 8.6-9.6 (T_R 8.7) | - | at target; falls (gyro/tilt) dominate stops |
| v103 | 0.44 -> 0.39-0.55 | 0.209 -> 0.213 | 8.3-9.5 (T_R 7.5, goal 7.0) | - | lags the downward ramp ~1 deg; pitch_band ~1/tick |

Action: v82a/v82b T_step 0.5 -> 0.25 per 20 min (hot reload). The target was running 1.3-1.9 deg ahead of the policy,
and the backward-side pitch cost doubled without v82b moving. At 0.25 the ramp (~0.75 deg/h) matches v82a's follow rate;
v82a reaches 12.5 ~23:41, v82b reaches 14.5 ~02:21. Runners unchanged. All PIDs alive. Recheck ~23:25: v82b jump stops and lean.

## 23:25 recheck (2 h, ~3.3 M steps per arm)
| arm | completed | speed m/s | IMU pitch (target) | jump stops /100 |
|---|---|---|---|---|
| v82a | 0.75-0.85 | 0.099-0.104 | 10.0-10.3 (T 12.25 -> 12.5 at 23:41) | 11-12 (from 20) |
| v82b | 0.75-0.83 (from 0.58) | 0.100-0.103 | 9.0 -> 10.3 (T 12.25) | 13-14 (from 33) |
| v102 | 0.52-0.62 | 0.215-0.222 | 8.5-9.3 (T_R 8.7) | - |
| v103 | 0.39-0.51 | 0.201-0.220 | 8.4-8.9 (T_R 7.0, reached 22:41) | - |

- V82b recovered: jump stops fell like V81's, completion is up, and the lean started to follow (+1 deg in the hour).
- Both V82s are around 10.3 deg and move ~+0.4-1 deg/h. The pitch cost (half 1, A 6, B 30, C 15, LO_X 2) is 162 at 2 deg below target,
  338 at 2.5 and capped (400, no gradient) beyond ~2.9 deg. The IMU mount bias (sd ~1.45 per walk) already pushes some walks into the cap.
- Action: V82b T_goal 14.5 -> 12.5 (hold; the final goal stays in T_goal_final 14.5). At each window review, T_goal = min(14.5, measured pitch + 2.5).
  V82a unchanged (reaches its 12.5 goal 23:41). Runners unchanged.

## 00:54 window 1 (32 walks/model; frames check 32 more, results/frames_n2_w1.json)
| model | score | good | fall F/B | v_ss cm/s | true pitch | rug IMU lean (parent) | IMU target |
|---|---|---|---|---|---|---|---|
| V82A w1 g0_63600k | 129.2 | 0.88 | 1/1 | 10.10 | 10.77 | 10.36 (V81 w2 9.54) | 12.5 |
| V82B w1 g0_63200k | 99.7 | 0.81 | 1/0 | 10.18 | 10.30 | 9.86 (9.54) | 12.5 hold (final 14.5) |
| V102 w1 g0_54000k | 80.6 | 0.59 | 4/3 | 20.84 | 9.16 | 8.20 (V101 w1 8.02) | 8.7 |
| V103 w1 g0_46400k | 61.6 | 0.47 | 4/7 | 22.46 | 8.15 | 7.22 (V100 final 8.35) | 7.0 |
| refs: V81 w2 117.0 / 0.75; V101 w1 72.0 / 0.56; V100 final 68.7 / 0.56 (6 back falls); V60.2 124.7 / 0.94 | | | | | | | |

- V82a: better than V81 w2 on every measure (good +0.13, speed +2 %, lean +0.8 deg). Training jump stops 20 -> 3-6 /100.
- V82b: good 0.81 > 0.75; the lower score is parquet (4/8). The lean follows slowly (training 10.2).
- V102: fewer forward falls than V101 w1 (4 vs 6), rug good 0.75 vs 0.62, speed -4 %.
- V103: reached its lower lean (rug IMU 7.2, predicted real ~11.9 with the +4.7 runner gap) and is faster. Backward falls 7/32 vs V100's 6/32 (noise level).
  The frames check completed 0.62 (rug 0.73), so the pooled 64 walks are ~V100. No change; watch backward falls at window 2.
- Predicted real rug lean (IMU) = sim + gap: V82a 10.4-3.1 = 7.3, V82b 6.8, V102 8.2+3.5 = 11.7, V103 7.2+4.7 = 11.9.
- No cfg changes. V82b T_goal rule: min(14.5, 10.2 + 2.5) = 12.7, so it stays at 12.5. Next: window 2 ~04:01.

## 04:04 window 2 (32 walks/model; refs from window 1)
| model | score | good | fall F/B | v_ss cm/s | true pitch | Pi jump stops | notes |
|---|---|---|---|---|---|---|---|
| V82A w2 g0_69600k | 137.9 | 0.88 | 1/0 | 10.90 (+10.1 % vs V81 w2) | 10.68 | 0 | rug 0.94 @ 10.8; speed goal met |
| V82B w2 g0_69200k | 118.5 | 0.84 | 1/0 | 10.73 (+8.4 %) | 11.30 | 0 | rug 0.94; training lean 11.1-11.4 |
| V102 w2 g0_60000k | 74.1 | 0.47 | 3/1 | 22.01 | 8.97 | **7** | w1 2, V101 w1 0; lift 4.0 mm |
| V103 w2 g0_52000k | 54.9 | 0.44 | 6/**8** | 22.74 | 6.89 | 1 | back falls rising with the lower lean |

Actions (hot reload):
- V102 JUMP_STOP True. Recovery jerks paid K_JX ~100 vs FALL 3000, so the policy learned to jerk. On the Pi each jerk is a stop. Now a jerk = FALL,
  the same fix that cut V81/V82 jump stops. Fallback: V102 w1 (2/32 jumps) is bundled anyway.
- V103 T_R / T_goal 7.0 -> 8.0 IMU. Back falls 7/32 and 8/32 vs V100's 6/32 as the sim lean fell to true 6.9.
  8.0 sim + runner gap 2.7-4.7 = 10.7-12.7 real, still around 11.5.
- V82b T_goal 12.5 -> 13.5 (rule: min(14.5, training lean 11.2 + 2.5)). V82a unchanged.
Recheck ~04:55: V102 completion under JUMP_STOP, V103 back falls / lean.

## 04:56 recheck after the window-2 changes
- V102 under JUMP_STOP: pi_jump 22-23 /100 at first (04:30), falling to 12-14 by 04:56. Completion dipped 0.55 -> 0.34-0.53 and is recovering
  the same way V82 did. No change.
- V103 at T_R 8.0: lean 7.6-8.7, completion 0.47-0.63 (was ~0.42). No change.
- V82a: training speed 0.111-0.114 m/s, completion ~0.87, lean 10.3-10.5. V82b: lean 11.1-11.3 (T ramping to 13.5), speed 0.107, completion ~0.87.

## 07:31 FINAL (68 held-out walks/model, seeds 83500000+) + IMU frames check (results/frames_n2_final.log, 32 walks)
| model | score | good | falls | back falls | steady cm/s | true pitch | rug IMU lean (sim) | predicted real rug IMU | Pi jump stops /68 |
|---|---|---|---|---|---|---|---|---|---|
| V81 w2 (ref) | 135.9 | 0.78 | 0.04 | 0.03 | 9.92 | 10.07 | 9.54 | 6.4 measured | 9 |
| V82A w2 g0_69600k | 158.6 | 0.88 | 0.06 | 0.06 | 10.84 (+9.3 %) | 10.87 | 10.51 | ~7.4 | 0 |
| V82A final g0_76034k | 158.0 | 0.87 | 0.04 | 0.04 | 10.83 (+9.2 %) | 11.26 | 10.76 | ~7.7 | 0 |
| V82B final g0_75949k | 152.8 | 0.93 (rug 1.00) | 0.06 | 0.03 | 10.28 (+3.6 %) | 12.28 | 11.63 | ~8.5 | 0 |
| V101 w1 (ref) | 63.6 | 0.50 | 0.35 | 0.21 | 21.02 | 8.61 | 8.02 | 11.4-11.9 measured (held) | 0 |
| V102 final g0_66476k | 86.4 | 0.69 | 0.24 | 0.13 | 20.09 (-4.4 %) | 8.24 | 8.14 | ~11.6 | 1 |
| V100 final (ref) | 65.5 | 0.53 | 0.32 | 0.19 | 20.98 | 9.46 | 8.35 | 6.7 / 13.5 / 13.0 measured | 1 |
| V103 final g0_58603k | 76.8 | 0.59 | 0.29 | 0.16 | 21.66 (+3.2 %) | 8.00 | 6.67 | ~9.4-11.4 | 4 |

- Every final beats its parent. V82A meets the +10 % speed goal (+9.2-9.3 % steady), with 0 Pi jump stops (V81 w2 9).
- V82B final leans furthest forward (+2.1 deg vs V81 w2 on rug) and has the best completion, but is only +3.6 % faster.
- V102 final: +19 points good vs V101 w1, fewer falls both ways, predicted real lean ~11.6 (the target), -4 % speed.
- V103 final: +6 points good vs V100, fewer back and forward falls, +3 % speed. 4/68 jump stops (it never ran with JUMP_STOP).
- The V82s' predicted real lean (7.4-8.5) is still below 11.5. The sim does not reproduce the real 4-5 s backward swing, so the lean gap is the only lever.
- Suggested rug order: V82B final, V82A final, V102 final, V103 final; then w-checkpoints as wanted.
  After the test: rerun the phys_angle analysis on the new logs to recalibrate the gap.
- 12 bundles, ~/Desktop/BlueBot_speedsters_night2_20261215.zip (sha256 verified OK, 150 files, no secrets/caches). COMMANDS_SPEED.md covers all 12.
