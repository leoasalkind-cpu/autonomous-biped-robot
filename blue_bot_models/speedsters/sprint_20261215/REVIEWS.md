# SPEEDSTERS SPRINT (12-15, simulation only): decision log

**Request (user 12-15 15:38):** "in 2 hours eval todays models and then pick the best and fasted to train alone for 2 hours to reach
25 cm/s in real life."

## Plan (orchestrate_sprint.py, launched by launch_sprint.sh)

1. **17:38: stop today's runs.**
   - Each arm still training gets a `stop` through its run's own control.json: V83b and V104 in angle_20261215, V106 and V107 in imit_20261215.
   - The trainers save a checkpoint when stopped.
   - Then the two controllers (verified PIDs 15633 / 16674) are ended, so their later windows and deadlines (19:38 / 21:37 / 18:21 / 21:52) do not run.
2. **Evaluate today's models.**
   - Each run's own FINAL (its final(), same seeds and walks as planned; bundles deferred).
   - Covers every window checkpoint and the latest checkpoint of V83a / V83b / V104 / V105 / V106 / V107, against their parents, with V60.2 as the score base.
3. **Pick "the best and fastest".**
   - Pool: today's runner checkpoints (V104-V107). The precise V83s are built for ~10-11 cm/s.
   - v\* = the fastest steady speed. Eligible = steady >= 0.92 v\* and good >= 0.5.
   - Pick = the best run score among the eligible.
4. **V108 = the pick, trained alone for 2 h** (10 envs = the whole Mac).
   - Reward = the pick's live cfg with the speed pushed:
     - W_V 1.0 -> 1.5;
     - K_T 1 -> 2;
     - speed target v_tgt raised every 20 min to 1.06 x the training speed, toward rug 0.33 / hard 0.36 m/s.
   - Removed: imitation terms, speed cap, wire and pitch-target ramps.
   - Kept: the angle cost (PX at the pick's T_R), the Pi target-step stop, the margins to the Pi stops, FALL 3000 and every protective stop.
   - PPO: lr 1e-4, clip 0.2, 100k critic warm-up.
   - Meanwhile prep_speed.py bundles every checkpoint of the two stopped runs (nice 15, one at a time).
5. **~19:55 FINAL of V108** (checkpoints at 40 / 80 min and the last).
   - Compared with the pick on new seeds 84900000+, in the same 68 walks.
   - Then REPORT_SPRINT.md, bundles, and ~/Desktop/BlueBot_speedsters_sprint_<date>.zip.
   - The angle and imitation zips come from the same pass: BlueBot_speedsters_angle_<date>.zip and BlueBot_speedsters_imit_<date>.zip.

## 25 cm/s on the robot: what it means in the simulator

- The only measured real speed is V60.2: about 5 cm/s on the robot vs 6.6 cm/s sim steady on the rug (0.75; 0.83 against its 6.0 average rug speed). 25 cm/s real is therefore about 33 cm/s sim rug steady.
- Today's runners walk 20-22 cm/s steady in the sim, so the goal needs about +50 %. Two hours have given +5-10 % in past runs.
- The policy sets its own step rate. Night-2 finals:
  - V60.2: 4.7 steps/s, 7 cm/s.
  - V82s: 4.4-4.6 steps/s, ~10.5 cm/s.
  - Runners: 3.9-4.2 steps/s, ~21 cm/s steady, about 50 mm per step at steady.
- 33 cm/s means about 80 mm steps at 4.1 steps/s, or a faster step rate. Both must stay inside the Pi's joint-target step limit (0.12 rad per tick, kept).

Code changes (backups in code_before/):
- speed.py: SPRINT block, V108 built from pick.json.
- train_speed.py: PPO_CFG['v108'].
- prep_speed.py: DOC['v108'].
- New orchestrate_sprint.py.

## 16:45: pick rule fixed (controller relaunched, PID 21300 -> 23473; it was only waiting)

The run scores of the two FINALs cannot be compared with each other:
- they use different seeds;
- their angle targets differ: 8.0 / 6.8 sim in the angle run vs 11.7 in the imitation run.

At the windows, the same V102 final scored 62.0 in the angle run and 36.4 in the imitation run.

New "best" = a common score: 100 good - 60 falls + 2 x steady cm/s - drift cm/m (no angle term), minus the same score of V102 final g0_66476k in that run's FINAL. Both FINALs evaluate V102 final as a ref, so subtracting it cancels each run's seed difficulty.

Window 1, for reference (steady cm/s / falls):

| model | steady cm/s | falls |
|---|---|---|
| V104 | 20.8 | 0.34 |
| V105 | 21.8 | 0.44 |
| V106 | 20.2 | 0.16 |
| V107 | 20.3 | 0.28 |

Checked on the night-2 data: the pick rule works.

## 19:10: FINALs and pick (70 min later than planned)

- 17:38: all four arms stopped within seconds through control.json.
- Delay: the step that ends each old controller waited for it to have no live child processes. Each controller still had one (most likely Python's multiprocessing resource tracker, which lives as long as its parent). So each wait ran its full 40 min timeout: angle ended 18:18, imit 18:58. FINALs 19:06 / 19:10. V108 started 19:10:39 with the full 2 h (deadline 21:10:39).
- FINALs: angle 748 walks of 11 models in 7.3 min; imit 476 walks of 7 models in 4.4 min.

Runners (common score = vs V102 final in the same FINAL; steady = sim rug steady cm/s):

| model | run | steady | good | falls | drift cm/m | IMU lean | common |
|---|---|---|---|---|---|---|---|
| **V107 w1 g0_70000k (pick)** | imit | 20.3 | 0.72 | 0.19 | 11.1 | 9.5 | **+4.2** |
| V106 w1 g0_52400k | imit | 20.4 | 0.65 | 0.24 | 10.2 | 10.2 | -4.6 |
| V107 w2 g0_72696k | imit | 20.1 | 0.65 | 0.25 | 10.1 | 9.8 | -6.1 |
| V104 final g0_73284k | angle | 20.7 | 0.68 | 0.22 | 9.9 | 8.7 | -7.1 |
| V105 w1 g0_59155k | angle | 21.7 | 0.62 | 0.22 | 6.1 | 7.9 | -7.2 |
| V104 w1 g0_71200k | angle | 20.7 | 0.65 | 0.22 | 9.3 | 8.4 | -9.3 |
| V106 w2 g0_54979k | imit | 19.6 | 0.60 | 0.28 | 9.7 | 10.9 | -12.7 |
| V101 w1 (ref) | imit | 21.2 | 0.60 | 0.28 | 9.3 | 9.6 | -9.1 |
| V103 final (ref) | angle | 21.4 | 0.63 | 0.26 | 6.5 | 7.9 | -9.3 |
| V102 final (ref, base) | angle / imit | 19.9 / 20.6 | 0.72 / 0.69 | 0.19 / 0.22 | 7.4 / 11.2 | 9.0 / 8.8 | 0 |

- Fastest v* = V105 w1 at 21.7; eligible >= 19.95 and good >= 0.5 (6 runner checkpoints).
- The pick is only +4 over V102 final; today's runner training gave little over last night's best.
- Precise V83s (not in the pool): V83A w1 +14.2, V83B w1 +13.9 at ~10.5 cm/s with 1 % falls, about as good as V82A/B final.

V108 cfg = V107's live cfg minus imitation / V_CAP / T ramps, with W_V 0.5 -> 1.5, K_T 1 -> 2, JUMP_STOP on, T_R 11.0 kept, v_tgt rug 0.200 / hard 0.227 (1.06 x training median 0.189 / 0.214).

## 21:14: V108 result (2 h alone, 70.0M -> 80.4M steps, ~1400 steps/s)

FINAL, 68 walks on seeds 84900000+ (common = 100 good - 60 falls + 2 steady - drift):

| model | steady | rug steady | ~robot | good | falls | drift | IMU lean | common |
|---|---|---|---|---|---|---|---|---|
| V107 w1 (pick) | 19.9 | 19.5 | 14.7 | 0.78 | 0.13 | 9.5 | 9.2 | 100.5 |
| V108 m40 | 19.3 | 19.0 | 14.2 | 0.65 | 0.15 | 10.6 | 9.7 | 83.3 |
| V108 m80 | 19.3 | 18.8 | 14.1 | 0.68 | 0.16 | 11.6 | 10.1 | 85.4 |
| V108 final | 20.6 | 20.2 | 15.2 | 0.63 | 0.16 | 9.3 | 10.2 | 85.3 |

- V108 final: +3.5 % steady speed and leans closer to the 11.0 target; fewer good walks (0.63 vs 0.78) and slightly more falls (0.16 vs 0.13).
- Training: speed flat (rug ~0.19), Pi target-step stops fell 15-20 -> 7-10 per 100 walks; the extra speed pay went into survival, not stride (step ~35 mm, 4.1 steps/s unchanged).
- 25 cm/s on the robot (~33 sim) not reached: best estimate ~15 cm/s for both.
- Fix before reuse: stop_runs children() wait never empties (likely multiprocessing resource tracker), cost 2 x 40 min.
