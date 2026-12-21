# SPEEDSTERS round 2: V81 and V101, decision log

User request, 12-14 13:15: "v80's need to be faster (without loosing reliability). v100's need to be more reliable (without loosing speed, we can also try to slightly keep it in a straiter). lets run another training for the next 7 hours for both: v101, v81".

## 14:14 setup

Controller: speedsters/orchestrate_v81.py --hours 7.
- PID 62110, held awake by caffeinate -i -m -s -w (PID 62113).
- Deadline 21:14.
- Windows at ~16:34 and ~18:54 (every 2.33 h).
- 8 envs per lineage.

Everything for this round lives in speedsters/v81_v101/: runs, results, logs, REPORT_V81_V101.md, control.json.

Seeds:
- Window seeds 81100000+ and final seeds 81500000+. Both are new: never used by the night run or the videos.
- V60.2, V80 final and V100 final are evaluated on the same seeds as references.

### V81, from V80 final g4_42905k

Weights, Adam state and reward normaliser are carried over.

**Why V80 stopped getting faster.** V80's KL anchor (0.01, to V60.2) dominated its updates all night:
- anchor_loss 2.2-3.4 x 0.01 = 0.022-0.034, against |pg_loss| 0.003-0.013.
- Its mean action stayed within 1.3-1.6 deg of V60.2. V100, with no anchor, moved 11-14 deg.
- approx_kl ~0.025 kept tripping the 1.5 x 0.01 early stop.

That fits the per-surface lean staying exactly V60.2's for 9 h, and speed flat at ~9.3 cm/s for 6 h.

**PPO:**
- Anchor 0.002, now to V80 final.
- lr 3e-5 -> 5e-5.
- clip 0.1 -> 0.15.
- target_kl 0.01 -> 0.02.
- Exploration std x exp(0.15), once at the start.

**Reward:**
- Same as V80 final: pitch A 6 / B 30 / C 15 in the IMU frame, lift floor K_C 12, the same Pi checks and stop charges. Reliability and the two rules stay protected by the same costs.
- Speed target v0 = 1.25 x V80's training speed over its last ~2 M steps (rug 0.0895 -> 0.1119, hard 0.0997 -> 0.1246 m/s).
- The target rises x1.15 at each window.

### V101, from V100 final g6_40972k

Weights, Adam state and reward normaliser are carried over.

**PPO:**
- lr 1e-4 -> 7e-5.
- clip 0.2 -> 0.15.
- Anchor 0.

**Reward, "more reliable without losing speed":**
- **Speed floor instead of a rising target.** v_tgt = V100's training speed (rug 0.2029, hard 0.2209 m/s). Every 30 min it is raised to V101's own training median, never lowered and never pushed above what V101 does.
  - V100's target had been saturated since ~05:00, a constant cost with no gradient.
  - The uncapped pay for speed is unchanged, so going faster still pays.
- **Launch ramp (PAY_T1 3 s).** The speed pay is scaled by t / 3 s during the launch. ALIVE is paid in full.
  - V100's falls are mostly launch falls.
  - In the session simulator on the rug, V100 completed the launch on only 7 of 16 starts.
- **Margin cost** to the Pi stops: K_M 15 -> 20.
- **More low-grip practice:** P_PARQUET 0.25 -> 0.35 (levels 0-3). V100 completed 2 of 12 parquet walks.

**Reward, "slightly straighter":**
- Per tick: K_H 0.5 x min(4, (max(0, |heading error| - 2 deg) / 8 deg)^2), heading measured against the start heading.
- At 10 deg this costs 0.5 per tick, against speed pay ~3 + alive 2.
- It also targets the parquet heading stops (6 of 12 for V100 final).

### Scores

- V81 = the V80 score.
- V101 = 100 good - 60 falls + 2 x steady cm/s - drift cm per m.

### Pre-flight

- Pipeline test (13:21-13:44, scratchpad, 2 envs, 0.12 h): trainers, window, refs, final evaluation and report all passed.
  - The Mac idle-slept during the test (13:28-13:43, sleep after 1 min). The real run is held by caffeinate.
- Backups: results/*_before_v81_v101_1320.py.
- orchestrate_speed.py now iterates only v80 / v100 (unchanged behaviour).

## 15:40 trend check (training rollouts, stochastic; 1.43 h in)

**V81** (43.5 -> 47.8 M steps). Each line is a ~10 min bin, first -> last. V80's last 40 min at the end of the night run are shown for comparison.

| | V80 night end | V81 14:25 | V81 15:39 |
|---|---|---|---|
| completed | 0.84-0.87 | 0.89 | 0.90-0.95 |
| v_ss (cm/s) | 9.5-9.7 | 9.55 | 9.72-9.79 |
| v_ss rug / hard | 9.1 / 10.1 | 8.9 / 10.0 | 9.35 / 9.95 |
| in_band (IMU frame) | 0.35-0.41 | 0.38 | 0.43-0.45 |
| between-walk sd (IMU frame) | 1.7-1.9 | 1.83 | 1.42-1.63 |
| lift rug L/R (mm) | 5.4-6.0 / 4.9-5.2 | 5.9 / 5.7 | 5.3-6.0 / 5.2-5.7 |

- Reliability and pitch are a little better.
- Speed is up only ~2.5 %, mostly on the rug.
- **The anchor no longer dominates:** anchor_loss 5.3-6.2 x 0.002 = 0.011-0.012, against |pg_loss| 0.018-0.023. Mean action 0.8 deg from V80 final. approx_kl 0.012-0.014 (stop at 0.03). clip_fraction ~0.30.
- **Pitch and clearance still dominate the per-tick cost:** pitch ~40, clearance ~58, speed shortfall ~10.
- **Decision:** no change.
  - Window 1 raises the target x1.15 automatically. The shortfall cost and its gradient then roughly double: ~10 -> ~25 per tick at the current speed.
  - Decide at window 1 from the held-out evaluation.

**V101** (41.6 -> 45.9 M steps).

| | 14:25 | 15:40 |
|---|---|---|
| completed (all, stochastic) | 0.50 | 0.50-0.52 |
| completed on low grip (levels 0-3) | 0.19 | 0.31-0.35 |
| completed on parquet | 0.02-0.09 | 0.06-0.07 |
| v_ss (cm/s) | 21.8 | 22.7 |
| v_ss rug / hard | 20.4 / 22.5 | 21.0-21.4 / 23.2-23.4 |
| drift (cm per m) | 9.8 | 6.6-7.0 |

- Speed floor ratcheted at 14:44 and 15:14 to rug 0.218 / hard 0.230.
- **Decision:** no change. Both user goals are moving the right way (low-grip reliability up, drift down ~30 %), and speed is held.

## 16:37 window 1 (held-out, seeds 81100000+, 32 walks per model: rug 16, friction 8, parquet 8)

| model | score | good | falls | steady cm/s | in 9-11 (true) | lift mm | drift cm/m |
|---|---|---|---|---|---|---|---|
| V81 w1 g0_50800k | **164.4** | 0.97 | 0 | **9.40** | 0.35 | **8.04** | 13.3 |
| V80 final (ref) | 162.6 | 0.97 | 0 | 9.17 | 0.35 | 7.12 | 11.9 |
| V101 w1 g0_48800k | 87.8 | 0.66 | 0.25 | 21.2 | 0.19 | 5.66 | **5.2** |
| V100 final (ref) | 97.8 | 0.75 | 0.19 | 21.1 | 0.21 | 5.78 | 8.1 |
| V60.2 (parent) | 139.5 | 0.94 | 0.03 | 7.56 | 0.32 | 6.15 | 13.4 |

### V81

Small gains:
- Speed +2.5 % (rug 8.92 vs 8.58).
- Lift +0.9 mm (rug 4.94 vs 4.22).
- Reliability and the pitch band are the same as V80.
- One rug walk was stopped by the Pi target-step check (> 0.12 rad at 6.6 s). No falls.

Change: **anchor 0.002 -> 0.0005** (stop, then restart from the saved checkpoint as gen 1; no exploration bump).
- At only 0.86 deg from V80 final, the anchor term is already 60 % of |pg_loss|.
- It grows with the square of the move (each joint's std is only ~2.5 deg), so 0.002 would cap V81 at ~1-1.5 deg from V80. That is the same lock that stalled V80.
- Reliability stays guarded by the fall / Pi-stop charges, the per-window held-out evaluation and the collapse net. Every window checkpoint is kept.

Stage 1 is applied automatically: target x1.15 (rug 0.1287, hard 0.1433 m/s).

### V101

- **Straighter:** drift 5.2 vs 8.1 cm/m (-35 %). |lateral offset at the end| is smaller on most rug starts (e.g. 81100004: -31 vs -70 cm).
- **Speed held:** 21.2 vs 21.1 cm/s.
- **Not yet more reliable:**
  - Parquet 2/8 = V100.
  - Rug 12/16 vs 14/16.
  - The four rug stops are all **backward tips**: robot pitch 0-3 deg in the first seconds, then down to -9/-10 deg, Pi tilt rule at 3.6, 3.7, 5.7 and 9.3 s.
  - Paired by start, V101 leans 1-1.5 deg less forward than V100 on 14 of 15 rug starts with pitch data (e.g. 81100008: mean 1.6 vs 3.9). The starts that tip are the low-lean ones.

Change: **backward-lean guard** in the runner reward (code change in speed.py, so V101 is restarted from the saved checkpoint as gen 1):
- K_B 1.0 x min(4, ((4 - pitch) / 2)^2) per tick, robot-equivalent pitch.
  - 0 at >= 4 deg, 1 at 2 deg, 4 (cap) at <= 0 deg. Compare speed pay ~3 + alive 2.
  - The margin cost only acts from -11 deg (4 deg inside the 15 deg backward Pi boundary). By then the tip is already under way.
- Smoke test on g0_48800k (scratch runs dir): 0.26-0.77 per tick, no errors.

Code:
- speed.py runner branch: + cb (back_lean). Inactive unless the cfg has K_B.
- train_speed.py: `--ppo '{"beta": x}'` now overrides the arm's anchor.
- Backups: results/*_before_w1_1650.py.

**IMU-frame pitch check** (frames_check.py --tag r2_w1, 32 noise-free walks, seeds 80900000+, results/frames_r2_w1.json):

| | V81 w1 | V80 final |
|---|---|---|
| IMU-frame pitch | 10.20 | 10.10 |
| in 9-11 (IMU frame) | 0.48 | 0.48 |
| between-walk sd (IMU frame) | 1.35 | 1.45 |
| rug / friction / parquet pitch (IMU frame) | 9.56 / 10.88 / 10.41 | 9.40 / 10.80 / 10.36 |
| speed (cm/s) | 9.5 | 9.2 |
| completed | 0.81 | 0.84 |

- The pitch rules are kept exactly as V80.
- Completion differs by one parquet walk. This env mixes in friction 4-10 and the harsher sim tilt stop.

## 17:48 trend check (gen 1, ~1.1 h after the 16:41 restarts; training rollouts, stochastic)

### V81, anchor 0.0005

| | 16:49 | 17:48 |
|---|---|---|
| speed (cm/s) | 9.7 | 10.0 |
| rug / hard (cm/s) | 9.1 / 10.4 | 9.5 / 10.5 |
| completed | 0.88-0.89 | 0.88-0.94 |
| rug lift L/R (mm) | 5.5 / 5.5 | 6.3-8.3 / 6.0-6.8 |
| hard lift (mm) | 11-12 | 12.3-12.7 |
| in 9-11 (IMU frame) | 0.41 | 0.41-0.45 |
| between-walk sd | 2.0 | 1.4-1.5 |

- Speed +3 % in one hour, against +2.5 % in the 2.4 h of gen 0.
- The policy is now free to move: 0.81 -> 1.34 deg from V80 final. Anchor term 0.0072, against |pg| 0.018. approx_kl 0.022-0.024 (stop at 0.03). clip_fraction 0.37.
- **No change.**

### V101, backward-lean guard

- Completed (stochastic) 0.47-0.56, flat.
- Low grip 0.23-0.39, noisy.
- Speed 22.2-22.6 cm/s, held.
- Drift 6.4-7.8 cm/m.
- Guard cost only 0.045 per tick: the noisy training walks rarely lean below 4 deg.
- Stop shares are flat, except gyro 0.18 -> 0.23.
- Exploration std is shrinking on its own (log_std -2.66, ~1 deg per joint, against V100's -2.39).
- **No change yet.** The guard has had ~1 h. Judge it at window 2 on the deterministic held-out walks (rug backward tips).

## 18:57 window 2 (held-out, the same seeds as window 1, 32 walks per model)

| model | score | good | falls | steady cm/s | in 9-11 (true) | lift mm | drift cm/m | stops |
|---|---|---|---|---|---|---|---|---|
| V81 w2 g1_58000k | 136.3 | 0.78 | 0 | **9.79** | 0.35 | **8.68** | 10.6 | target step 6, heading 1 |
| V81 w1 g0_50800k | 164.4 | 0.97 | 0 | 9.40 | 0.35 | 8.04 | 13.3 | target step 1 |
| V80 final (ref) | 162.6 | 0.97 | 0 | 9.17 | 0.35 | 7.12 | 11.9 | heading 1 |
| V101 w2 g1_56000k | 89.9 | 0.69 | 0.22 | 20.9 | 0.20 | 5.12 | 7.5 | gyro 4, tilt 3, heading 2, target step 1 |
| V101 w1 g0_48800k | 87.8 | 0.66 | 0.25 | 21.2 | 0.19 | 5.66 | 5.2 | tilt 5, heading 3, gyro 3 |
| V100 final (ref) | 97.8 | 0.75 | 0.19 | 21.1 | 0.21 | 5.78 | 8.1 | gyro 4, tilt 2, heading 2 |

### V81

**Faster:** +6.8 % over V80 (rug 9.28 vs 8.58, parquet 9.39 vs 8.86). Lift +1.6 mm. Same pitch band. No falls.

**But the Pi's target-step check (> 0.12 rad per tick) ended 6 walks:**
- rug 3, parquet 3, at 2.5-6.6 s and once at 13.8 s.
- Cause: in training the step was only a cost (JUMP_STOP False, K_J 10 / K_JX 10 x lam).
  - jump_soft doubled in gen 1 (0.022 -> 0.050 per tick), still negligible next to pitch 34 / clearance 54.
  - The relaxed anchor let the policy take the cheap jumps.

Change, hot reload with no restart:
- **JUMP_STOP True.** A step over 0.12 rad ends the training walk with the usual stop charge, exactly as on the Pi.
  - V81's exploration noise is ~0.7 deg tick-to-tick (log_std -3.34), so noise alone does not trip it. That had been the reason for False with the noisy V100.
- **K_J 10 -> 30** (soft zone 4.5-6.88 deg).
- **Speed stage held at 1** (not 2), so the speed push does not grow while the jumps are trained out. Speed is still well below the stage-1 target (0.10 vs 0.129 / 0.143 m/s).
- Fallback: V81 w1 (164.4) is in the final evaluation and gets a bundle either way.

### V101

**Backward-lean guard:**
- Rug 14/16, as V100 (w1 12/16).
- Backward tips 4 -> 2. The 2 left are seeds 81100003 / 81100015, which V100 also fails.

**Parquet still 2/8 = V100.**
- The 6 parquet stops are launch slips: gyro 4, heading 2, at 0.8, 1.7, 2.4, 2.9, 4.5 and 8.5 s.
- Friction 6/8 (one target step at a 15.6 deg lean, one backward tip at 11.9 s).
- Drift 7.5, between w1 (5.2) and V100 (8.1).

Change, hot reload: **PAY_T1 and SHORT_T0 3 -> 5 s.** The speed pay ramps in over 5 s and there is no shortfall cost before 5 s: a gentler launch on every surface.

**19:11 follow-up (12 min after the hot reload, training rollouts):**
- **V81:**
  - Jump stops per 100 training walks went 0 -> 32-36 at once. The stochastic policy jumps more often than the held-out 6/32.
  - Then they fell back to 20, and completion recovered 0.54 -> 0.72.
  - Speed holds at 10.0-10.5 cm/s. jump_soft 0.11-0.12 per tick.
  - It is learning to avoid the jumps. No change.
- **V101:** completion 0.51-0.58, speed 21-22 cm/s (brief dip to 20.7 at 19:02). No change.

## 19:45 physical rug tests reported by the user (night-run models; the user holds the robot on wires and pulls it upright)

| walker | user | Pi stop |
|---|---|---|
| V80 final g4_42905k | "good, but needs to learn not to lean backwards; it wanted to fall back a few times -> raise its minimum allowed backward tilt" | 18.0 s, floor tilt 20.35 deg (pitch +20.2, roll +2.9). Stop plot: no forward tipping beyond the walking envelope |
| V80 w1 g3_9600k | "even better on the rug, but also kept wanting to fall backwards" | 26.1 s, floor tilt 20.04 deg (pitch +19.9). Stop plot: acceleration began AFTER release |
| V100 final g6_40972k | "the fastest by far, but we can train it to avoid falls better" | 12.5 s, floor tilt 19.96 deg + body rotation 4.35 rad/s. Stop plot: tipping forward faster BEFORE release |

- Requirement for the V80 lineage: raise the minimum allowed (backward) lean.
  - Not applied to the running V81 (the user is testing its window checkpoints now). It goes into tonight's run after the logs are measured.
- V100 lineage: fewer falls.
- The user picks tonight's overnight models after testing V81 / V101.
- Logs requested to experiments/physical_campaign/floor_logs, for the measured pitch and hw_analysis.
- Interim bundles for V81 w1/w2 and V101 w1/w2 built now (v81_v101/interim_w1w2, Desktop BlueBot_speedsters_v81_v101_w1w2_20261214.zip).

## 19:47 recovery check (45 min after the 19:00 hot reloads, training rollouts)

**V81:**
- Jump stops per 100 training walks: 32-36 -> 27 -> 21 -> 14 -> 7.
- Completion back to 0.85.
- Speed holds at ~10.0 cm/s.
- In 9-11 (IMU frame) 0.42-0.45.
- **No change.**

**V101, 5 s launch:**
- Completion 0.51 -> 0.60.
- Low grip 0.25-0.31 -> 0.45-0.50.
- Gyro stops 19-21 -> 14 per 100.
- Speed 21.7-22.3 cm/s, held.
- **No change.**

Next: the final at 21:14 (automatic: held-out evaluation on seeds 81500000+, every V81 / V101 checkpoint bundled, Desktop zip).

## 21:20 FINAL (held-out, new seeds 81500000+, 68 walks per model) and bundles

| model | score | good | falls | steady cm/s | lift mm | drift cm/m | target-step stops | rug / parquet good |
|---|---|---|---|---|---|---|---|---|
| V80 final (ref) | 135.2 | 0.82 | 0.10 | 9.00 | 5.28 | 9.6 | 0 | 0.92 / 0.42 |
| V81 w1 g0_50800k | **147.7** | 0.85 | 0.10 | 9.47 | 6.06 | 9.7 | 1 | 0.88 / 0.67 |
| V81 w2 g1_58000k | 136.9 | 0.76 | 0.07 | 9.64 | 6.89 | 9.0 | 8 | 0.88 / 0.42 |
| V81 final g1_64414k | 146.0 | 0.82 | 0.09 | **9.90 (+10 %)** | **7.51** | 10.3 | **1** | 0.88 / 0.42 |
| V100 final (ref) | 57.2 | 0.50 | 0.38 | 20.79 | 5.06 | 11.5 | 0 | 0.50 / 0.08 |
| V101 w1 g0_48800k | 72.5 | 0.56 | 0.29 | 20.81 | 4.40 | 7.3 | 1 | 0.67 / 0.17 |
| V101 w2 g1_56000k | 76.8 | 0.62 | 0.31 | 20.65 | 4.44 | 7.7 | 0 | 0.71 / 0.17 |
| V101 final g1_62536k | **77.6** | 0.59 | 0.28 | 20.84 | 5.46 | **6.2** | 2 | 0.71 / 0.00 |

- **V81 final:** +10 % speed over V80 at the same reliability, lift +2.2 mm. The 19:00 jump-stop fix worked (target-step stops 8 at w2 -> 1).
- **V101:** +6-12 pts good over V100 at the same speed; drift 11.5 -> 6.2-7.7 cm/m.
- **Bundles:** 6 bundles (all V81 / V101 checkpoints) in ~/Desktop/BlueBot_speedsters_v81_v101_20261214.zip (sha256 verified). Commands in v81_v101/COMMANDS_SPEED.md.
- V81 final has not been tested physically. It is the jump-fixed child of V81 w2, the user's pick.
- 21:21 night 2 started (speedsters/night2_20261214).
