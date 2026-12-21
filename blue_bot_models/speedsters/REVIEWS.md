# Speedsters: review log (decisions taken during the night)

The automatic 3-hourly results are in REPORT_SPEED.md. This file records every manual decision and the reason for it.

## 23:40 launch

- V80 and V100 both start from V60.2 g1_2162k, with 8 envs each, for 12 h (deadline 11:40).
- Reward settings are in speed.DEFAULT_CFG.
- V80 speed stage 0 targets V60.2's own speed, measured in this env as 6.01 cm/s on rug and 8.87 cm/s on hard floor.
- V100's speed target starts at 1.2× V60.2 and rises every 30 min.

## 00:45 early health check (1 h, ~2.8M steps each)

Quick check in the Pi harness without exploration noise. Spare seeds 80300000+, 16 walks per model: rug 8, parquet 4, friction 8 4. Source: results/check_1h.json.

| model | good | falls | cm/s (rug) | share 9-11 deg | lift L/R mm |
|---|---|---|---|---|---|
| V60.2 | 0.88 | 0.00 | 7.0 (6.2) | 0.15 | 5.9 / 6.3 |
| V80 g0_2400k | 0.81 | 0.00 | 7.1 (7.1) | 0.16 | 6.4 / 6.7 |
| V100 g0_2800k | 0.50 | 0.50 | 9.4 (11.2) | 0.19 | 7.0 / 7.5 |

Training statistics, which include exploration noise:
- V100's steady speed rose from 8.4 to 16.9 cm/s, while its completed walks fell from 0.85 to 0.69.
- V80's in-band share stayed flat at about 0.36. It deviated only 0.9 deg from V60.2, and its KL was 0.0045 against a 0.01 target, so it was learning too slowly.

Decisions:

1. **V100: falling was too cheap.** Half the harness walks ended in a Pi tilt-rule or gyro stop. I raised the reward for staying up and the fall penalty:
   - ALIVE 0.5 → 1.5 per tick
   - FALL 200 → 1000

   The change reloads live; no restart.

2. **V80: faster learning.**
   - lr 3e-5 → 1e-4
   - clip 0.1 → 0.2
   - target KL 0.01 → 0.02

   Method:
   - control.json id 1 stored the new settings.
   - I stopped the trainer by its verified PID 38277, so it saved g0_2917k.
   - The controller restarted it as gen 1 from g0_2917k (PID 40100).

   The controller log calls this a "crash restart", but it was deliberate, to change the PPO settings.

## 01:45 follow-up check (2 h)

Quick harness check (spare seeds 80300000+, 16 walks each; results/check_2h.json):
- **V80 g1_6400k** (60 min at the higher learning rate):
  - good 0.88, no falls
  - 7.4 cm/s (rug 7.2)
  - share 9-11 deg 0.18
  - lift 6.5 / 7.2 mm
  - Pitch is unchanged so far. Lift is a little above V60.2 (5.9 / 6.3).
- **V100 g0_6000k**: good **0.19**, falls 0.25. Stops:
  - target jump > 0.12 rad: **6**
  - gyro 2, heading 2, Pi tilt rule 2

  Training speed was ~19 cm/s, but the deterministic harness walks were stopped by the Pi checks.

**Finding:** the training env did not include two of the Pi's own protective stops:
- the per-tick joint-target step limit (0.12 rad = 6.9 deg);
- the joint-lag rule (> 6 deg for 0.6 s).

The harness and the real Pi both apply them, so V100 learned jerky target steps that the Pi would stop immediately.

Probe: V60.2 never exceeds ~5 deg per tick; its only big step is on the walk-end tick, which the harness ignores. V100 6000k trips the step limit in 2 of 4 walks.

**Decision (code change in speed.py; previous version kept as results/speed_py_before_pi_checks_0150.py):**
- Both lineages now treat the Pi's lag and step checks as protective stops. These are copied from the harness (pieval21): lag first, then step, skipped on the walk-end tick.
  - V80: the stop works like the Pi tilt rule (-50 plus the stop charge).
  - V100: the stop counts as a fall (-1000, and the rest of the walk is forfeited).
- V100 also gets a soft cost from 4.5 deg per-tick step: K_J 5 x min(1, ((step - 4.5) / 2.38)^2) per tick.
- Both trainers were stopped by verified PID (40100 V80, 38278 V100) and restarted by the controller from the checkpoint saved on stop:
  - V80 gen 2 from g1_6767k (lr 1e-4 kept)
  - V100 gen 1 from g0_6519k

  The controller log calls these restarts "crash restarts"; they were deliberate.

## 01:52 correction: the Pi step check is a steep cost, not a stop, in training

The first minutes after the restart showed the problem. V100 finished only 12% of its walks, and 56 of about 88 stops were the step stop.

Cause: exploration noise. V100's noise alone makes consecutive commands differ by about 0.047 rad (sigma). That trips 0.12 rad about every 14 ticks. On the Pi the policy runs without noise, so the stop mostly punished the noise, not the gait.

Change (speed.py; previous code kept as results/speed_py_jump_stop_0149.py; cfg JUMP_STOP false):
- Per tick: cost K_J x min(1, ((step - 4.5 deg) / 2.38)^2) + K_JX x (step - 6.88 deg) beyond the limit.
  - V100: K_J 5, K_JX 50 per degree. A probe showed the noise-free V100 6000k still reaches 7.4-7.5 deg, and the Pi stops at the first excess.
  - V80: K_J 10, K_JX 10 per degree, both x lam. V80 stays near 5 deg anyway.
- The joint-lag rule (> 6 deg for 0.6 s) stays a protective stop in both lineages.

Both trainers were restarted again by verified PID (42003, 42005):
- V80 gen 3 from g2_7034k
- V100 gen 2 from g1_6742k

The controller counted these as "crash" restarts (budget 6 per lineage; now V80 3, V100 2). From now on, manual restarts go through control.json, which does not use that budget.

## 02:43 window 1 review (3 h)

Pi harness, window seeds, 32 walks each (rug 16, parquet 8, friction 8). Full table in REPORT_SPEED.md.

| model | good | falls | cm/s (rug) | steady cm/s | pitch mean | share 9-11 | lift L / R mm | apex L / R mm |
|---|---|---|---|---|---|---|---|---|
| V60.2 | 0.97 | 0 | 7.95 (7.19) | 8.2 | 11.0 | 0.23 | 5.6 / 5.7 | 10.4 / 10.4 |
| V80 g3_9600k | 1.00 | 0 | 9.30 (9.02) | 9.5 | 10.9 | 0.27 | 6.4 / 6.6 | 11.3 / 11.3 |
| V100 g2_9200k | 0.56 | 0.31 | 12.3 (12.6) | 21.3 | 10.7 | 0.21 | 9.1 / 7.2 | 16.6 / 15.9 |

**V80**
- Results: +17 % speed (+25 % on the rug), +0.9 mm lift on both feet, clearance gate PASS, no falls.
- Pitch improved only a little: share 9-11 is 0.27 vs 0.23. The time outside the band still comes mostly from walk-to-walk lean (between-walk sd 2.0 deg, within-walk 0.8).
- The speed stage advanced automatically to 1 (x1.2 of V60.2).
- Decision: no change. lr 1e-4 has run for only ~1.5 h of the window because of the restarts.

**V100**
- Results: completed walks run at a steady 21.3 cm/s, 2.6x V60.2.
- Falls are 0.31 of walks: Pi tilt rule 5, gyro 5, heading 3, target step 1 (of 32).
- Decision (live reload): "don't fall" weighted more.
  - FALL 1000 -> 3000
  - ALIVE 1.5 -> 2.0
  - K_JX 50 -> 100 per degree beyond the Pi step limit

**Export pipeline test**
- prep_speed.py was run on the two window-1 checkpoints in a scratch folder with 2 rug starts.
- Bundles v19_sess_v80_w1_g3_9600k (8e3a58f52873) and v19_sess_v100_w1_g2_9200k (d5e4c3fe7ae7) built, with parity ~3e-7.
- Pi install folders, commands and zip were all produced. The test zip was deleted from the Desktop.
- Rug session check:
  - V80: first walk 2/2.
  - V100: first walk 0/2 (gyro stop). The V100 launch inside the V19 session (startup actor, then walk residual) is not robust yet.

## 04:10 mid-window check (window 2)

Training statistics since 02:43 (with exploration noise):
- **V80** (gen 3, 15.2M steps):
  - completed 0.89-0.96
  - steady 8.4-9.7 cm/s (rug 7.6-9.0, hard 8.9-10.2; stage-1 target rug 7.2, hard 10.6)
  - in-band 9-11 ~0.37 (V60.2 0.32 in this env)
  - lift on hard floor 11-12 mm (V60.2 10.7 / 9.4); rug about equal to V60.2

  No change.
- **V100** (gen 2, 14.5M steps):
  - steady 20 -> 22.3 cm/s
  - completed walks flat at ~0.50 in spite of FALL 3000 (stops per 100: tilt ~18, Pi tilt ~10, gyro ~13, heading ~7)

**Why the fall penalty stopped working past ~1500:**
- The reward normaliser clips each normalised reward at 10.
- The V100 return std is 148, so any fall penalty above ~1480 raw is clipped. Raising FALL from 1000 to 3000 only moved it from 6.8 to the 10 cap.
- With gamma 0.99 (horizon ~2 s), a fall a few seconds ahead also counts little when the step that causes it is taken.

**Probe** (V100 g2_14400k, 10 noise-free walks in the training env; script in the session scratchpad):
- 3 completed, 7 stopped, all within the first 1-6 s.
- The 7 stops:
  - backward tilt x3, at -13 to -14.5 deg (the Pi boundary for backward lean is 15)
  - gyro > 3 rad/s x2
  - forward Pi tilt x1 (18.9 deg)
  - heading > 20 deg x1

So V100's weak spot is the launch (the same as the rug session check at window 1). Completed walks run at 23-26 cm/s with gyro p95 ~2.0-2.1 rad/s and heading up to 17 deg.

**Decision: V100 margin cost** (code in speed.py, V100 only through cfg K_M; previous code kept as results/speed_py_before_margin_0435.py):
- Per tick: K_M x (mt^2 + mg^2 + mh^2), each term capped at 1.5:
  - mt = how far inside the last 4 deg before the Pi floor tilt boundary
  - mg = |gyro| above 2.2 rad/s, scaled to 1 at the Pi's 3.0 rad/s limit
  - mh = |heading error| above 12 deg, scaled to 1 at the Pi's 20 deg limit
- K_M = 5, so a tick at a limit is worth about as much as alive + speed pay (~5.3).
- The cost is paid on the ticks where a fall is being decided, so the clip and the discount above do not weaken it.

Applied:
- cfg via speed.write_cfg.
- control.json id 2 (stop, saved g2_14809k) and id 3 (restart from it) -> V100 gen 3, PID 47154, at 04:15.
- No crash budget used.

Smoke test before applying: K_M 5 adds 9-51 raw in total over a failed launch, mostly in its last 25 ticks.

Note on pitch frames: V60.2's 9-11 deg share reads 0.32 in the training env (n 22 rug walks, mean 9.2) and 0.17 in the window-1 harness (rug mean 11.4, n 16). Both use the same IMU gravity. The difference is within the walk-to-walk lean spread (sd 2-3 deg) on different seeds. All models are compared on the same harness seeds, so the ranking is fair, but absolute pitch carries about ±1 deg uncertainty.

## 04:55 V100 follow-up

The margin cost at K_M 5 had no effect in 40 minutes (2.3M steps). Completed walks stayed at 0.45-0.52, with tilt stops 21-35 per 100. The cost was only 0.04-0.06 per tick on average.

**Second launch-fall cause:** V100's below-target cost was charged from the first tick.
- During the launch the speed is ~0 against a v_tgt of ~0.27 m/s, so V100 paid the maximum below-target cost for the first 2-3 s.
- That pushes a violent start, the phase where all the probe falls happened.
- V80's speed terms already start at 3 s.

**Decisions:**
- speed.py: new cfg key SHORT_T0, set to 3 s. The below-target cost starts at 3 s. The previous code is kept as results/speed_py_before_short_t0_0500.py.
- K_M 5 -> 15.

Smoke test: g3_16800k, 2 noise-free launches. Both stopped at 2.7-2.8 s, with no below-target cost before 3 s and margin cost 17 and 56.

Restart: control.json ids 4/5 restarted V100 as gen 4 from g3_17210k at 04:56 (PID 48348). No crash budget was used.

## 05:42 window 2 review (6 h)

Pi harness, window seeds, 32 walks each (rug 16, parquet 8, friction 8). Full table in REPORT_SPEED.md.

| model | good | falls | cm/s | pitch mean | share 9-11 | between-walk sd | lift L / R mm | apex L / R mm |
|---|---|---|---|---|---|---|---|---|
| V60.2 | 0.97 | 0 | 7.95 | 11.03 | 0.23 | 2.38 | 5.6 / 5.7 | 10.4 / 10.4 |
| V80 w1 g3_9600k | 1.00 | 0 | 9.30 | 10.86 | 0.27 | 2.01 | 6.4 / 6.6 | 11.3 / 11.3 |
| **V80 w2 g3_20400k** | 1.00 | 0 | 8.53 | 10.75 | 0.28 | 1.90 | 6.9 / 7.0 | 11.8 / 11.9 |
| V100 w1 g2_9200k | 0.56 | 0.31 | 12.3 | 10.66 | 0.21 | 2.80 | 9.1 / 7.2 | 16.6 / 15.9 |
| **V100 w2 g4_19600k** | 0.41 | 0.47 | 10.1 | 11.31 | 0.18 | 3.05 | 6.8 / 5.8 | 16.6 / 15.7 |

- **V80:**
  - Results: no falls, lift and apex up again (+1.3 mm over V60.2), pitch share flat at 0.28.
  - Speed is down from 9.3 to 8.5 cm/s on all three surfaces. Still +7 % over V60.2.
  - The speed stage advanced automatically to 2 (x1.44 of V60.2: rug 8.7, hard 12.8 cm/s).
- **V100** by surface:
  - Friction 8: 0.88 good at 20.7 cm/s.
  - Rug: 0.38 good, 10 Pi tilt stops.
  - Parquet: 0/8. All 8 stopped at launch, gyro 4 and heading 4. Window 1 was also 0/8 on parquet.

### Finding 1: V100 never trained on parquet

- V60's training surfaces are 50 % rug and 50 % friction levels 4-10, so sliding friction is 1.27-2.5 off the rug.
- The harness parquet is 0.40-0.50.
- V80 and V60.2 walk gently enough to cope, but V100's launch slips into gyro and heading stops. A scratch run reproduced it: gyro stops after 0.4 s and 6.5 s on mu 0.43 and 0.48.

**Decision:** cfg P_PARQUET 0.25 (new speed.py code). A quarter of V100's walks now run on surf.PARQUET (mu 0.40-0.50), and the rest keep the V60 mix.

### Finding 2: the sim randomises the IMU mounting per walk, and the policy only sees the IMU

- Measured over 40 resets (domain.imu_tilt @ gravity vs true gravity): IMU minus true pitch has mean +0.31, sd 1.45 and range -2.4 to +2.8 deg.
- The V80 pitch cost and the harness both used true body pitch. About half of the between-walk lean variance (1.45^2 of ~2.0^2) was out of any policy's reach, which explains why the share stayed at ~0.28.
- On the robot, "10 deg" is the IMU reading. The Pi logs report it and the Pi tilt rule uses it.
- In the scratch run: V80 g3_20800k true pitch 9.33 (in band 0.65) vs IMU 10.16 (in band 0.77). The policy already holds its IMU reading near 10.

**Decision:** cfg PITCH_FRAME 'imu' (new speed.py code). V80's pitch cost uses the IMU-reported pitch, with the same 3.2 + cal_train offsets; the mean bias is ~0, so the calibration is unchanged.
- The harness still reports true pitch and cannot see the IMU frame, so its 9-11 share will stay limited by the bias spread.
- The training log now has both frames: pitch_mean / in_band (true) and pitch_mean_imu / in_band_imu, plus between-walk sd, and completed / speed on parquet.

### Applied

- Code backups:
  - results/speed_py_before_imu_parquet_0600.py
  - results/train_speed_py_before_imu_stats_0600.py
- control.json:
  - ids 6/7: V80 restarted as gen 4 from g3_21042k (PID 50006)
  - ids 8/9: V100 restarted as gen 5 from g4_20093k (PID 50032)
  - both at 05:46; no crash budget used.

### 05:48 pitch in both frames (new frames_check.py; results/frames_w2.json)

- Setup:
  - Training env in measure mode, noise-free, seeds 80900000+.
  - 16 walks per model on the V60 mix (rug / friction 4-10), plus 6 on parquet.
- Pitch by surface, IMU frame (true frame within ~0.4 deg except on friction):

  | model | rug | friction | parquet | in band (true / IMU) |
  |---|---|---|---|---|
  | V60.2 | 9.08 | 10.98 | 10.53 | 0.45 / 0.47 |
  | V80 w2 | 9.17 | 11.08 | 10.79 | 0.48 / 0.47 |

- Between-walk sd: IMU 1.64 vs true 1.84 for V80 (V60.2: 1.96 vs 2.19).
  - Most of the remaining spread is between surfaces, not IMU bias: rug ~9.1, hard ~10.6-11.1.
  - V80 has not changed this from V60.2 yet.
  - The fix is to lean ~1 deg more on the rug and ~1 deg less on hard floors. The IMU-frame cost gives the policy a reward it can actually observe and learn this from.
- V100 w2 on parquet: 0/6 (gyro 4, heading 2), the same as the harness.
- First training rows after the restart:
  - V80 in-band IMU 0.37, true 0.36.
  - V100 completed 0.30, parquet 0/x, the expected dip right after adding parquet.

## 06:45 trend check (1 h after the window-2 changes)

**V80** (gen 4, 24.6M steps): training in-band 0.35-0.45 in the IMU frame (0.37 at the restart).
- Between-walk sd in the IMU frame is down to 1.4-1.9 in several rows (2.0 at the restart).
- Pitch cost per tick 24-47 (was ~40-50).
- Speed ~9 cm/s against stage-2 targets of 8.7 rug / 12.8 hard; below-target cost 8-15 per tick.
- Lift about 8-9 mm.

No change.

**V100** (gen 5, 23.4M steps): parquet launches completed 0 % for the whole hour.
- One row reached 5 %.
- Overall completion 0.33-0.49, of which 25 % of walks are parquet.
- Speed elsewhere is unchanged at ~21 cm/s.

Going from friction >= 1.27 straight to 0.45 gave no learnable path.

The surface campaign (REPORT_SURFACE.md) notes that no surface coefficient is measured: parquet mu 0.40-0.50 is an estimate, but a plausible one for the real floor.

**Decision:** cfg LOW_LEVELS [0, 1, 2, 3] (new speed.py code). The 25 % low-grip share is now spread over the friction study's levels 0-3 (mu 0.45 / 0.66 / 0.86 / 1.07). Level 0 is the harness parquet.

Smoke test on g5_23200k:
- level 1 (mu 0.66): 1 of 3 completed at 21 cm/s
- level 0: 0 of 2

Backups: results/speed_py_before_low_levels_0650.py and results/train_speed_py_before_low_levels_0650.py.

control.json 10/11 restarted V100 as gen 6 from g5_23543k (PID 51789) at 06:46. The training log now also reports completed_low and n_low (levels 0-3).

## 08:55 window 3 review

**Harness, window 3** (results/window_3.json: 32 walks per model, rug 16 / parquet 8 / friction 8; true pitch frame):

| model | good | falls | v_ss cm/s | pitch | in 9-11 (true) | lift / apex mm |
|---|---|---|---|---|---|---|
| V60.2 parent | 0.97 | 0 | 8.22 | 11.03 | 0.23 | 5.61 / 10.37 |
| V80 w2 g3_20400k | 1.00 | 0 | 8.80 | 10.75 | 0.28 | 6.93 / 11.86 |
| V80 w3 g4_31600k | 1.00 | 0 | 9.55 | 10.82 | 0.28 | 5.92 / 11.47 |
| V100 w2 g4_19600k | 0.41 | 0.47 | 22.9 | 11.31 | 0.18 | 6.29 / 16.16 |
| V100 w3 g6_30000k | 0.59 | 0.25 | 21.5 | 10.33 | 0.19 | 5.38 / 15.28 |

- V80 speed by surface: rug 9.26 (parent 7.46), friction 8 10.49 (9.18), parquet 9.18 (8.78).
- V80 lift by surface vs parent: rug 2.54 (2.03), friction 8 7.93 (7.52), parquet 11.60 (12.43, below the parent).
  - Window 2 was higher everywhere (3.18 / 9.62 / 13.14), so stage 2 eroded lift.
  - Apex is still above the parent on every surface.
- V100 by surface: rug good 0.75 (0.38 in w2), friction 8 0.88, parquet 0/8 (stops: gyro / heading; 13.7 cm/s before stopping).

**Pitch in both frames** (frames_check.py --tag w3, training env with domain randomisation, noise-free, 32 walks per model):

| model | rug IMU | friction IMU | parquet IMU | in band IMU | betw sd IMU | completed |
|---|---|---|---|---|---|---|
| V60.2 | 9.17 | 11.01 | 10.74 | 0.45 | 2.02 | 0.84 |
| V80 w3 | 9.15 | 11.01 | 11.30 | 0.44 | 2.03 | 0.78 |
| V100 w3 | 7.36 | 9.86 | 7.50 | 0.33 | 2.47 | 0.62 |

- V80's lean per surface is the parent's, unchanged after 9 h and 3 h of IMU-frame cost.
- On friction floors the lean is tight but centred on the band edge: 11.01 +- 0.51 (between-walk sd), i.e. half the walks above 11.
  - This is the equilibrium of the speed pull against the pitch cost.
  - In stage 2 the hard-floor speed pull was ~15 lam per cm/s (q 0.76); the pitch cost slope just inside 11 was 4 lam per deg (A 2) and 20 lam per deg just outside (B 20).
- The rug spread (sd 2.26) is the largest share of out-of-band time. V80 has not learned it.
- V80 parquet completion in this env is 0.62 (3 heading stops) vs the parent's 0.88. The harness parquet (8/8 good) does not show this. V80 never trains on parquet.

**Training logs.**
- V80 gen 4 (stage 2), 3 h:
  - v_ss 0.090-0.096 m/s, flat; completed 0.85-0.89.
  - in_band_imu 0.37 -> 0.40.
  - Lift: hard 10.0-11.8 (ref 9.83 / 10.19); rug 4.4-6.0 (ref 5.81 / 6.53).
  - Cost per tick: clearance 54, pitch 36, below-target 9, speed pay 0.86.
- V100 gen 6, 2 h:
  - completed 0.40-0.49 with exploration noise (action std 0.098, V80 0.053).
  - Low-grip (levels 0-3) completed 0.08 -> 0.13; parquet 0 until the last row (0.11).
  - v_ss 0.21-0.23, flat.
  - The below-target cost has been saturated since ~05:00 (v_tgt 0.33-0.34 vs 0.22). It is now a constant 0.85 per tick with no gradient; speed pressure comes from the uncapped pay term.

**Decisions.**
- **V80** (hot reload, no restart; cfg before: results/v80_reward_cfg_before_w3_0900.json):
  - Pitch centre A 2 -> 6, walls B 20 -> 30, C 10 -> 15. Cost at 11.0 = 6 lam, 11.3 = 18, 11.5 = 30, 12 = 81.
  - Lift floor K_C 8 -> 12.
  - Reason: stage 3 (applied 08:41) raises the hard-floor speed target to 15.3 cm/s. The pull grows to ~19 lam per cm/s, which would otherwise buy more lean above 11 and more lift. The user asked for both constraints to be extreme; V100 is the pure-speed lineage.
  - Window 3 checkpoint g4_31600k is preserved and gets a bundle at the final (prep_speed bundles every window checkpoint), so the final can compare.
- **V100**: no change. Falls halved (0.47 -> 0.25) and rug good doubled since window 2. The low-grip curriculum is slowly working (0.08 -> 0.13) and needs the remaining 3 h.
  - The saturated target stays: the user asked for a target that rises non-stop, and a constant cost does not change the gradient.

Next: trend check ~09:50 (revert V80 if completion or speed collapses), final 11:40.

## 09:43 trend check (47 min after the window-3 change)

**V80** (35.6M steps, stage 3, A 6 / B 30 / C 15 / K_C 12):
- Completion 0.85-0.90 and speed 0.087-0.097 m/s, both unchanged.
- Rug lift 5.5-6.1 mm (4.6-4.7 in the last rows before the change); hard lift 10.0-11.1, unchanged.
- in_band_imu 0.35-0.42, unchanged so far.
- Cost per tick: clearance 74, pitch 45, below-target 21 (stage 3).
- No collapse, so no revert.

**V100** (33.9M steps):
- Training completion 0.40-0.45 -> 0.50-0.57.
- Low-grip completion 0.11 -> 0.16-0.26.
- First parquet completions in training (0.01-0.05 in two bins).
- Speed 0.21-0.22 m/s.
- The curriculum is working.

**Decision:** no change to either lineage. Final at 11:40.

## 11:47 final

Training ended 11:40.
- V80: g4_42905k, 42.9M steps.
- V100: g6_40972k, 41.0M steps.

The final held-out evaluation (68 walks per model, seeds 80500000+) and prep_speed.py finished at 11:47.

**Bundles.**
- 8 bundles (every window checkpoint and both finals).
- Export parity: open-loop max action diff 2.3-2.9e-7.
- pi_install folders, COMMANDS_SPEED.md.
- Desktop zip BlueBot_speedsters_20261214.zip, sha256 170bf695 (verified).

**Final held-out (harness, true pitch):**

| model | good | falls | steady cm/s | in 9-11 | lift / apex mm | score |
|---|---|---|---|---|---|---|
| V60.2 | 0.93 | 0.01 | 7.79 | 0.30 | 4.78 / 8.71 | 136.7 |
| V80 w1 | 0.94 | 0.01 | 9.30 | 0.31 | 5.50 / 9.57 | 152.9 |
| V80 w3 | 0.91 | 0.03 | 9.38 | 0.34 | 4.83 / 9.83 | 152.3 |
| V80 final | 0.91 | 0.04 | 9.28 | 0.33 | 5.45 / 9.82 | 148.9 |
| V100 final | 0.65 | 0.22 | 20.40 | 0.23 | 4.75 / 13.60 | 31.0 |

- V80 final lift beats V60.2 on every surface. V80 w3 did not: high friction 1.73 vs 1.87, parquet 10.28 vs 10.63.
- V100 final is the best V100: falls 0.31 / 0.37 / 0.38 at w1-w3 -> 0.22, parquet 0 -> 2 of 12.

**IMU frame** (frames_check --tag final):
- V80 final between-walk sd 1.45 (w3 2.03, parent 2.02).
- Lean rug 9.40 / friction 10.80 / parquet 10.36 (w3: 9.16 / 11.01 / 11.30).
- Parquet completion 0.88 (w3 0.62).
- The 08:55 weights worked.

**Session simulator on the rug** (walk -> stop -> restart, 16 starts): V80 final 13, V60.2 13, V100 final 4.

The suggested physical test order is in REPORT_SPEED.md. The Desktop zip keeps the generated report: results/REPORT_SPEED_as_generated_1145.md.
