# V124: walk -> fast walk -> run from standing, with balance (simulation only)

User 12-17 ~12:20 (after the V122 52000k wire runs): "take v122 and teach it first to walk, then to walk fast, then to run all while keeping
balance. the servos, power, and links are all holding up well in this speed so the main issue is acceleration and balance. train this
model for the next 8 hours alone. monitor it in one hour ... then every 3 hours ... reward function. the top speed can now go up as much
as possible, eg 50+ cm/s ... see image of proper ankle motion during a real run" (example_images/Screenshot 12.20.03: running ankle path,
a teardrop loop with heel rise at push-off and a high back-swing).

## What the floor logs showed (floor_logs_v122, 4 wire runs 12:10-12:11, all stops off)
- All 10 s completed (wire); pitch -33..+48 deg, body rotation up to 7-10 rad/s: balance lost every run.
- Real servos: hip pitch delay 105-110 ms, knee 115-130 ms (sim 70 / 85); measured joint speed p99 4.0-4.5 rad/s (sim 6.3);
  |cmd - meas| p95 45 deg; knee measured max 67-76 vs commanded 85. A7 needs 5.85 rad/s: the real legs cannot follow it.
- servo_match.py: V122 in the sim with the servos slowed to the real speed falls within 2 s every time (matches the floor).

## Setup (started 12:32, PID 46471, deadline 20:32)
- Teacher family (teacher_family_v124.py, results/family_v124.json): 0.10 / 0.18 / 0.26 m/s walks (double support), 0.34 / 0.42 / 0.50 /
  0.58 m/s runs (flight), all at <= 4.3 rad/s joint speed (30000 iterations, speed weight 50), toe push-off (flat constraint fades over
  the last 30 % of stance; heel rise 5-13 deg), knee <= 85 (fast runs fold only ~40-50 deg at this servo speed).
- imit124.RunRampEnv: reference = speed-blended family (stance-normalised phase); RAMP episodes (70 %): home crouch, reference fades in
  over 0.5 s, speed from 0.10 m/s rising at 0.10-0.25 m/s^2 to v_top; RSI (30 %): mid-gait at a random speed, then ramps; command input =
  speed / 12; balance costs (rate > 1.5 rad/s, pitch error > 8 deg, roll > 6 deg); gyro stop off; servo speed x 0.62-0.85, bus dead
  time 40-95 ms; 12 s episodes.
- train_v124.py: from v122_52000k (+ VecNormalize, command stats reset), lr 1.5e-4, log_std +0.3, 9 envs; v_top 0.45 -> +0.04 per
  curriculum step (>= 50 % ramp completion and end speed >= 0.9 v_top), cap 0.70; hot reload runs/v124/reward_cfg.json.
- Reviews: ~13:32 (health), ~16:32, ~19:32, final after 20:32.

## 13:32 health review (1 h)

- Trainer PID 46471 alive, ~2300 sps, log every 100k, checkpoints 2M / 4M / 6M / 8M. No errors, no cfg changes.
- 0.1M -> 8.3M steps: standing-start (ramp) episodes running the full 12 s 0 -> ~55 %; ramp episode length 0.7 -> ~8 s; falls in the
  first 1.5 s 98 % -> 12 %; pitch error rms 11.6 -> 6.2 deg, roll ~5 deg, body rate rms 1.7 -> 1.2 rad/s; pose error vs family 14.8 -> 7 deg;
  contact match 0.61 -> 0.77. Stops now ~half falls (tilt > 30) / half breaks.
- Speed plateau: end speed of ramp episodes 0.26-0.28 m/s (RSI 0.27-0.30) while the schedule reaches 0.41-0.45; peak 0.35. v_top stays
  0.45 (needs end speed >= 0.405). V122's speed term exp(-(gap / 0.08)^2) gives ~no gradient once the gap is > 0.15 m/s.
- Prepared (OFF until the 16:36 review): imit124 CFG k_speed_wide / speed_band_wide (0.20) / k_speed_lin (extra speed terms with a gradient
  far below target; need a restart from the latest checkpoint), train_v124.py --resume (keeps command statistics + log_std, v_top from the
  checkpoint state; tested on runs/v124_test_resume: 40 % full runs right away). Backups code_before/*_at_launch.py.
- Decision: no change now (the user's order is walk -> fast walk -> run; balance first is working). At 16:36: if the end speed is still
  ~0.27, restart from the newest checkpoint with k_speed_wide 0.15 (band 0.20) and k_speed_lin 0.05.

## 13:40-13:58 drift from the green line (user: "make sure the diagonal walk away from the green line is fixed"; why was V123 26000k
## straight for the first 0.5 m?)

- V123 video paths (experiments/videos_20261209/out/v123_rug_g0_26000k/*.npz): all three models (V113 parent, V123 4000k, V123 26000k)
  are on the line for the first ~1.5 s (0.25 m), then the path turns 13-15 deg right between t = 1.5 and 2.5 s and stays ~10-13 deg off.
  1.5-2.5 s is exactly the V113 stack's frozen STARTUP MODULE fade-out (w = 1 to 1.5 s, cosine to 0 at 2.5 s; composite.py): the startup
  module walks straight, the walk residual that takes over does not. Also gated at 3 s in V113/V123: stride reward W_S 20 and W_H 20
  (S_T0 / H_T0 3 s), launch lunge cost until 4 s, speed pay ramp to 5 s - they shape the post-startup gait, but the turn starts before 3 s.
- V124 baseline (drift_check.py, v124_10000k, 12 standing starts): drift median 7 cm/m, |offset| at 1 m ~15 cm (a sideways lurch while
  accelerating), nose error at 12 s median 8 deg (up to 15), sides 8 right / 4 left. Its only straight term: heading reward weight 0.05.
- Added to imit124 (default off; on in V124b): k_head per tick x min(16, ((|nose error| - 1 deg) / 4 deg)^2) (no saturation until 17 deg;
  V113's capped at 9 deg); k_vlat x min(9, (sideways speed EMA 0.3 s / 0.03 m/s)^2); k_y x min(16, (distance from the green line / 0.05 m)^2);
  weak right hip-roll servo (kp x 0.4-0.8) in p_weak_r of the episodes. Plus the prepared speed terms. Trainer applies a pre-written
  reward_cfg.json at the start.
- Test from v124_10000k (runs/v124_test_st, k_head 0.03 / k_vlat 0.02 / k_y 0.01): straight cost 0.25-0.28 per tick (~40 % of the positive
  reward); weak right half the time -> drift 14 cm/m. V124b uses k_head 0.025, k_vlat 0.02, k_y 0.008, p_weak_r 0.5, k_speed_wide 0.15
  (band 0.20), k_speed_lin 0.05.
- restart_v124b.sh (PID 48111): after v124_12000k is written, SIGTERM V124 (verified PID 46471; no final save needed), start V124b
  (--resume from v124_12000k, same envs, until 20:32). Reviews moved to V124b (crons 16:36, 19:37, 20:41).
- 13:59:50 switch done: V124 stopped after v124_12000k (last log: ramp completion 0.69, end speed 0.305, pitch ~6 deg); V124b PID 48324
  started 13:59:53 from v124_12000k, cfg applied at start (k_head 0.025, k_vlat 0.02, k_y 0.008, p_weak_r 0.5, k_speed_wide 0.15,
  k_speed_lin 0.05). First V124b line (100k): ramp completion 0.59, straight cost 0.26 / tick, |offset| at the end 23 cm, drift 14 cm/m,
  nose rms 14 deg (baseline with the weak right servo in half the episodes).

## 15:10 user check ("any improvement?")
- Training log 100k -> 9700k (68 min): nose rms 14.4 -> 7.7 deg, drift 14 -> 7 cm/m, |offset| at end 23 -> 12-13 cm (weak right servo in 50 %
  of tries), end speed 0.296 -> 0.332 m/s, ramp completion 0.59 -> ~0.72 (last 5 lines). v_top still 0.45 (needs end speed >= 0.405).
- drift_check.py, same 12 seeds, healthy servo (results/drift_v124b_8000k.txt vs drift_v124_12000k.txt):
  drift median 9.5 -> 4.8 cm/m; |offset| median at 2 m 21 -> 5 cm, at the end 28 -> 16 cm, worst 65 -> 24 cm; distance in 12 s 3.37 -> 3.71 m;
  full runs 10/12 -> 9/12 (two 'broke' = hard-impact stumbles in the first second). Sides 5 R / 7 L: wander, not a one-sided crab.
- Watch at 16:36: speed is the lagging goal (curriculum stuck at 0.45); first-second stumbles.

## 15:15 user: "add a loss that tells the policy to start slow, then gradually increase speed to 50 cm/s?"
- The ramp already exists (hold 0.3 s at 0.10 m/s, then +accel to v_top); the speed reward is one-sided (only too slow is punished).
- start_check.py v124b_8000k, 48 standing starts, healthy servo (results/start_v124b_8000k.json): 40/48 full. Falls 3 at 1-2 s, 3 at 2-4 s,
  2 later; at the fall the robot is BEHIND the plan (-0.08 to -0.20 m/s) and leans back from the teacher's lean (-6 to -9 deg), never ahead.
  Fall rate by ramp steepness: accel 0.10-0.15 -> 0/15, 0.15-0.20 -> 5/18, 0.20-0.25 -> 3/15.
- Decision: no over-speed penalty (would push the wrong way). Gentler ramp now: accel [0.10, 0.25] -> [0.06, 0.15] m/s^2 via hot reload
  (runs/v124b/reward_cfg.json, backup code_before/reward_cfg_v124b_before_gentle_ramp_1525.json). The Pi ramp (table_ref v2) must use the
  same range. Prepared next step if falls persist at 16:36: the plan waits for the robot (pauses while the body leans back > ~5 deg from
  the teacher lean - IMU only, so the Pi can do the same).

## 16:36 3-hour review #1 (V124b 0 -> 22M steps, 13:59 -> 16:43)
Training log (1M means): end speed 0.29 -> 0.39 m/s (v_top still 0.45, curriculum needs 0.405); nose rms 12.5 -> 7.7 deg; drift 13.2 -> 7.5 cm/m;
|y| end 22.5 -> 12.7 cm (weak right servo in 50 %); pose rms 6.7 -> 7.7 deg, roll 5.2 -> 5.8, w_rms 1.19 -> 1.28 (rising with speed);
ramp completion 0.62 -> 0.62-0.68 (no gain; 0.69-0.71 at 9-10M before the 15:15 gentle ramp - confounded with the speed rise).
Straightness plateaued from ~9M. log_std -2.39 -> -2.91.
Fixed checks (healthy servo, timed ramp 0.10-0.25):
| checkpoint | full (12) | dist 12 s | drift median | |y| 2 m | |y| end median / worst | start_check full (48) |
| v124_12000k (parent) | 10 | 3.37 m | 9.5 cm/m | 21 cm | 28 / 65 cm | - |
| v124b_8000k | 9 | 3.71 m | 4.8 cm/m | 5 cm | 16 / 24 cm | 40 |
| v124b_20000k | 8 | 4.32 m | 5.5 cm/m | 9 cm | 21 / 34 cm | 38 |
start_check 20000k: falls now spread (3 at 0-1 s, 3 at 1-2 s with roll 7-10 deg, 4 later); 'behind the plan' pattern weaker (-0.005 to
-0.035 m/s in the first 2 s). Gentle ramp did not cut falls.
User 16:36: "the speed should increase naturally so the robot gets the best natural transition from walking to jogging to running".
-> SELF-PACED plan (speed_gov.py, pure numpy = Pi-ready): LegSpeed = stance-ankle FK from the observation's servo angles + IMU pitch +
   the gait clock's stance schedule, tau 0.6 s (speed_est_check.py v124b_20000k: bias +0.024 m/s, rms 0.065; mid-stance windows worse);
   Governor = estimate + 0.06 m/s lead, +-0.30 m/s^2, [slowest walk, v_top], v0 during hold + fade-in. Teacher blend + command input =
   the governor speed, so walk -> jog -> run happens at the speed the robot actually reaches. k_speed_top 0.08 (actual speed / v_top).
   p_pace_time 0.25 (timed ramp kept as a fallback for the Pi). Untrained 20000k on self pace: 37/48 full (timed 38/48), end 0.40 m/s,
   0.9 x top reached at median 2.7 s. Trainer test (runs/v124c_test) OK.
-> restart_v124c.sh: after v124b_24000k, stop PID 48324, V124c (--resume from v124b_24000k, runs/v124c/reward_cfg.json) until 20:32.
   Backups: code_before/imit124_before_selfpace.py, train_v124_before_selfpace.py, start_check_before_selfpace.py.
- 16:56:38 switch done: PID 48324 stopped after v124b_24000k; V124c trainer PID 53311 (runs/train_v124c.pid) for 3.589 h. First lines 100-300k: ramp completion 0.50-0.69 (self 0.50-0.68, timed 0.50-0.74), end speed 0.39-0.40, 0.9 x top at ~3.0 s, estimate error rms 0.085-0.090 (stochastic actions), v_top 0.45.

## 19:37 3-hour review #2 (V124c 0 -> 20.6M steps, 16:56 -> 19:37)
Curriculum: top speed 0.45 -> 0.49 (2.8M) -> 0.53 m/s (15.2M). Training log (2M means): end speed 0.40 -> 0.43-0.44, peak 0.40 -> 0.46;
0.9 x top reached in 3.1 -> 4.3 s (top rose); ramp completion 0.59 -> 0.52-0.57 (self 0.55, timed 0.50); drift 9.0 -> 7.6 cm/m, nose 8.3 deg,
|y| end ~13 cm (weak servo 50 %); pose 8.0-8.4 deg, roll 5.9, w 1.31-1.35 (flat); estimate error 0.080 -> 0.073 m/s.
Fixed checks on v124c_20000k (healthy servo):
- start_check self pace: 37/48 full, end 0.443 m/s, 0.9 x top at median 3.6 s; falls in the first 2 s: 3 (timed: 7); later falls at
  0.39-0.42 m/s with pitch +5-10 deg (falling forward at speed). Timed pace: 32/48, end 0.457.
- vs v124b_20000k (top 0.45): timed 38/48 end 0.40, self 37/48 end 0.396 -> V124c keeps 37/48 at +12 % end speed.
- drift_check (timed): 8/12 full, 4.96 m in 12 s (v124b_20000k 4.32, parent 3.37), drift 6.5 cm/m (5.5 / 9.5), |y| 2 m 9.8 cm,
  |y| end median 25 / worst 50 cm over 5 m; falls now late (4.9-7.1 s), not at the start.
Decision: no reward change (55 min left - a change gets ~1.5M steps; keep the final checkpoints on one consistent setting). For a next
run: forward-lean falls at speed (tilt_free 8 -> 6 deg or a lean-rate term), k_y up if the 5 m offset matters.

## 20:41 final wrap-up (training ended 20:32; V124c final 27756k, top 0.53)
- eval_v124.py, 32 checkpoints x 96 standing starts (timed 0.06-0.15) + V124c self-paced + finalists with the weak right servo
  (results/eval/). Picks: V124b 20000k most reliable (77/96, weak 55/96, 4.18 m, drift 3.3 cm/m); V124c 16000k self (64/96, weak 43/96,
  4.72 m); V124c final self (55/96, weak 36/96, 4.76 m, peak >= 0.50 m/s in 71 %); V124b 24000k most weak-servo-robust (63 / 62).
- Self pace ~ timed on 96 starts (final 55 vs 51, 16000k 64 vs 52); first-2 s falls equal (9 / 9) - the 19:37 "halves early falls"
  (48 starts) did not hold up.
- Video videos/v124_final_run.mp4 (usual layout; launch panel shows the speed plan via the new 'cmd_t' key in straight_line_videos.py,
  backup code_before/straight_line_videos_before_v124_plan.py).
- Pi package pi_v124/: family_ref.py + speed_gov.py + ppo_run_v124.py (asserted patches on the 12-17 Pi launcher) + 5 walkers;
  test_v124_vs_sim.py 6/6 for all 5 (exact parity both paces); fake-bus self-test; installer dry run (fake HOME) 5 x SELF-TEST PASS,
  re-install refused. Desktop BlueBot_V124_run_20261217/ (zip be050b00, COMMANDS_V124.md, REPORT_V124.md, video). Nothing sent to the Pi.
