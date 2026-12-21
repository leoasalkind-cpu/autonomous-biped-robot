# V124: walk → jog → run from standing (12-17, 12:32–20:32)

**Goal (user, 12:20):** take V122 and teach it to walk, then walk fast, then run, keeping its balance. The top speed should go as high as possible (50+ cm/s), with a proper ankle motion: a teardrop-shaped ankle path and the heel rising at push-off. At 13:55 the user added "make sure the diagonal walk away from the green line is fixed", and at 16:36 "the speed should increase naturally".

Everything here is simulation on the Mac. Nothing was sent to the Pi.

## What was trained

**Teacher family** (`results/family_v124.json`): seven whole-cycle teacher gaits, from 0.10 to 0.58 m/s.
- The walks have double support and the runs have flight.
- Every gait is limited to the real servo speed (4.2–4.4 rad/s peak) and includes toe push-off.

**Environment** (`imit124.py`): the V122 imitation environment, with the reference blended across the family by speed.
- **Start:** a standing start, with the gait fading in from the home crouch over 0.5 s.
- **Real-servo timing:** servo speed × 0.62–0.85, extra bus dead time of 40–95 ms, and the measured bus model.
- **Balance and straightness:** balance costs, plus straightness costs for nose heading, sideways speed and distance from the line.
- **Weak right hip:** in half of the episodes the right hip-roll servo is made weak, as on the real robot.

**Runs:**

| Run | Time | Steps | Changes |
|---|---|---|---|
| V124 | 12:32–13:59 | 12M | from V122 52000k; timed ramp |
| V124b | 13:59–16:56 | 24M | + straightness costs + speed terms + weak right servo; at 15:15, gentler ramp (0.10–0.25 → 0.06–0.15 m/s²) |
| V124c | 16:56–20:32 | 27.8M | **self-paced speed** (`speed_gov.py`): the gait plan = the robot's own leg-speed estimate + 0.06 m/s, with 25 % timed starts; pull toward the top speed; the curriculum raised the top speed 0.45 → 0.49 → 0.53 m/s |

## How it was evaluated
`eval_v124.py` ran every checkpoint (32) on the same 96 standing starts:
- real-servo settings, 12 s per start, each checkpoint at its own trained top speed;
- timed ramp at 0.06–0.15 m/s², with V124c also tested self-paced;
- the finalists were tested again with the weak right hip servo.

Results are in `results/eval/*.json` and `*.txt`.

| Checkpoint (plan) | Top | Full 12 s, healthy | Full 12 s, weak right hip | Falls in the first 2 s | Distance in 12 s | End speed (median) | Peak speed (mean / max) | Drift | Off the line at 2 m |
|---|---|---|---|---|---|---|---|---|---|
| V124 12000k (time) | 0.45 | 54/96 | 53/96 | 25 | 3.32 m | 0.32 m/s | 0.35 / 0.48 | 8.5 cm/m | 15 cm |
| **V124b 20000k** (time) | 0.45 | **77/96** | 55/96 | 8 | 4.18 m | 0.40 m/s | 0.44 / 0.53 | **3.3 cm/m** | 9 cm |
| V124b 22000k (time) | 0.45 | 77/96 | – | 9 | 4.21 m | 0.40 m/s | – | 3.5 cm/m | 8 cm |
| V124b 24000k (time, last) | 0.45 | 63/96 | **62/96** | 20 | 4.22 m | 0.40 m/s | 0.41 / 0.55 | 2.9 cm/m | 8 cm |
| **V124c 16000k** (self) | 0.53 | 64/96 | 43/96 | 14 | 4.72 m | 0.45 m/s | 0.49 / 0.64 | 3.3 cm/m | 9 cm |
| V124c 16000k (time) | 0.53 | 52/96 | – | 14 | 4.75 m | 0.45 m/s | 0.49 / 0.63 | 3.3 cm/m | 6 cm |
| **V124c final 27756k** (self) | 0.53 | 55/96 | 36/96 | 9 | 4.76 m | 0.45 m/s | 0.50 / 0.64 | 3.8 cm/m | 8 cm |
| V124c final 27756k (time) | 0.53 | 51/96 | – | 9 | 4.86 m | 0.46 m/s | 0.50 / 0.67 | 3.9 cm/m | 8 cm |

## What it achieved
- **Speed:** distance in 12 s from standing went from 3.3 m (V124) to 4.2 m (V124b) and 4.8 m (V124c), +45 %.
  - V124c's full runs end at a median of 45–46 cm/s.
  - 71–73 % of V124c starts reach a peak of 50 cm/s or more, up to 67 cm/s.
  - It has not yet held 50+ cm/s steadily: the top-speed curriculum reached 0.53 m/s, and the next step to 0.57 needs runs that end at 0.48 m/s.
- **Diagonal walk (green line): fixed in simulation.**
  - Drift went from 8.5 cm/m (V124) to about 3.3 cm/m.
  - At 2 m the robot is 8–9 cm off the line, against 15 cm before. With the weak right hip servo it is 2.6–3.5 cm/m.
  - What remains is wander to both sides, not a one-way slant.
  - The slant in V123 came from its startup module fading out between 1.5 and 2.5 s (it was straight for about 0.5 m, then the walker alone drifted). V124 has no such hand-over.
- **Reliability:** V124b 20000k completes 80 % of standing starts, against 56 % for V124. V124c trades reliability for speed: 55–65 % complete. Its falls come later, while running at 0.39–0.42 m/s, with the body leaning 5–10° too far forward.
- **Self-paced speed (the user's "natural" speed-up):** the robot picks its own acceleration and reaches 90 % of top speed at a median of 3.0 s. On 96 starts it is about as reliable as the timed ramp: 55 against 51 full runs for the final checkpoint, and 64 against 52 for 16000k. Falls in the first 2 s were the same (9 against 9 for the final). The earlier 48-start check showed half the early falls (3 against 7); that did not hold up with more starts.
- **Weak right hip servo:** it still costs a lot. Full runs drop 20–30 points for V124b 20000k and the V124c walkers. V124b 24000k is the exception (63 → 62).

## Video
`videos/v124_final_run.mp4` (also in the Desktop folder), in the usual layout:
- **Columns:** V124b 20000k (timed), V124c 16000k (self-paced) and V124c final (self-paced), from the same typical start (12006464): the V124c final's median distance.
- **Main view:** behind the robot on the green line, with front and side views, the map, and speed, heading, pitch and roll.
- **Launch:** the first 5 s in slow motion, with the planned speed, torso pitch and roll, and the joint plots (target against measured).
- **On this start:** all three complete. They cover 4.47, 5.07 and 4.80 m, and end 13, 18 and 20 cm off the line.

## Pi package (Mac only: built and tested; nothing sent)
Desktop folder `BlueBot_V124_run_20261217/`:
- `bluebot_v124_run_20261217.zip` with its `.sha256`, and `COMMANDS_V124.md`.

**What the package adds:**
- **Walkers** (every run's last checkpoint plus the two picks): `v124b_20000k`, `v124c_16000k`, `v124c_final_27756k`, `v124b_24000k`, `v124_12000k`.
- **New modules:** `bluebot_deploy/family_ref.py` (the speed family, the fade-in from home, and the speed plan, timed or self-paced) and `bluebot_deploy/speed_gov.py` (the leg-speed estimate and the plan).
- **Launcher:** `ppo_run_v124.py`, built on the Pi's own launcher by asserted text replacements.
  - It adds `--pace self|time` and `--accel`.
  - It keeps the same stop switches as V122, all on by default.
  - It logs the planned speed and the speed estimate every tick.

**Tests:**
- `test_v124_vs_sim.py` (6/6 for each walker): the Pi controller on the Pi's 12-17 code, run in closed loop against the training simulator in both plans.
  - Observation, servo targets, planned speed, gait period and speed estimate match exactly (≤ 2e-15).
  - Actions match SB3 to within 4e-7.
  - The knees reach 85° and are capped there.
- **Installer dry run** on a copy of the Pi's code tree: all five walkers pass `SELF-TEST PASS`, and a second install is refused (add-only).

**For the floor:**
- **Wire:** with `self` pacing, keep the wire slack once the robot stands. The estimate reads the legs, so it speeds up when the wire carries the weight. Use `--pace time` for held or in-air runs.
- **Floor space:** about 6 m for 12 s.
- **Gyro stop:** V124 trained without one.

## Next
1. **Forward-lean falls at speed** (V124c): tighten the free lean band (8° → 6°) or add a cost on the lean rate.
2. **Weak right hip servo:** more episodes with it (p_weak_r 0.5 → 0.8), or a range that includes weaker cases. V124b 24000k shows it can be learned.
3. **Steady 50+ cm/s:** continue V124c from 16000k with (1) and (2); the curriculum then needs end speeds of 0.48 m/s.
4. **Floor logs** from V124b 20000k and V124c 16000k will show whether the real servo timing matches, and how the leg-speed estimate behaves on the real floor (the `v_est_mps` against `v_plan_mps` columns).
