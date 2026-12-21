# Second servo controller: simulation study and recommendation

Written 2026-12-11. **Simulation only.** No Pi, hardware, deployment file or training run was touched. All checkpoints were evaluated read-only.

Full tables (all 20 metrics, 95 % CIs, paired differences): [REPORT_TABLES.md](REPORT_TABLES.md). Phase 1 details: [PHASE1_FINDINGS.md](PHASE1_FINDINGS.md). Plots: [plots/](plots/). Raw results: `results/*.jsonl` (one line per walk, 20,700 walks in total).

## Bottom line

1. **With today's Pi software, the second controller makes things worse, not better.**
   - **v13 family and V19:** about the same success, 3–8 % slower.
   - **Best straight walkers (v40, v41.2, v41.4):** they lose 14–17 percentage points of 30 s walks on parquet, mostly in the first 10 s after launch. Push recovery drops by 14 points.
2. **The cause is one line of the observation, not the hardware.**
   - The Pi (and the simulator) estimate each joint's speed from its last two reads.
   - Two controllers put those reads 30 ms apart instead of 60, so the speed input gets about twice as jumpy as anything the policies saw in training.
   - **The fix:** compute the speed against a read at least 55 ms old (a "55 ms speed window").
3. **The speed window is worth doing now, on today's single-controller robot** (simulated): it is neutral to slightly positive.
   - **Success, paired:** v41.2 +6 pts [−1, +13], v41.4 +3 [0, +7], v13.2 +3 [−1, +8], v40 +2 [−5, +10], v13_cl_str −1 [−5, +2].
   - **Distance:** +0.03 to +0.14 m.
   - **Why it is low-risk:** reads are already about 60 ms apart today, so it changes little. It also makes the software ready for a second controller.
4. **With the same speed window on both, the second controller makes walking steadier but not more reliable** for today's models.
   - **Success:** −7 to +3 pts (only v41.4's −7 [−12, −3] is significant).
   - **Steadiness:** pitch RMS −0.1 to −0.25°, time above 13° −0.2 to −0.5 s per 30 s walk (20–40 % less), joint tracking −0.1°.
   - **Speed:** the line models are 0.2 cm/s faster, the v13 family 0.2–0.3 cm/s slower.
   - **Drift:** unchanged.
   - **Hardware benefits:**
     - feedback age drops from 31 to 17 ms median
     - joint-position error falls by about 40 %
     - the 120 ms stale-servo stop that hit the real robot once in 74 s gets a 30 ms margin instead of about 1 ms
   - **The extra 25–50 g has no measurable effect.**
5. **Communication is not the main bottleneck.** The servo's own delay of about 85 ms (measured) stays the same with any number of controllers. Two controllers shorten the whole command-to-feedback loop by only about 12 %.
6. **Recommendation:**
   - **First:** the 55 ms speed window on the Pi, verified with your usual floor A/B.
   - **Then:** install the second controller mainly as a reliability and headroom upgrade (stale-servo margin, steadier and fresher feedback).
   - **Gains:** turn that into fewer falls with a fine-tune on a randomised 16–40 Hz bus. Don't expect walking gains from the board alone with today's models.

## What is measured, what is simulated, what is assumed

| | Source |
|---|---|
| Today's bus: 16.4 Hz per servo; read gap p50 60 ms, max 109 ms; feedback age p50 34 ms; servo delay 85 ms (70–90); 91.8 % of bus time on position reads; one 122 ms stale-servo stop in 74 s | **Measured** (11 real Pi floor logs) |
| Read time per servo: 5.2 ms normally, about 30 % slow reads of 10–24 ms | **Measured** |
| The Pi computes joint speed from each joint's last two reads (`to_state` in `ppo_suspended_test.py`) | **Read from the deployed code** (local copy `experiments/heading_trim_20261210/to_pi_v2/`) |
| Bus timeline model for configuration A (16.4 Hz; gaps 47 / 60 / 78 / 87 / 113 ms; age 30 / 63 ms) | **Simulated**, fitted to the measurements above |
| B: 2 controllers at about 25 Hz (USB / CPU contention slows reads 1.35×) | **Assumption**, conservative |
| C: 2 controllers at 30–33 Hz (each read as fast as today) | **Assumption**, expected case |
| D: 2 controllers at about 40 Hz (fewer slow reads than today; the ceiling is about 44 Hz) | **Assumption**, optimistic |
| Servo dead time, motor response, torque and speed limits, IMU, 50 Hz policy | Identical in every configuration (the simulator's calibrated values) |
| Second board +25 g at the electronics, or +50 g 3 cm back and 3 cm to the side | **Assumption** (board not chosen yet) |
| Every walking result below | **Simulated** (MuJoCo, 1.839 kg robot, Pi safety rules active) |

**The design is paired.** Each start number gives the same terrain, robot randomisation and servo dead time in every configuration. Only the communication differs, so differences are the controller's effect, not luck. I checked that re-running a start reproduces it exactly.

The old simulator bus model and the new A model give the same results within noise for all 7 models on parquet (for example v41.2: 73 % vs 71 %; v13.2: 93 % vs 91 %). So today's models are not overfitted to the simulator's old evenly spaced reads, and A is a fair baseline.

## Communication in each configuration (simulated, 2,100 walks each)

| | A: 1 controller | B: 2, ~25 Hz | C: 2, 30–33 Hz | D: 2, ~40 Hz |
|---|---|---|---|---|
| Feedback per servo | 16.4 Hz | 24.7 Hz | 31.5 Hz | 39.2 Hz |
| Gap between reads of one servo, p50 / p95 / worst | 60 / 78 / 119 ms | 38 / 58 / 112 ms | 30 / 46 / 93 ms | 24 / 37 / 71 ms |
| Feedback age at the policy tick, p50 / p95 | 31 / 64 ms | 21 / 46 ms | 17 / 37 ms | 14 / 29 ms |
| Worst feedback age in any walk (Pi stops at 120 ms) | 119 ms | 108 ms | 90 ms | 69 ms |
| Walks where some servo's feedback passed 100 ms | 800 of 2,100 | 21 | 0 | 0 |
| Command wait for the bus, p50 / p99 | 1.3 / 5.0 ms | 1.9 / 6.9 ms | 1.5 / 5.5 ms | 1.3 / 4.4 ms |
| Error of the joint position the policy sees (v41.2, RMS vs truth) | 1.9° | | 1.0° (1.1° with the 55 ms speed window) | 0.7° (0.9°) |

**Stale-servo stops:**
- **Simulated A:** no walk reached the 120 ms limit, but 38 % came within 20 ms of it.
- **Real robot:** it did reach the limit once (122 ms in 74 s).
- **With C:** the worst case is 90 ms. This benefit doesn't depend on retraining or on the speed window.

The simulated A slightly underestimates the real tail: a 113–119 ms simulated maximum against 109–122 ms measured.

## Results by model (parquet, normal robot, 100 paired starts per configuration, 30 s walks)

| Model | Success A / B / C / D, today's Pi software | Paired C − A | **C with 55 ms speed window − A** | Distance A → C → C + window |
|---|---|---|---|---|
| v13_cl_str_4000k | 94 / 93 / 93 / 91 % | −1 pt [−6, +4] | +2 [−2, +6] | 2.07 → 1.90 → 2.09 m |
| v13.2_strait_improved 7000k | 91 / 94 / 93 / 90 % | +2 [−3, +7] | **+4 [+1, +8]** | 2.03 → 1.88 → 2.07 m |
| v13_3_robust c3_4000k | 91 / 91 / 91 / 89 % | 0 [0, 0] | (not run) | 1.98 → 1.85 m |
| v19 session walker (C_L125 6000k) | 87 / 87 / 85 / 88 % | −2 [−8, +4] | (not run) | 2.44 → 2.29 m |
| v40 38.8M | 70 / 61 / 53 / 54 % | **−17 [−25, −9]** | −1 [−7, +5] | 2.46 → 1.94 → 2.39 m |
| v41.2 40.8M | 71 / 63 / 54 / 54 % | **−17 [−25, −10]** | +4 [−2, +10] | 2.48 → 1.96 → 2.65 m |
| v41.4 60.8M | 71 / 59 / 57 / 60 % | **−14 [−21, −8]** | −4 [−9, 0] | 2.19 → 1.81 → 2.15 m |

With the window, D (about 40 Hz) gives the same picture as C: v40 +2, v41.2 −1, v13.2 +4 against A. So the optimistic 40 Hz brings nothing extra over 30–33 Hz.

**C with the window against A, on the same completed walks:**

| | Pitch RMS | Time above 13° | Joint tracking | Speed | Drift per metre |
|---|---|---|---|---|---|
| v13.2 | −0.09° | −0.13 s | −0.07° | ±0 | −0.6 cm/m (not significant) |
| v13_cl_str | −0.14° | −0.27 s | −0.07° | −0.1 cm/s | ±0 |
| v40 | −0.05° | −0.09 s | −0.09° | +0.26 cm/s | −0.4 (not significant) |
| v41.2 | −0.08° | −0.14 s | −0.08° | +0.22 cm/s | ±0 |
| v41.4 | −0.19° | −0.24 s | −0.10° | ±0 | −0.3 (not significant) |

The rest of this report is mostly about the configurations **without** the window (today's Pi software): the rug, high-friction, weak-right, speed, 60 s, push and mass runs. Those were run before the cause was found. Wherever the window was not tested, expect the "C as is" numbers to be pessimistic for the line models.

**Other surfaces and the weak right hip-roll servo** (success C − A, paired, today's Pi software):

| | parquet, weak right | low-pile rug | high friction (soft, grippy) |
|---|---|---|---|
| v13_cl_str | −9 pts [−16, −3] | +2 [−3, +7] | −2 [−7, +3] |
| v13.2 | −5 [−12, +2] | −4 [−10, +1] | −7 [−14, −1] |
| v13_3_robust | −5 [−12, +1] | −8 [−14, −3] | −9 [−15, −4] |
| v19 walker | +3 [−4, +10] | −1 [−6, +4] | −2 [−8, +3] |
| v40 | −8 [−17, +1] | −1 [−5, +3] | −3 [−10, +4] |
| v41.2 | −7 [−16, +2] | −4 [−10, +2] | −5 [−10, 0] |
| v41.4 | −8 [−17, +2] | does not walk (0.05 m in 30 s in every configuration) | does not walk |

**Drift without the window:** per metre walked, it is the same or worse everywhere, and clearly worse with the weak right servo (2–8 cm/m for every model; v41.2 goes from 9.6 to 12.1 cm/m). On rug and high friction the v13 family walks 25–45 % less far with C, so its absolute sideways offset is smaller, but per metre it drifts 4–7 cm/m more. **With the window** (tested on parquet with the normal robot only), drift per metre is unchanged.

**Side finding:** v41.4 stands nearly still on the rug and on the soft high-friction surface: 0.04–0.06 m in 30 s, with 23 tilt stops per 100 in every configuration. Its lean fix taught it to stop rather than walk on grippy floors. It is not a candidate for anything but parquet.

## Why faster feedback hurt, and the fix

Without the window, the line models' extra stops are almost all at launch:

| v41.2, parquet | A | C | C + 55 ms window |
|---|---|---|---|
| Stops in the first 10 s | 19 | 33 | 17 |
| Stops in the first 2 s / 2–10 s / after 10 s | 8 / 11 / 10 | 15 / 18 / 13 | |
| Main stop reason | gyro 13, tilt 8 | gyro 22, tilt 13 | |
| Step length | 20.6 mm | 17.7 mm | about A + 0.4 mm |
| Joint-position error the policy sees | 1.9° | 1.0° | 1.1° |

**How the joint speed is calculated today:**
- The policy is given each joint's position (the last read, extrapolated by speed × age) and speed.
- The speed is (newest read − previous read) / (time between them).
- With 60 ms between reads (today), the 0.24° position steps and the 5–20 ms jitter of slow reads are averaged over 60 ms.
- With 30 ms between reads, the same steps and jitter make the speed input about twice as jumpy.

The policies react to that jumpiness at launch: shorter steps, more torso wobble, more gyro and tilt stops.

**The diagnostic** (`plots/speed_window_diagnostic.png`, 2,500 paired walks) keeps everything about C except one thing: the speed is computed against the newest read that is at least 55 ms older. That brings every model back to its single-controller level or slightly above, while keeping about 85 % of the gain in position accuracy.

**How much of that is the window and how much the controller?** I also ran today's single controller with the same 55 ms window (A + window, 500 paired walks):

| Model | A | A + window | C + window | **Controller effect: C + window − A + window** | Window effect: A + window − A |
|---|---|---|---|---|---|
| v13.2 | 91 % | 94 % | 95 % | +1 pt [−2, +4] | +3 [−1, +8] |
| v13_cl_str | 94 % | 93 % | 96 % | +3 [−1, +8] | −1 [−5, +2] |
| v40 | 70 % | 72 % | 69 % | −3 [−11, +4] | +2 [−5, +10] |
| v41.2 | 71 % | 77 % | 75 % | −2 [−8, +4] | +6 [−1, +13] |
| v41.4 | 71 % | 74 % | 67 % | **−7 [−12, −3]** | +3 [0, +7] |

**Controller effect with the same window, on the same completed walks:**
- pitch RMS −0.09 to −0.25°
- time above 13° −0.21 to −0.53 s
- joint tracking −0.09 to −0.13°
- speed +0.17 to +0.25 cm/s for v40 / v41.2, and −0.22 to −0.28 cm/s for the v13 family
- drift per metre: no change

D (about 40 Hz) with the window is the same as C, or slightly worse for v41.2 and v41.4.

**Reading:**
- **The window:** a small, free improvement for today's robot.
- **The second controller:** makes every model steadier (less time near the tilt limit), but today's policies don't turn that into fewer stops. They were trained on 16 Hz feedback. Turning it into fewer stops is what a fine-tune on the new bus would be for.

**The equivalent Pi change** (not made; the Pi stays untouched until you decide):
- **Where:** `to_state()` in `ppo_suspended_test.py`. It currently takes the speed from the joint's last two reads.
- **Change:** keep each joint's last few (stamp, angle) reads and divide by the newest read at least 55 ms older.
- **Other runtimes:** any other runtime that feeds these policies would need the same change.
- **In the simulator:** the change is `STATE['vel_win'] = 0.055` in `dual_env.py`.

## Speed, endurance, pushes and mass (today's Pi software, without the window)

**Higher speed commands** (v41.2, v40, v13.2; commands 0.025–0.065; 100 starts each):

| | Speed reached | Success at the normal command → highest command |
|---|---|---|
| v41.2, A | 11.3 → 13.8 cm/s | 71 → 54 % |
| v41.2, C | 11.1 → 13.6 cm/s | 54 → 44 % |
| v41.2, D | 11.0 → 13.5 cm/s | 54 → 42 % |
| v40, A / C / D | same speeds | 70 → 51 % / 53 → 37 % / 54 → 42 % |
| v13.2 | does not follow the command (7.7 → 6.1 cm/s in A, 7.1 → 5.0 in C) | about 90 → 85 % |

- **Without the window:** two controllers don't make any model walk faster. At every command, success with C or D is lower than with A.
- **With the window:** at the normal command, v41.2 walks 7 % further than with A (+0.17 m [0, +0.35]) and v40 about the same. Higher commands with the window were not tested.

**60-second walks**, for the next training run (100 starts each, parquet):

| | Still walking at 10 / 20 / 30 / 60 s (A) | Same with C | Falls per minute after the first 10 s (A) |
|---|---|---|---|
| v13.2 normal | 94 / 91 / 91 / 91 % | 95 / 93 / 93 / 92 % | 0.04 |
| v41.2 normal | 81 / 74 / 71 / 63 % | 67 / 56 / 54 / 49 % | 0.31 |
| v40 normal | 80 / 75 / 70 / 65 % | 62 / 58 / 53 / 51 % | 0.26 |
| v41.2 weak right | 77 / 73 / 71 / 68 % | 70 / 68 / 64 / 61 % | 0.15 |
| v13.2 weak right | 93 / 90 / 88 / 86 % | 86 / 86 / 83 / 82 % | 0.10 |

What the 60 s walks show:
- **v13.2:** once it is past launch, it falls about once per 25 minutes of walking.
- **v41.2 and v40:** they fall about once every 3–4 minutes of walking, on top of losing about 20 % in the first 10 s.
- **How v41.2's 37 lost walks (out of 100) split:** 8 in the first 2 s, 11 at 2–10 s, 10 at 10–30 s and 8 at 30–60 s.
- **Stop reasons:** gyro 13, tilt 12, heading 6, off course 6.
- **Training horizon:** the V13-family training episodes are 40 s (walk_v13_2 parent config), so the 30–60 s falls are rarely seen in training.

**Small pushes** (a 0.12 m/s sideways kick at 8 s):

| | A recovered | C recovered | Paired C − A |
|---|---|---|---|
| v41.2 | 77 % | 63 % | −14 pts [−22, −6] |
| v40 | 75 % | 61 % | −14 pts [−23, −5] |
| v13.2 | 93 % | 93 % | 0 [−4, +4] |

These are without the window. Push recovery with the window wasn't tested; given the launch results, the line models' loss here is likely the same estimator effect.

**Mass of the second board** (v41.2 and v40 on C, paired against C without the extra mass):
- **+25 g at the electronics:** success −1 [−7, +5] and +3 [−3, +9].
- **+50 g, 3 cm back and 3 cm to the side:** success +4 [−2, +10] and +6 [−2, +13], with pitch RMS −0.3° (slightly less forward lean).
- Neither changes drift (within ±0.3 cm). **The board's mass is not a concern.**

## Answers to the nine questions

1. **Is installing the second controller worthwhile?**
   - **As a reliability and headroom upgrade, yes. As an immediate walking upgrade, no** (simulated).
   - **What it gives:**
     - a 30 ms margin on the stale-servo stop the real robot has already hit (measured once in 74 s)
     - 40 % more accurate joint positions
     - steadier walking: 20–40 % less time near the tilt limit
     - no penalty from the board's mass
   - **What it doesn't give:** today's policies don't complete more walks. With the same speed window on both, success is −7 to +3 pts.
   - **Required with it:** the 55 ms speed window on the Pi. Without it, the best straight walkers lose 14–17 points.
   - **Worth doing on its own:** the window helps a little on today's robot as well.
2. **Which walking model benefits the most?**
   - **From the controller itself (same window on both):** v13_cl_str (+3 pts [−1, +8], launch stops −4 [−8, −1], time above 13° −0.53 s) and v13.2 (+1, time above 13° −0.22 s).
   - **From the speed window alone, on today's robot:** v41.2 (+6 pts [−1, +13]).
   - **Least suited:** v41.4 (−7 pts with the controller, even with the window).
3. **How much does walking stability improve?**
   - **With the same window on both:**
     - pitch RMS −0.09 to −0.25°
     - time above 13° −0.2 to −0.5 s per 30 s walk (20–40 % less)
     - joint tracking −0.1° (−3 %)
   - **Stops:** not fewer for today's policies.
   - **Without the window:** the line models' launch stops double.
4. **How much does straight-line accuracy improve?** Not measurably.
   - **With the window:** drift per metre is unchanged (within ±0.7 cm/m, not significant).
   - **Without it:** worse with the weak right servo (2–8 cm/m).
   - **What actually sets the drift:** the weak right hip-roll servo and the learned gait, not feedback timing.
5. **How much faster can Blue-Bot reliably walk?** Not measurably faster with today's models.
   - **With the same window on both:**
     - **v40 and v41.2:** walk 0.17–0.25 cm/s faster (+2 %)
     - **v13 family:** walks 0.2–0.3 cm/s slower
   - **Not tested:** higher speed commands with the window.
6. **Does faster feedback introduce any instability in the existing policies?**
   - **Yes, through the joint-speed input:** launch gyro and tilt stops for v40, v41.2 and v41.4, shorter steps, worse push recovery.
   - **The 55 ms window removes most of it.** v41.4 still loses 7 points with the window.
   - **v13 family and V19:** no new instability even without the window.
7. **Is communication latency the main bottleneck?** No. Physical servo dynamics and the learned gait dominate.
   - **Unchanged in every configuration:** the servo's own command-to-motion delay of 85 ms (measured).
   - **Total loop:** feedback age + compute + servo delay is about 120 ms in A and about 105 ms in C (−12 %).
   - **What stops the robot:** launch technique, tilt and heading, not stale data.
8. **Should we retrain our best model for the dual-controller configuration?**
   - **Yes, if the board goes in.** That is the only way to turn the steadier, fresher feedback into fewer stops. With the window, today's models only break even (v41.4 loses 7 points).
   - **What:** a short fine-tune of the chosen walker (v41.2 for straightness, or v13.2 for reliability) with:
     - the bus rate randomised over 16–40 Hz
     - the 55 ms windowed speed estimator in the simulator
     - 60 s episodes (see below)
   - **The result:** the same policy runs on one or two controllers.
   - **Without the window:** do not run today's line models on a dual-controller robot.
9. **What additional improvements could realistically be expected after retraining?** (Prediction, not measured.)
   - Some of the 20–40 % reduction in time near the tilt limit should turn into fewer tilt and gyro stops: perhaps a few percentage points of success.
   - Practically no stale-servo stops.
   - **No large speed or straightness gain**, because the 85 ms servo delay and the weak right servo remain.
   - **The bigger lever for falls:** the 60 s training proposal below, not the bus.

## Proposal for the next training run (1-minute walks)

Based on the 60 s results above. Nothing has been started.

**Episodes and terminations:**
- Train with 60 s episodes, or randomise 30–60 s, instead of 40 s. 30–60 s falls make up 8 of the 37 v41.2 losses and are rarely seen in training today.
- Keep the Pi stop rules as terminations, so a late fall costs all the remaining walking reward.
- About half of v41.2's losses are in the first 10 s (launch), so keep a launch curriculum. Start from rest in every episode; most of an episode is steady walking.

**What to target:**
- Gyro and tilt are v41.2's main stop reasons. Penalise gyro spikes (torso angular rate above about 70 % of the Pi limit) and keep the v41.4-style tilt shaping. v41.4's tilt penalty must not teach standing still: v41.4 does not walk on rug or high friction.
- Train with the windowed joint-speed estimator and a bus rate randomised over 16–40 Hz, using this study's `bus_model.py`. The policy then runs on one or two controllers and is robust to slow reads.

## Which model walks best on high friction (follow-up study)

**Setup** (simulated):
- **Models:** all 21 walking models we have.
- **Floor:** today's bus model (A), 1.839 kg robot, Pi protections on.
- **Friction levels 0 → 10:**
  - sliding friction μ 0.45 (parquet) → 2.50 (extreme), in equal steps
  - pivot friction 0.005 → 0.060
  - the floor keeps parquet's firm contact at every level, so only grip changes
- **Walks:** 32 starts per level, 30 s, plus a **ramp walk** that raises the floor one level every 2.7 s, from 0 to 10, within one 30 s walk.
- **Ranking:** good walks (no safety stop and at least 1 m in 30 s) over levels 6–10 plus the ramp. A model that stands still never counts as a success.
- **Results:** `friction_results.json`, `plots/friction_levels.png`.

| # | Model | Good walks, levels 6–10 + ramp (95 % CI) | Parquet (level 0) | Extreme (level 10) | Ramp 0 → 10 | Distance in 30 s | Drift |
|---|---|---|---|---|---|---|---|
| **1** | **v13_line_tilt_6258k** | **94.8 % [90.6, 97.9]** | 94 % | 91 % | 88 % | 2.03 m | 6.2 cm/m |
| **2** | **v31_strait_feet_13514k** | **93.2 % [87.5, 97.4]** | 88 % | 84 % | 84 % | 2.81 m | 5.2 cm/m |
| **3** | **v13_CL_clearance_3500k** (the V19 session walker's walk) | **91.1 % [87.0, 94.8]** | 100 % | 72 % | 84 % | 2.54 m | 6.5 cm/m |
| 4 | v13_cl_str_4000k | 90.1 % | 94 % | 75 % | 81 % | 1.77 m | 8.4 cm/m |
| 5 | v19_grip_rug c3_2000k | 87.5 % | 78 % | 78 % | 72 % | 3.12 m | 5.7 cm/m |
| 6 | v34 11.6M | 87.0 % | 72 % | 88 % | 75 % | 3.36 m | 4.3 cm/m |
| 8 | v13.2_strait_improved 7000k | 85.9 % | 94 % | 72 % | 81 % | 1.75 m | 8.2 cm/m |
| 18 | v41.2 40.8M | 79.7 % | 72 % | 66 % | 72 % | 2.98 m | 3.9 cm/m |
| 21 | v41.4 60.8M | 59.4 % (it "completes" 85 % but barely moves) | 81 % | 6 % | 78 % | 1.79 m | 3.7 cm/m |

**How close the top places are:**
- **#1 vs #2:** statistically tied (paired over the same starts: +1.6 pts [−1.6, +5.2]).
- **#1 vs #3:** #1 is better (+3.6 [+1.0, +6.2]).
- **#1 vs #4:** #1 is better (+4.7 [+2.1, +7.3]).
- **Pick:** if distance matters, **v31_strait_feet** is the better all-rounder at equal reliability: 2.81 m against 2.03 m in 30 s, and straighter.

**What the friction study shows:**
- **Grip alone barely hurts until levels 9–10.** Most models do as well at levels 2–8 as on parquet. The line models (v32–v41) even do better, because they slip on parquet (v32: 66 % on parquet, 91 % at level 10).
- **At level 10 the feet stick and scuff.** Across all models, foot lift halves (11.0 → 5.6 mm) and slip drops (33 → 21 mm/s). The losses there are mostly tilt stops.
- **v41.4 stops walking at level 10** (6 % good walks), the same lean-fix behaviour it shows on the rug.
- **The soft "high-friction" surface in the dual-controller grid is much harder than any level here.** It combines μ 1.6 with 3× softer, sinking contact. v13.2 manages 71 % there against 94 % at level 7 (μ 1.88, firm). So on real grippy floors, softness and sinking are probably the bigger problem than the friction coefficient itself. That is an inference: the real rug and mat properties have not been measured.

**Video:** `friction_ramp_top3_30100021.mp4`.
- The top 3 side by side on the ramp, with the current FRICTION LEVEL shown under each map.
- It replays an evaluated ramp start with typical drift; all three complete it (2.15 / 2.83 / 2.82 m).
- `friction_ramp_top3_30100000.mp4` is an extra, unusually drifty start (all three complete, 40–56 cm sideways).

## Videos (Phase 5)

Each video has three synchronised columns on the same start: **A** (1 controller, today), **C** (2 controllers, today's Pi software) and **C + 55 ms speed window**.
- **What's in each video:**
  - the green start line, black torso path, and blue / orange footprints
  - speed, distance, sideways offset and heading
  - pitch and roll
  - simulated feedback rate and age per column, configuration, and safety-stop reason
  - a slow-motion launch with torso and joint plots
- **What's shown:** the walks are the evaluated ones, re-simulated. Each column reproduces its evaluation result to the millimetre.

| Video | What happens |
|---|---|
| `dual_v41.2_40800k_successful_30100020_3col.mp4` | all three walk 30 s (3.16 / 3.14 / 3.20 m) |
| `dual_v41.2_40800k_typical_30100087_3col.mp4` | all three walk 30 s (3.19 / 3.13 / 3.25 m) |
| `dual_v41.2_40800k_failed_30100017_3col.mp4` | **C stops at 2.4 s (gyro) after 0.14 m**; A and C + window walk 3.6 m. The typical dual-controller failure. |
| `dual_v13.2_strait_improved_7000k_successful_30100023_3col.mp4` | all three walk 30 s (2.06 / 1.95 / 2.06 m) |
| `dual_v13.2_strait_improved_7000k_typical_30100010_3col.mp4` | all three walk 30 s (2.20 / 2.10 / 2.26 m) |
| `dual_v13.2_strait_improved_7000k_failed_30100009_3col.mp4` | **A stops at 2.0 s (heading)**; C and C + window complete (1.46 / 1.48 m) |

Folder: `experiments/videos_20261209/out/`.

## Files

- **Scripts:**
  - `verify_logs.py`: Phase 1 log statistics
  - `bus_model.py`, `dual_env.py`: bus timelines; in-memory simulator patch, including the `vel_win` speed window
  - `eval_dual.py`: plans: core, legacy, weakR, speed, endurance, push, mass, velwin, velwinA
  - `analyze.py`: analysis.json, REPORT_TABLES.md, plots
  - `dual_videos.py`: comparison videos
  - `friction_study.py`, `friction_report.py`
- **Plots:**
  - `plots/success.png`, `lateral_mean.png`, `pitch_rms.png`, `tracking.png`
  - `plots/speed.png`, `speed_sweep.png`, `endurance.png`
  - `plots/speed_window_diagnostic.png`, `friction_levels.png`
- **Bugs fixed during the study:**
  - **Stale-servo check:** my first check counted the 0.4–0.7 s settling period before the first control tick on the soft high-friction surface (3 starts). It stopped those walks at the first tick in every configuration. Fixed, and the 84 affected walks were re-run. The original rows are kept in `results_core_preFirstTickFix.jsonl.bak`. No genuine stale-servo stop occurred in any walk.
  - **Video floor:** the first video render used the video harness's default parquet friction draw instead of the evaluation's, so the "same start" was a slightly different floor. Fixed (`dual_videos.py` passes the evaluation's parquet), and the videos were re-rendered and checked against the evaluation.
