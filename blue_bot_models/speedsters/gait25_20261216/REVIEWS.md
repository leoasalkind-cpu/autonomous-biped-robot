# SPEEDSTERS GAIT25 (12-16 overnight, simulation only): decision log

**Request (user 12-15 ~23:30, after the rug tests):** "take these two models and teach them the new form of walking required to reach 25 cm/second.
I think it will either require larger steps, or running (both legs off the floor). Plan the training for both models overnight so 4 models
tomorrow. I am going to sleep so please run the training without me. Also inspect the progress every 3 hours to see if any improvements can be
made to the loss functions. Run the trainings for the next 9 hours."

The user's rug-test observations:
- V107 w1 g0_70000k (#1): "very good, stable, barely needed my support. However almost fell backwards 3 times, so the backwards lean is
  something that must be eliminated in training."
- V107 w2 g0_72696k (#6): "I think this was the best. It walked for almost a meter without me supporting it, only needed me to hold it in the
  start since it launches itself forward at the start, and lost control after that near meter independent stride."

## Arms (orchestrate_gait25.py, 3 envs each, 9 h, windows at 3 h and 6 h, FINAL at 9 h)

| arm | parent | new gait objective |
|---|---|---|
| V109S | V107 w1 g0_70000k | longer steps |
| V109R | V107 w1 g0_70000k | running (flight phase) |
| V110S | V107 w2 g0_72696k | longer steps |
| V110R | V107 w2 g0_72696k | running (flight phase) |

**Common reward:**
- Base: V107's live runner cfg, minus the imitation terms, the 0.12 m/s speed-pay cap and the pitch-target ramps. Kept: the angle cost at T_R 11.0, the Pi target-step stop, the margins, FALL 3000 and every protective stop.
- Speed push as V108: W_V 1.5, K_T 2. v_tgt every 20 min = 1.06 x the training median, capped at the goal (rug 0.33 / hard 0.36 m/s = 25 cm/s on the robot / 0.75).
- **Back lean (V107 w1):** guard K_B 1 -> 3 and P_LO 4 -> 6 deg. Also random backward pushes in training (PB_RATE 0.03 /s, 0.04-0.10 m/s, after 3 s), so the policy learns to recover from backward lean.
- **Launch lunge (V107 w2):** K_LF 6 x min(4, ((IMU pitch - (T_R + 1.0)) / 1.5)^2) per tick in the first 4 s.

**S arms: stride.**
- At every touchdown after >= 3 swing ticks, d = that foot's advance along the walk line during its swing.
- Reward: + 20 x min(1.5, d / S_T) - 0.25 x 8 x min(4, ((1 - d / S_T) / 0.1)^2).
- S_T starts at 0.090 m. It is ramped every 20 min to 1.05 x the training median, toward S_GOAL 0.14 m (x1.65 = the speed ratio needed).

**R arms: running.**
- A flight phase (both feet <= 5 % body weight) that starts from single support on one foot and ends by landing on the other foot alone counts as a running step.
- Running step: + 6 x min(8, flight ticks) x v-gate, paid at the landing.
- Bounce shaping per tick: + 3 x max(0, 1 - total foot load / body weight) x v-gate.
- v-gate = min(1, v / v_tgt), so hopping in place earns nothing.

**PPO:** lr 1e-4, clip 0.2, 100k critic warm-up (actor frozen), as V108.

**Evaluation:**
- Windows: 32 nominal walks + 8 rug walks with a 0.10 m/s backward push at 10 s (seeds 85100000+).
- FINAL: 68 walks + 12 backward-push walks (seeds 85500000+).
- Score = 100 good - 60 falls + 2 x steady cm/s - drift (nominal walks).
- Collapse net per window: good < 0.5 x the previous -> roll back.
- Then bundles for every checkpoint + ~/Desktop/BlueBot_speedsters_gait25_<date>.zip.

## Baseline (V107 w1 / w2 deterministic in this env, 8 walks each)

| measure | value |
|---|---|
| foot advance per swing (median) | 85.6 / 83.4 mm (rug ~78, hard ~90) |
| touchdowns | 3.9 per s |
| bounce | 0.135 / 0.13 |
| running steps | 0 (flight 0-2 ticks per walk) |
| launch IMU pitch max | 13.6 / 13.5 |
| steady speed | 0.197 / 0.196 m/s |

Per-walk reward sizes (w1):

| term | per walk |
|---|---|
| speed pay | 6200 |
| alive | 2900 |
| angle cost PX | 13,000-17,000 at PX_LO 1 (V107 leans ~9.3 IMU vs T_R 11) |

PX_LO 2.5 was tried: it made the angle cost ~4x the speed pay, so PX_LO stays 1.0 (V107's).

## Honest expectations

- In the sim: 25 cm/s on the robot needs ~+65 % speed.
- **Running** on these servos is uncertain: Hiwonder bus servos, the Pi's gyro 3 rad/s and tilt stops, and the 0.12 rad/tick target-step stop are all modelled and kept. If running is not physically possible within them, the R arms will not find it.
- **Longer steps** are the likelier route. Gait cadence is tied to the phase clock (~3.9-4.1 steps/s), which comes from the Pi software, so it is not changed.

Code changes (backups in code_before/):
- speed.py: GAIT25 block plus the runner-branch terms and stats.
- train_speed.py: PPO_CFG and new log stats.
- prep_speed.py: DOC.
- New orchestrate_gait25.py and launch_gait25.sh.

## Review 1a, 12-16 01:35 (interim, 1 h 45 min in, ~3 M steps per arm)

**Training trend (stochastic policy, last rows):**

| arm | completion | steady speed | foot advance | running steps | bounce | launch pitch max |
|---|---|---|---|---|---|---|
| V109S | .45-.67 | .200-.214 | 88-96 mm (S_T .090 -> .0974) | 0 | .12-.13 | 13.7 -> 15.0 |
| V109R | .39-.52 | .195-.218 | 88-97 mm | 0 | .114-.129 | 13.4 -> 14.2 |
| V110S | .39-.68 | .199-.211 | 89-96 mm (S_T .090 -> .1006) | 0 | .114-.126 | 13.7 -> 15.1 |
| V110R | .37-.62 | .201-.214 | 90-94 mm | 0 | .118-.128 | 13.3 -> 14.2 |

Per-tick reward: angle cost PX ~7.5, speed pay ~4.1, alive 2, fall ~2, stride pay ~1.0, bounce pay ~0.33.

**Findings:**
1. The R arms found **no running step at all** (flight share .0003-.0008, zero alternating flights). The flight reward is never sampled, so PPO cannot learn it.
   - Load probe of V110R g0_75600k (4 deterministic walks): total foot load per tick median 0.93 (5 % at 0.55). Single support reaches 0.57 at its lowest.
   - But a foot-to-foot handover takes **6 double-support ticks of the 13-tick step** (46 %), with 0.88 of body weight at the lowest.
   - This is a shuffling, long-double-support gait. Shortening double support is the step between walking and running. It also frees swing time for longer steps.
2. **The launch lunge got worse under the speed push.**
   - Training launch maximum rose from 13.5 to 15 deg (parent V107 w2: 13.5).
   - The V110R deterministic probe reached 17.4 deg on one hard-floor walk.
   - The old lunge cost capped at 15 deg (min(4, ...)), so it had no gradient above 15.

**Changes:**
- All four arms, hot reload: launch lunge K_LF 6 -> 40, LF_SC 1.5 -> 3. The cost still starts at 12 deg (T_R + 1).
  - Per tick: 13 deg 4.4, 14 deg 18, 15 deg 40, 16 deg 71, 18 deg 160 (cap).
  - Before: 13 deg 2.7, 14 deg 11, flat 24 above 15.
- R arms: new **HANDOVER** term in speed.py (code backup in code_before/speed_0150_before_handover.py).
  - At each foot-to-foot handover after 3 s: + W_H 20 x v-gate x [max(0, 1 - double-support ticks / 8) + max(0, 1 - lowest total load in the handover)].
  - At most 40 per handover; a real flight scores the full second half, plus the running-step reward.
  - Rate-limited to one handover per 6 ticks, so fast foot taps earn nothing.
  - Today: ~5 per handover. Double support 3 ticks at 0.5 load = 22.5.
- The R arms were restarted via control.json from their latest checkpoints (V109R g0_72800k, V110R g0_75600k; gen 1, 100k critic warm-up) to load the new code. The S arms keep training (hot reload only).
- New stats: ds_med, ho_min_med (training log) and n_ho (per walk).
- Not changed:
  - PX (the angle target T_R 11 counters the backward lean; relaxing it would weaken that).
  - The S arms' stride reward: they will be judged on the 02:47 window evaluation.

## Review 1, 12-16 02:52-03:00 (window 1 = 3 h; 32 nominal walks + 8 rug walks with a 0.10 m/s backward push at 10 s)

| model | score | good | falls fwd / back | steady cm/s (sim) | ~robot cm/s (x0.75) | launch pitch max | back push good |
|---|---|---|---|---|---|---|---|
| V109S w1 g0_75200k | 65.2 | .56 | .22 / .03 | 19.5 | 14.6 | 14.2 | .63 |
| V109R w1 g1_74800k | 84.4 | .69 | .16 / .03 | 20.1 | 15.1 | 14.2 | .50 |
| V110S w1 g0_77600k | 76.8 | .63 | .13 / .09 | 20.5 | 15.4 | 14.0 | .63 |
| V110R w1 g1_77600k | 75.9 | .59 | .22 / .03 | 20.7 | 15.5 | 14.3 | .63 |
| V107 w1 (parent) | 92.5 | .72 | .03 / .09 | 20.4 | 15.3 | 13.5 | .63 |
| V107 w2 (parent) | 77.8 | .63 | .13 / .09 | 20.1 | 15.1 | 13.5 | .75 |

**Reading:**
- **No speed gain after 3 h.** The deterministic steady speed equals the parents' (~20 sim).
  - In training (stochastic) the speed is ~0.21 and the foot advance is flat at 88-97 mm. The S_T ramp has only reached 0.099-0.101 m.
- **R arms: no running step.** Double support stayed at 5 ticks for 1.3 h of the 01:35 handover term (W_H 20). Its pay is ~0.55 per tick, against an angle cost of ~7.
- **Backward falls fell:** the w1 arms went from .09 (V107 w1) to .03, the user's request. But forward falls rose to .16-.22 (V107 w1: .03).
- **Many failures are shared seeds** that fail for every model, parents included: a rug launch tip at 1.0 s with pitch 18-20, a rug walk stopped at 0.1 s, and parquet heading stops.
  - The extra failures of the new arms are 2-3 rug tilts (forward, pitch 18-19), at 1.2-4.6 s or mid-walk.
  - With 32 walks, 1 walk = 3 % good.
- **Exploration had collapsed:** policy log std -2.97 (std 0.05). PPO approx_kl was 0.026-0.030 with clip fraction 0.25-0.28, so the updates were KL-limited in noisy directions.

**Changes (03:00; all four arms restarted from their latest checkpoints with a 100k-step critic warm-up and exploration std x exp(0.2): log std -2.95 -> -2.75):**
- **S arms:** stride W_S 20 -> 40, K_S 8 -> 16, plus the double-support part of HANDOVER: W_H 20 with H_UL 0 (no unloading pay).
  - Rationale: at the fixed phase-clock cadence, a step can only get longer if the swing gets more time. 5-6 of each 13-tick step are double support.
- **R arms:** HANDOVER W_H 20 -> 40, running step W_F 6 -> 12.
- **Kept:**
  - The launch lunge cost K_LF 40 / LF_SC 3. It has been active for 1.3 h; window launch max 14.0-14.3 vs the parents' 13.5. Judge at window 2.
  - The angle target, the back-lean guard and the backward pushes (backward falls are down).
- Code:
  - train_speed.py: bump_gen / warm_gen, so the bump happens once at the named gen only (a crash restart does not repeat it). Backup in code_before/train_speed_0300_before_bumpgen.py.
  - New control.json entries r1_*.
- Safety net unchanged: if a window's good share falls below 0.5 x the previous, the arm rolls back.
- Window-1 checkpoints stay in the FINAL evaluation as fallbacks.

## Interim 04:15-04:45: WHY the gait does not change (action saturation)

**Training trend 03:00 -> 04:15** (after the doubled gait terms and the exploration bump):
- Unchanged: foot advance 88-98 mm, double support 5-6 ticks of 13, handover lowest load ~0.95-1.05, running share 0, speed 0.20-0.22 (stochastic).
- V110R training completion slipped from .50 to .33-.39 (more gyro and tilt stops).

**Probe** (deterministic, 4 walks: V110S g1_80400k and parent V107 w2 g0_72696k; scratchpad sat_probe.py):

| joint (physical order) | L hip roll | L hip pitch | L knee | L ankle | R hip roll | R hip pitch | R knee | R ankle |
|---|---|---|---|---|---|---|---|---|
| share of ticks at the +-1 action limit, V110S | .28 | .27 | .37 | **.54** | .27 | .27 | .37 | **.52** |
| same, parent V107 w2 | .26 | .20 | .34 | .46 | .26 | .21 | .34 | .43 |
| median action, V110S | .26 | -.06 | -.40 | **-.94** | -.23 | -.08 | -.47 | **-.89** |

- The policy's unclipped mean reaches -1.9 / +2.5: it asks for more than the action range allows.
- **What this means:** the Pi target law is target = clip(reference(phase, walk_v_cmd) + 0.25 rad x filtered action, joint limits).
  - With the bundle's walk_v_cmd 0.025 m/s, the reference gait's own stride is only 0.025 x (1 - 0.397) x 0.5135 s x ref_amp 0.73 = **~6 mm**.
  - Practically all forward walking is made by the residual, which is capped at +-0.25 rad per joint.
  - The ankles sit at their action limit about half the time (median -0.9 x 0.25 rad, near the -0.35 rad controller joint limit). Knees and hips are at the limit a quarter to a third of the time.
  - The V100-V110 speed plateau (~20 cm/s sim, ~15 robot) is this ceiling. More reward pushes the policy further into saturation (V110S .54 vs parent .46 at the ankles) without a longer step.
- **What would lift the ceiling** (deployment-interface changes, NOT made overnight; they change what the bundle tells the Pi):
  1. A larger walk command in the bundle (controller.json walk_v_cmd; deploy_config command_range_mps is [0, 0.05] today). The reference gait's stride grows linearly with it (0.10 m/s -> ~23 mm, 0.25 -> ~57 mm), freeing the residual. This needs training with that command (a curriculum 0.025 -> target) and bundles exported with the same command.
  2. A larger residual_scale (0.25 rad/unit, in the bundle's deploy_config): more authority per joint. Joint limits, the 0.12 rad/tick target-step stop and every Pi watchdog are unchanged either way.
  - Both go beyond loss-function changes and alter how the Pi drives the robot from the bundle, so they are left for the user's decision. The sim env takes the command from the V8-stack episode profile; plumbing it through the env, the harness and the exporter is ~1-2 h of work plus a training run.
- Tonight's run continues with the loss functions only. The next decision is at window 2 (05:47).

## Review 2 (05:50-05:54): final phase = reliability

**Window 2 (05:47, 32 walks per model: rug / rug + backward pushes / fric8 / parquet; sim cm/s, robot ~x0.75)**

| model | score | good | falls fwd / back | launch fail | v_ss | launch max pitch | back-push recovered |
|---|---|---|---|---|---|---|---|
| V109S w2 g1_80000k | 77.8 (w1 65.2) | .62 (.56) | .19 / .06 | .22 | 20.7 | 14.1 | .50 |
| V109R w2 g2_79600k | 69.9 (w1 84.4) | .53 (.69) | .16 / .03 | .19 | 20.0 | 12.4 | .50 |
| V110S w2 g1_82800k | 61.0 (w1 76.8) | .56 (.62) | .31 / .06 | .28 | 21.0 | 13.8 | .50 |
| V110R w2 g2_82400k | 68.9 (w1 75.9) | .53 (.59) | .22 / .03 | .28 | 21.4 | 14.1 | .50 |
| V107 w1 (parent of V109) | 92.5 | .72 | .03 / .09 | .12 | 20.4 | 13.5 | .75 |
| V107 w2 (parent of V110) | 77.8 | .62 | .12 / .09 | .22 | 20.1 | 13.5 | .75 |

- **Gait:** no change from the 03:00 terms. Training foot advance stayed at ~95 mm, with 0 running steps and a flight share of 0.001. This is expected from the action-saturation finding above.
- **Speed:** +0.3 to +1.3 sim cm/s over the parents (V110R w2 21.4 vs 20.1), so about +1 robot cm/s at best.
- **Backward falls (the user's w1 complaint):** down from .09 to .03-.06.
- **Forward falls:** up from .03-.12 to .16-.31. Most of them happen at the launch: launch-fail share .19-.28 vs .12-.22, worst on the parquet harness.
- **Backward-push recovery:** .50 vs the parents' .75 (n = 8 each, so noisy).
- Every eval failure is a Pi stop (tilt / gyro / heading). V110S had 8 gyro stops in 32 walks.
- Three of the four arms scored below their window-1 checkpoint. The 03:00 changes (stronger gait terms + exploration bump) bought no gait change and coincided with less reliability.

**Changes (for the last ~2 h 50 min):**
- **Checkpoints:** each arm continues from its better window.
  - V109S continues from latest (gen 2 from g1_80400k).
  - V109R rolls back to g1_74800k (gen 3), V110S to g0_77600k (gen 2) and V110R to g1_77600k (gen 3).
  - No exploration bump; 100k-step critic warm-up (warm_gen).
- **Rolled-back arms:** v_tgt is reset to its value at that checkpoint (V109R .2073/.2342, V110S .2116/.2314, V110R .2191/.2362), and V110S S_T to 0.1006. The 20-min ramp re-follows the training speed.
- **Gait terms back to their starting weights:**
  - S arms: W_S 20, K_S 8, handover W_H 0.
  - R arms: W_F 6, W_H 20 (the 01:35 level).
  - They keep each arm's flavour, at the weights that did not cost reliability in the first 3 h.
- **Margin to the Pi's own stops K_M 20 -> 40.** The cost is 0 while tilt stays more than 4 deg inside the Pi boundary, gyro below 2.2 rad/s and heading error below 12 deg. It doubles the dense cost on exactly the ticks where the tilt / gyro / heading stops are decided. G0 stays 2.2, so normal walking is not penalised.
- **Launch lean (the user's w2 complaint):** LF_DB 1 -> 0, so the quadratic launch cost starts at T_R = 11 deg instead of 12 in the first 4 s. With K_LF 40 / LF_SC 3, 13.5 deg now costs 27.8 per tick instead of 10.
- Unchanged: W_V 1.5 / K_T 2 speed push, back-lean guard K_B 3 / P_LO 6, backward pushes, angle cost PX, all Pi limits in the sim harness.
- Backups: code_before/reward_cfg_<arm>_0600_before_review2.json, code_before/control_0600_before_review2.json. New control.json entries r2_*.
- **FINAL at 08:47** evaluates the w1 + w2 stems plus the final checkpoints, and every one gets a Pi bundle.

### Interim 07:00 (1 h after review 2; training medians of the last 8 logs, stochastic policy)

| arm | before (05:40-05:53) | after (06:48-07:00) |
|---|---|---|
| V109S g1 -> g2 (continued) | completion .58, v_ss rug .203, launch max 13.6 | .61, .199, **12.8** |
| V109R g2 -> g3 (rolled back to w1) | .52, .191, 12.9 | .51, .202, 13.8 |
| V110S g1 -> g2 (rolled back to w1) | .48, .203, 13.6 | .51, .203, 13.8 |
| V110R g2 -> g3 (rolled back to w1) | .41, .219, 14.1 | **.51**, .204, 13.8 |

- No collapse.
- Completion is flat or up, most clearly on V110R. The continued V109S launch lean is coming down.
- Speed is unchanged except V110R: its w1 base is ~1.5 cm/s slower than its w2 checkpoint.
- No further change: with 1 h 45 min left, there is not enough time to judge one. The FINAL decides between the w1 / w2 stems and the finals.

## FINAL (08:47-08:56): held-out evaluation, 68 walks per model on new seeds

Conditions: rug 24, rug + backward pushes, rug 60 s, parquet 12, friction 8 12, high friction 12. Score = 100 good - 60 falls + 2 v_ss - drift. Robot speed is about 0.75 x sim.

| model | score | good | rug good | rug falls fwd / back | launch max pitch | rug v_ss sim | rug sequence check |
|---|---|---|---|---|---|---|---|
| V107 w2 (ref, parent of V110) | 74.7 | .59 | **.73** | .14 / .07 | 14.8 | 19.2 | - |
| **V109R w1 g1_74800k** | **74.1** | .60 | .61 | .25 / .05 | 15.5 | 19.6 | 7/16 |
| V109R w2 g2_79600k | 71.2 | .59 | .64 | .27 / **.02** | 13.9 | 19.0 | 5/16 |
| V107 w1 (ref, parent of V109) | 70.7 | .56 | .61 | .16 / **.16** | 14.7 | 19.6 | - |
| V109S w2 g1_80000k | 69.2 | .53 | .61 | .30 / .02 | 15.0 | 19.5 | 6/16 |
| V110S w1 g0_77600k | 67.0 | .53 | .61 | .18 / .09 | 14.7 | 19.9 | 7/16 |
| V110S w2 g1_82800k | 64.2 | .50 | .55 | .27 / .05 | 15.1 | 19.7 | 5/16 |
| V109S w1 g0_75200k | 62.5 | .53 | .50 | .30 / .02 | 15.7 | 18.1 | 4/16 |
| V110R w2 g2_82400k (fastest) | 61.4 | .47 | .50 | .36 / .02 | 15.0 | **20.9** | 3/16 |
| V109R final g3_79904k | 59.9 | .53 | .59 | .36 / .02 | 14.8 | 18.5 | 5/16 |
| V110R w1 g1_77600k | 57.7 | .49 | .55 | .34 / .05 | 14.8 | 19.6 | 4/16 |
| V110R final g3_82712k | 56.2 | .43 | .48 | .36 / .05 | 14.4 | 20.0 | 3/16 |
| V109S final g2_85509k | 56.1 | .44 | .61 | .18 / .02 | 13.8 | 19.4 | 6/16 |
| V110S final g2_82715k | 38.5 | .38 | .43 | .32 / .14 | 14.7 | 19.9 | 3/16 |
| V60.2 (slow parent) | 88.2 | .87 | .89 | .02 / .05 | 12.7 | 7.3 | 13/16 |

**Verdict:**
- **No new gait.** There are no longer steps (step 28-35 mm, about the same as the parents) and no running (flight share 0.001).
- **Speed is unchanged:** rug 18.1-20.9 sim vs the parents' 19.2-19.6, so about 14-16 cm/s on the robot.
- The cause is action saturation (see the 04:15 interim): the reward cannot lift the ceiling while the reference gait gives ~6 mm of stride at walk_v_cmd 0.025.
- **Backward lean (V107 w1 complaint) is fixed in sim for the V109 line.** Rug backward falls dropped from .16 to .02-.05, but the falls moved forward: .25-.36 vs .16.
- **The forward launch (V107 w2 complaint) is not fixed.** The launch max pitch is unchanged (14.4-15.1 vs 14.8), and rug forward falls are .18-.36 vs .14.
- **Review 2 (06:00) made things worse:**
  - Every final checkpoint scored below the checkpoint it started from: V109S 69.2 -> 56.1, V109R 74.1 -> 59.9, V110S 67.0 -> 38.5, V110R 57.7 -> 56.2.
  - V109S final shows 12 "target jump > 0.12 rad" Pi stops in 68 walks; the other models have 0-3. The probable cause is the earlier launch-lean cost (LF_DB 0) together with K_M 40.
  - Lesson: in the last 3 h, do not tighten reliability costs on a saturated policy. Keep the window checkpoints as the deliverables.
- **Best candidates:**
  - V109R w1 (top score, 74.1).
  - V109R w2 (best rug good share among the new models and lowest backward falls). Like V109S final, it has a lower launch lean (13.9).
  - V110R w2 is the fastest (20.9 sim rug, about +1.3 robot cm/s) but falls the most.
- **Bundles:** 12 bundles, each matching its checkpoint to 3e-7. Desktop zip BlueBot_speedsters_gait25_20261216.zip (sha256 5db0bd12...). COMMANDS_SPEED.md is in the zip; RUG_ORDER_GAIT25.md holds the test order.
