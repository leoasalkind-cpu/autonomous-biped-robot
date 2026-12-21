# V111-V113 reviews (simulation only)

## Plan (12-16 10:05-11:04)

**User's request:** "take v109 [V109R w1 g1_74800k, user's pick], train v111 and give it a massive penalty if the feet don't land on the exact same line as the original location of the foot, ^2 as the distance from the first foot increases; v112 takes v109 and loosens the constraints even more, a positive reward for running-like motion [Muybridge running sequence]; also train a v113 which tries both approaches at the same time; train for the next 10 hours, check every 3 hours". Follow-ups:
- The user chose a **higher walk command** for V112 / V113.
- At ~11:00: "remove the gyro constraints that caused many walks to stop early ... be more lenient with the new policy to move as it wants".

**Run:** speedsters/v111_20261216, launched 11:03:58 by `orchestrate_v111.py --hours 10` (PID 59686, under caffeinate).
- Deadline 21:03. Windows at ~14:03 / 17:03 / 20:03, then FINAL. Then `prep_v111.py` builds the bundles at each checkpoint's walk command and the Desktop zip BlueBot_speedsters_v111_20261216.zip.
- 3 envs per arm. All three arms start from V109R w1 g1_74800k with a 100k-step critic warm-up.
- Reward = V109R's cfg in effect when g1_74800k was saved (parent_cfg_v109r_w1.json) plus the terms below.

**Walk command limit (found while planning):**
- The Pi launcher refuses any walker whose deploy_config differs from the Pi's shared one, and that includes command_range_mps [0, 0.05]. The walk controller also clips the command to that range.
- So a bundle's walk_v_cmd can rise to **0.05 m/s** at most without changing the Pi configuration, which stays untouched. That doubles the reference stride (~6 -> ~11 mm).
- V112 / V113 ramp CMD_V 0.03 -> 0.05 (+0.005 per 20 min while training completion >= 0.85 x the first).
- In training it reaches the env through V13Env.cmd_fixed, with the Pi's 0.01 m/s^2 ramp. The evaluation harness runs each checkpoint at the command it was trained with (cmd_for: reward-cfg history at the checkpoint's save time).
- prep_v111.py writes that command into the bundle's controller.json walk_v_cmd and recomputes the bundle hash. It refuses > 0.05 or a non-shared command range.
- Probe (4 training-env walks each): the parent at 0.05 behaved like at 0.025 (2/4 complete, 0.21-0.23 m/s, +1-5 mm advance).

**Terms (speed.py, 12-16 V111-V113 block):**
- **V111 footprint line:**
  - At each touchdown, d = |sideways offset (cm) of that foot from its own start position|, perpendicular to the start heading.
  - Cost per touchdown: 0.12 x d^2, capped at 1000 (120 at 32 cm).
  - A protective stop is charged the walk's average line cost per tick x the remaining ticks (cap 6000), so falling never escapes the cost.
  - Smoke test (parent, 2 walks): feet a median 18-34 cm off their start lines over 30 s, giving a line cost of 4.4-9.6k per walk vs a speed pay of ~6.1k.
  - First design (quadratic to 4 cm, linear beyond, cap at 7 cm) saturated on almost every touchdown, so it gave no gradient (the 12-09 lesson). Replaced before launch.
- **V112 running-like motion:**
  - Flight steps W_F 12, bounce W_BO 3, handover W_H 20.
  - Stride W_S 20, with no shortfall cost and S_T ramped toward 0.16 m.
  - Knee drive (the running swing's heel kick): W_KN 15 x v-gate x min(2, (peak swing knee flexion - 20 deg) / 5).
  - Walk command 0.03 -> 0.05.
- **V113:** V112 + the V111 footprint line.
- **Gyro (user 11:00):**
  - The **training-side gyro margin cost is off for all three** (G0 2.2 -> 2.99, no cost below the Pi's limit).
  - The Pi's own 3 rad/s gyro watchdog is a physical safety limit: it stays in the sim because the robot stops there anyway.
- **Looser for V112 / V113 (user 11:00):**
  - Angle cost PX_K 0.5 -> 0.1; pitch band K_P 0.6 -> 0.
  - Soft joint-speed K_J 5 -> 1; the Pi 0.12 rad step stop stays.
  - Heading cost K_H 0.5 -> 0.25 with a 4 deg free band (was 2).
  - Tilt margin starts 2 deg inside the Pi boundary (was 4); heading margin from 16 deg (was 12).
- **Kept everywhere:** launch-lean cost K_LF 40, back-lean guard K_B 3 / P_LO 6, random backward pushes, speed push W_V 1.5 / K_T 2 with the v_tgt ramp, every protective stop.

**Dry run** (test mode, 0.12 h, scratch folder):
- The whole chain ran: trainers, the v_tgt / S_T / CMD_V ramps, a window, FINAL.
- Each checkpoint was evaluated at its own command (w1 at 0.04, final at 0.05), and the new stats were logged (ln_med_cm, ln_p90_cm, kn_med_deg, cmd_v).
- prep_v111 tested separately: walk_v_cmd patch + hash recomputation, refusal of 0.06, rug stop / restart check at 0.05.

**Backups:** code_before/speed_before_v111.py, code_before/train_speed_before_v111.py.

## Interim 11:45 (40 min, ~1.45M steps per arm; training logs, stochastic policy)

| arm | completion first -> now | v_ss rug | foot advance mm | feet off own line median / p90 cm | knee swing peak deg | walk cmd | stops per log row, first -> now |
|---|---|---|---|---|---|---|---|
| V111 | .59 -> **.43** | .197 -> .202 | 94 | 17.8 / 29 -> 17.8 / 28 | 22.5 -> 23.2 | 0.025 | gyro 10 -> 16, **Pi step stop 6.5 -> 20** |
| V112 | .51 -> .48 | .199 -> .212 | 94 -> 98 | 24 / 44 -> 21 / 35 | 22.9 -> 22.6 | 0.035 (0.04 from 11:44) | gyro 10 -> 21, step stop 7 -> 5.5 |
| V113 | .51 -> .52 | .210 -> .209 | 94 -> 98 | 15 / 24 -> 20 / 33 | 22.7 -> 22.6 | 0.035 (held: completion < 0.85 x first) | gyro 13 -> 14.5, step stop 8.5 -> 15.5 |

- **Costs per tick (last log):**
  - Footprint line 4.4-4.6 (V111 / V113), i.e. ~1x the speed pay of 4.3-4.4, as intended.
  - Knee drive +0.55, stride +1.25 (V112 / V113).
  - The angle cost px is 9.2 per tick in V111 (V109R weights) vs 1.8 in V112 / V113 (PX_K 0.1).
- **Watch at window 1:**
  - V111 completion is falling. Its extra stops are mostly the Pi 0.12 rad target-step stop, probably sharp corrections against the line cost.
  - Gyro stops are up in all arms since the training gyro margin was removed. As expected, the policy now goes closer to the Pi's 3 rad/s stop.
  - Possible fixes: restore a weak gyro margin close to the limit (G0 ~2.7), and raise K_J on V111.
- No change now: it is too early (it includes the 100k-step critic warm-up), and the collapse net is armed.

## Window 1 review (14:04-14:20, ~3 h, deterministic harness 32 walks per model: fric8 / parquet / rug / rug + backward push, 8 each)

| model (walk cmd) | score | good | falls fwd / back | startup fail | v_ss cm/s | step mm | drift cm/m | stops (Pi tilt / gyro / step / heading) |
|---|---|---|---|---|---|---|---|---|
| V111 w1 g0_81200k (0.025) | 73.5 | .59 | .19 / .06 | .28 | 19.8 | 32.7 | 8.6 | 4 / 5 / 1 / 2 |
| V112 w1 g0_81200k (0.05) | 69.3 | .53 | .25 / .09 | .28 | 21.5 | 34.2 | 6.2 | 7 / 4 / 0 / 3 |
| **V113 w1 g0_81200k (0.04)** | **78.9** | .56 | .16 / .03 | **.19** | **21.5** | **36.1** | 7.3 | 2 / 5 / 1 / 3 |
| V109R w1 (parent, 0.025) | 74.8 | .56 | .19 / .00 | .31 | 19.8 | 33.0 | 7.9 | 4 / 3 / 2 / 4 |
| V107 w2 (ref, 0.025) | 89.9 | .69 | .06 / .03 | .22 | 20.0 | 37.2 | 9.5 | 1 / 4 / 0 / 4 |

- With 32 walks per model, a score gap under ~10 points is within noise. V113 leads the new arms: +8.6 % steady speed, longer steps (36 vs 33 mm) and fewer startup failures than the parent. V112 at 0.05 is as fast, but falls more (tilt stops; backward-push walks 2/8 good vs the parent's 6/8).
- No running: flight share 0.001-0.002 in all models.
- Parquet is still bad for every model, the reference included (good 0-.25).

**Training trends 11:05 -> 14:09 (stochastic policy, 100-walk rows):**
- Completion:
  - V111 .55-.60 -> .37-.44.
  - V113 .56-.62 -> .46-.52.
  - V112, without the line cost, held .47-.55, the parent's own training level (.47-.62).
- Feet off their start line (median): V111 17.8 -> 14-25 cm (noisy, no improvement); V113 13.7 -> 17 cm; V112 21-32 cm.
- Knee swing peak stuck at 22-23.5 deg in all arms. Foot advance V112 95 -> 102 mm, V113 95 -> 102 mm.
- **Correction to the 11:45 interim:** the "gyro stops rose" reading was a warm-up artefact. The parent V109R trained at 13-19 gyro stops per 100 walks with the old margin; the arms are now at 13-28. Removing the training gyro margin did not change the gyro stop rate much. The margin cost in V109R was only 0.08-0.2 per tick. Kept off as the user asked.

**Finding 1, the footprint-line stop loophole (V111 / V113):**
- V111 inherits V109R's angle cost (px ~7 per tick, the parent's level too). Per tick it earns about pay 4.2 + alive 2 + bounce / handover 0.9 and pays about px 7 + line 4.4 + small terms 2.6. So every alive tick is net negative (about -7), and only the stop charges keep it walking.
- The line stop charge was the walk's AVERAGE line cost so far x the remaining ticks. But the sideways offset grows over a walk (heading drift ~8-10 cm per m), so the average undercharges. An early stop saved most of the future line cost (e.g. a stop at 5 s was charged ~1-2.5k vs ~6k for walking on).
- That matches V111's falling completion with more step / gyro / tilt stops, while V112 without the line held its completion.
- **Fix (speed.py, backup code_before/speed_before_w1_review.py):**
  - The stop charge rate is now max(the average so far, the CURRENT rate = mean latest per-foot touchdown cost x touchdowns per tick, LN_SRATE 5.0 per tick ~ a full walk's mean line cost).
  - The cap LN_SCAP goes 6000 -> 9000. The floor also applies to stops before LN_T0 0.5 s.
  - Smoke test: launch stops (0.04-0.28 s) charged 7.4-7.5k; a V113-cfg walk 30 cm off its line stopping at 10.7 s charged the 9000 cap (walking on at that offset would cost ~9.9k).
  - Effect: a protective stop costs about as much line cost as walking on, so the line cost no longer pays the policy to stop.
- V111 / V113 restarted at 14:16 from g0_81600k with the new code (control.json, gen 1, 100k critic warm-up), PIDs 65871 / 65887. V112 untouched (PID 59690).

**Finding 2, action saturation limits the running terms (V112 / V113):**
- Probe: V112 w1 g0_81200k deterministic at walk command 0.05, 4 walks, scratchpad g25/sat_probe.py.
- Share of ticks at the +-1 action limit: hip roll .41 / .39, hip pitch .27 / .31, knee .33 / .35, ankle .54 / .56. The policy's unclipped knee request reaches +1.8 / +2.3.
- Raising the walk command to the Pi's 0.05 cap did not relieve the saturation (V110S at 0.025: knee .37, ankle .52-.54).
- So the knee drive pays for the existing ~23 deg and cannot grow. Running (flight) is out of reach with residual_scale 0.25 and command cap 0.05. Both are shared Pi deployment settings and stay unchanged.
- Running terms kept as they are (they cost nothing); the speed gain so far comes from the 0.05 / 0.04 command (+7 % foot advance).
- No change to V112: it is the user's "looser" arm. Its extra tilt falls and weak backward-push recovery are the trade-off of the loosened lean costs. Window 2 will show whether it settles at 0.05.
- V113's command ramp stays as designed: held at 0.04 while its training completion is < 0.85 x the first 0.62. The line fix should lift its completion.

## Which limits bind (user question 12-16 ~14:40; probe: scratchpad v111/limits/limit_probe.py + phase_probe.py)

Probe setup: deterministic, 4 walks each, steady walking after 3 s. V112 w1 g0_81200k at walk command 0.05; parent V109R w1 at 0.025 gives the same picture.
- **Joint range limits:**
  - Only the **ankle lower limit -19.8 deg** (controller_limits -0.346 rad; negative = shin tilting forward over the foot) is reached. The target is below it on 14 % of ankle ticks (parent 12-15 %).
  - It is hit on 21 % of stance ticks, and 98 % of the hits are in stance: the stance foot cannot let the body roll further over it.
  - The reference gait's own stance ankle already runs at -16.6 to -19.8 deg, so there is at most 3 deg of room.
  - Never reached: the knee (0 / 67.7), hip pitch (-63 / +79), hip roll (inward 13.4; targets stay within 5 deg inward / 12.6 deg outward), and the Pi's 14 deg combined inward cap (p98 5.3 deg).
- **Residual cap +-0.25 rad (residual_scale): knee extension.** The combined action is clipped at -1 on 42 % of knee ticks (stance .43, swing .39). The policy wants the knee straighter than reference - 14 deg: targets 29-48 deg vs a reference of 43-54 deg. The frozen base already pushes the knee by -0.59 action.
- **Learner authority K8 = 0.5** (the trained residual adds at most +-0.5 action = +-7.2 deg on top of the frozen base walker): the learner sits at its own +-1 limit while the combined action is NOT clipped for:
  - ankle toes-up: 41 % of ticks, against the base's +0.53 push;
  - hip pitch flexion: 22 %;
  - hip roll outward: 22 % (combined action clipped in only ~30 % of those);
  - knee bend: 14 %.
- Where each limit lives:
  - The ankle floor and residual_scale are in the Pi's shared deploy_config, and the ankle floor is a physical protection. Unchanged.
  - k8 is read from each bundle's controller.json and is not in the shared-config check. But the session composite uses ONE k8 for the walk, stop and turn residuals, so a larger k8 would also need the stop and turn residuals retrained.

## Interim 15:20 (1 h after the line stop-charge fix; training logs, 40 rows per arm since 14:17)

| arm | completion before the fix (last rows) | since the fix: first half -> second half (last 10) | feet off own line, median cm | v_ss |
|---|---|---|---|---|
| V111 | .37-.44 | .43 -> .48 (**.50**) | 19.7 -> 21.9 | .211 |
| V113 | .46-.52 | .44 -> .45 (.44) | 20.1 -> 19.3 | .225 -> .228 |
| V112 (no change) | .47-.55 | .48 -> .48 (.47) | 22.2 -> 21.4 | .221 -> .224 |

- V111 is recovering toward its starting .55-.60.
- V113 has not recovered. Its extra stops are sim tilt falls (16-28 per 100 walks, like V112's 15-23 from the loosened lean costs), not line-related stops. Its walk command stays at 0.04 (completion < 0.85 x 0.62).
- **The footprint line is not being learned yet.** Offsets are ~20 cm in all three arms, V112 without the line included; drift is 8-10 cm per m everywhere.
  - The likely reason: the robot cannot see its sideways position. The Pi has no position estimate, only heading.
  - So the policy (and the critic, same inputs) cannot tell how far off the line it is. The touchdown cost arrives as a noisy, delayed signal driven mostly by heading drift.
  - Candidate for window 2 if this persists: a local helper term on the sideways displacement of each step (relative to the start heading), which the policy can relate to its heading and gait, kept alongside the user's d^2 line cost.
- No change now. The next review is window 2 at ~17:04.

## Window 2 review (17:04-17:15; harness 32 walks per model)

| model (walk cmd) | score | good | falls fwd / back | startup fail | v_ss cm/s | step mm | drift cm/m | back-push walks good |
|---|---|---|---|---|---|---|---|---|
| V111 w2 g1_86800k (0.025) | 74.6 | .63 | .28 / .00 | .28 | 19.7 | 33.5 | 8.4 | 6/8 |
| **V112 w2 g0_87200k (0.05)** | **79.6** | .56 | .13 / .03 | .22 | 20.6 | 35.8 | 6.5 | 5/8 |
| V113 w2 g1_86800k (0.045) | 64.7 | .50 | .22 / .09 | .28 | 21.8 | 33.8 | 6.3 | 3/8 |
| V113 w1 (0.04, for reference) | 78.9 | .56 | .16 / .03 | .19 | 21.5 | 36.1 | 7.3 | 3/8 |
| V109R w1 (parent, 0.025) | 74.8 | .56 | .19 / .00 | .31 | 19.8 | 33.0 | 7.9 | 6/8 |
| V107 w2 (ref) | 89.9 | .69 | .06 / .03 | .22 | 20.0 | 37.2 | 9.5 | 4/8 |

- **V112 recovered at 0.05:** 69.3 -> 79.6, falls .34 -> .19, backward-push walks 2/8 -> 5/8. It adapted to the 0.05 command over ~4 h.
- **V113 dropped:**
  - The controller stepped its walk command 0.04 -> 0.045 at 16:46 (one lucky completion row .53 passed the 0.85 x .62 rule), 18 min before the window checkpoint.
  - Training completion fell .49 -> .34-.38, and targets are held (< 0.6 x first).
  - The w1 checkpoint (0.04, 78.9) is kept as a deliverable either way.
- V111 holds the parent's level, and its training completion recovered after the 14:16 fix (.42-.49).

**Drift probe (scratchpad v111/limits/drift_probe.py):**
- Method: 6 deterministic walks each, V111 w2 and V112 w2. The sideways offset is split into a heading part (along-heading motion x sin(heading error)) and a crab part (sideways motion x cos).
- Full 30 s walks:

  | walk | sideways | heading part | crab part |
  |---|---|---|---|
  | V111 walk 2 | -19 cm | -29 | +10 |
  | V111 walk 3 | -71 cm | -75 | +4 |
  | V112 walk 2 | -49 cm | -41 | -8 |
  | V112 walk 3 | -43 cm | -61 | +18 |

- The robot slowly turns right: mean heading error -3 to -7 deg, -7 to -17 deg at the end. **The footprint-line offset is heading drift.**
- The policy observes its heading error, but the heading cost was K_H 0.5 x ((|err| - 2) / 8)^2, only ~0.2 per tick at 7 deg (V113: K_H 0.25, 4 deg band).
- This is why the d^2 line cost (which the policy cannot see) was not learned, while a heading cost can be.

**Changes (cfg only, hot-reloaded each episode, no restart), 17:10:**
- V111 and V113 heading cost: K_H -> 1.5, H_DB -> 1 deg, H_SC -> 4 deg.
  - Per tick: 0.4 at 3 deg, 1.5 at 5 deg, 3.4 at 7 deg, cap 6 from 9 deg (speed pay ~4.2).
  - The user's d^2 footprint line stays as it is: the heading term is its observable part.
- V113 walk command goal 0.05 -> 0.045: no more command steps; the last ~4 h adapt at 0.045, as V112 needed ~4 h at 0.05.
- V112 unchanged (best this window).

## Interim 18:20 (check after the 17:10 heading change)

Training trend per 20 min (mean of rows; stops per 100 walks):

| arm | bins | completed | v_ss cm/s | drift cm/m | straight cost/tick | heading stops | pi_jump stops |
|---|---|---|---|---|---|---|---|
| V111 | 16:40 -> 18:00 | .48 -> .44 | 20.5 -> 20.9 | 8.5 -> 9.3 | 0.10 -> 1.56 | 3.7 -> 3.9 | 11 -> 9 |
| V112 | 16:40 -> 18:00 | .47 -> .32 | 21.8 -> 21.5 | 7.3 -> 7.8 | 0.03 | 4.4 -> 4.0 | 13 -> 28 |
| V113 | 16:40 -> 18:00 | .46 -> .43 | 22.1 -> 21.6 | 7.9 -> 8.2 | 0.03 -> 1.44 | 4.5 -> 2.6 | 9 -> 11 |

- **Heading cost (V111 / V113):** active (straight cost ~1.3-1.6 per tick, about a third of the speed pay), but drift has not moved in the first 70 min. No change; recheck at window 3.
- **V113 at 0.045:** training completion is back to .43-.48 (the 17:07 hold read .34 from the few rows after the step).
- **V112 is learning toward the Pi's 0.12 rad per-tick target step stop.** The action spread is fixed (std 0.053 for all checkpoints), so it is the mean action. Deterministic probe, 8 walks per checkpoint (scratchpad v111/jump/jump_probe.py):

| V112 checkpoint | median of the largest step per walk | ticks over 4.5 deg | deterministic walks stopped by pi_jump |
|---|---|---|---|
| w1 g0_81200k | 6.01 deg | 8.9 % | 0 / 8 |
| w2 g0_87200k | 6.28 deg | 17.1 % | 0 / 8 |
| g0_90000k (18:10) | 6.69 deg | 21.6 % | 4 / 8 |
| V113 g1_89200k | 6.37 deg | 15.7 % | 0 / 8 |

  The steps are in hip pitch and knee (faster leg swing for speed / knee drive). The 6.88 deg (0.12 rad) step limit is a Pi safety check and stays. **18:27 change, V112 only, cfg-only:** soft jump cost K_J 1 -> 5 (the parent / V111 value; it ramps from 4.5 deg to the limit). Backup code_before/v112_reward_cfg_before_1840.json.

## Check 19:15 (45 min after the V112 jump-cost change)

- **V112 (K_J 5 from 18:27):** training completion .32 -> .45, pi_jump stops 28 -> 12-14 per 100, speed unchanged (22.1 cm/s). Deterministic g0_91600k: median max step 6.52 deg (was 6.69), pi_jump 2/8 (was 4/8). Working; no further change.
- **V111:** completion .48 -> .36 while it speeds up (v_ss 20.5 -> 21.5, step 103 -> 108 mm) after the 17:47 v_tgt raise; tilt stops 8 -> 13, line stop charge up. The orchestrator held its targets at 19:07 (as designed). Deterministic g1_90800k: 6.33 deg, pi_jump 1/8, 2 pi_tilt. No change; window 3 decides.
- **V113:** steady (completion .45-.48 at 0.045, pi_jump 12-14).
- All three now push hip-pitch / knee swing to within ~0.3 deg of the Pi's 6.88 deg step limit, so the per-tick step limit (with the residual cap) is now the binding constraint on swing speed.

## Final (21:13) and wrap-up

- The controller has 3 windows over 10 h: windows 1-2 plus the FINAL. There was no 20:04 window; my 18:20 / 19:15 notes that mention one were wrong.
- FINAL (68 walks each): V113 w1 101.5 > parent 96.3 > ref 94.8 > V113 final 94.6 > V112 w1 93.0 > V113 w2 92.9 > V112 w2 91.3 > V111 w1 82.3 > V112 final 82.1 > V111 w2 81.7 > V111 final 75.4.
- The 17:10 heading cost lowered final-checkpoint drift (V111 6.5, V113 7.0 vs the parent's 9.2 cm/m). V111 lost reliability for it.
- The 18:27 V112 K_J change stopped the climb in jump stops, but V112 final (82.1) is still below V112 w1 / w2.
- prep bug: the rug stop + restart check errored for every non-0.025 walker. Cause: after one exec of the patched run19, inspect.getsource returned the module head. Fixed in prep_v111._rug_task by caching the original source; rerun with rug_recheck_v111.py into results/launch_check_v111_rug_recheck.json; AGENT_SPEED.md updated. The bundles themselves were unaffected.
- Corrected zip: ~/Desktop/BlueBot_speedsters_v111_20261216_r2.zip (the first zip is kept).
