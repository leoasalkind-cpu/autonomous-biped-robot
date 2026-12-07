# turn_90_v2: P90 settle probe, C90 diagnostics, and one C91 training run (simulation only)

**Starting points.** p90_0k and c90_0k from turn_90_v1, read-only.

**Status.** The C91 training run is prepared and preflighted but has **not been started**.

**Seeds and integrity.**
- Every run used fresh T91_DEV seeds, booked in `results/dev_seed_ledger.json`.
- T90_FINAL (502.0M) is reserved: no turn_90_v2 code reads it (preflight Q1).
- The following are hash-verified before and after every step: the 362 protected files, all of turn_compare_v1, all 302 turn_90_v1 files (including p90_0k and c90_0k), the frozen turn_90_v2 code, and the hardware profile.
- Every safety limit is unchanged.

## Hardware assumptions
Every run uses `hardware_profiles/baseline_existing.json`. It records the assumptions the plant code actually uses:
- **BNO055 fused heading:** scale error up to ±2 %, drift up to 0.5°/min, 0.2° noise.
- **Gyro:** noise 0.1 rad/s, bias 0.02, gait vibration up to 0.3 rad/s rms at 14–20 Hz, 4 Hz low-pass.
- **Servo positions:** 0.24° per count, 0.01 rad noise.
- **Sensor noise:** applied only in the randomized cells; the nominal cell is noise-free.

The new IMU and controller boards are **not modelled**. `hardware_profiles/new_hardware_UNIDENTIFIED.json` is a placeholder listing what to identify and measure. No code loads it, and every run asserts the baseline profile.

**What the Pi can observe** (from the deploy package):

| Signal | Source on the Pi |
|---|---|
| IMU gravity vector | BNO055 |
| IMU gyro | BNO055 |
| Heading | BNO055 fused heading (the default), or optionally integrated gyro |
| Servo positions | HTD-35H read command 28 |
| Servo temperature and voltage | Slow round robin |
| Joint speed | Not read from the servos; finite difference of positions, so one count per tick is 0.21 rad/s |

**Not observable on the Pi:** foot contact or load (no sensor, and no load register is read), foot speed or slide, torso position, and true heading.

## P90: evaluation only, no training
Runs: `t91/p90_probe.py`, results in `results/p90_signals.json` and `results/p90_probe.json`.

**Existing settle rule.** It already uses only Pi signals: the 0.5 s mean gyro below 0.10 rad/s and the differenced joint speed below 0.30 rad/s, held for `settle_hold_s` (1.0 s).

**Calibration seeds** (offset 0; 14,206 settle and hold samples):
- Both feet were loaded in **100 %** of samples, so **foot loading is not what goes wrong**.
- The existing gyro test barely separates truly still from sliding (AUC 0.53). Tilt change scores 0.54.
- A load proxy from servo tracking asymmetry correlates only −0.13 with the true load share, so it is not usable.
- Joint stillness from servo positions separates well: AUC 0.85 / 0.93 / 0.96 for 0.5 / 1.0 / 1.5 s windows.
- **Chosen Pi rule:** the existing test, plus every joint's mean servo position changing by at most 0.15° between the halves of a 1.5 s window. With this rule, 100 % of flagged ticks were truly still and 81 % of truly still ticks were flagged.
- A 0.5 s window only ever passes in the noise-free nominal cell. The joint-position noise of 0.57° per reading swamps it.

**Probe** (fresh offset 100; 198 standable ±90° turns per variant, 42 excluded; episodes run 10 s past HOLD_HOME; the scored hold is recomputed from the trace and matches the official scorer on 18 of 18 episodes):

| ±90° | current | longer settle (2.0 s) | Pi settle rule |
|---|---|---|---|
| Success, left / right | 77 / 70 | 86 / 82 | 87 / 82 |
| Protective stops, left / right | 11 / 17 | 11 / 17 | 11 / 17 |
| Hold failures (slide) | 23 | 2 | 1 |
| Slide path from final active step, p50 / p95 (mm) | 3.9 / 8.5 | 4.2 / 8.7 | 4.3 / 9.4 |
| Slide before HOLD_HOME / during scored hold, p50 (mm) | 3.1 / 0.96 | 3.8 / 0.66 | 3.7 / 0.60 |
| Settle duration, p50 / p95 (s) | 1.48 / 1.57 | 2.48 / 2.57 | 2.40 / 4.25 |
| Command to scan (= HOLD_HOME), p50 (s) | 29.6 | 30.6 | 30.5 |
| Command to end of first qualifying 5 s hold, p50 (s) | 33.5 | 35.3 | 35.4 |
| Command to end of first physically still 5 s window, p50 (s) | **33.55** | **33.55** | **33.55** |

- **The changes do not improve the landing. They start the scoring clock later.**
  - Slide from the final step is unchanged.
  - The robot first becomes physically still at the same time in all three variants.
  - The extra successes (21 / 22 turns that were hold-fails) come from moving the scored 5 s window past the slide.
  - Command-to-scan grows by about 1.0 s.
- **The Pi rule's advantage** is that it adapts: median 2.4 s, longer when the joints are still moving (p95 4.3 s). It left the fewest hold failures.
- **45° and 15°:** the same pattern, with successes 48 → 54–55 and 50 → 56–57 of 64.
- **Remaining P90 failures** are protective stops (tilt 20, heading 8), which happen before the settle.

## C90: diagnosis
Runs: `t91/c90_diag.py`, results in `results/c90_sensing.json` and `results/c90_brake_screen.json`.

**What braking uses** (unchanged turn_90_v1 ArcTurn90):
- **Heading:** the controller's yaw input, which is the BNO055 fused-heading model.
- **Rotation rate:** the controller's own 0.5 s difference of that heading. With `brake_tau_s` 0, the rate is not used.
- **Odometry gate:** from the controller's own commands, at least 0.5 × the arc length.
- **Trigger:** braking starts when sensed progress reaches the target minus 2°. On ±90°, braking was triggered by heading in 166 of 198 turns.

**Sensing** (offset 200; 198 standable ±90° turns; the same pairs rerun with the true yaw given to the controller, simulation only):

| ±90° | IMU heading (as deployed) | true heading (simulation only) |
|---|---|---|
| Success, left / right | 54 / 55 | 53 / 49 |
| Stops, left / right | 13 / 14 | 14 / 16 |
| Misses, left (under / over) | 18 / 9 | 17 / 9 |
| Misses, right (under / over) | 13 / 9 | 11 / 14 |
| Final error, p05 / p50 / p95 (°) | −5.9 / −0.4 / +5.8 | −4.3 / −0.4 / +5.0 |

**At braking start** (medians):
- True heading 88.9 / 89.5° (left / right), sensed 88.3 / 88.6°. Sensed minus true is −0.7°, with |·| p95 2.4°.
- True rate 15–19°/s. The controller's sensed rate is 17–18°/s.
- A single gyro sample reads 37–45°/s, because of the within-step yaw wobble and vibration.

**At HOLD_HOME:** sensed minus true is +0.1 to +0.2°, with |·| p95 1.7–1.9°.

**Where the final error comes from** (±90°, IMU):
- Error at braking: −1.1 ± 2.2°.
- Added after braking starts (stop, the 1 s step in place, settle): **+0.7 ± 3.1°** (5–95 %: −3.4 to +6.7° left, −4.9 to +4.7° right).
- Sensing error at hold: standard deviation (SD) 1.0°, against a final-error SD of 3.4°. That is about 9 % of the variance.
- True heading gives no gain: 102 vs 109 successes.
- **Conclusion:** the error is mainly execution during and after braking, while the learned residual is active. It is not sensing.

**Rate-aware braking, policy frozen** (offset 300; 100 standable ±90° turns per variant):

| Variant | ±90° success | Effect vs current |
|---|---|---|
| Current braking | 52 | — |
| Heading-rate or gyro-rate braking, 5 variants (τ 0.15–0.3 s, margins 0.5–2°) | 40–45 | lose 11–15 turns, gain 3–5 |

- Every rate variant adds underturns: the arc stops rotating almost as soon as braking starts, so predicting more rotation brakes too early.
- The gyro rate had to be averaged over 0.5 s. A single sample reads about 3× the true rate.
- **No braking change was adopted, and C91 uses the unchanged C90 controller** (`results/c91_controller.json`). My screen rule ranked the variants without requiring them to beat the current braking, so I rejected its pick instead of confirming a regression.

## C91 reward check, before PPO
Run: `t91/reward_check.py`, results in `results/reward_check.json`.

- **Exactness:** the new environment with the old weights reproduces turn_90_v1's reward exactly (6 episodes, maximum difference 2e-15).
- **Audit set:** 848 episodes on fresh T91_AUDIT seeds (90 / 45 / 15°, left and right), with c90_0k acting deterministically and stochastically.
  - Outcomes: 420 successes, 92 hold failures, 239 heading misses, 83 early stops (before braking), 14 late stops.
  - No timeouts occurred, so a counterfactual timeout was scored for each episode that reached hold.
- **Rescoring:** every audit episode was rescored with both the total return and γ = 0.99.

| | Old weights | Revised weights |
|---|---|---|
| Median return: success / hold fail / miss / timeout / late stop / early stop | −172 / −224 / −249 / −307 / −206 / **−138** | **93** / −10 / −13 / −169 / −208 / −203 |
| Matched starts where the better outcome scores lower | 121 of 1,619 | 0 |
| Ticks where stopping now beats carrying on (total / discounted) | 198,537 / 63,864 | 0 / 0 |
| Hold episodes where postponing HOLD_HOME pays (discounted) | 337 of 751 | 0 |
| Braking-point signal: discounted success gap ÷ shaping spread | 0.04 | 7.8 |

- **Old weights:** an early stop scored above a success. The 532-tick shaping, about −0.6 per tick (dominated by arc-path and tilt terms), drowned the terminal reward. With γ = 0.99 the +10 success bonus is worth 2 at the braking point.
- **Discounting trap:** negative slide and drift terminals (up to −40 each) made every miss or hold-fail worth postponing.
- **Weights chosen** by a rule fixed beforehand, from 64 passing sets out of 144:
  - Shaping ×0.1, with path weight 0.5 → 0.25.
  - Success 10 → 100.
  - Protective stop −100 → −200.
  - Timeout −20 → −150.
  - Slide and drift terminals removed.
  - The graded heading and end-point hold bonus (20) kept.
- **Example** (grip_high, seed 703003000, −90°): a heading miss scores −35 and an early stop −226 under the revised weights, against −662 and −516 under the old. More matched examples are in `matched_examples`.

## C91 run (prepared, not started)
**Setup:**
- Warm start: a trainable copy of c90_0k, identical policy state, 136,595 learner parameters. The walker is frozen and hash-checked.
- Controller: unchanged. Step 0 = c90_0k, verified identical to turn_90_v1 on 96 of 96 episodes.
- Reward: revised.
- Angle mix: 60 / 25 / 15 % at 90 / 45 / 15° from the first rollout, left = right.
- PPO: the parent's settings, with γ = 0.99.

**Gates:**
- Run every 200k steps on T91_SELECT offset 0: 72 starts at ±90° plus 36 each at 45° and 15°.
- A new best must beat the previous best by at least one standard error, which is 0.063 at step 0.

**Stopping:**
- The 4M-step budget.
- Success: at least 95 % with no stops at 3 gates in a row.
- Collapse: stops 15 points above step 0 at 3 gates in a row.
- Plateau: after 50 % of the budget, 8 gates without an improvement.

**Selection** (T91_SELECT offset 100): step 0 plus the top 5 gates, each re-evaluated on 240 ±90° starts and 96 each at 45° and 15°. Eligibility limits apply to stops, clearance, 15° / 45° regressions and the gap between directions.

**Independent confirmation** (T91_CONFIRM, 360 ±90° starts plus 120 each at 45° and 15°, paired against step 0):
- **Improvement is declared only if** a one-sided exact McNemar test gives p < 0.05, stops are non-inferior, there are no 45° or 15° regressions, and both directions hold.
- Otherwise the result is recorded as "no improvement declared".

## Preflight (`results/t91_preflight.json`: TURN_90_V2 PREFLIGHT OK)
- **Seeds:** blocks are disjoint, and nothing reads T90_FINAL.
- **Integrity:** all match, the baseline hardware profile is active, and no code loads the new-hardware placeholder.
- **Step zero:** matches turn_90_v1 on 96 of 96 episodes.
- **Reward:** the old weights are reproduced exactly, fail the checks, and the revised weights pass.
- **Trainer preflight:**
  - Warm start is identical, and checkpoints reload to 1.3e-7.
  - The policy moves, and the success-stop path works.
- **Launcher dry run:** passed in 55 s.
- **Benchmark:** about 960 steps/s and about 21 s per gate.
- **Training:** none started.

**Estimated runtime:** at most about 1.5 h (training about 70 min, gates about 7 min, selection about 6 min, confirmation about 3 min). A plateau stop cannot fire before 2M steps, which is about 40 min.

## Launch
```bash
cd /Users/leosalkind/BlueBot-turning-20261127/BlueBot_models_20261123 && nohup caffeinate -dims /bin/zsh experiments/turn_90_v2/run_c91.sh > experiments/turn_90_v2/runs/c91.log 2>&1 &
```
Monitor with `tail -F experiments/turn_90_v2/runs/c91.log experiments/turn_90_v2/runs/logs/C91.train.log`.

## Caveats
- Everything here is simulation, on the existing hardware assumptions. The new boards could change the sensing share, which is small here, and the settle rule's thresholds, which depend on servo-position noise.
- The P90 settle results are a trade: the extra successes cost about 1 s and do not reduce slide. The landing itself still needs work.
- The C91 reward was chosen on frozen-policy episodes. A trained policy can reach states the audit did not cover; the gates, selection and confirmation are there to catch that.
