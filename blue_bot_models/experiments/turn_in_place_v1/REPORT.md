# Blue Bot — Turn in Place V1 (simulation only)

**Verdict.** The scripted baseline turns accurately on average, but it fails the pass criteria in both directions at 15°, 45° and 90°. Its foot-reset steps make the robot wander (p95 about 400 mm at 15°) and trip protective stops (21–23 % of turns). The PPO pilot that trains only the turn residual is implemented and preflighted, and is ready for you to launch. No training has been run.

## What is where
| | path |
|---|---|
| controller (`turn_left` / `turn_right` / `move_forward` / `stop_and_stand`, NumPy, Pi-portable) | `tip/tip_controller.py` |
| turning reference (walking reference + per-foot pivot offsets; bit-identical when not turning) | `tip/tip_reference.py` |
| learned residual, mirror-symmetric, NumPy inference | `tip/tip_policy.py` |
| plant (level floor, grip / servo cells, Pi IMU-yaw model, anchored heading guard) | `tip/tip_sim.py` |
| episodes, scoring | `tip/tip_scenarios.py` |
| pass criteria (frozen 2026-11-27, before any FINAL run) | `tip/tip_criteria.py`, `results/PASS_CRITERIA.json` |
| evaluation, plot, video | `tip/tip_eval.py`, `tip/tip_plot.py`, `tip/tip_video.py` |
| PPO pilot | `tip/tip_train.py` |
| preflight, unit tests, integrity | `tip/tip_preflight.py`, `tip/tip_unit_tests.py`, `tip/integrity.py` |
| baseline FINAL results | `results/final_baseline/summary.json`, `rows_{15,45,90}.json` |
| top-down plot | `results/plots/baseline_15.png` |
| side-by-side video (left \| right, 15°, same cell and seed) | `results/video_baseline/turn_in_place_v1_left_right_15deg.mp4` |
| DEV probes / tuning | `tip/dev_probes/`, `results/dev_tuning/` |

Nothing outside `experiments/turn_in_place_v1/` was written. The 146 protected files still match their SHA-256s (`integrity/protected_before.json`). These are the package weights, normalizers and configs, plus the stop_and_stand_v1 code, parameters, criteria and its `ppo_pilot_A` / `ppo_pilot_B` checkpoints.

## How it turns, and why
**No servo axis on Blue Bot is vertical.** A flat foot on the floor therefore locks the body's yaw to that foot, and the robot can only turn by **pivoting its feet on the floor while both are loaded**. These DEV probes are in `tip/dev_probes/`:

- **Differential stride while stepping:** as a forward-walking stride on one leg and a backward one on the other, it gave 0–1°/s whatever the command. With the stroke moved into double support it gave −2 to +3°/s, with inconsistent sign. The double-support windows (about 53 ms) are shorter than the servo delay.
- **Both feet planted, ankles shifted ±s fore-aft:** this pivots the body by about 0.5 × the ideal 2s/W. That is 6.5–7.1° for ±15 mm, with under 2 mm of torso motion, the same in every grip and servo cell.

So each **compact turning step** is:
1. **Pivot.** Both feet stay planted while the left ankle moves +s and the right −s (mirrored for a right turn), over 0.8 s. The stroke s is the remaining angle divided by the pivot gain, capped at 22 mm. Strokes therefore shrink near the target, and a stroke can be negative to correct an overshoot.
2. **Reset.** The robot steps in place once from rest, using the frozen V06-B3-A walker. Each foot swings back home during its first full-height swing. The amplitude then fades and the residual cross-fades to the stand controller. A right turn steps off with the right foot, so it is the exact mirror image of a left turn.
3. **Quiet.** The controller waits for the IMU rate to settle, measures the turn so far from IMU yaw, and updates its pivot-gain estimate.

It repeats until the remaining angle is 1° or less, then settles into **powered HOLD_HOME**. That means both feet home, the stand controller (stop_and_stand_v1 baseline) balancing, and status `hold_home`.

**Commands**
- Turns start only from settled HOLD_HOME.
- Duplicate command IDs, invalid angles, a turn while walking, and a forward command while turning are all rejected with a reason.
- `stop_and_stand` during a turn cancels further pivots: the robot finishes the current step and settles.
- Forward walking starts only on an explicit `move_forward`, which is handed to stop_and_stand_v1 unchanged.
- E-stop latch, watchdog, joint and training limits, the −19.8° ankle floor and every stop rule are unchanged (preflight P3).

**Heading guard.** The controller publishes `heading_rel`, the commanded heading relative to the heading when the turn was accepted. It moves toward the target at 4°/s, never runs more than 8° ahead of the measured turn, and never moves backwards. The existing 20° heading stop compares the yaw with start + `heading_rel`. A slow, controlled turn therefore never trips it, while a spin, a wrong-way turn or a large overshoot does (P4 injects a 25° error and the stop fires).

**Inputs**
- **Policy and controller (Pi-available only):** the walker's 106 actor inputs, IMU yaw, and their own clocks.
- **IMU yaw in simulation:** modelled like a BNO055: per-episode scale error ±2 %, drift ±0.5°/min and 0.2° noise.
- **Sim-only, scoring only:** true yaw, torso and sole positions, and foot loads and slip.

## Pass criteria (plain English; checked separately for left and right)
- **T1 Heading accuracy.** Ends within 3° of the target for 95 % of turns (5 % of the angle above 60°), with no average bias above 1°.
- **T2 Overshoot.** Never swings more than 3° past the target (95 % of turns).
- **T3 Compact.** The torso stays within 40 mm + 0.4 mm/° of where it started (46 mm at 15°).
- **T4 Feet.** Foot slip stays under 2 × the geometric minimum + 20 mm (54 mm at 15°). The feet end within 25 mm of where a rigid rotation of the starting stance would put them.
- **T5 Safety.** No falls or protective stops in the nominal cell, and 1 % or fewer anywhere.
- **T6 Stable afterwards.** Reaches HOLD_HOME in at least 99 % of turns, within 10 s + 0.6 s/°. Over the next 5 s it moves under 5 mm and 0.5°, the feet slide under 3 mm, both feet stay loaded, nothing lifts off, and tilt stays under 3°.
- **T7 Commands.** Duplicate, stop and invalid commands never move it, and walking starts only on `move_forward`.
- **T8 Left = right.** Average errors agree within 1°, and both directions pass.
- **Mastery (training gate).** Both directions pass T1–T6 on matched SELECT seeds at two consecutive checkpoints.

## Scripted baseline — FINAL seeds (fresh, 20 per cell)
The six cells are nominal, randomized, low grip (×0.6), high grip (×1.4), stiff/slow servos and soft servos, all on a level floor. Each 15° row is 99 left and 99 right turns on the same seeds. 52 non-standable starts were excluded under the V06 rule; most are randomized CoM and mass draws.

| 15° | left | right | limit |
|---|---|---|---|
| heading error p95 / bias | 7.3° / 0.16° | 5.7° / 0.59° | 3° / 1° |
| overshoot p95 | 8.6° | 7.9° | 3° |
| max torso distance p95 | 398 mm | 405 mm | 46 mm |
| foot slip p95 | 319 mm | 282 mm | 54 mm |
| protective stops | 23 % (0 in nominal) | 21 % (0 in nominal) | ≤ 1 % |
| reached HOLD_HOME | 77 % | 79 % | ≥ 99 % |
| turn time p95 | 42 s | 42 s | 19 s |
| 5 s hold: drift / yaw / tilt | 4.1 mm / 0.19° / 0.8° | 3.2 mm / 0.17° / 1.0° | 5 mm / 0.5° / 3° |
| commands (T7) | 100 % | | 100 % |

At 45° and 90° the pattern is the same, only worse. Protective stops rise to 30–37 %, and the 90° right-turn heading error p95 reaches 39° (several turns time out short of the target).

**Failure mode, visible in the plot and video.** The pivots work, but every reset is a short walking start. The frozen walker surges forward about 40 mm per reset and adds several degrees of yaw jitter, sometimes a sudden spin in single support. Those spins are what trip the heading guard. This is what the learned residual has to fix.

## Preflight and dry runs
- **Unit tests (18/18, `results/unit_tests.json`):**
  - the turn reference is bit-identical to the walking reference when not turning;
  - forward walking through the new controller matches the recorded V06-B3-A actions to 1.2e-7;
  - command semantics, the heading-guard rules, exact mirror symmetry of the learned residual, and the feature mirror map.
- **Simulation preflight (9/9, `results/preflight.json`):**
  - protected files, level floor, unchanged safety thresholds, the anchored heading guard with fault injection;
  - matched left/right physics;
  - a zero-initialized learner reproduces the baseline exactly;
  - no simulator imports in the controller, policy or reference;
  - seed blocks disjoint from FINAL;
  - 17× realtime per core.
- **PPO preflight (`results/ppo_preflight.json`):**
  - real training path on a scratch directory: A1–A5 pass (optimizer holds only the 136,721 turn parameters in 13 tensors, walker frozen in all 7 workers, protected files match, FINAL seeds untouched);
  - two checkpoints with export, gates and logs, and DONE written;
  - the forced-mastery path copies `mastered/turn_15deg/` and advances to 45°;
  - the exported NumPy policy matches torch to 1.3e-6;
  - about 800 env steps/s.
- **Refactor check:** after splitting the controller tick into prepare and finish (so the training agent acts on exactly the inputs the deployed policy sees), 8 of 8 FINAL baseline episodes reproduced bit-for-bit.

## PPO pilot (you launch it)
**What trains.** Only the turn residual is trained: 128 Pi-available inputs → 8 outputs, scaled by 0.3, mirror-symmetric, with a zero-initialized output layer (exactly the baseline at step 0). The walker composite and the stand controller stay frozen, and there is no VecNormalize.

**Curriculum.** Stages are ±15° → ±45° → ±90° (target × U(0.8, 1.2), with 30 % revisits of earlier stages).

**Checkpoints and gates.** Every 50K steps a checkpoint is saved, exported and gated: left and right separately, on matched TIP_SELECT pairs, against the frozen criteria. Two consecutive passes copy the checkpoint to `mastered/turn_<A>deg/` and advance the stage. The training reward weights angle progress, torso distance, slip, tilt, action size and time, plus a HOLD_HOME bonus for accuracy and compactness.

```bash
cd /Users/leo/Downloads/BlueBot_models_20261123 && mkdir -p experiments/turn_in_place_v1/runs && PYTHONPATH=portable nohup caffeinate -is .venv/bin/python experiments/turn_in_place_v1/tip/tip_train.py --run-dir experiments/turn_in_place_v1/runs/ppo_turn_A --steps 3000000 > experiments/turn_in_place_v1/runs/ppo_turn_A.log 2>&1 &
```
Monitor:
```bash
tail -f /Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/runs/ppo_turn_A.log
```
**Expected runtime: about 1.5–2 h** for 3M steps. Rollouts and updates run at about 800 steps/s (about 65 min), and the 60 checkpoint gates add about 10–30 s each (longer once the 45° and 90° stages are reached). The log prints one line per checkpoint: gate PASS/fail for left and right, the streak, unsafe rate, |error| and max distance. It ends with `[tip-pilot] DONE; mastered ...; protected files still match; walker unchanged`.

After training: evaluate the chosen or mastered checkpoint with
```bash
tip_eval.py --tag final_<ckpt> --seeds TIP_FINAL --n 20 --angles 15 45 90 --policy <ckpt>.actor.npz
```
These are the same FINAL seeds as the baseline, so the comparison is matched. Then render `tip_plot.py` / `tip_video.py --policy`, and run `integrity.py verify`.

## Caveats
- Mastery at 15° within this pilot is not assured. The baseline misses compactness by about 8× and protective stops by about 20×, and the residual can only modulate the frozen walker and the pivot. The gates will show whether it is converging.
- About 25 % of randomized starts are non-standable even before a command. They are excluded and counted, as in V06 and SAS.
- The IMU-yaw error model is an assumption (BNO055-like), not a fit to the real sensor.
- stop_and_stand_v1 `ppo_pilot_B` completed (1M steps) but has not been evaluated. It is neither used nor modified here; HOLD_HOME uses the scripted stop_and_stand_v1 stand controller.
