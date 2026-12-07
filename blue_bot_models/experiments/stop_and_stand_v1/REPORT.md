# Blue Bot — Stop and Stand V1: baseline evaluation and PPO pilot preparation

Simulation only. The physical robot was not used. Training was **not** started.

## Verdict

The scripted braking-and-standing baseline **did not pass** the frozen criteria: 16 of 23 pass. It is therefore **not** saved as
Stop and Stand V1. A CPU PPO pilot for the stop/stand component is prepared and has passed its preflight. B3-A stays frozen.

| Failing criterion | Baseline (FINAL seeds) | Limit | Root cause | Can PPO fix it? |
|---|---|---|---|---|
| C4 drift over a 60 s hold | p95 30.8 / max 36.7 mm | 20 / 30 mm | slow stance creep in every randomized cell (nominal: 0.9 mm) | **yes**: pilot target |
| C4 foot slide while standing | max 38.6 mm | 5 mm | same creep; the home stance creeps up to ~10 mm even before any walking | **yes**: pilot target |
| C2 goal accuracy, 0.25 m | p95 87.7 mm | 50 mm | open-loop odometry: robot speed / command varies by ±17 % per episode | **no**: needs a distance sensor |
| C2 goal accuracy, 1.0 m | p95 176 mm, mean 75 mm | 100 / 50 mm | same | **no** |
| C7 restart success | 0.84 | 0.97 | 18 of 19 failures: the 0.25 m restart walk ended > 75 mm from its goal (same odometry); 1 gyro stop | **no** (odometry) |

The PPO pilot can only address the creep. The distance failures need better odometry on the Pi (see below).

## Paths

| what | path |
|---|---|
| implementation (Pi-portable NumPy controller) | `experiments/stop_and_stand_v1/sas/sas_controller.py` (`StopAndStandV1`, `VERSION = 'stop_and_stand_v1'`) |
| baseline parameters (DEV-tuned + calibrated) | `experiments/stop_and_stand_v1/results/baseline_params.json` |
| simulation plant / scenarios / criteria / evaluator | `sas/sas_sim.py`, `sas/sas_scenarios.py`, `sas/sas_criteria.py`, `sas/sas_eval.py` |
| frozen pass criteria | `results/PASS_CRITERIA.json` (frozen 2026-11-25 11:44, before any evaluation; SHA-256 f7ced9ea…) |
| final baseline results | `results/final_baseline/summary.json`, `rows.json` (per episode) |
| video | `results/video_baseline/stop_and_stand_v1_stop_hold_restart.mp4` (25 s, real time) |
| PPO pilot | `sas/sas_train.py`, `sas/sas_policy.py`; preflight `results/ppo_preflight.json` |
| preflight / unit tests / integrity | `results/preflight.json`, `results/unit_tests.json`, `integrity/` |
| package verification log | `results/verify_package_sb3_sim.txt` |
| DEV tuning record | `results/dev_tuning/r1.json`, `r2.json`, `r3.json`, `odometry_compare.json` |

## 1. Starting point (verified)

- `tools/verify_package.py --sb3 --sim`: **16/16 PASS** with the exact environment (`.venv` == `env/pip_freeze.txt`; mujoco 4.0.1,
  torch 2.15.0, SB3 2.9.2). The V06-B3-A 300K composite (frozen V05-A + V06-A2 startup + B3-A cruise) reproduces its recorded actions:
  NumPy 1.2e-7, SB3 reload 1.2e-7. All five simulate without falling. "Trajectory identical" is False for all five, which the
  tool documents as expected away from the build Mac.
- The controller wraps the walker unchanged. While walking it reproduces the recorded B3-A actions (unit test: 1.2e-7; closed loop
  in simulation: 9.8e-7 over 500 ticks). Command 0.070 m/s with the trained 0.014 m/s² ramp.
- **Integrity**: SHA-256 hashes of every package file and of 56 protected files were recorded before any work: all weights, all 5
  VecNormalize pickles, configs, portable exports, calibration and MANIFEST. **After the experiment all 56 match. No package file
  changed or went missing.** One file was added, `repo/v06_stable_start/results/V06A_PASSED.json`, written by `relocate.py` as
  the README's `--sb3` procedure requires. All new work is under `experiments/stop_and_stand_v1/`.

## 2. Behaviour implemented

**move_forward(distance_m, command_id=None)**: records the start (gait phase 0, heading target = current IMU yaw, startup window
restarted, 1 s reference ramp, exactly like the trained robot start). It walks at 0.070 m/s and brakes when
`odometry + v_cmd × stop_time_s ≥ distance`.

- Progress is measured along the start heading, and lateral error is recorded (sim-only).
- Distance estimate available on the Pi: `odo_gain × ∫ commanded speed` (odo_gain 1.193, because the walker covers 19 % more ground
  than commanded; stop lead 0.593 s; both calibrated on DEV seeds).
- Leg-kinematic odometry from servo angles alone was tested and rejected. Without foot-contact sensing the gait schedule picks the
  wrong stance leg, so the estimate collapses or goes negative under slip.
- **What the Pi would need**: foot-contact or load sensors, so leg odometry can use the real stance foot, and/or an exteroceptive
  distance sensor, such as an optical floor-flow sensor or a camera/UWB position fix, to see slip. In simulation, distance is
  measured from the true torso position (sim-only, scoring only).

**stop_and_stand(command_id=None)**: cancels the walking goal immediately and stops from the current gait phase.

- The command brakes at 0.5 m/s².
- The stepping reference's amplitude fades to 0 over 0.45 s. Phase-aligned fades were tested and made startup stops worse.
- The walker's residual cross-fades over 0.4 s to the stand controller.
- The stand controller holds the home crouch (both feet flat, equal knees, upright torso) and keeps actively balancing with ankle
  pitch-rate damping (kd 0.02). Sign verified by kick tests: the negative sign falls; 0.05 caused a small self-sustained wobble.
- It reports **'stopping'** during the transition and **'standing'** once settled: a 0.5 s mean of the IMU rate below 0.1 rad/s
  and every servo speed below 0.3 rad/s, held for 0.5 s.

**Persistence**: standing lasts until a *fresh* move_forward arrives. Silence, the cancelled goal's timers, repeated stops and
re-delivered command_ids never move it. A fresh move received while stopping is queued until standing is reached.

**Safety (unchanged and in force)**: tilt 15°, rotation 3 rad/s, heading 20°, fall, 3 BW impact / over-speed, training joint
limits, the −19.8° ankle floor, plus the floor-rule stall lag (6° for 0.6 s, measured like `tests/sim_floor_trial.py`). Also an
emergency-stop latch and a 100 ms control-loop watchdog.

**Inputs**: Pi-available only (IMU, servo feedback, command, gait clock, controller time, IMU yaw). All scoring measurements are
labelled sim-only.

## 3. Pass criteria (frozen before evaluation) and baseline results

Final evaluation: reserved SAS_FINAL seeds (12.6M range, never used before or for tuning), robot start, 7 cells (nominal, m_shell,
m_cad, com_fwd15, com_fwd22, com_back15, stiff_slow), 20 seeds × 8 scenarios. That is 1120 episodes, of which 944 were scored.

- 176 episodes (16 %) were excluded because the robot cannot stand in its home pose *before* walking. This is the V06 reviews'
  `standable_only` rule; com_back15 accounts for 80 of them.
- The walker itself failed in 10 episodes before any stop request (pre-existing; counted separately).

| # | criterion | limit | baseline | |
|---|---|---|---|---|
| C1 | travel after stop, cruising: mean / p95 | ≤ 50 / 80 mm | 43.9 / 53.9 mm | ok |
| C1 | travel after stop, startup: p95 | ≤ 50 mm | 48.8 mm | ok |
| C2 | goal 0.25 m: p95 \|err\| / mean | ≤ 50 / 50 mm | 87.7 / 43.4 mm | **FAIL** / ok |
| C2 | goal 1.0 m: p95 \|err\| / mean | ≤ 100 / 50 mm | 176 / 74.5 mm | **FAIL / FAIL** |
| C3 | 'standing' reported | ≥ 99 % | 100 % | ok |
| C3 | settle time p95 / max | ≤ 2.5 / 4.0 s | 1.88 / 2.28 s | ok |
| C4 | drift, 5 s hold: p95 / max | ≤ 10 / 20 mm | 5.3 / 7.4 mm | ok |
| C4 | drift, 60 s hold: p95 / max | ≤ 20 / 30 mm | 30.8 / 36.7 mm | **FAIL** |
| C4 | foot slide while standing: max | ≤ 5 mm | 38.6 mm | **FAIL** |
| C4 | lift-offs after 'standing' | 0 | 0 | ok |
| C5 | both feet loaded | ≥ 99 % | 100 % | ok |
| C5 | torso tilt change / knee asymmetry | ≤ 3° / 2° | 2.84° / 1.97° | ok |
| C6 | falls / protective stops after a stop request | 0 nominal, ≤ 1 % | 0 nominal, 0.11 % (1 / 934) | ok |
| C7 | explicit restart success | ≥ 97 % | 83.8 % | **FAIL** |
| C8 | silence / timers / repeat / duplicate leave it standing | 100 % | 100 % | ok |

Coverage: short and long walks, and stops during startup, left swing, right swing and steady walking. Stiff/slow servos and the
mass and CoM variants are included. Holds of 5 s and 60 s with no follow-up command, repeated stops, a re-delivered cancelled
command, and an explicit restart. Lateral error at 1 m (reported, not gated): mean 81 mm, p95 240 mm.

## 4. PPO pilot (prepared, not run)

- **Trains**: only the stop/stand residual. Inputs: 125 Pi-available values (V05-A-normalized walker observation with the frozen
  statistics, stop features, walker action, scripted stand action). Output: 8 values, scaled by 0.3, zero-initialized, so step 0
  equals the baseline. It acts only through the stand blend.
- **Walker**: runs as the verified NumPy export inside each worker. It is not a torch module and its arrays are read-only.
- **Reward**: targeted at the observed failure: foot slip speed and torso drift while standing, holds of 8–40 s, plus stopping,
  posture and safety terms. Uses SAS_TRAIN seeds (12.9M range).
- **Preflight** (`results/ppo_preflight.json`), all passed:
  - **A1**: the optimizer holds exactly the 13 tensors / 135,313 parameters of the `stop_and_stand_v1` learner. One update changed
    only those tensors.
  - **A2**: the walker's weights and normalization are hash-identical in all 7 workers before and after. The learner uses no
    VecNormalize, so no running statistics exist anywhere.
  - **A3**: all protected files still match. The same assertions abort the run if they fail at start, at every checkpoint or at the
    end.
  - **A4**: the run directory must be new and outside the package's protected folders. Checkpoints are written every 50K steps to
    `<run-dir>/checkpoints/sas_pilot_<N>k.{zip,actor.npz,json}`.
- **Throughput**: 1,330 steps/s with 7 workers, measured from one short 7K-step rollout plus an update.

**Launch (one command):**
```bash
cd /Users/leo/Downloads/BlueBot_models_20261123 && mkdir -p experiments/stop_and_stand_v1/runs && nohup caffeinate -is .venv/bin/python experiments/stop_and_stand_v1/sas/sas_train.py --run-dir experiments/stop_and_stand_v1/runs/ppo_pilot_B --steps 1000000 > experiments/stop_and_stand_v1/runs/ppo_pilot_B.log 2>&1 &
```
**Monitor:**
```bash
tail -f /Users/leo/Downloads/BlueBot_models_20261123/experiments/stop_and_stand_v1/runs/ppo_pilot_B.log
```
**Expected runtime** for 1M steps: about 15–20 min. Measured in real runs: 1,122 steps/s over the first 50K steps of the
aborted `ppo_pilot_A` run, and 1,270–1,310 steps/s in a checkpoint smoke test.

`runs/ppo_pilot_A/` is an aborted first launch, kept as-is. It stopped at 50K steps when writing the checkpoint summary failed
(a NumPy float32 was not JSON-serializable; fixed and smoke-tested). Its `sas_pilot_50k.zip` / `.actor.npz` are valid.

**After training: candidate vs baseline on matched SELECT seeds, then the reserved FINAL seeds.** Use a new tag per run, and the
same offset for both the baseline and the candidate:
```bash
.venv/bin/python experiments/stop_and_stand_v1/sas/sas_eval.py run --set SAS_SELECT --n 10 --params experiments/stop_and_stand_v1/results/baseline_params.json --tag select_baseline
.venv/bin/python experiments/stop_and_stand_v1/sas/sas_eval.py run --set SAS_SELECT --n 10 --params experiments/stop_and_stand_v1/results/baseline_params.json --stand-policy experiments/stop_and_stand_v1/runs/ppo_pilot_B/checkpoints/sas_pilot_<N>k.zip --tag select_pilot_<N>k
```
The FINAL seeds were used once, for this baseline result. For an untouched final evaluation of a chosen candidate, run
`sas_eval.py final ... --offset 500` (fresh seeds within the reserved block). Then render its video with
`sas/sas_video.py --stand-policy`.

Even a perfect pilot would still fail C2 and C7 without better odometry. Those need the sensor change above, not training.
