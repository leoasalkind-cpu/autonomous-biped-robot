# V10 physical screen: V10-A 2500k vs V10-B 6000k (PARTIAL: 6.5M of 7.5M steps)

Prepared on the Mac. **You install the package and operate the robot; nothing here was run on the Pi.**

> **V10-B is PARTIAL.** It has 6.5M saved steps of its 7.5M budget, and its chosen checkpoint is 6.0M. V10-A completed 7.5M, and its chosen checkpoint is 2.5M. An A-vs-partial-B trial can identify a useful V11 parent. It cannot show which V10 recipe (original vs expanded friction) is better at equal training time.

## 1. Checkpoints (V10 existing rule: ELIGIBLE with the highest mean dev-seed score10)

| | Walker name | Checkpoint | Steps | Training budget | Evaluation | dev score10 (V9-D same episodes) |
|---|---|---|---|---|---|---|
| V10-A 2500k | `v10_a_2500k` | `experiments/walk_v10/runs/v10_A/checkpoints/checkpoint_2500k` | 2,500,000 | 7.5M of 7.5M (complete) | monitor-evaluated during training; ELIGIBLE; 40 episodes | 0.720 (0.713) |
| V10-B 6000k (PARTIAL: 6.5M of 7.5M steps) | `v10_b_6000k` | `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k` | 6,000,000 | 6.5M of 7.5M (PARTIAL) | monitor-evaluated during training; ELIGIBLE; 40 episodes | 0.720 (0.713) |

The Pi launcher logs the zip sha256 as `policy.model_sha256`:

- `v10_a_2500k`: `9a988e26d6a9050dcbc1ff3e40ecf307326414cbb250a41ed868b4448e799e7e`
- `v10_b_6000k`: `9ae2e99916acbc539f3d039eee5402105d090be96332bbe685db2774dfcd11d9`

## 2. Offline verification (Mac, simulation)

- **`v10_a_2500k`**:
  - **Stack:** identical to V9-D's outside the reward (differing config keys: none); K8 0.5, K_s 1.0.
  - **NumPy port, open loop:** max action diff 1.5e-07.
  - **NumPy port, closed loop (20 s, 1,000 ticks per episode):** joint targets stay identical to 1e-4 rad for [1000, 255, 270, 1000] ticks. SB3 against itself with 1e-7 action noise stays identical for [1000, 308, 235, 1000] ticks, so a later separation is contact chaos, not a port error.
  - **Tracking:** max |target − measured| 12.0°.
  - **Injected stops:** yaw +25 deg at 3 s → heading at 3.02 s; pitch +17 deg at 3 s → tilt at 3.02 s.
- **`v10_b_6000k`**:
  - **Stack:** identical to V9-D's outside the reward (differing config keys: none); K8 0.5, K_s 1.0.
  - **NumPy port, open loop:** max action diff 1.7e-07.
  - **NumPy port, closed loop (20 s, 1,000 ticks per episode):** joint targets stay identical to 1e-4 rad for [1000, 105, 141, 1000] ticks. SB3 against itself with 1e-7 action noise stays identical for [1000, 158, 234, 1000] ticks, so a later separation is contact chaos, not a port error.
  - **Tracking:** max |target − measured| 12.8°.
  - **Injected stops:** yaw +25 deg at 3 s → heading at 3.02 s; pitch +17 deg at 3 s → tilt at 3.02 s.
- **`v9_b_6500k`**:
  - **Stack:** identical to V9-D's outside the reward (differing config keys: none); K8 0.5, K_s 1.0.
  - **NumPy port, open loop:** max action diff 1.7e-07.
  - **NumPy port, closed loop (20 s, 1,000 ticks per episode):** joint targets stay identical to 1e-4 rad for [970, 283, 219, 1000] ticks. SB3 against itself with 1e-7 action noise stays identical for [1000, 283, 219, 1000] ticks, so a later separation is contact chaos, not a port error.
  - **Tracking:** max |target − measured| 12.1°.
  - **Injected stops:** yaw +25 deg at 3 s → heading at 3.02 s; pitch +17 deg at 3 s → tilt at 3.02 s.

## 3. Held-out simulation screen (new seeds; 20 s Pi profile; both mass placements; low + normal grip)

| Simulation, 20 s, low + normal grip | `v10_a_2500k` | `v10_b_6000k` | `v9_b_6500k` |
|---|---|---|---|
| Walking stops (share) | 0.07 | 0.09 | 0.05 |
| Travel along start line, mm | 1070 | 1184 | 927 |
| Peak cross-track, mm | 131 | 116 | 121 |
| Final cross-track, mm | 117 | 101 | 103 |
| Max heading error, deg | 8.1 | 9.5 | 6.6 |
| Loaded-foot slip, mm/s | 16.3 | 17.8 | 16.2 |
| Swing-toe drag share | 0.095 | 0.098 | 0.089 |
| Swing clearance L / R median, mm | 7.7 / 7.6 | 7.9 / 7.8 | 9.2 / 8.9 |
| Touchdown width L / R median, mm | 79 / 79 | 75 / 75 | 81 / 80 |
| Landing ahead of own hip L / R, mm | 30 / 32 | 30 / 31 | 27 / 28 |
| Weaker-foot step-through | 0.87 | 0.91 | 0.85 |
| Max forward / backward pitch, deg | 8.5 / 0.9 | 7.4 / 2.1 | 7.6 / 1.0 |
| Return to crouch success | 0.91 | 0.80 | 0.93 |
| Stop reasons | tilt: 6 | gyro: 1, heading: 2, tilt: 4 | tilt: 4 |

These are simulation grips; the real parquet and mat friction have not been measured.

## 4. Install (once)

**Mac** (copy the archive to the Pi):
```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
scp experiments/walk_v10/physical/export_20261201_160402/BlueBot_V10_Pi_inputs_20261201_160402.tar.gz leo@leos-pi.local:~/
```
**Pi** (extract into a new folder; check identity and replay; nothing moves):
```bash
mkdir -p ~/bluebot_v10_inputs
tar xzf ~/BlueBot_V10_Pi_inputs_20261201_160402.tar.gz -C ~/bluebot_v10_inputs
python3 ~/bluebot_v10_inputs/pi_check/verify_on_pi.py
```
**Pi** (the step I could not verify from the Mac): register the two walkers with the floor launcher the same way the V9 walkers were installed from `BlueBot_V9_Pi_inputs_20261201_122703.tar.gz`. The archive mirrors that layout: `v10/`, `runs/config_used.json`, `runs/v10_X/checkpoints/…`.

  - Walker names: `v10_a_2500k` → `experiments/walk_v10/runs/v10_A/checkpoints/checkpoint_2500k.zip`, and `v10_b_6000k` → `experiments/walk_v10/runs/v10_B/checkpoints/checkpoint_6000k.zip`.
  - **Blocker:** the launcher (`walk_from_home.py`), its walker registry and `robot_joint_reset` exist only on the Pi. If the launcher cannot resolve these names with its pose, IMU, servo, bus-timing, watchdog and floor checks intact, stop there and send me the launcher source. Do not substitute another walker.

**Pi** (identity check, only if the launcher's `--fake` option uses its simulated bus, as its recorded arguments `fake`, `fake_limp`, `fake_blocked` and `fake_txn_ms` suggest; I could not read its code). Run it from the folder you used for the V9 floor trials. The printed `policy.model_sha256` must match the expected value for each walker. If `--fake` would touch the servos, skip this step and check the sha256 in the first real trial's log instead.
```bash
python3 walk_from_home.py --walker v10_a_2500k --fake --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface fake_check
python3 walk_from_home.py --walker v10_b_6000k --fake --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface fake_check
```

## 5. Floor trials (in this order; run `walk_from_home.py` from the same folder as the V9 floor trials)

Each trial: a separate `robot_joint_reset`, then the floor trial from the verified current crouch. The floor command has one "press Enter to start walking" prompt and the existing automatic pose, IMU, servo, bus-timing, watchdog and floor checks. Up to 20 s of walking at 0.025 m/s with the 0.010 m/s² ramp, both covers, 1.806 kg, then the return to crouch and the existing supervised hold. There is no extra suspended rehearsal. Film each trial in slow motion.

### Trial 1: V10-A 2500k on parquet

**Pi:**
```bash
./run robot_joint_reset
python3 walk_from_home.py --walker v10_a_2500k --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface parquet
```
Record in `trial_log.csv`, row 1: the video file name, trial ID, walking ticks, duration and stop reason the launcher prints, and the logged `model_sha256` (expected `9a988e26d6a9…`). A blocked start with zero walking ticks is a **blocked attempt**; log it and run the reset again before retrying.

### Trial 2: V10-A 2500k on regular mat

**Pi:**
```bash
./run robot_joint_reset
python3 walk_from_home.py --walker v10_a_2500k --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface regular_mat
```
Record in `trial_log.csv`, row 2: the video file name, trial ID, walking ticks, duration and stop reason the launcher prints, and the logged `model_sha256` (expected `9a988e26d6a9…`). A blocked start with zero walking ticks is a **blocked attempt**; log it and run the reset again before retrying.

### Trial 3: V10-B 6000k (PARTIAL: 6.5M of 7.5M steps) on parquet

**Pi:**
```bash
./run robot_joint_reset
python3 walk_from_home.py --walker v10_b_6000k --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface parquet
```
Record in `trial_log.csv`, row 3: the video file name, trial ID, walking ticks, duration and stop reason the launcher prints, and the logged `model_sha256` (expected `9ae2e99916ac…`). A blocked start with zero walking ticks is a **blocked attempt**; log it and run the reset again before retrying.

### Trial 4: V10-B 6000k (PARTIAL: 6.5M of 7.5M steps) on regular mat

**Pi:**
```bash
./run robot_joint_reset
python3 walk_from_home.py --walker v10_b_6000k --enable-motion --floor-speed 0.025 --floor-seconds 20 --cover both --mass-kg 1.806 --surface regular_mat
```
Record in `trial_log.csv`, row 4: the video file name, trial ID, walking ticks, duration and stop reason the launcher prints, and the logged `model_sha256` (expected `9ae2e99916ac…`). A blocked start with zero walking ticks is a **blocked attempt**; log it and run the reset again before retrying.

## 6. After the trials

**Mac:** copy the Pi `trial_records/` and `logs/` the same way as the V8/V9 bus archives, then record every V10 attempt automatically (walker, logged sha256 vs expected, surface, trial ID, walking ticks, duration, stop reason, blocked flag):
```bash
cd ~/BlueBot-turning-20261127/BlueBot_models_20261123
.venv/bin/python experiments/walk_v10/physical/v10_trial_record.py --export experiments/walk_v10/physical/export_20261201_160402 --records ~/Desktop/<the copied archive or folder>
```
Fill in `insights_v10_a_2500k.txt` and `insights_v10_b_6000k.txt` (one per checkpoint). Pair each trial folder with its slow-motion video, and write `unknown` for anything the log or video cannot measure. Then send them with the trial records; you choose the V11 parent.

