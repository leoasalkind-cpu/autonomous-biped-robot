# Dual servo controller study, phase 1: what we measure and what the simulator does

Written 2026-12-11. SIMULATION ONLY. No Pi, hardware or training was touched.

## Measured on the robot (11 real Pi floor logs, `phase1_log_stats.json`, `phase1_gaps.json`)

| Quantity | Your estimate | Measured (median of logs) | Range or tail |
|---|---|---|---|
| Position feedback per servo | 16-17 Hz | **16.4 Hz** | 11.6-17.6 Hz (the 11.6-13.2 Hz logs are older launcher versions) |
| Gap between two reads of the same servo | ~60 ms | **60.3 ms** | 5th percentile 49, 95th 75, 99th 86, max 109 ms (9,643 gaps) |
| Servo tracking delay, command to motion (Pi `servo_delay_estimate`) | 70-95 ms | **85 ms** | 10th-90th percentile 70-90 ms, min 65, max 95 |
| Bus time spent reading positions | 92 % | **91.8 %**, flagged saturated | 88.9-92.3 %; status reads 6.7 %, writes 1.4 % |
| Policy rate | 50 Hz | **50.0 Hz** | |
| One position read (USB request + reply) | n/a | 5.2 ms median | 90th percentile 10.7 ms, max 15-24 ms (about 30 % of reads are slow) |
| Feedback age when the policy reads it | n/a | 33.7 ms median | 95th percentile 59.8 ms |
| Command wait for the bus (submit to on the wire) | n/a | 0.35-2.5 ms median | 99th percentile 4-5 ms |
| Pi stale-servo safety stop | n/a | limit 120 ms | 1 stop (122 ms, left ankle) in 74 s of logged walking |

## How the simulator models it today (`repo/blue_bot_rl/v2/env_robust.py`, `BlueBotRobustEnv`)

All V13, line (v31-v41.x) and V19 walkers train and evaluate on this layer. The V13 harness (`eval22`) and the V19 harness (`seq4`) both use `BlueBotRobustEnv.servo_torque` and `read_sensors`.

| Item | Current simulator | Assessment |
|---|---|---|
| Servo response delay | Servo dead time of 30-70 ms per episode, then the MuJoCo position servo (kp × 0.55-1.15, kd, strength ± 10 %, backlash, friction), giving about 65-110 ms effective. Calibrated on the 11-20 floor log. | Physical motor response. Kept unchanged in every configuration. |
| Commands | Written once per 20 ms tick; servo j receives its target after compute (1-4 ms) + (j+1) × 0.87 ms, then the dead time. | No wait behind a read in progress (the Pi waits 0.35-5 ms). |
| Position feedback | Reads spaced evenly inside each tick, 2.4-3.1 per tick (15-19 Hz per servo), round robin, one slot lost every 5th tick. | No jitter, no slow reads, no stalls. Reads are evenly spaced, while the real ones are 5-24 ms each. |
| Sequential readings | Round robin over all 8 servos | Correct for one controller |
| Observation extrapolation | Newest read + speed × age (age capped at 80 ms); speed from the last two reads; 0.24° quantisation | Same estimator as the Pi |
| Torque and velocity limits | MuJoCo actuator limits and the servo model | Unchanged |
| Policy timing | 50 Hz, 1 ms physics (20 substeps) | Unchanged |
| Sensor noise | IMU bias / noise / vibration; one-tick stale IMU 5 % of the time; joint offset ± 0.02 rad | Unchanged (the IMU is on SPI, not the servo bus) |
| Battery voltage / power | Not modelled as a separate variable; servo strength randomised ± 10 % | Same battery for one or two controllers, unchanged |
| Stale-servo safety stop (120 ms) | **Not modelled** | Added for this study |

## Simulator change for the study (`bus_model.py`, `dual_env.py`, in memory only)

One continuous bus timeline per controller:
- **Reads:** round robin over that controller's servos. Read times are drawn from a mixture fitted to the measured reads: 70 % at about 5.2 ms, 27 % at about 10.6 ms, 3 % at 12-24 ms.
- **Status reads:** a 7.2 ms status read every ~14 position reads (matching the measured 6.7 % of bus time).
- **Writes:** one per tick. A write waits for the read in progress, but for no more than one normal read (matching the measured waits).
- **When a reading is taken:** the servo samples its position 1.5 ms into the read, and the reply (the timestamp) arrives at the end of the read.
- **Two controllers:** each gets a random phase and ± 3 % rate variation, so the two legs are not synchronised.
- **Stale-servo rule:** the Pi's 120 ms stale-servo stop is added.

The new configuration A reproduces the logs:

| | Simulated | Measured |
|---|---|---|
| Feedback per servo | 16.4 Hz | 16.4 Hz |
| Read gap, 5th / 50th / 95th / 99th percentile / max | 47 / 60 / 78 / 87 / 113 ms | 49 / 60 / 75 / 86 / 109 ms |
| Feedback age, median / 95th percentile | 30 / 63 ms | 34 / 60 ms |
| Write wait, median / 99th percentile | 1.3 / 5.1 ms | 0.35-2.5 / 4-5 ms |

Configurations, all with the same servo dead time, motor model, estimator, IMU and 50 Hz policy:
- **A:** 1 controller, 8 servos, measured behaviour.
- **B:** 2 controllers × 4 servos at 24-26 Hz. Assumes USB / Python GIL contention slows each read by about 1.35×.
- **C:** 2 controllers × 4 servos at 30-33 Hz. Each read is as fast as today.
- **D:** 2 controllers × 4 servos at 38-40 Hz. Assumes fewer slow reads than today (read scale 0.87×). The timing ceiling with today's read times and zero contention is about 44 Hz per servo, so D is only reachable if the slow reads largely disappear.

What the extra controller does and does not change:
- **What changes is communication only:** feedback rate and age, write timing, and four frames per write instead of eight.
- **The motor itself does not move any faster.**

Mass and placement of the second board are unknown. The sensitivity runs assume:
- +25 g at the existing electronics location
- +50 g, 3 cm back and 3 cm to the side

## Models evaluated (paths verified)

| Model | Harness | Checkpoint (under `experiments/`) |
|---|---|---|
| v13_cl_str_4000k | V13 | `walk_v13_2/parent/checkpoint_4000k.zip` |
| v13.2_strait_improved 7000k | V13 | `walk_v13_2/runs/v132_strait_improved/best/v13_2_strait_improved_7000k.zip` |
| v13_3_robust c3_4000k | V13 | `campaign_20261209/runs/v13_3_robust/checkpoints/c3_4000k.zip` |
| v19_sess_w6000k walk (C_L125 6000k) | V19 session (seq4) | `night_v19/runs/w19_20261206/C_L125/checkpoints/checkpoint_6000k.zip` |
| v40 38.8M | V13 | `v13_line_20261209/runs/v40/checkpoints/ln_38800k.zip` |
| v41.2 40.8M (best straight walker, 12-11 ranking) | V13 | `v13_line_20261209/runs/v41.2/checkpoints/ln_40800k.zip` |
| v41.4 60.8M (lean fix) | V13 | `v13_line_20261209/runs/v41.4/checkpoints/ln_60800k.zip` |
