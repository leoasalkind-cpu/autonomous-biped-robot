# Blue-Bot: an autonomous bipedal robot

<p align="center">
  <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_1080p.mp4">
    <img src="media/blue_bot_journey_preview.webp" width="720" alt="Blue-Bot: 20-second highlights of the journey video, from the first designs to walking and voice control">
  </a>
</p>
<p align="center">
  <b>⬇ <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_1080p.mp4">Download the 3-minute journey video</a></b> (1080p, 42 MB, with sound)
  · <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_2k.mp4">full quality</a> (2048×1152, 100 MB)<br>
  <sub>Above: a silent 20-second preview of the video.</sub>
</p>

<p align="center">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB">
  <img alt="Gemini 3.5 Flash-Lite" src="https://img.shields.io/badge/planner-Gemini%203.5%20Flash--Lite-8E75B2">
  <img alt="PPO with stable-baselines3" src="https://img.shields.io/badge/RL-PPO%20(stable--baselines3)-2E7D32">
  <img alt="MuJoCo" src="https://img.shields.io/badge/simulation-MuJoCo-1565C0">
  <img alt="Raspberry Pi 4" src="https://img.shields.io/badge/robot-Raspberry%20Pi%204-C51A4A">
  <img alt="ROS 2 Jazzy" src="https://img.shields.io/badge/ROS%202-Jazzy-22314E">
</p>

Blue-Bot is a 47 cm, 1.84 kg bipedal robot that takes a **spoken goal** and carries it out on its own.
- **Planning:** a Gemini planner chooses each move from the robot's camera, LiDAR map and IMU.
- **Execution:** a walking controller, learned with reinforcement learning in simulation, moves its eight servos at 50 Hz on a
  Raspberry Pi 4.

This repository contains the complete system: the autonomy stack that runs on the robot, the simulation and training code, all 226
trained walking controllers with their lineage and reward functions, and the hardware bring-up.

| Component | Implementation |
|---|---|
| Task input | A spoken goal (e.g. *"go into room number four"*), transcribed offline on the Pi (Vosk) |
| Planner | Gemini 3.5 Flash-Lite, which chooses one action per step from a fixed menu, using a camera photo, a LiDAR task map, the odometry pose and the building layout |
| Execution | A trained walking policy: a NumPy actor on the Pi at 50 Hz that walks, turns and stops on command, with its own safety stops |
| Perception | IMX519 camera, LD19 360° LiDAR with scan-matching odometry, ISM330DHCX IMU, USB microphone |
| Learning | PPO in a MuJoCo model calibrated to the robot (servo timing, backlash, mass, friction, a weak hip servo, soft floors): 226 controllers, V1 → V131 |
| Operator tools | A browser dashboard: live camera, LiDAR, 3D robot, task map, command timeline, servo and Pi health |

**Contents:** [1. Autonomous agent](#1-autonomous-agent) · [2. Learning to walk](#2-learning-to-walk) ·
[3. Hardware](#3-hardware) · [4. Repository structure](#4-repository-structure) · [5. Getting started](#5-getting-started) ·
[6. Safety](#6-safety) · [7. Project status](#7-project-status) · [8. Data and publication notes](#8-data-and-publication-notes)

---

## 1. Autonomous agent

### 1.1 Architecture

Gemini never controls a servo. Control is split into three layers that run at very different rates:

| Layer | Rate | Responsibility |
|---|---|---|
| **Planner:** Gemini (`gemini-3.5-flash-lite`, minimal thinking, HTTPS from the Pi) | one call per step, every few seconds | Decides **what** to do next: one action from a fixed menu |
| **Supervisor:** the Pi hub ([`bluebot-peripherals/`](bluebot-peripherals/)) | between steps | Decides **whether** the action is allowed and safe now; dispatches it to the walker, waits for completion and measures the result with the LiDAR |
| **Controller:** a trained walking policy (e.g. a V19 session walker) | 50 Hz | Decides **how** to move all eight servos to walk, turn and stop, and keeps its own safety stops (tilt, heading, stale data, servo temperature) |

```
 Mac browser ──ssh -L 8770──▶ Pi hub (127.0.0.1:8770)
   dashboard                    microphone → Vosk transcript (the goal)
                                camera · LiDAR · IMU  → observation + LiDAR odometry map
                                agent_task loop ─────────── HTTPS ──────────▶ Gemini
                                     │  validated action                          │
                                     ▼                                            │ one JSON decision
                                FIFO "Walk_Forward #<task>-s<n>"  ◀───────────────┘
                                     │                       ▲ walker status file (10 Hz)
                                     ▼                       │
                        Trained walking policy (operator-launched, 50 Hz, owns the servos and its safety stops)
```

### 1.2 Control loop

<p align="center">
  <img src="media/agent_flowchart.png" width="720" alt="Agent flowchart: start task, prompt to Gemini (constant context and per-step JSON plus images), Gemini's decision, the Pi hub validating and executing it, and the goal check that loops back to the next step">
</p>

1. **Start the task (once).**
   - The operator presses **Start Task** and speaks the goal.
   - The Pi transcribes it offline and asks for up to three recordings if the speech is unclear. The verbatim transcript becomes the
     fixed goal; no further audio is recorded.
   - After the operator launches the walker and it confirms its standing hold, a LiDAR sweep **S0** defines the map origin.
2. **Prompt.** Each call to Gemini contains:
   - **Constant context:**
     - the rules (one action per step, distance comes only from the LiDAR, repeat incomplete moves);
     - the hallway layout and goal rule (enter the target door and pass 0.30 m beyond its line);
     - the action contract.
   - **Per-step data:**
     - the goal and the goal parts completed so far;
     - the walker state and IMU heading;
     - the LiDAR odometry pose and the distance moved;
     - per-door distance, bearing and "passed through" flags;
     - the last four steps.
   - **Two images:** the camera photo and the LiDAR task map with the path traced from S0.
3. **Decision.** Gemini returns exactly one JSON object, enforced by a response schema:
   ```json
   {"action": "walk_forward", "seconds": 6, "goal_part": "go into room number four", "progress": "yes",
    "reason": "Door 4 is still 1.1 m ahead on the right; walk forward to come level with it.", "evidence": ""}
   ```
4. **Validation and execution.**
   - **Validation:** the hub checks the decision against the contract: the action is allowed, the walker is standing, enough session
     time is left, and the observation is fresh. Anything else ends the step as `need_help`. Nothing is clamped or silently retried.
   - **Execution:** the hub writes one command to the walker's FIFO, waits until it reports standing, then takes a new observation
     (photo, LiDAR scan match, IMU heading).
   - **Record:** every step is logged to the command timeline and to a downloadable test report.
5. **Termination.**
   - The task succeeds with `goal_complete` only when the target door's `passed_through` flag is true.
   - It ends early on `need_help`, a walker safety stop (never retried), 8 model steps, 300 s, or the end of the walker session.

| Action | Pi command | Completes when |
|---|---|---|
| `walk_forward(seconds)` | `Walk_Forward`, then `Stop_and_Stand` after the chosen time (walker backstop 8 s) | the walker reports standing; the distance is measured by LiDAR |
| `turn_left()` / `turn_right()` | `Turn_Left` / `Turn_Right` (about 90°) | the walker finishes the turn and stands |
| `take_picture()` | full-resolution `Take_Image` | a photo ID is saved |
| `observe()` | a fresh observation, no motion | – |
| `need_help()` / `goal_complete(evidence)` | ends the task | – |

**Design evolution.** The loop started as a [first design sketch](media/agent_flowchart_first_design.png). Testing on the robot
changed four things:
- the start became a LiDAR baseline instead of given coordinates;
- walk counts became walk durations, with the distance measured by LiDAR;
- the goal check became "passed through the door";
- the LiDAR task map is now sent to Gemini next to the photo.

### 1.3 Dashboard and sensor API

The hub serves a browser dashboard ([`bluebot-peripherals/dashboard/`](bluebot-peripherals/dashboard/)) on port 8770. The Mac
opens it through an SSH tunnel (`tools/mac/open_agent_ui`).
- **Robot Dashboard:** a 3D robot (pitch, roll, floor contact), the map and heading, live LiDAR and camera, and the task's command
  timeline.
- **Hardware Health:** Pi temperature, and the temperature and voltage of each servo, with alerts.

The sensors are also exposed as commands, to Claude Code through the MCP server `bluebot-sensors` and to any Python agent via
`sensors.py`:

| Command | Returns |
|---|---|
| `Record_Task(seconds=5)` | the English transcript (offline Vosk) and the WAV path |
| `Take_Image()` | a full-resolution JPEG, a ~1600 px copy and a `capture_id` |
| `Get_Image_Detail(capture_id, left, top, right, bottom, units)` | a closer crop of the same capture, without a new photo |
| `Record_Lidar(seconds=10)` | a timestamped LD19 point CSV and the longest packet gap |
| `Get_Direction_from_IMU()` | relative yaw (positive = left), the reference and its age |

**Documentation:**
- [`bluebot-peripherals/README.md`](bluebot-peripherals/README.md): file map by role, sensor commands, installation.
- [`bluebot-peripherals/AGENT.md`](bluebot-peripherals/AGENT.md): the operator manual, covering the walker bridge, task lifecycle,
  LiDAR odometry, API, settings and replay tests.

---

## 2. Learning to walk

### 2.1 Approach

Blue-Bot's walking is learned, not scripted. Every controller is trained in simulation and transferred to the robot unchanged:

| Stage | What happens |
|---|---|
| **Simulate** | A MuJoCo model calibrated to the robot: measured mass, servo speed and torque limits, single-bus timing (65–110 ms servo delay), backlash. Floor friction, mass, a weak right hip-roll servo and floor softness are randomised per episode |
| **Train** | PPO (stable-baselines3). Each policy maps **106 observations** to **8 joint targets** at 50 Hz. The observations are three ticks of body tilt, gyro, joint positions and velocities and previous actions, plus the speed command, gait clock, heading error and reference pose. Each run starts from a parent checkpoint |
| **Select** | Checkpoints are ranked on fixed test conditions: hard floor at three frictions, soft floors, a weak hip, and a push / trip / slip test. The pick is confirmed on fresh conditions not used for ranking. A model is promoted only if it beats its parent |
| **Verify** | The actor is exported to NumPy with its normalisation and training settings. A parity test requires the Pi's controller code to reproduce the simulator's observations, actions and servo targets exactly (7/7 checks). An add-only installer is dry-run before release |
| **Deploy** | The robot owner launches every powered run: voltage check, a no-motion rehearsal that must end in `POWERED-PPO GATE: PASS`, then a floor run on a slack safety wire. The logs feed the next training round |

### 2.2 Model lineage

**226 controllers** were trained between 2026-11-19 and 2026-12-20. The [**models lineage tree**](models%20lineage%20tree/)
links every model to the checkpoint it was trained from, with dates, results and file locations. The main milestones:

| Period | Models | Milestone |
|---|---|---|
| 11-19 → 11-23 | V1 → V06 | Plain PPO (V1) failed. V2 introduced a **residual on a stepping reference gait**, the basis of every later walker. Goal V2 became the first deployed walker |
| 11-29 → 12-03 | V7 → V13 | The walker was retrained for the real robot. The **V13 curriculum** produced the two reference walkers that most later work builds on |
| 12-04 → 12-08 | V14 → V23 | Clearance, **stop** (passed on the floor), **walking turn**, and session walkers combining walk, turn and stop. Human-like gaits proved infeasible within the servo limits |
| 12-08 → 12-13 | V13.x → V67 | **Straight-line walking** (V41.2), friction and body-pitch control (V60.2), turn/stop loops. Driven by real rug tests and a weak hip-roll servo found on the robot |
| 12-13 → 12-16 | V80 → V113 | **Speed:** precise walkers and runners. V107 walked the real rug almost unsupported |
| 12-17 → 12-20 | V120 → V131 | A **restart by imitation** of hand-built running gaits, then a walk-to-run ramp from standing, recovery from pushes, trips and slips, and three **soft-floor strategies** |

<details>
<summary><b>Training history in more detail</b></summary>

- **V1 → V06.**
  - V1 (plain PPO on joint positions) never learned to walk: its steps triggered the hardware-safety stops.
  - V2 let a parametric stepping gait do the walking, with the network adding a small, filtered ±0.25 rad correction.
  - Goal V2 added a realistic servo-bus model and goal reaching.
  - V04 added impact-aware touchdown costs, and V05-A safe acceleration to 0.065 m/s.
  - V06 composed the frozen V05-A with a learned startup correction and a cruise residual.
- **V7 → V13.** The models switched to the measured mass, friction bands and the Pi's real launch sequence, and to a reward of
  steps, progress, grip, straightness and startup. Staged trees led to the V13 lanes, whose best walkers `v13_cl_str_4000k`
  (straight) and `v13_cl_clr_3500k` (clearance) both walked on the robot.
- **V14 → V23.**
  - Skills were added on V13: clearance (V14), stop (V15 → the V17 hybrid stop), walking turn (V17 → Turn V3) and foot lift
    (V16, V18).
  - V19 combined frozen walk, turn and stop networks into session walkers.
  - V21 → V23 attempted a 40 mm-lift human gait, which made 0 of 160 runs under the Pi's joint-speed limits.
- **V13.x → V67.** Floor tests showed a 21–24° crab caused by a weak right hip-roll servo, which the simulation now models.
  - Footprint-line and heading rewards led to **V41.2**, the best straight walker.
  - Friction randomisation (V50) and a body-pitch band (V60 → V66) produced the hub model **V60.2**.
  - V65 ran a self-improving turn/stop loop.
- **V80 → V113.** Two lines grew from V60.2: precise walkers with an exact torso-angle target (V80 → V83), and runners (V100 →
  V113) with speed stages, a posture target measured on the robot, imitation of a real hand-held walk (V107), running rewards
  and a heading cost.
- **V120 → V131.**
  - V120/V122 were trained from random weights to imitate teacher gaits derived from a Muybridge photo series, under the real
    servo-speed limits.
  - V124/V125 learned to start from standing and ramp from walk to run, with a self-paced speed governor.
  - V127 added random disturbances.
  - V130 added a back-to-walk bonus.
  - V131 trained three strategies against falls on soft floors: capture-point stepping, a near-fall barrier, and gentle
    commands.

</details>

### 2.3 Reward design

The exact training reward of each main improvement is written out in LaTeX, with the coefficients actually used, in
[**`reward_functions.md`**](models%20lineage%20tree/reward_functions.md). Detailed derivations with code references are in
[`reward_functions_detailed/`](models%20lineage%20tree/reward_functions_detailed/). As an example, these are the three V131
soft-floor strategies, each added on top of the shared imitation, balance and speed reward:

```math
C^{\mathrm{steps}}_t = 0.3\,\min\!\big(4,\ e_x^2+e_y^2\big),\qquad
C^{\mathrm{calm}}_t = 0.4\,\min\!\Big(4,\ \Big(\tfrac{(\Delta\theta-10^\circ)_+}{5^\circ}\Big)^2+\Big(\tfrac{(\lvert\phi\rvert-13^\circ)_+}{4^\circ}\Big)^2+(\omega_{xy}-3.2)_+^2\Big)+5\cdot\mathbf 1[\text{near miss}],\qquad
C^{\mathrm{smooth}}_t = 0.04\,\min\!\Big(4,\ \tfrac{\overline{\Delta u^2}}{0.06^2}\Big)+0.02\,\min\!\Big(4,\ \tfrac{\overline{\ddot q^{\,2}}}{75^2}\Big)
```

- $e_x, e_y$: how far the extrapolated centre of mass lies outside the stance foot's capture band, in units of 3 cm.
- $\Delta\theta$: torso-pitch error. $\phi$: roll. $\omega_{xy}$: tilt rate (rad/s).
- $\Delta u$: servo-target change per tick. $\ddot q$: joint acceleration.

### 2.4 Current models

The newest models are V131 (2026-12-20). The results below are from simulation: the ranking and fresh test conditions combined,
counting finished 12 s walks.

| Model | Role | Hard floor (/576) | Soft floors (/576) | Disturbance test (/288) | Speed (m/s) |
|---|---|---|---|---|---|
| **`v131_smooth_4000k`** | Simulation pick: gentle-command strategy | **516** | **397** | **146** | 0.36 |
| `v131_calm_8000k` | Near-fall barrier strategy; fastest | 474 | 367 | 136 | 0.45 |
| `v131_steps_24000k` | Capture-point strategy | 494 | 335 | **146** | 0.43 |
| `v130_b_20000k` | Parent; most reliable on hard floors | 515 | 282 | 128 | 0.41 |

These models are packaged for the Pi and not yet floor-tested (see [Project status](#7-project-status)).
- **Proven on the robot:** V107 w1 on the rug, V41.2 for straight walking, and the V17 hybrid stop.
- **Fastest real walk:** 15 cm/s, the speed test in the journey video.
- **Used by the agent:** the V19 session walkers.

---

## 3. Hardware

| Subsystem | Details |
|---|---|
| Structure | 47 cm, 1.839 kg with covers. 3D-printed shell, refined over four versions (V4 gave the robot its blue colour and name) |
| Actuation | 8 Hiwonder serial bus servos: hip roll, hip pitch, knee and ankle on each leg, on one half-duplex bus |
| Compute | Raspberry Pi 4. Training runs off-board on a Mac mini |
| Sensors | ISM330DHCX IMU (SPI, walking controller), IMX519 camera, LD19 360° LiDAR, USB microphone; BNO055 IMU (ROS 2 stack) |
| Power | Battery supply to the servo bus (about 12 V), with a DC/DC converter for the electronics |
| Software on the robot | The walking controller (NumPy, 50 Hz), the `bluebot-peripherals` hub and agent, and a ROS 2 Jazzy sensor stack in Docker |

**Measured performance.** The [hardware performance report](bluebot-peripherals/hardware_performance/REPORT.md) analyses every
powered floor run from the Pi logs. As of 2026-12-12:
- **Hardware faults** (stale servo replies, over-temperature) ended 9 % of powered floor runs. Most runs ended on dynamics stops
  (tilt, heading), and these did not correlate with run-to-run hardware variation.
- **Latency:** every run shares a constant latency budget: ~34 ms feedback age, ~6 ms command path, and ~110 ms of servo lag.
- **Modelled options:** a second servo bus (one per leg) would raise per-joint feedback from 16.5 Hz to about 42 Hz. A
  lower-latency USB adapter may achieve most of that gain; a bench test is proposed.

**Bring-up and ROS 2.**
- [`hardware/imu`](hardware/imu): BNO055 test.
- [`hardware/microphone`](hardware/microphone): microphone test.
- [`ros2_ws/`](ros2_ws/): the `biped_sensors` package, which publishes `/imu/data` and `/audio/raw`.
- [`start_sensors.sh`](start_sensors.sh): starts the ROS 2 sensor nodes.

---

## 4. Repository structure

| Path | Contents |
|---|---|
| [`bluebot-peripherals/`](bluebot-peripherals/) | Robot-side autonomy: Gemini agent, sensor hub, dashboard, sensor commands (MCP and Python), LiDAR odometry, walker bridge, tools, replay tests, hardware performance report |
| [`models lineage tree/`](models%20lineage%20tree/) | The lineage of all 226 models (overview, full tree, per-era diagrams, CSV/JSON) and the reward functions in LaTeX |
| [`blue_bot_models/`](blue_bot_models/) | The training workspace as used: simulation environments, training, evaluation and export scripts, reports, results, logs, simulation videos, the best and final checkpoints of every run, and the Pi walker packages |
| [`hardware/`](hardware/), [`ros2_ws/`](ros2_ws/), [`start_sensors.sh`](start_sensors.sh) | Sensor bring-up and the ROS 2 sensor stack |
| [`media/`](media/) | The video preview, the agent flowcharts and the 3D model of the robot |
| [`media/blue_bot.stl`](media/blue_bot.stl) | 3D model of the assembled robot: binary STL, 193,262 triangles, millimetres, Z up. GitHub opens it in an interactive 3D viewer (rotate, zoom, wireframe); download it for a slicer or CAD tool |
| [Release `project-video-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/project-video-20261221) | The journey video (1080p and the original) |
| [Release `checkpoints-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221) | Intermediate training snapshots of the 12-08 → 12-20 runs (20 GB in per-campaign archives), kept out of git history |

<details>
<summary><b>Inside <code>blue_bot_models/</code></b></summary>

The paths match the original training workspace, so the scripts run unchanged.

| Folder | Models | Contents |
|---|---|---|
| `repo/` | V1 → V06 | The original RL package `blue_bot_rl`, the MuJoCo model and calibration, the Goal V2 / V04 / V05 / V06 runs, the first Pi deploy package |
| `portable/`, `calibration/`, `results/`, `env/`, `tools/` | 11-23 package | NumPy exports of the V06 controllers, calibration references, review reports, the exact Python environment (`env/pip_freeze.txt`) |
| `experiments/walk_v7` … `walk_v23`, `turn_*`, `stop_and_stand_*`, `night_v17`, `night_v19`, `startup_v20`, `v18_followups` | V7 → V23 | Retrained walkers, the V13 curriculum lanes, stop / turn / lift skills, session walkers |
| `experiments/*_2026120*`, `*_2026121*` | V13.x → V67 | Straight line, friction / lock / bus, pitch, turn / stop loops, hardware analysis, simulation videos |
| `experiments/walk_v13/physical/` | – | The Pi walking controller (`pi_controller_ism330`) and the session-walker bundles |
| `speedsters/` | V80 → V131 | The speed line (`speed.py`), then one folder per campaign (`v120` … `v131`) |
| `speedsters/v1xx_*/pi_v1xx/` | V124 → V131 | Pi export, parity test, add-only installer, command sheets |

</details>

---

## 5. Getting started

**Evaluate a walking controller in simulation** (Mac or Linux, Python 3.12):

```bash
cd blue_bot_models
python3 -m venv .venv && .venv/bin/pip install -r env/pip_freeze.txt
cd speedsters/v131_20261219
../../.venv/bin/python eval_v131.py --stems ../v130_20261219/runs/v130_b/checkpoints/v130_b_20000k \
    runs/v131_smooth/checkpoints/v131_smooth_4000k --pace self --rug rug_soft --mu 1.6 --n 48 --tag try_rug_soft
```

**Run the agent on the robot:** follow [`bluebot-peripherals/README.md`](bluebot-peripherals/README.md) (installation and
device settings) and [`AGENT.md`](bluebot-peripherals/AGENT.md) (operator procedure).

**Restore intermediate checkpoints:** download the campaign's archive from the
[checkpoints release](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221) and unzip it in
the repository root. The files return to their original paths.

---

## 6. Safety

- **Bounded autonomy.** Gemini selects only from a fixed action menu and never sets speeds or joint targets. The Pi validates
  every decision before dispatch.
- **Human in the loop.**
  - The operator launches every walker and every powered run by hand.
  - The dashboard tab must check in with the Pi every second. If it is silent for 5 s, the walk is stopped.
- **Controller safeguards.**
  - The walker always keeps its stops for stale IMU or servo data, missing servos and servo temperature, plus the watchdog and
    torque-off at the end.
  - Motion stops (tilt, gyro, heading) may be disabled by the operator only for runs on the safety wire.
- **Verified deployment.** Every controller passes the simulator parity test and a powered rehearsal gate before its first floor
  run.
- **Credentials.** The Gemini key lives only in the Pi hub's environment. It is never sent to the browser, written to logs or
  committed.

---

## 7. Project status

*As of 2026-12-21.*

- **Agent:** the spoken-task loop runs on the robot with the V19 session walkers. Each trial is documented by a generated test
  report (see [`agent_test_description/`](bluebot-peripherals/agent_test_description/)).
- **Walking:**
  - The V124 → V131 models (walk-to-run ramp, recovery, soft-floor strategies) are packaged with parity tests and command sheets.
  - Their floor tests are pending a repair of the servo power supply and USB link.
  - The planned first test compares V131 with its parent on the real rug.
- **Hardware:** the performance report's main open question is whether the constant servo-bus latency limits the walking
  policies. A low-latency adapter bench test is proposed.
- **Planned:**
  - on-board compute (Jetson Orin or an off-board GPU);
  - an end-to-end vision-language-action controller.

---

## 8. Data and publication notes

- **What `blue_bot_models/` contains.** It holds simulation work plus the Pi deployment code and the robot's own telemetry logs.
  All of its videos are simulation renders.
- **Not published:**
  - private camera and microphone recordings;
  - machine-local Python environments and caches;
  - third-party wheels and images;
  - credentials;
  - from `bluebot-peripherals/`: `captures/` (photos, audio, LiDAR, event history), the replay fixtures and the machine-local
    settings files.

  [`blue_bot_models/PUBLISH_NOTES.md`](blue_bot_models/PUBLISH_NOTES.md) lists each exclusion and the reason.
- **Release archives.** Intermediate checkpoints are published as release archives so that the repository stays practical to
  clone. Archive checksums and per-file lists: [`blue_bot_models/CHECKPOINT_ARCHIVES.md`](blue_bot_models/CHECKPOINT_ARCHIVES.md).
