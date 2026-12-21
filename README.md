# Autonomous Biped Robot ("Blue Bot")

<p align="center">
  <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_1080p.mp4">
    <img src="media/blue_bot_journey_preview.webp" width="720" alt="Blue-Bot: 20-second highlights of the journey video, from the first designs to walking and voice control">
  </a>
</p>
<p align="center">
  <b>⬇ <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_1080p.mp4">Download the 3-minute journey video</a></b> (1080p, 42 MB, with sound)
  · <a href="https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/download/project-video-20261221/blue_bot_journey_video_2k.mp4">full quality</a> (2048×1152, 100 MB)<br>
  <sub>Above: a silent 20-second preview. From the first sketches and shell versions to walking on its own at 15 cm/s and following
  spoken commands with a camera, LiDAR and Gemini.</sub>
</p>

A small two-legged robot that learns to walk in simulation and then walks on the real floor. Blue Bot has eight hobby servos, a
Raspberry Pi and an IMU, and weighs 1.84 kg. Its walking controllers are neural networks trained with reinforcement learning
(PPO) in a MuJoCo model of the robot. They are exported to plain NumPy and run on the Pi at 50 Hz. The repository also holds the
robot's ROS 2 sensor stack (IMU, microphone). A spoken-task agent already drives it: Gemini picks each move from a voice
command, the camera and the LiDAR, and calls a trained walking policy to move all eight servos.

From the first attempt (V1, 2026-11-19) to the newest models (V131, 2026-12-20), **226 controllers** were trained.
[**`models lineage tree/`**](models%20lineage%20tree/) shows how each one descends from the others, and
[**the reward functions**](models%20lineage%20tree/reward_functions.md) behind the main improvements are written out in LaTeX.

| | |
|---|---|
| **Robot** | 8 Hiwonder bus servos (hip roll, hip pitch, knee, ankle on each leg), Raspberry Pi 4, ISM330DHCX IMU (walking) and BNO055 IMU (ROS 2), USB microphone; camera and LiDAR mounted; 1.839 kg with covers |
| **Simulation** | MuJoCo model calibrated to the robot: servo speed and torque limits, single-bus timing (65–110 ms servo delay), backlash, mass and friction randomisation, a weak right hip-roll servo, soft floors |
| **Learning** | PPO (stable-baselines3 2.9, PyTorch 2.15, MuJoCo 4.0, Gymnasium 1.4) on a Mac mini; observation normalisation; 106 observations, 8 joint targets per tick |
| **On the robot** | torch-free NumPy controller on the Pi, 50 Hz, with safety stops, a watchdog and a rehearsal gate before any powered run |
| **Autonomy** | spoken-task agent: offline speech recognition on the Pi, then Gemini 3.5 Flash-Lite chooses each move from the voice command, camera (IMX519) and LiDAR (LD19) and dispatches it to a trained walker; live dashboard with camera, LiDAR and joint data (snapshot: `blue_bot_models/bluebot-peripherals-2026-12-10.zip`) |
| **Newest models** | V131 (12-20): three soft-floor strategies. Simulation pick `v131_smooth_4000k`; parent `v130_b_20000k` (most reliable on hard floors) |

## Repository layout

| Path | What is there |
|---|---|
| [`models lineage tree/`](models%20lineage%20tree/) | **The family tree of every model** (overview diagram, full tree, per-era diagrams, CSV/JSON) and **the reward functions** in LaTeX |
| [`blue_bot_models/`](blue_bot_models/) | The training workspace, published as is: simulation environments, training / evaluation / export scripts, reports, results, logs, simulation videos, the best and final checkpoints of every run, and the Pi packages. Folder guide below |
| [`hardware/`](hardware/) | Sensor bring-up on the Pi: BNO055 IMU ([`hardware/imu`](hardware/imu)) and USB microphone ([`hardware/microphone`](hardware/microphone)) |
| [`ros2_ws/`](ros2_ws/) | ROS 2 Jazzy (Docker on the Pi): the `biped_sensors` package publishes `/imu/data` and `/audio/raw` |
| [`start_sensors.sh`](start_sensors.sh) | One command that starts the ROS 2 sensor nodes |
| [`media/`](media/) | The video preview shown above. The full journey video is a download in the release [`project-video-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/project-video-20261221) |
| [Release `checkpoints-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221) | The intermediate training snapshots of the 12-08 … 12-20 runs (20 GB, per-campaign zip files). They are outside git history so the repository stays clonable |

The camera, LiDAR, microphone and the spoken-task agent run in a separate peripherals project on the Pi. A snapshot is published as
`blue_bot_models/bluebot-peripherals-2026-12-10.zip`. Planned next: on-board compute (Jetson Orin / off-board GPU) and an end-to-end
vision-language-action controller. The empty placeholder folders for these were removed on 12-21; each will get a folder when its work
begins.

### Inside `blue_bot_models/`

The paths are the same as in the training workspace, so the scripts run unchanged. They find each other by relative path.

| Folder | Models | Contents |
|---|---|---|
| `repo/` | V1 → V06 (11-19 → 11-23) | the original RL package `blue_bot_rl`, the MuJoCo model and calibration, the Goal V2 / V04 / V05 / V06 runs, the first Pi deploy package |
| `portable/`, `calibration/`, `results/`, `env/`, `tools/` | 11-23 package | NumPy exports of the V06 controllers, calibration references, review reports, the exact Python environment (`env/pip_freeze.txt`) |
| `experiments/walk_v7` … `walk_v23`, `turn_*`, `stop_and_stand_*`, `night_v17`, `night_v19`, `startup_v20`, `v18_followups` | V7 → V23 (11-29 → 12-08) | the retrained walkers, the V13 curriculum lanes, stop / turn / lift skills, session walkers |
| `experiments/*_2026120*`, `*_2026121*` | V13.x → V67 (12-08 → 12-13) | straight line (`v13_line`, `f1_speed`), friction / lock / bus (`friction_v50`, `lock_v51/52`, `bus_v53`), pitch (`pitch_v60` … `v66`), turn / stop loops (`turn_v61`, `loco_v65`, `transition_v67`), hardware analysis, simulation videos (`videos_20261209`) |
| `experiments/walk_v13/physical/` | – | the Pi controller (`pi_controller_ism330`) and the session-walker bundles |
| `speedsters/` | V80 → V131 (12-13 → 12-20) | the speed line (`speed.py`, V80 – V113), then one folder per campaign: `v120_20261217` (imitation restart), `v124`, `v125`, `v127`, `v130`, `v131` |
| `speedsters/v1xx_*/pi_v1xx/` | V124 → V131 | Pi export, parity test (Pi controller = simulator), add-only installer, command sheets |

`blue_bot_models/PUBLISH_NOTES.md` lists what was left out and why: private recordings, the Python environment, caches, third-party
images and the intermediate checkpoints.

## How a controller goes from simulation to the robot

1. **Simulate the real robot.** The MuJoCo model uses the measured mass (1.806 → 1.839 kg), servo speed and torque, and the
   timing of the single servo bus, so the policy sees joint feedback as old as the real Pi sees it. Floor friction, mass, a weak right
   hip-roll servo and, for V131, the floor softness are randomised per episode.
2. **Train with PPO.** Each policy maps 106 observations to eight joint targets, 50 times a second.
   - The observations are three ticks of body tilt, gyro, joint positions and velocities, and previous actions, plus the speed
     command, the gait clock, the heading error and the reference pose.
   - Every training run starts from a parent checkpoint (see the tree).
   - Rewards can be hot-reloaded during a run, and every change is logged and replayed at export.
3. **Select fairly.** Checkpoints are ranked on fixed starting conditions: hard floor at three frictions, soft floors, a weak hip, and a
   fixed push / trip / slip test. The pick is then confirmed on fresh conditions that were not used for ranking. A model is
   recommended only if it beats its parent.
4. **Export and check.** The actor is exported to NumPy together with its observation normalisation and the training settings of its
   own checkpoint. A parity test drives the Pi's controller code against the simulator and requires identical observations, actions and
   servo targets (7/7 checks). An add-only installer is dry-run in fake Pi homes.
5. **Test on the robot, by hand.** The robot owner launches every powered run:
   - a voltage check;
   - a rehearsal with no motion, which must end in `POWERED-PPO GATE: PASS`;
   - a floor or rug run on a slack safety wire.

   The stops for stale data, missing servos and servo temperature, the watchdog, and Ctrl+C or the power switch always stay on.
   Floor logs come back to the Mac and feed the next round.

## Project history: from V1 to V131

The [lineage tree](models%20lineage%20tree/) has every model. These are the main steps.

**1. First walkers (11-19 → 11-23, V1 → V06).**
- **V1, plain PPO on joint positions, never learned to walk.** Its steps triggered the hardware-safety stops: millisecond foot-force
  spikes above three body weights.
- **V2 changed the design.** A parametric stepping gait does the walking, and the network only adds a small learned correction:
  ±0.25 rad, low-pass filtered. Every later walker keeps this idea in some form.
- **Goal V2** added a realistic servo-bus model and goal reaching, and became the deployed reference walker. V2-SC was the first
  policy on the real floor (11-20).
- **V04** added impact-aware touchdown costs.
- **V05-A** added safe acceleration to 0.065 m/s and became the frozen base of all later composites.
- **V06** composed V05-A with a learned startup correction and a cruise residual: 0.070 m/s in simulation, and the startup ran on
  the robot.

**2. Skills on a frozen walker (11-25 → 11-28).** Stop-and-stand and several kinds of turns were trained on top of the frozen V06
walker. They plateaued, but the scripted stop pieces came back later.

**3. Retraining the walker for the real robot (11-29 → 12-03, V7 → V13).**
- The models switched to the measured mass, friction bands, and the launch sequence the Pi actually runs.
- A new reward was added: steps, progress, grip, straightness and startup.
- Staged trees followed: clearance → straightness → width, then curriculum lanes.
- **V13** trained ten lanes. Two became the references for everything after them: **`v13_cl_str_4000k`** (straight) and
  **`v13_cl_clr_3500k`** (clearance). Both walked on the robot.

**4. Skills, sessions and the human-gait dead end (12-04 → 12-08, V14 → V23).**
- Clearance (V14), stop (V15, then the V17 hybrid stop, which passed on the floor), a walking turn (V17 → Turn V3) and foot lift
  (V16, V18) were trained on V13.
- V19 combined frozen walk + turn + stop networks into *session walkers*. `v19_sess_t17p50` became the physical baseline.
- V21 → V23 tried a human-like gait with 40 mm foot lift. It was impossible within the Pi's joint-speed limits (0 of 160 runs), so
  the branch ended.

**5. Straight lines, friction and posture on the real rug (12-08 → 12-13, V13.x → V67).** Real floor tests showed the robot crabbing
about 21–24° to the right. The cause was a weak right hip-roll servo, which the simulation now models.
- **Straight walking:** a footprint-line reward and heading costs led to **V41.2**, the best straight walker. On the real floor it
  walked fast and handled the rug, with corrections.
- **Friction and posture:** friction randomisation (V50), lock and bus studies (V51–V53), and a body-pitch band (V60 → V63/V66).
  **V60.2** became the hub: it walked the real rug with assistance at about 10° lean.
- **Turning and stopping:** a self-improving turn/stop loop (V65). Walking was fine on the rug, but the turn and stop transitions
  were not.

**6. The speedsters (12-13 → 12-16, V80 → V113).** Two lines grew from V60.2:
- the **precise walkers** V80 → V83, with an exact torso-angle target;
- the **runners** V100 → V113, with speed stages, the "perfect angle" measured on the robot, imitation of a real hand-held walk
  (V107), a GAIT25 running reward, and a heading cost.

V107 w1 was the best real-rug result of this period: "very stable, barely needed support". The speed ceiling turned out to be
action saturation, not the reward.

**7. Imitation restart and robustness (12-17 → 12-20, V120 → V131).**
- **V120 / V122 restarted from random weights.** They imitate hand-built running "teacher" gaits derived from a Muybridge photo
  series, under the real servo speed limits. A separate Pi launcher came with them.
- **V124 → V125** learned to start from standing and ramp from walk to fast walk to run, with a self-paced speed governor and fall
  and impact costs.
- **V126 → V127** added friction bands and random pushes, trips, slips and leg sags.
- **V130** added exploration and a back-to-walk bonus. **`v130_b_20000k`** is the most reliable walker in simulation (515 of
  576 normal walks).
- **V131** trained three strategies on soft, sinking floors, so a rug does not turn "one wrong step" into a fall:
  - **steps**: capture-point foot placement;
  - **calm**: a near-fall barrier;
  - **smooth**: gentle joint commands.

  **Smooth (`v131_smooth_4000k`) is the simulation pick:** soft floors 397 vs 282 of 576, hard floors unchanged, 13 % slower. It
  is packaged and waiting for the real-rug comparison.

## Reward functions

[`models lineage tree/reward_functions.md`](models%20lineage%20tree/reward_functions.md) writes out, in LaTeX, the exact per-tick
reward of each main improvement, with the coefficients actually used, from the first walkers to V131. As one example, V131's three
strategy terms (charged each tick on top of the shared V124–V130 reward):

```math
C^{\mathrm{steps}}_t = 0.3\,\min\!\big(4,\ e_x^2+e_y^2\big),\qquad
C^{\mathrm{calm}}_t = 0.4\,\min\!\Big(4,\ \Big(\tfrac{(\Delta\theta-10^\circ)_+}{5^\circ}\Big)^2+\Big(\tfrac{(\lvert\phi\rvert-13^\circ)_+}{4^\circ}\Big)^2+(\omega_{xy}-3.2)_+^2\Big)+5\cdot\mathbf 1[\text{near miss}],\qquad
C^{\mathrm{smooth}}_t = 0.04\,\min\!\Big(4,\ \tfrac{\overline{\Delta u^2}}{0.06^2}\Big)+0.02\,\min\!\Big(4,\ \tfrac{\overline{\ddot q^{\,2}}}{75^2}\Big)
```

- $e_x, e_y$: how far the extrapolated centre of mass is outside the stance foot's capture band, in units of 3 cm.
- $\Delta\theta$: the torso-pitch error. $\phi$: the roll. $\omega_{xy}$: the tilt rate (rad/s).
- $\Delta u$: the change of the servo targets per tick. $\ddot q$: the joint accelerations.

## Using the models

```bash
cd blue_bot_models
python3 -m venv .venv && .venv/bin/pip install -r env/pip_freeze.txt      # Python 3.12, the exact training environment
# evaluate the V131 pick against its parent on a simulated soft rug (simulation only)
cd speedsters/v131_20261219
../../.venv/bin/python eval_v131.py --stems ../v130_20261219/runs/v130_b/checkpoints/v130_b_20000k \
    runs/v131_smooth/checkpoints/v131_smooth_4000k --pace self --rug rug_soft --mu 1.6 --n 48 --tag try_rug_soft
```

The best, final and exported checkpoints of every run are in the repository. To restore the intermediate snapshots of a run, download
its archive from the release and unzip it in the repository root.

## Notes

- **Everything under `blue_bot_models/` is simulation work plus the Pi deployment code and the robot's own telemetry logs.** All
  videos are simulation renders.
- **Real-robot tests are always launched by a person.**
  - For runs on the safety wire, the operator may switch off the motion stops (tilt, gyro, heading; `--no-motion-stops`).
  - The stale-data, missing-servo and servo-temperature stops, the watchdog and torque-off at the end always stay on.
  - The training and export code never changes the Pi's safety settings.
- **Not published:** private camera and microphone recordings, machine-local Python environments and caches, third-party wheels and
  images, and credentials (see `blue_bot_models/PUBLISH_NOTES.md`).
