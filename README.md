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
## What Blue Bot is

Blue Bot is a small, 1.84 kg, two-legged robot built around a Raspberry Pi 4 and eight hobby bus servos: hip roll, hip pitch,
knee and ankle on each leg. Its walking is learned, not scripted. Neural-network controllers are trained with reinforcement
learning (PPO) in a MuJoCo model calibrated to the real robot, then exported to plain NumPy and run on the Pi at 50 Hz.

On top of walking, Blue Bot has a camera (IMX519), a 360° LiDAR (LD19), an IMU and a microphone. Together they let it take a
**spoken goal** like *"go into room four"* and carry it out. **Gemini** plans each move from what the robot sees, and the trained
walking policy executes it.

From the first attempt (V1, 2026-11-19) to the newest models (V131, 2026-12-20), **226 walking controllers** were trained.
[**`models lineage tree/`**](models%20lineage%20tree/) shows how each one descends from the others, and
[**the reward functions**](models%20lineage%20tree/reward_functions.md) behind the main improvements are written out in LaTeX.

| | |
|---|---|
| **Robot** | 8 Hiwonder bus servos (hip roll, hip pitch, knee, ankle on each leg), Raspberry Pi 4, ISM330DHCX IMU (walking) and BNO055 IMU (ROS 2), USB microphone, IMX519 camera, LD19 LiDAR; 1.839 kg with covers |
| **Autonomy** | spoken-task agent ([`bluebot-peripherals/`](bluebot-peripherals/)): offline speech recognition on the Pi, then Gemini 3.5 Flash-Lite chooses each move from the voice command, camera, LiDAR map and hallway layout, and the Pi dispatches it to a trained walker |
| **Dashboard** | browser UI served by the Pi: live camera, LiDAR, 3D robot, task map, command timeline, servo and Pi hardware health |
| **Simulation** | MuJoCo model calibrated to the robot: servo speed and torque limits, single-bus timing (65–110 ms servo delay), backlash, mass and friction randomisation, a weak right hip-roll servo, soft floors |
| **Learning** | PPO (stable-baselines3 2.9, PyTorch 2.15, MuJoCo 4.0, Gymnasium 1.4) on a Mac mini; observation normalisation; 106 observations, 8 joint targets per tick |
| **On the robot** | torch-free NumPy controller on the Pi, 50 Hz, with safety stops, a watchdog and a rehearsal gate before any powered run |
| **Newest models** | V131 (12-20): three soft-floor strategies. Simulation pick `v131_smooth_4000k`; parent `v130_b_20000k` (most reliable on hard floors) |

## The agent: how Gemini controls the robot

Gemini never moves a servo. Control is split into three layers that run at very different speeds:

| Layer | Runs | Decides |
|---|---|---|
| **Gemini** (`gemini-3.5-flash-lite`, minimal thinking, called over HTTPS from the Pi) | once per step, every few seconds | *what* to do next: one action out of a small fixed menu (walk forward for N seconds, turn left, turn right, take a picture, observe, ask for help, goal complete) |
| **Pi hub** ([`bluebot-peripherals/`](bluebot-peripherals/)) | between steps | *whether* that action is allowed and safe right now, then sends it to the walker, waits for it to finish and measures the result with the LiDAR |
| **Walking policy** (a trained PPO controller, e.g. V60.2) | 50 Hz | *how* to move all eight servos to walk, turn and stop, while keeping its own safety stops for tilt, heading, stale data and servo temperature |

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

### The flowchart

<p align="center">
  <img src="media/agent_flowchart.png" width="720" alt="Agent flowchart: start task, prompt to Gemini (constant context and per-step JSON plus images), Gemini's decision, the Pi hub validating and executing it, and the goal check that loops back to the next step">
</p>

**1. Start the task (runs once).**
- The operator presses **Start Task** in the dashboard and speaks a goal, e.g. *"go into room number four"*.
- The Pi records it and transcribes it offline with Vosk. If the speech is unclear, it asks for up to 3 recordings.
- The verbatim transcript becomes the goal. No more audio is recorded, so later speech cannot change it.
- The agent waits up to 180 s for the operator to launch the walker and for the walker's confirmed standing hold.
- A LiDAR sweep S0 defines the map origin (0, 0), with the robot facing +y. Every later pose is measured from S0.

**2. The prompt to Gemini.** Each call has two parts:
- **Constant context, sent with every call:**
  - The system rules:
    - one action per step, only from the standing hold;
    - the distance travelled comes only from the LiDAR, never from time;
    - the walker sets the speed, and Gemini only picks how many seconds to walk;
    - repeat an unfinished move, e.g. walk the missing 0.5 m again, or repeat a turn that came out under 45°.
  - The hallway layout ([`new_agent_context_files/`](bluebot-peripherals/new_agent_context_files/): README, `context.json` and a
    dimensioned map image) and the goal rule: *enter* the target door and pass 0.30 m beyond the door line.
  - The action contract: which actions exist and their limits.
- **Per-step JSON and images:**
  - the goal and the goal parts completed so far;
  - walker state and IMU heading;
  - the **LiDAR odometry pose** (x, y, yaw from scan matching) and the distance moved since the last stop;
  - a **hallway block** with distance, bearing, "inside the doorway?" and "passed through?" for each door;
  - walk planning (commanded 0.025 m/s, measured m/s, seconds allowed);
  - the last 4 steps;
  - two images: the **camera photo** and the **LiDAR task map** with the path traced from S0 to now.

**3. Gemini's decision.** Gemini returns exactly one JSON object, enforced by a response schema. For example:

```json
{"action": "walk_forward", "seconds": 6, "goal_part": "go into room number four", "progress": "yes",
 "reason": "Door 4 is still 1.1 m ahead on the right; walk forward to come level with it.", "evidence": ""}
```

**4. The Pi checks and executes.**
- The hub checks the reply against the contract: the action is allowed, the walker is in the standing hold, enough walker session
  time is left, and the observation is fresh. Anything else ends the step as `need_help`. Nothing is clamped or silently retried.
- It writes one line to the walker's FIFO (`Walk_Forward`, `Turn_Left`, `Turn_Right`).
- For a walk, it sends `Stop_and_Stand` after the chosen seconds. A turn stops by itself.
- It waits for the walker to confirm standing, then takes a new observation: camera frame, LiDAR sweep → scan match → new pose and
  updated map, and IMU heading.
- Every step (decision, reason, outcome, files) goes to the command timeline and the downloadable test report.

**5. Goal reached?** The task ends with `goal_complete` only when the hallway block shows the target door's `passed_through` as true.
Otherwise the loop goes back to step 2. The task also ends early on:
- `need_help`;
- a walker safety stop, which is never retried;
- 8 model steps;
- 300 s of task time;
- the end of the walker session.

| Gemini action | What the Pi does | Finished when |
|---|---|---|
| `walk_forward(seconds)` | `Walk_Forward #<task>-s<n>`, then `Stop_and_Stand` at the bound (walker backstop 8 s) | the walker reports standing; the distance comes from the LiDAR |
| `turn_left()` / `turn_right()` | `Turn_Left` / `Turn_Right #<task>-s<n>` (about 90°) | the walker finishes the turn and stands |
| `take_picture()` | full-resolution `Take_Image` | a saved photo ID |
| `observe()` | a fresh observation, no motion | – |
| `need_help()` / `goal_complete(evidence)` | ends the task | – |

**Safety by design.**
- Gemini picks only from a menu and never sets a speed or a joint target.
- The Pi validates every reply.
- The operator launches the walker by hand, and the operator's browser tab must ping the Pi every second: if it is lost for 5 s,
  the walk is stopped.
- The walker keeps all of its own safety stops.
- The Gemini key lives only in the Pi hub's environment. It is never sent to the browser or written to logs.

**From the first design to the current loop.** The flowchart started as the
[first design sketch](media/agent_flowchart_first_design.png). Building and testing it on the robot changed four things:
- the start position became the LiDAR baseline S0 instead of given coordinates;
- "walk straight x times" became walk *seconds*, with the distance measured by LiDAR;
- the goal check moved from "inside a room radius" to "passed through the door";
- the LiDAR task map is now sent to Gemini as an image next to the camera photo.

**Read more:**
- [`bluebot-peripherals/README.md`](bluebot-peripherals/README.md): folder map, sensor commands, install;
- [`bluebot-peripherals/AGENT.md`](bluebot-peripherals/AGENT.md): the operator manual, covering the walker bridge, task lifecycle,
  LiDAR odometry, dashboard, API, settings and replay tests.

## Dashboard UI and sensor commands

The Pi hub serves the dashboard ([`bluebot-peripherals/dashboard/`](bluebot-peripherals/dashboard/)) on port 8770. A Mac opens
it through an SSH tunnel (`tools/mac/open_agent_ui`).
- **Robot Dashboard tab:** the 3D robot (pitch, roll, floor contact), the map and heading, the live LiDAR, the live camera, and the
  command timeline of the current task.
- **Hardware Health tab:** Pi temperature, and the temperature and voltage of each of the eight servos, with red alerts.

The same sensors are available as commands. Claude Code calls them through the project MCP server `bluebot-sensors`, and any
Python agent can import them from `sensors.py`:

| Command | Returns |
|---|---|
| `Record_Task(seconds=5)` | the English transcript (offline Vosk) and the WAV path |
| `Take_Image()` | a full-resolution JPEG, a ~1600 px copy and a `capture_id` |
| `Get_Image_Detail(capture_id, left, top, right, bottom, units)` | a closer crop of the same capture, without a new photo |
| `Record_Lidar(seconds=10)` | a timestamped LD19 point CSV and the longest packet gap |
| `Get_Direction_from_IMU()` | relative yaw (positive = left), the reference and its age |

## Repository layout

| Path | What is there |
|---|---|
| [`bluebot-peripherals/`](bluebot-peripherals/) | **The Pi software for sensing and autonomy:** the Gemini spoken-task agent, the sensor hub, the **dashboard UI**, the **sensor commands** (MCP + Python), LiDAR odometry and maps, the walker bridge, Mac/Pi tools, replay tests and the hardware performance report. See its [README](bluebot-peripherals/README.md) |
| [`models lineage tree/`](models%20lineage%20tree/) | **The family tree of every model** (overview diagram, full tree, per-era diagrams, CSV/JSON) and **the reward functions** in LaTeX |
| [`blue_bot_models/`](blue_bot_models/) | The training workspace, published as is: simulation environments, training / evaluation / export scripts, reports, results, logs, simulation videos, the best and final checkpoints of every run, and the Pi walker packages. Folder guide below |
| [`hardware/`](hardware/) | Sensor bring-up on the Pi: BNO055 IMU ([`hardware/imu`](hardware/imu)) and USB microphone ([`hardware/microphone`](hardware/microphone)) |
| [`ros2_ws/`](ros2_ws/) | ROS 2 Jazzy (Docker on the Pi): the `biped_sensors` package publishes `/imu/data` and `/audio/raw` |
| [`start_sensors.sh`](start_sensors.sh) | One command that starts the ROS 2 sensor nodes |
| [`media/`](media/) | The video preview shown above and the agent flowcharts. The full journey video is a download in the release [`project-video-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/project-video-20261221) |
| [Release `checkpoints-20261221`](https://github.com/leoasalkind-cpu/autonomous-biped-robot/releases/tag/checkpoints-20261221) | The intermediate training snapshots of the 12-08 … 12-20 runs (20 GB, per-campaign zip files). They are outside git history so the repository stays clonable |

`bluebot-peripherals/` replaces the earlier snapshot `blue_bot_models/bluebot-peripherals-2026-12-10.zip`, which is still in the git
history. Planned next: on-board compute (Jetson Orin / off-board GPU) and an end-to-end vision-language-action controller.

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
  images, and credentials (see `blue_bot_models/PUBLISH_NOTES.md`). From `bluebot-peripherals/`: the `captures/` folder (photos,
  audio, LiDAR, event history), the replay fixtures and the machine-local settings `sensors.local.json` / `agent.local.json`.
