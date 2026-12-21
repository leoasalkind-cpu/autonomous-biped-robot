# bluebot-peripherals: sensors, dashboard and the Gemini agent (Raspberry Pi)

This folder is the software that runs on Blue Bot's Raspberry Pi 4 next to the walking controller. It is published exactly
as it runs from `~/bluebot-peripherals` on the Pi. The modules import each other and find their data relative to this folder,
so the Python files stay flat at the top level. The tables below group them by job.

It does four things:

1. **Owns the sensors.** It owns the IMX519 camera, the LD19 LiDAR, the USB microphone, the ISM330DHCX IMU (when no walker
   runs) and read-only servo telemetry. Each device has exactly one owner at a time.
2. **Serves the dashboard.** The browser UI shows the live camera, LiDAR, a 3D robot, the map, hardware health and the command
   timeline (`dashboard/`).
3. **Exposes the sensor commands.** Claude Code (MCP) or any Python agent can call `Record_Task`, `Take_Image`,
   `Get_Image_Detail`, `Record_Lidar` and `Get_Direction_from_IMU`.
4. **Runs the spoken-task agent.** It records a spoken goal, then asks Gemini for one move at a time and sends each move to the
   trained walking policy. See [AGENT.md](AGENT.md) for the full operator manual and the
   [flowchart in the main README](../README.md#the-agent-how-gemini-controls-the-robot).

Nothing here sends motor commands of its own. Motion is only ever a one-line command (`Walk_Forward`, `Turn_Left`,
`Turn_Right`, `Stop_and_Stand`) to the separately launched walker. The walker keeps all of its own safety stops.

## Folder map

### Spoken-task agent (Gemini)

| File | Role |
|---|---|
| [`agent_task.py`](agent_task.py) | The task loop inside the hub: record goal → standing hold → observe → ask Gemini → validate → dispatch → wait for standing → repeat |
| [`agent_gemini.py`](agent_gemini.py) | Gemini REST client (standard library, no SDK). Builds the prompt (rules, step JSON, images) and parses the JSON decision |
| [`agent_contract.py`](agent_contract.py) | The Pi's action/state contract: which actions are allowed in which walker state, and the bounds on `seconds` |
| [`agent_observe.py`](agent_observe.py) | One fresh observation while standing: camera still, LiDAR sectors, IMU yaw, walker state, ages of every field |
| [`agent_odometry.py`](agent_odometry.py), [`lidar_track.py`](lidar_track.py), [`lidar_odometry.py`](lidar_odometry.py), [`lidar_motion.py`](lidar_motion.py) | LiDAR odometry: scan matching between stops gives the pose (x, y, yaw) and the distance actually walked |
| [`agent_trace_map.py`](agent_trace_map.py) | Draws the task map (path S0 → now) that is sent to Gemini as an image each step |
| [`hallway_context.py`](hallway_context.py) + [`new_agent_context_files/`](new_agent_context_files/) | The hallway layout (README, `context.json`, map image) and the per-door block (distance, bearing, `passed_through`) |
| [`agent_walker.py`](agent_walker.py) | Link to the operator-launched walker: FIFO commands out, status file in |
| [`agent_config.py`](agent_config.py) | Defaults (model, walk seconds, step and time limits, walker bundle). Machine overrides go in `agent.local.json` (not in git) |
| [`agent_report.py`](agent_report.py) + [`agent_test_description/`](agent_test_description/) | "Download test report": one Markdown description per task (an example is included) |
| [`agent_data_sim.py`](agent_data_sim.py), [`agent_map_sim.py`](agent_map_sim.py), [`map_session.py`](map_session.py) | Hand-moved tests: record observation sequences, and check the LiDAR map Gemini would see |
| [`launce_blue_bot_agent_server`](launce_blue_bot_agent_server) | One command that starts (or reuses) the hub with the agent settings and prints the Mac commands |

### Hub and dashboard UI

| File | Role |
|---|---|
| [`hub.py`](hub.py), [`hub.sh`](hub.sh) | The long-running hub: device owner, HTTP API and WebSocket on `127.0.0.1:8770`, dashboard server. `./hub.sh start\|stop\|status\|restart` |
| [`dashboard/`](dashboard/) | **The UI**: `index.html`, `app.js`, `app.css`, `robot3d.js` (three.js 3D robot) and `vendor/` (three.js r170, MIT) |
| [`robotmodel.py`](robotmodel.py) + [`robot_model/`](robot_model/) | Reads the MuJoCo model (MJCF) into JSON for the 3D view |
| [`body_tilt.py`](body_tilt.py) | Body pitch/roll and floor contact for the 3D view |
| [`events.py`](events.py), [`paths.py`](paths.py) | Command-timeline events (`captures/events/events.jsonl`) and capture paths |
| [`health.py`](health.py), [`servo_health.py`](servo_health.py) | Hardware Health tab: Pi temperature/voltage, per-servo temperature and voltage levels, red alerts |
| [`mapstate.py`](mapstate.py) | Robot pose on the dashboard map |
| [`lidar_ab.py`](lidar_ab.py) | LiDAR A→B test from the dashboard (no walker, no model) |
| [`walker_session.py`](walker_session.py) | Hub-managed walker process for the dashboard-only trial |
| [`replay.py`](replay.py) | Replay devices (recorded fixtures instead of real hardware) for tests |

### Sensors and sensor commands

| File | Role |
|---|---|
| [`sensors.py`](sensors.py) | The sensor entry points: `Record_Task`, `Take_Image`, `Record_Lidar`, `Get_Direction_from_IMU`. They go through the hub when it runs and use the devices directly when it does not |
| [`server.py`](server.py), [`.mcp.json`](.mcp.json), [`CLAUDE.md`](CLAUDE.md) | The `bluebot-sensors` MCP server for Claude Code, plus `Get_Image_Detail` |
| [`camera.py`](camera.py), [`imaging.py`](imaging.py) | IMX519 live preview + full-resolution stills, agent-sized copies and detail crops |
| [`lidar.py`](lidar.py) | Continuous LD19 / D300 reader (230400 baud, CRC-checked) |
| [`heading.py`](heading.py) | Relative heading from the ISM330DHCX gyro (positive = left) |
| [`servobus.py`](servobus.py), [`servos.py`](servos.py), [`servo_read.py`](servo_read.py) | **Read-only** HTD-35H / LX-16A servo telemetry (position, voltage, temperature) |
| [`devices.py`](devices.py), [`hub_client.py`](hub_client.py) | One owner per device across processes, and the client that asks the hub |
| [`servo_calibration.json`](servo_calibration.json), [`servo_dashboard_corrections.json`](servo_dashboard_corrections.json) | Servo calibration used for the dashboard joint angles |
| [`setup.sh`](setup.sh), [`requirements.txt`](requirements.txt), [`sensors.example.json`](sensors.example.json) | Install: apt + pip, the offline Vosk English model, and `sensors.local.json` from the example |

### Walker bridge, tools, tests, reports

| Path | Role |
|---|---|
| [`walker_bridge/`](walker_bridge/) | Installs the agent state bridge into a V19 walker checkout (`apply_bridge.py --check / --apply`, with backups). The walker then reports its live state and accepts `Command #<id>` |
| [`tools/`](tools/) | `replay_stack.py` (whole stack, no hardware, no paid calls), `mock_walker.py`, `gemini_diag.py`, `odometry_bench.py`, `replay_segment.py` |
| [`tools/mac/`](tools/mac/) | Mac commands: `open_agent_ui` (SSH tunnel + open the dashboard) and `connect_pi` (VS Code Remote-SSH on the Pi over the phone hotspot) |
| [`tools/pi/`](tools/pi/) | `prefer_hotspot.sh`: keeps the Pi on the operator's hotspot, and never switches while a walker runs |
| [`tests/`](tests/) | Replay and unit tests: agent scenarios, Gemini timing, LiDAR matching, the walker bridge against the real controller code (`--fake`), and UI tests (Chromium) |
| [`hardware_performance/`](hardware_performance/) | Hardware performance report built from the real walker logs (servo-bus timing model, findings). Run `update_report.py` after each physical test |

## Sensor commands

| Command | What it returns |
|---|---|
| `Record_Task(seconds=5)` | Records the USB microphone and returns the English transcript (Vosk, offline on the Pi) and the WAV path. An empty transcript means no speech was recognized |
| `Take_Image()` | One full-resolution 4656×3496 JPEG, a ~1600 px copy and a `capture_id`. The live preview pauses for about 1.1 s |
| `Get_Image_Detail(capture_id, left, top, right, bottom, units)` | A closer view of the same capture, without taking a new photo (`units`: `fraction`, `overview_px` or `original_px`) |
| `Record_Lidar(seconds=10)` | Timestamped LD19 points as a CSV (host time, sensor time, angle, distance in mm, intensity). Check `longest_packet_gap_s` for interrupted coverage |
| `Get_Direction_from_IMU()` | Relative forward yaw in degrees, positive to the left. The first call sets zero (keep the robot still). Pass `reset_reference=true` to re-zero. The heading drifts over time |

From Claude Code in this folder, the project MCP server `bluebot-sensors` (`.mcp.json`) exposes them as tools. From Python:

```python
from sensors import Record_Task, Take_Image, Record_Lidar, Get_Direction_from_IMU

task = Record_Task(seconds=5)       # text, speech_detected, audio_path
photo = Take_Image()                # image_path, capture_id
scan = Record_Lidar()               # csv_path, point count, longest_packet_gap_s
heading = Get_Direction_from_IMU()  # heading_deg, reference, reference_age_s
```

Hardware errors are returned as they are, together with the relevant device setting. They are not hidden or retried.

## Install (on the Pi)

```bash
cd ~/bluebot-peripherals
bash setup.sh            # apt + pip into .venv, offline Vosk model (~40 MB), creates sensors.local.json
```

Then set your devices in `sensors.local.json` (it stays out of git):

- **LiDAR.** Set `lidar_port`. Run `ls -l /dev/serial/by-path/` before and after plugging in the LD19 adapter, and use the path
  that appeared.
- **Microphone.** By default the only USB capture device is used. With several, set `microphone_device` (e.g. `plughw:3,0`; see
  `arecord -l`).
- **IMU.** The ISM330DHCX is on SPI0 CE0. Set `forward_axis` to the board axis that points to the robot's front (e.g. `+x`,
  `-y`). Only one process may read it: the walker owns it while walking.
- **Camera.** Uses `rpicam-still`. Set `"camera_rotation": 180` if the camera is mounted upside down.
- **Servos.** Set `servo_port`. The hub only ever reads from the bus, and it hands the bus to the walker when the walker starts.

## Run

```bash
./launce_blue_bot_agent_server            # hub with agent settings; prints the port and the Mac commands
./hub.sh start                            # or: the hub alone (sensors + dashboard)
```

On the Mac, forward port 8770 (`open_agent_ui`, VS Code's Ports panel, or
`ssh -N -L 8770:127.0.0.1:8770 <pi>`) and open http://localhost:8770/.

The Gemini key is set on the Pi only: put `GEMINI_API_KEY=...` in `~/.config/bluebot/gemini.env` and run `chmod 600` on it. The
hub reads it from its environment. It is never sent to the browser and never written to logs.

## Tests (no motion, no hardware, no paid calls)

```bash
.venv/bin/python tests/test_agent_replay.py          # 12 agent scenarios with a mock walker, fixture sensors and a mock model
.venv/bin/python tests/test_gemini_timing.py         # Gemini HTTP timing against local fake servers
.venv/bin/python tools/replay_stack.py turn_picture  # watch a replayed task in the dashboard (port 8790)
```

The full list is in [AGENT.md → Replay and tests](AGENT.md#replay-and-tests-no-motion-no-hardware-no-paid-calls). The replay
fixtures (`tests/fixtures/`) are recordings of the real room and voice. They are kept off GitHub, so the replay tests need your
own captures copied there.

## Not published

`captures/` (photos, audio, LiDAR, event history), `models/` (the Vosk download), `.venv/`, `sensors.local.json`,
`agent.local.json`, `agent_data_simulations/` and any key file. See [`.gitignore`](.gitignore).
