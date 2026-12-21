# Spoken-task agent

Press **Start Task** in the dashboard, say a task such as "walk forward then stop" or "turn right, take a picture, then stop", and the Pi runs it one confirmed step at a time. Everything runs on the Pi inside the existing hub: the microphone recording and transcript, the task loop, the Gemini client and walker dispatch. Each Mac is only a browser, connected through an SSH port forward.

```
Mac browser ──ssh -L 8770──▶ Pi hub (127.0.0.1:8770): dashboard, sensors, agent_task loop ──HTTPS──▶ Gemini (only this hub)
                                   │ FIFO "Walk_Forward #<task>-s<n>"        ▲ walker status file (10 Hz)
                                   ▼                                         │
                              V19 session walker (operator-launched, owns the IMU and, while it runs, the servo bus; enforces its own bound and lease)
```

## Start it (Pi)

```bash
~/bluebot-peripherals/launce_blue_bot_agent_server            # start or reuse; prints the port and the Mac commands
~/bluebot-peripherals/launce_blue_bot_agent_server --status   # report only
~/bluebot-peripherals/launce_blue_bot_agent_server --restart  # restart the hub with the agent settings
```

The first run writes `sensors.agent.local.json`, a copy of `sensors.local.json` with `imu_enabled: false`. The walker owns the IMU; the servo bus is read by the hub (read-only) only while no walker runs and is handed to the walker when it starts (see Servo health); the hub owns the camera, the LiDAR and, while a task is recording, the microphone. A second run finds the running hub and reuses it. If that hub has no agent API, the launcher stops and tells you to use `--restart`. The launcher never homes the robot, powers it, enables torque or starts a walk.

**Gemini key (Pi only).** Put `GEMINI_API_KEY=...` on one line in `~/.config/bluebot/gemini.env`, and optionally `GEMINI_MODEL=...` (default `gemini-3.6-flash`). Then run `chmod 600 ~/.config/bluebot/gemini.env` and `--restart`. The key goes only into the hub's environment and travels in the `x-goog-api-key` header. It is never sent to a browser and never written to events or records. Without a key, tasks still record, transcribe and observe, then fail at the first decision with "Model no key".

**SSH targets for the printed instructions.** `~/.config/bluebot/ssh_targets` holds one `<label> <ssh-target>` per line. It is not in git.

## Open it (either Mac)

**`open_agent_ui`** (Mac command, `tools/mac/open_agent_ui`). It tries the targets in the Mac's `~/.config/bluebot/ssh_targets` (the last one that worked first, 6 s connect timeout, your normal SSH host-key checking and authentication). It keeps one background SSH connection (control socket `~/.ssh/bluebot-agent-ui.sock`) that forwards Mac `127.0.0.1:18771` (or the next free port up to 18799) to Pi port 8770. Over that connection it runs `launce_blue_bot_agent_server` (start or reuse the hub; the walker can stay stopped), checks the dashboard page and `/api/robot/state` through the forward, then opens the URL in the default browser. A second run reuses the connection. If no target works, it lists each target with its SSH error. `open_agent_ui --status` and `open_agent_ui --close` are also available. The script contains no host names.

Install once per Mac (copies the script, `install.sh` and the Pi's `ssh_targets` over one SSH session; installs to `~/.local/bin` and adds that to PATH in `~/.zshrc`):

```bash
d=$(mktemp -d) && for t in <apartment-target> <campus-target>; do ssh -o ConnectTimeout=6 "$t" 'tar -C ~/bluebot-peripherals/tools/mac -cf - open_agent_ui install.sh -C ~/.config/bluebot ssh_targets' | tar -xf - -C "$d" && [ -f "$d/install.sh" ] && break; done; [ -f "$d/install.sh" ] && bash "$d/install.sh"
```

**`connect_pi`** (Mac command, `tools/mac/connect_pi`; phone-hotspot workflow). It opens VS Code (Remote-SSH) on the Pi from whatever network the Mac shares with it.
- **Finding the Pi:** it tries the Pi's mDNS name first, then scans the Mac's own local network (/24 or smaller) for SSH.
- **Verification:** an address counts only if it presents the Pi's own ed25519 host key, taken from the settings file.
- **Settings:** `~/.local/share/bluebot/connect_pi.conf` on the Mac.
- **SSH config:** it writes one marked `Host bluebot-pi` block into `~/.ssh/config` with that key pinned, then runs `code --remote ssh-remote+bluebot-pi`. VS Code asks for the Pi's password.
- **Install once per Mac** while it can reach the Pi:

```bash
d=$(mktemp -d) && for t in <apartment-target> <campus-target>; do ssh -o ConnectTimeout=6 "$t" 'tar -C ~/bluebot-peripherals/tools/mac -cf - connect_pi install_connect_pi.sh -C ~/.config/bluebot connect_pi.conf' | tar -xf - -C "$d" && [ -f "$d/install_connect_pi.sh" ] && break; done; [ -f "$d/install_connect_pi.sh" ] && bash "$d/install_connect_pi.sh"
```

Pi side, once:
- `sudo tools/pi/install_prefer_hotspot.sh "<saved hotspot connection>"` gives that saved connection autoconnect priority 200.
- It also starts `bluebot-prefer-hotspot`, which moves the Pi onto the hotspot within about 20–40 s of the hotspot appearing. It never switches while a walker runs.
- Logs: `journalctl -u bluebot-prefer-hotspot`. Undo with `--remove`.

By hand instead:

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=5 -L 8770:127.0.0.1:8770 <ssh-target>
# then open http://localhost:8770/
```

Both Macs can be open at once and see the same task, events and feeds. The tab that pressed **Start Task** is the operator, and it pings the Pi every second over `/ws`. If it is not seen for 5 s (closed tab, sleeping Mac, dropped tunnel), the Pi stops the task: a walk gets `Stop_and_Stand` immediately and a turn finishes and stands. Any tab can press **Stop Task**. A refresh keeps the tab's identity.

## Walker (operator, separate Pi terminal)

The walker needs the **agent state bridge**. It was applied to `~/bluebot_walk_v13_ism330` on 2026-12-08 (v1; the
originals are in `backup_20261208_012520_pre_agent_bridge/`) and upgraded to v2 (servo-bus hand-over and servo
health; `hardware_pi.py` and the v1 `agent_bridge.py` are in `backup_20261208_030839_pre_agent_bridge/`). A further
`--check` refuses with "already applied and up to date".
For another walker checkout:

```bash
cd ~/bluebot-peripherals
.venv/bin/python walker_bridge/apply_bridge.py --check <walker dir>    # shows the diff, writes nothing
.venv/bin/python walker_bridge/apply_bridge.py --apply <walker dir>    # backup_<time>_pre_agent_bridge/ first
```

To remove v2 only, stop the walker and copy the two files from `backup_20261208_030839_pre_agent_bridge/` back (the
hub then leaves the servo bus closed). To remove the bridge completely, also copy the v1 backup's
`ppo_suspended_test.py` and `bluebot_deploy/commands.py` back and delete `bluebot_deploy/agent_bridge.py`.

The bridge adds `bluebot_deploy/agent_bridge.py` and makes three anchored edits: `commands.py` accepts `Command #<id>`, and `ppo_suspended_test.py` creates the bridge, calls it once per tick and reports the end. It does nothing unless `BLUEBOT_AGENT_STATUS` is set. When it is set, the bridge:
- writes the walker's live status (phase, segment, session time and limit, IMU yaw and tilt, joint tracking, faults, command records, end reason including SAFETY STOP);
- stops a walk started by the agent after `BLUEBOT_AGENT_MAX_WALK_S` (8 s), as a backstop to the Pi's own bound;
- stops such a walk if the agent heartbeat is older than 3 s, for example when the hub dies.

The launcher prints the exact walker command. It is your §7.1 floor command plus the bridge variables and `--script 3:Stop_and_Stand`, so the session brakes to the standing hold 3 s after Enter 2. It also creates the status folder (`mkdir -p`), because `/run/user/1000` is empty after a reboot, and the bridge skips status writes it cannot make rather than stop the walker.

Dashboard (Spoken task card, bottom line) as the walker comes up:
- before Enter 2: `Walker dispatch unavailable: No walker status …`, or `… session ended` / `… process … is not running` left over from a previous session;
- after Enter 2, while the opening walk runs: `Walker: <bundle> · walk · <n> s of session left`, then `stopping` while it brakes;
- **ready**: `Walker: <bundle> · standing · <n> s of session left` (grey, not amber). From here a task can send commands.

`<bundle>` is `walker_bundle` (default `v19_sess_t17p50`; this Pi's `agent.local.json`: `v19_sess_w6000k` since 2026-12-08). With `walker_bundle_sha256` set, the walker's status file must also report that actor sha256; a different name or hash leaves dispatch unavailable (`Walker bundle … differs …`) and nothing is sent. The launcher prints the walker command for the configured bundle.

Enter 1 and Enter 2 stay with you. The agent also requires a controller-confirmed standing hold before its first command. If the walker is still walking, the agent sends `Stop_and_Stand #<task>-hold` and waits.

## Task lifecycle

1. **Start Task**: one Pi microphone clip, up to 10 s. **Finish Recording** ends it early (SIGINT; the WAV header is repaired). The clip is transcribed once by Vosk, the same path as `Record_Task`. An empty or unclear transcript changes the state to *Needs another recording*.
2. The verbatim transcript is bound as the goal. No more audio is recorded during the task, so later speech can never change it.
3. **Standing hold** is confirmed, as described above.
4. **Each step:**
   - Observation, taken standing: an IMX519 still through `Take_Image` (preview pauses about 1.1 s), 8 LiDAR sectors from the live sweep, the walker's measured IMU yaw and joints, walker state, the previous step's confirmed result and elapsed time. Stale or missing fields are listed explicitly. LiDAR is reported in the sensor frame until `lidar_forward_offset_deg` is set. The sweep is the first complete one acquired entirely after the stop; the same sweep feeds the CSV, the sectors and the LiDAR odometry (below). Distance is never estimated from speed × time.
   - The request to the model carries the step ID, the verbatim goal, the actions available in the current state (with reasons for any that are unavailable), the confirmed goal parts and recent steps. A turn or walk part counts as complete when the walker reports standing; a picture counts when `Take_Image()` returns a saved photo ID.
   - The reply is a structured JSON object: one action, bounded `seconds`, a short reason, `goal_part`, `progress`, and evidence for completion. It is checked against the Pi contract and the walker's live state. Anything else is rejected and the task fails; nothing is clamped or retried.
   - Dispatch writes one FIFO line per step. The step state is then read back from the walker: *received* (the FIFO write, which only means submitted), *accepted* or *rejected*, *acting*, *braking*, *standing*. For walks the Pi sends `Stop_and_Stand #<task>-s<n>-end` at the bound. Turns finish by themselves.
5. **Outcome**: *completed*, *stopped* (operator, or operator lost), *failed* (model error, contract rejection, walker lost, or a safety stop, which is never retried) or *needs help* (model asked, command refused, no progress, step limit 8, time limit 300 s).

The Command timeline shows **one task**: the entries whose `run_id` is that task's ID, and their children. A fresh
page with no active task shows an empty list. A new task, started from any tab, replaces the shown one from its
first recording. A finished task stays shown until the next start, including after a refresh of the same tab, and a
refresh during a run rebuilds it from the Pi's event log (`GET /api/robot/task/<id>/events`). Every other call
(MCP tools, sensor buttons, other processes) is still written to `captures/events/events.jsonl`; the note above the
list counts how many were hidden.

Every entry in the right-hand timeline shares the task ID (`run_id`) and the step ID (`<task>-s<n>`, as `parent_id`). The entries are Record_Task (WAV), Goal_Bound, Stand_Hold, Agent_Step_n, Observe (thumbnail, sensor ages, observation JSON), Model_Decision (reason and request/reply JSON), Pi_Command (exact FIFO line, accepted or rejected), Walker_Outcome (timeline, stopped by, measured yaw), Take_Image (photo ID), Goal_Part_Complete and Agent_Task. Replay entries carry a **REPLAY** tag and the page shows a replay banner.

## Observation-only test (Start Observation Test)

Proposals only: the real Pi microphone, Vosk, camera still, LiDAR sweep and one model request per step, and
**nothing is sent to the walker** (no standing hold, no FIFO line, no walker heartbeat), whether or not the
walker bridge is applied. Use it with the walker stopped and the robot moved by hand.

1. Pi: put the key in `~/.config/bluebot/gemini.env` (`GEMINI_API_KEY=...`, `chmod 600`), then
   `./launce_blue_bot_agent_server --restart`. The card's Model line must show
   `gemini-3.5-flash-lite · thinking minimal` with no warning.
2. Mac: forward port 8770 as below and open http://localhost:8770/.
3. Press **Start Observation Test**, speak the goal, press **Finish Recording** (or wait 10 s). An unclear clip
   asks for one more recording; the bound goal is the exact transcript and never changes.
4. The card shows **Proposed — not executed**, the action and reason, the exact JPEG the model received, the
   camera and LiDAR ages, and the distances block. The step ends there; nothing moves.
5. Move the robot by hand if you want, then press **Moved by hand → Observe** (logged as `Manual_Reposition`:
   not measured, not walker-confirmed) or **Not moved → Observe** (`Observe_Request`). An optional note is kept.
   The next step sends the same goal, the manual moves, and an empty `goal_parts_completed`.
6. **End test** (the Stop button) when done.

**Model.** Start Task uses `gemini_model` / `gemini_thinking`, Observation Test `propose_gemini_model` /
`propose_gemini_thinking`; all default to `gemini-3.5-flash-lite` with `minimal` thinking (sent as
`generationConfig.thinkingConfig.thinkingLevel`). Both use `gemini_timeout_s` (30 s, one attempt in Observation Test;
Start Task retries once only on 429/503). The timeline shows the configured model on every model event, and a successful
`Model_Decision` adds `answered by <modelVersion>` as reported by Google. Why: on 2026-12-08 the same saved request
(t145336-36df-s1) timed out at 30 s on gemini-3.6-flash (and on 3.5-flash), while 3.5-flash-lite with minimal
thinking returned a valid proposal in 11.6 s; the key is on Google's free tier (gemini-3.6-flash: 20 requests/day).
`tools/gemini_diag.py` repeats such comparisons from a saved step.

Each Observe makes one HTTPS request (no automatic retry in this mode). After a model error (timeout, HTTP 503, …)
the card says **No proposal received** with the reason and offers **Retry Gemini**: one click takes one fresh
observation (camera, LiDAR) and sends one model request with the same spoken goal (logged as `Model_Retry`, no
move reported); the walker stays stopped. A second click while the retry runs is refused. **End test** while a
request is pending discards its late reply (the step is marked aborted and its proposal is never shown).

Each model request records its HTTP timing in the step's `reply.json` (`http_timing`), in the event's error and in
`hub.log` (`[gemini] …` line): DNS, connect, TLS, send, wait-for-response and read times, HTTP status, the
server's `server-timing` header, and on failure the phase that failed. `kind` is `network` for a DNS, connect,
TLS or send failure and `timeout` when the whole request was sent and no complete reply arrived within
`gemini_timeout_s` (30 s, one overall deadline). Before 2026-12-08 the two were not distinguishable in the logs. Distances are reported as measured: the nearest LiDAR return per
45° sector, measured from the LiDAR's rotation centre, in the sensor frame while `lidar_forward_offset_deg` is
null. The door or target distance is **unverified**, because no LiDAR reading is associated with the camera
image. Heading and walker state are reported as unknown; distance traveled comes only from the LiDAR match
between stops (below). Each step's raw sweep is saved as
`captures/agent/<step>-lidar.csv`. The LD19 gives one timestamp per completed sweep, not per point.

## LiDAR odometry and map

The map is updated only at **stops**, from a verified match of the stop's stationary sweep. Between stops the
intermediate sweeps are recorded and tracked in small pieces, and the result is the starting guess for that
verification (below). The model is called only at the stops, as before.

- **S0 baseline**: after the transcript is accepted, one complete sweep acquired entirely after the robot is
  stationary (Start Task: after the walker reports the standing hold; Observation Test: keep the robot still when the
  card says so). The timeline shows `LiDAR_Baseline` "baseline captured". A new task starts a new baseline and map.
- **Each later stop** (after a walk or turn: the walker's standing confirmation; Observation Test: each Observe
  click): the first complete sweep (≥340 of 360 degrees, started at the 0° wrap) whose first packet arrived after the
  stop, then the endpoint verification (`lidar_track.verify_endpoint`, below). The match runs in a low-priority
  thread, overlapping the camera still, and Stop Task stays answered during it. Timeline: `LiDAR_Odometry`.
- The model request (`lidar_odometry`) and the card carry both sweep IDs, displacement, yaw, overlap and status,
  e.g. "Previous walk: estimated 0.27 m between stops, yaw +0.4° (sweeps #157 → #174, overlap 0.97)". A rejected
  match is "distance unknown — <reason>"; it is **never counted as zero**, and the path total becomes unknown.
  `distance_traveled` (LiDAR, between stops) and `distance_remaining_to_target` (unverified: no reading is tied to
  the door in the image) are separate fields.
- **Map** (Map & heading panel → **LiDAR map**; **Floor plan** keeps the manual view): S0 at (0, 0), heading 0°,
  +x = the LD19 0° mark, counterclockwise positive. Each accepted match is composed onto the previous stop's pose
  and that stop's sweep is overlaid. Markers: baseline green circle, walker stop blue circle, hand move orange
  square, no move gray diamond; solid lines join stops whose match was accepted ("estimated path between stops"),
  the arrow shows the latest heading. An unknown match leaves the stop **UNLOCALIZED** (gap in the route, raw scan
  kept and linkable); the next stop is also matched against the last localized stop and resumes the map only if
  that aligns. Stored as `captures/agent/<task>-map.json`; `GET /api/robot/task/<id>/map`.
- Limits: translation ≤ 1.0 m per segment; a weak, low-overlap, ambiguous or out-of-range match returns unknown
  with the failing check, its value and its threshold.

### Between stops: tracking, then endpoint verification

- **Recording** (`lidar_motion.LiveTracker`, from each stop's sweep to the next stop's; `"lidar_tracking": true` in
  `agent_config.py`): a listener on the LD19 reader (no polling gaps) feeds one low-priority thread. Files per
  segment in `captures/agent/`: `<task>-S<k>-S<k+1>-track.csv` (one row per sweep: seq, start and completion
  time, coverage, complete, `gap_before` = missing sweep IDs, recorded, processed or why skipped, match result
  with the failing check, overlap both ways, tracked pose, keyframe) and `<task>-S<k>-S<k+1>-sweeps.csv.gz` (raw
  sweeps, same columns as the stop CSVs, up to 1800 per segment).
- **Tracking** (`lidar_track.Tracker`): each selected sweep is matched to the current keyframe, starting from the
  last tracked pose (one ICP, 13–30 ms on this Pi). A new keyframe is set after 12 cm, 12° or overlap < 0.85.
  Standing still matches the same keyframe over and over, so no apparent travel builds up (live LD19, 5 s still:
  0.1–0.2 cm). Only the **newest** complete sweep is processed and only after the interval
  `max(0.10 s, p95 match time / 0.30)`, so nothing queues; at the measured times that is every sweep (10 Hz).
  Five failed matches in a row mark tracking **lost**.
- **Endpoint verification** (`lidar_track.verify_endpoint`): the stop's sweep against the previous stop, refined
  from the tracked pose **and** from a bounded coarse search (x/y within 1.0 m in 6 cm steps, yaw over 360° in 5°
  steps, distance-field scoring, 6 distinct candidates each refined with the same ICP checks). The best passing
  candidate is accepted unless another one is nearly as good but differs by > 8 cm or > 8° (ambiguous, so unknown).
  If the direct match fails and tracking held, the sweep is matched to the last tracking keyframe (the recent local
  map) and composed with its tracked pose. Otherwise the stop is **unknown**, and the failing check, value and
  threshold are logged with "[tracked]", "[tracking lost …]" or "[no intermediate tracking]".
  Per segment: `<task>-S<k>-S<k+1>-verify.json` (every attempt) and, in the card, `segment.tracking` (sweeps
  seen and matched, gaps, rate, lost) and `tracked_vs_final`. About 1.0–1.6 s per stop on this Pi (coarse search
  0.8 s).
- Regression pair from the failed hand move: `tests/fixtures/odometry/t032903-db0e/` (S0, S1, S2 only; the 815
  sweeps in between were not saved then). The scans support about 0.78 m, not the 0.30 m on the tape. Both
  matchers keep it **unknown** (ICP convergence 0.00118, needs < 0.0005; overlap 0.64 < 0.65).
- Offline replay of a recorded segment: `.venv/bin/python tools/replay_segment.py captures/lidar_ab/<id>` or
  `--a S1.csv --sweeps <prefix>-sweeps.csv.gz --b S2.csv [--rows]`.

### LiDAR-only A→B test (dashboard)

Map & heading → **LiDAR A→B**. No walker command and no model call. Refused while a task runs, and Start Task
cancels a test in progress.

1. Keep the robot still and click **Capture A**. A is the first complete sweep started after the click; recording
   and tracking start.
2. Move the robot by hand, let go, and click **Capture B**. Tracking stops, and B is the first complete sweep started
   after the click.
3. The verification result shows:
   - the scans overlaid: A blue, B aligned orange, tracked path dashed;
   - displacement in cm, dx/dy and yaw in A's frame (+x = LD19 0° mark);
   - overlap A→B and B→A;
   - ACCEPTED, or UNKNOWN with the failing check, its value and its threshold;
   - the method, the tracking stats and the Pi time.
4. Optionally enter the tape value. It is stored for evaluation only, as `error_cm`.

Files: `captures/lidar_ab/<id>/` A.csv, B.csv, AB-track.csv, AB-sweeps.csv.gz, result.json.

Measured on this Pi 4 (real LD19 + camera, robot still, `tools/odometry_bench.py --still 3`): match 1.06–1.20 s
wall (0.88–0.98 s CPU), fully hidden behind the 1.35–1.46 s camera still; added before the model request: the
sweep wait, 0.13–0.14 s. Stationary estimates: 0.000 m, yaw ≤ 0.2°, overlap 0.99–1.00.

Hand-move check (walker stopped; it uses the real camera, LD19 and Vosk with a fixture goal clip and a mock model,
so no paid call; stop the hub first, as it needs the devices):

```bash
./hub.sh stop
.venv/bin/python tools/odometry_bench.py              # prompts: still, 30 cm forward, turn ~90°, 30 cm; asks for tape values
./launce_blue_bot_agent_server                        # restart the hub afterwards
```

### Command timeline sidebar

The event list has its own scroll area (at least half the sidebar height); the goal, task state and controls stay
above it. The model's input image is a thumbnail (click for the full image); the sensor readings are in the
collapsed **Observation details**. Drag the sidebar's left edge to widen it (double-click resets; remembered per
browser). The list follows the newest events and keeps the latest `Model_Decision()` readable.

## 3D robot view: body pitch, roll and floor contact

The joints are drawn from the measured servo angles (each leg from its own servos). The whole body's orientation
comes from, in order:

1. **walker IMU** while the walker runs (agent bridge `imu.pitch_deg` / `roll_deg`; the deployed walker needs the
   updated bridge re-applied to publish them);
2. **mounted IMU read by the hub** while the walker is stopped (`body_tilt.py`: ISM330DHCX accelerometer, 0.5 s
   mean, the walker's `hardware_config.json imu.sensor_to_robot` calibration and pitch/roll convention; flagged
   MOVING when the window was not still);
3. otherwise **UNKNOWN — drawn upright**, with the reason. **Estimate from feet** (offered only then) tilts the body
   so both soles lie flat; it is labelled ESTIMATED, assumes a stationary pose with both soles flat, and reports how
   far the two soles disagree.

The badge in the view shows pitch (+ = leaning forward) and roll (+ = right side down) in degrees and the source.
Yaw is never drawn. The model's height is set so its lowest sole touches the floor. **Side** shows the lean
(robot front to the right of the screen); **Front** shows the legs.

The hub reads the IMU only while its own servo telemetry holds the servo bus; it closes the IMU before handing the
bus to a starting walker (which claims the bus before opening the IMU), so the walker always finds it free. It is
off in replay, when `imu_enabled` is true (the heading reader owns the IMU) and with
`"body_tilt_from_imu": false` in the sensor settings.

## Dashboard tabs: Robot Dashboard | Hardware Health

Two tabs under the top bar switch the page in place (same browser tab, same URL, no reload). **Robot Dashboard** (the
default) shows the 3D robot, Map & heading, LiDAR and Camera in a 2×2 grid, plus the command timeline. **Hardware
Health** shows the Pi 4 row and the eight servo rows, the threshold legends, Pi history and the alert-sound controls.
Switching only changes what is visible: the hub WebSocket, the operator ping, the camera / LiDAR / servo feeds, the task
and the timeline keep running. The robot panels and the timeline stay laid out (hidden) under Hardware Health, so the
3D view and the timeline's scroll position do not change, and no alert logic runs on a switch, so a switch never beeps.
The critical servo alert banner is above both tabs. While a task is active and Hardware Health is shown, the tab bar
shows the task state and a **Stop Task** button (the same action as in the timeline). A dot on the Hardware Health tab
turns amber or red when something there is yellow or red.

**Pi row.** SoC temperature in the same coloured number + short label cell as the servo temperatures, with Pi 4
thresholds (Raspberry Pi documentation, frequency management and thermal control): green below 70 °C, yellow from 70 °C,
red from 80 °C (the firmware throttles the ARM cores; from 85 °C also the GPU), grey if older than 15 s. The 5 V supply
has no sensor and shows `Not measured` (undervoltage is a firmware flag in Status). The SoC core voltage is shown in
Status as "SoC core voltage … (not the supply)". Missing readings show `Not measured`.

## Servo health (Hardware Health tab)

Per servo: physical joint name and ID, supply voltage (V) and temperature (°C), each with its own colour, a short
reason and its sample age. It works before any task starts.

- **Who reads the bus.** With no walker running, the hub's read-only telemetry owns the servo bus (position about
  10 Hz; temperature and voltage of each servo every ~2 s). When the walker starts, every real bus open in it
  (`ServoReader`, agent bridge v2) first writes `$XDG_RUNTIME_DIR/bluebot/servo bus.request` and waits for the
  `servo bus` lock. The hub sees the request between two servo polls, closes the port, then releases the lock, so
  the two processes never have the port open together. The walker keeps the lock until it exits, and its bridge
  publishes the controller's own samples (`servo_status.json` next to the walker status file, 5 Hz). The panel
  header says who reads the bus. The hub takes the bus back after the walker exits. If the lock is not released
  within 5 s the walker refuses to start, before anything moves. The hub never opens the bus if the installed walker
  lacks the hand-over (for example after restoring an older backup).
- **Levels** (each measurement on its own): green normal; yellow approaching a limit; blue below the preferred
  range; red critical (including critical undervoltage); gray missing or older than 5 s, with its age.

| Measurement | Green | Yellow | Blue | Red | Source |
|---|---|---|---|---|---|
| Temperature (IDs 2–8) | < 50 °C | ≥ 50 °C warm; ≥ 60 °C controller warning | none | ≥ 70 °C (controller SAFETY STOP) | 60/70: V19 `deploy_config.json` safety `temp_warn_c`/`temp_fault_c`; 50: `motor_test.py` `DASH_MAX_TEMP_C` |
| Temperature (ID 1, right ankle) | < 50 °C | ≥ 50 warm; ≥ 55 controller warning | none | ≥ 63 °C | `temp_overrides["1"]` in the same file |
| Supply voltage | 11.1–12.6 V | 9.5–10.0 V (within 0.5 V of the minimum; dashboard margin); 12.6–12.7 V | 10.0–11.1 V (below rated) | < 9.5 V undervoltage; > 12.7 V | 9.5: `vin_min_v`; 12.7: `motor_test.py` `MAX_VIN_V`; 11.1 rated / 9–12.6 V: HTD-35H documentation |

  Missing threshold: no lower temperature limit exists in the controller settings or the HTD-35H documentation
  (temperature is never blue); the documentation lists over-temperature protection without a value. If a source
  file cannot be read, the panel shows the raw value and lists the missing threshold.
- **Red alerts.** A persistent red banner at the top names joint, ID, reading, the threshold crossed and since when.
  **Enable alert sound** (panel header; one click, as browsers require) beeps when a measurement first turns red
  and every 5 s until **Acknowledge sound**; acknowledging keeps the banner. A red servo that stops answering keeps
  its last critical reading, marked **TELEMETRY LOST**, until a fresh reading that is not critical confirms
  recovery. Each red onset is logged once as `Servo_Alert` (inside the running task's timeline, if any).
  The controller's own safety checks are separate and unchanged.

## API (hub, 127.0.0.1:8770)

| Route | Kind | Notes |
|---|---|---|
| `GET /api/robot/state` | browser/HTTP | task, capabilities (model, walker), device owners, walker file paths |
| `GET /api/robot/contract` | browser/HTTP | permitted actions and walker states |
| `GET /api/robot/task/{id}` | browser/HTTP | full task record, also stored in `captures/agent/tasks/` |
| `POST /api/robot/task/start` | control | `{client_id, request_id, mode?}`; `mode` `run` (default) or `propose` (observation-only test); repeated `request_id` returns the same task; 409 if a task is active |
| `GET /api/robot/task/{id}/events` | read | every event of that task (and its children) from the event log, oldest first |
| `GET /api/robot/task/{id}/map` | read | that task's LiDAR map: stops, poses, kinds, route links, map-frame points (raw points for unlocalized stops) |
| `POST /api/robot/task/observe` | control | observation-only test: `{task_id, moved: true/false, note?}`; accepted only while waiting for Observe |
| `POST /api/robot/task/retry_model` | control | observation-only test after a model error: `{task_id}`; one fresh observation + one model request, same goal |
| `POST /api/robot/task/finish_recording` | control | ends the clip now |
| `POST /api/robot/task/record_again` | control | after an empty or unclear transcript |
| `POST /api/robot/task/stop` | control | immediate; idempotent |
| `GET /api/lidar/ab` | read | LiDAR A→B test: state, result, A/B sweeps, points (A, B raw, B aligned), tracked path, files |
| `POST /api/lidar/ab/capture` | control | `{which: "A" \| "B" \| "reset"}`; A refused while a task is active |
| `POST /api/lidar/ab/tape` | control | `{cm}`: evaluation only, never read by the matcher |
| `/ws` | WebSocket | existing status/events feed (now with `lidar_ab`), plus `{"type":"ping","client_id"}` from the page |

Control routes accept only loopback clients with a localhost `Host` (which blocks DNS rebinding), a localhost or absent `Origin`, and an `X-Bluebot-Client` header (so a cross-site request would need a CORS preflight, which is never granted).

| Model action | Pi command (FIFO) | End | Completion evidence |
|---|---|---|---|
| `walk_forward(seconds 3–6)` | `Walk_Forward #<task>-s<n>` | Pi `Stop_and_Stand #…-end` at the bound; walker backstop at 8 s; lease at 3 s | walker reports standing |
| `turn_right()` / `turn_left()` | `Turn_Right` / `Turn_Left #<task>-s<n>` | walker's automatic finish and brake (timeout 45 s) | walker reports standing |
| `take_picture()` | none (hub `Take_Image`) | n/a | saved photo ID |
| `observe()` | none | n/a (at most 2 in a row) | n/a |
| `need_help()` / `goal_complete(evidence)` | none | ends the task | n/a |

The last physical left turn (`logs/ppo_floor_v19_sess_t17p50_20261207_132805.json`) ended in a heading-watchdog SAFETY STOP. `turn_left` is still offered. Remove it with `"allowed_actions"` in `agent.local.json` if you prefer.

## Settings

**First walk trial (machine-local, `agent.local.json`):** `run_max_walks: 1` (Start Task ends as Completed, "Trial
complete", after one Walk_Forward whose standing the walker confirmed; the goal is not evaluated), `walk_seconds:
[3, 3]` (the Pi sends `Stop_and_Stand #<step_id>-end` at 3 s on the walker's segment clock) and `allowed_actions`
without the turns. Remove those three keys to return to the defaults. Checked against the deployed walker code in
`--fake` mode by `tests/test_walk_trial.py`. The V19 controller brakes no earlier than 3 s after a walk starts, so
an operator Stop during the first 3 s is accepted at once but takes effect at 3 s.

Defaults are in `agent_config.py`. Override them in `agent.local.json` (not in git): walker bundle and file paths, walk seconds, limits, operator lease, `lidar_forward_offset_deg` and `min_front_clearance_m`. The front-clearance check is only enforced once the LiDAR offset is set.

**LD19 mounting** (`agent.local.json`: `"lidar_forward_offset_deg": 270`). The value is the raw LD19 bearing
(clockwise, as in the CSVs) at which the robot's front lies. On this robot the 0° mark faces the robot's right, so:

| Robot direction | Raw LD19 bearing |
|---|---|
| front | 270° |
| right | 0° |
| back | 90° |
| left | 180° |

Hand moves confirm it: a forward push shows up as +y in the scanner frame, which is 90° counterclockwise of the
0° mark. This one setting drives:
- the model's LiDAR sectors (front, front-right, …);
- the front-clearance refusal for `walk_forward`;
- the dashboard drawing:
  - the live LiDAR circle is turned so the robot's front is up and its right is to the right, with labels showing
    the raw bearings where those points are drawn;
  - the heading arrows on the LiDAR map and in the A→B test point along the robot's front.

Raw CSV bearings, scan matching, map positions and poses stay in the scanner frame (+x = 0° mark) and are unchanged.

## Replay and tests (no motion, no hardware, no paid calls)

```bash
.venv/bin/python tests/test_agent_replay.py          # 12 scenarios (incl. door_propose, propose_retry, odometry_map), mock walker + fixture sensors + mock model (~3 min)
.venv/bin/python tests/test_gemini_timing.py         # HTTP phase timing against local fake TLS servers (ok, 503, silent, no TLS, refused); dummy key
.venv/bin/python tests/test_sidebar_ui.py            # command timeline layout, thumbnail, details, drag, Retry Gemini / End test (Chromium)
.venv/bin/python tests/test_walk_trial.py            # first walk trial vs the DEPLOYED walker code (--fake): one Walk_Forward, Pi stop, standing, timeout / late reply / Stop
.venv/bin/python tests/test_body_tilt.py             # body pitch/roll math, IMU hand-over (fake spidev), 3D view badge and floor contact (Chromium)
.venv/bin/python tests/test_servo_health.py         # servo levels, red latch, bus hand-over (pty), dashboard banner/sound (Chromium)
.venv/bin/python tests/test_health_tabs.py --live    # Robot Dashboard / Hardware Health tabs on a replay hub; --live also checks the running hub, page only (Chromium)
.venv/bin/python tests/test_walker_bridge.py         # agent against the REAL V19 controller code (--fake, scratch copy)
.venv/bin/python tests/test_lidar_match.py           # regression pairs, ambiguity, tracked moves, live stream, A→B dashboard (~3 min)
.venv/bin/python tools/replay_stack.py turn_picture  # watch it: forward 8790 and open http://localhost:8790/
```

Replays write to `captures/replay/<time>-<scenario>/`, never to your real event history. Fixtures in `tests/fixtures/` are copies of your own captures and are kept out of git.
