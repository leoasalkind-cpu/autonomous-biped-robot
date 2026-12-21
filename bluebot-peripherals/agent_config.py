"""Settings for the spoken-task agent (Pi side). Defaults here; overrides in agent.local.json
(machine-local, not in git) or the file named by BLUEBOT_AGENT_CONFIG (used by replay runs).

Walker policy selection lives here (walker_bundle), separate from the per-step actions the model chooses.
Without walker_launch the agent never launches, homes, powers or selects a walker: the operator starts the walker in a
terminal. With walker_launch "dashboard" the hub launches the configured walker (walker_session.py), but homing and
standing still need the operator's own dashboard clicks; the walker runs every check and watchdog itself.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from devices import LOCK_DIR as _RUNTIME_BLUEBOT   # noqa: E402  same runtime-dir rule as the device locks

RUNTIME = _RUNTIME_BLUEBOT / "agent"

DEFAULTS = {
    # walker (policy selection and the bridge files; the walker must be launched with the same paths)
    "walker_bundle": "v19_sess_t17p50",
    "walker_bundle_sha256": None,      # optional pin: the walker's actor sha256 (its status file reports it); null = name only
    "walker_dir": os.environ.get("BLUEBOT_WALKER_DIR") or str(Path.home() / "bluebot_walk_v13_ism330"),  # servo limits source
    "walker_fifo": str(Path.home() / "bluebot_commands.fifo"),   # the walker's own default (bluebot_deploy/commands.py)
    "walker_status": str(RUNTIME / "walker_status.json"),
    "walker_heartbeat": str(RUNTIME / "agent_heartbeat"),
    "walker_max_walk_s": 8.0,          # walker-side backstop (BLUEBOT_AGENT_MAX_WALK_S)
    "walker_heartbeat_s": 3.0,         # walker-side lease (BLUEBOT_AGENT_HEARTBEAT_S)
    "walker_status_stale_s": 1.5,
    # dashboard-only trial (2026-12-09): "dashboard" = Start Task launches ONE walker process itself (walker_session.py) when
    # no walker is running, and the operator's dashboard clicks replace Enter 1 / Enter 2 / Ctrl+C. null = the operator
    # launches the walker in a terminal (the walker running in a terminal always keeps that workflow).
    "walker_launch": None,
    "walker_python": "python3",
    "walker_cover": "both",
    "walker_mass_kg": 1.839,
    "walker_session_s": 150.0,
    "walker_floor_speed": 0.025,
    "walker_extra_args": [],           # tests only, e.g. ["--fake"]
    "walker_setup_wait_s": 330.0,      # hub-side ceiling for one setup step (the walker's own limits are 300 s / 90 s)
    "walker_exit_wait_s": 120.0,       # after End Session / a stop: homing, torque-off read-back, log and plot
    "walker_abort_kill_s": 20.0,       # Abort: SIGTERM (as Ctrl+C); still alive this long after -> SIGKILL
    # actions
    "allowed_actions": ["walk_forward", "turn_left", "turn_right", "take_picture", "observe", "need_help", "goal_complete"],
    "walk_seconds": [3.0, 6.0],        # V19 brakes no earlier than 3 s after a walk starts
    "walk_speed_m_s": 0.025,           # the walker's commanded speed (launcher: --floor-speed 0.025). Told to the model for
                                       # planning walk time only; the walker model sets the speed, the model never does
    "hallway_context_dir": None,       # 2026-12-13: hallway layout + goal folder (null = new_agent_context_files/; a missing
                                       # context.json = no hallway block, as before)
    "turn_timeout_s": 45.0,            # V19 turn: 12 s profile + K3 finish (T_max ~32 s) + brake + standing
    "stand_timeout_s": 15.0,
    "walker_wait_s": 180.0,            # 2026-12-13: Start Task records the goal first; if no walker session is running yet,
                                       # wait this long for the user to start one (Enter 1 / Enter 2) and reach the standing
                                       # hold before the first model call, so the walker is not standing through the
                                       # recording and transcription. 0 = old behaviour (no wait; dispatch disabled)
    # task limits
    "recording_max_s": 10,
    "recording_attempts": 3,
    "recording_wait_s": 120.0,         # how long a "record again" request waits for the operator
    "max_steps": 8,
    "run_max_walks": None,             # Start Task: end the task (completed, "trial complete") after this many confirmed
                                       # Walk_Forward segments; null = no limit (the model decides when the goal is met)
    "max_task_s": 300.0,
    "max_observe_only": 2,
    "max_no_progress": 3,
    "operator_lease_s": 5.0,           # the operator's browser must be seen this recently
    "observation_max_age_s": 30.0,
    # observation-only test (Start Observation Test): proposals only, the operator repositions the robot by hand
    "propose_max_steps": 20,
    "propose_max_task_s": 1800.0,
    # sensors
    "lidar_tracking": True,            # record + track intermediate sweeps between stops (lidar_motion)
    "lidar_forward_offset_deg": None,  # LiDAR angle of the robot's front; null = not calibrated (sectors stay in the sensor frame)
    "min_front_clearance_m": 0.4,      # only enforced when lidar_forward_offset_deg is set
    "camera_model_px": 1024,
    "map_image_to_model": True,        # 2026-12-13: send the task map with the traced path as a second image each step
    "observation_camera": "preview",   # per-step image: "preview" = the live 1024x768 frame (light); "still" = a full-resolution
                                       # still (1.9 s of heavy work that stalled the walker's servo loop on 2026-12-11)
    # model (the key itself is only ever read from the environment: GEMINI_API_KEY)
    # 2026-12-08: with the free-tier key the saved request t145336-36df-s1 timed out at 30 s on gemini-3.6-flash and
    # gemini-3.5-flash; gemini-3.5-flash-lite with minimal thinking returned a valid proposal in 11.6 s.
    "gemini_model": "gemini-3.5-flash-lite",   # Start Task (null = GEMINI_MODEL, else gemini-3.6-flash)
    "gemini_thinking": "minimal",      # Start Task: minimal | low | medium | high | null (model default)
    "gemini_timeout_s": 30.0,          # one overall deadline per request (both modes)
    # Observation Test (propose mode) has its own client settings
    "propose_gemini_model": "gemini-3.5-flash-lite",
    "propose_gemini_thinking": "minimal",   # minimal | low | medium | high | null (model default)
}


def config_file():
    override = os.environ.get("BLUEBOT_AGENT_CONFIG")
    return Path(override).resolve() if override else ROOT / "agent.local.json"


def load():
    cfg = dict(DEFAULTS)
    path = config_file()
    if path.exists():
        data = json.loads(path.read_text())
        unknown = sorted(set(data) - set(DEFAULTS) - {"_note"})
        if unknown:
            raise ValueError(f"{path.name}: unknown settings {unknown}")
        cfg.update({k: v for k, v in data.items() if k != "_note"})
    cfg["config_file"] = str(path) if path.exists() else None
    return cfg
