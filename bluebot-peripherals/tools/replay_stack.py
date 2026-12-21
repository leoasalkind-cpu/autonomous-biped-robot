#!/usr/bin/env python3
"""Run the whole spoken-task stack on the Pi with NO hardware and NO paid calls, for tests and for viewing.

    .venv/bin/python tools/replay_stack.py turn_picture        # then open http://localhost:8790/ (forward port 8790)
    .venv/bin/python tools/replay_stack.py --list

Starts, in a fresh folder captures/replay/<time>-<scenario>/ (BLUEBOT_CAPTURES; your real event history is untouched):
  * tools/mock_walker.py   labelled MOCK V19 walker (FIFO + bridge status), starting in its Enter-2 walk
  * hub.py                 the real dashboard hub + agent with BLUEBOT_REPLAY fixtures (camera, LiDAR, microphone)
                           and BLUEBOT_GEMINI_MOCK (deterministic replies; no network)
on port 8790 by default, so it never collides with the real hub on 8770.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
PY = str(ROOT / ".venv" / "bin" / "python")

WALK_DONE = {"action": "goal_complete", "seconds": 0, "progress": "yes", "goal_part": "",
             "reason": "The walk ended in a confirmed standing hold.",
             "evidence": "goal_parts_completed: walk forward confirmed by the walker reporting standing; the robot is stopped."}
SCENARIOS = {
    # The first replay requested: "Turn right, take a picture, then stop" (labelled fixture transcript; no such recording exists)
    "turn_picture": {
        "wavs": [{"transcript": "turn right take a picture then stop"}],
        "replies": [
            {"delay_s": 0.8, "reply": {"action": "turn_right", "seconds": 0, "progress": "unknown", "goal_part": "turn right",
                                       "reason": "Goal starts with a right turn; walker is standing.", "evidence": ""}},
            {"delay_s": 0.8, "reply": {"action": "take_picture", "seconds": 0, "progress": "yes", "goal_part": "take a picture",
                                       "reason": "Turn right is confirmed complete; next part is the picture.", "evidence": ""}},
            {"delay_s": 0.8, "reply": {"action": "goal_complete", "seconds": 0, "progress": "yes", "goal_part": "",
                                       "reason": "Turn and picture are confirmed; robot is standing.",
                                       "evidence": "goal_parts_completed: turn right (walker reported standing), take a picture "
                                                   "(Take_Image returned a saved photo ID); walker phase standing = stopped."}}]},
    # Real audio through the real Vosk path; one bounded walk; confirmed stand; second observation; goal complete
    "walk_stop": {
        "wavs": ["walk_forward_then_stop.wav"],
        "replies": [
            {"delay_s": 0.5, "reply": {"action": "walk_forward", "seconds": 3.5, "progress": "unknown", "goal_part": "walk forward",
                                       "reason": "Goal asks to walk forward; robot is standing.", "evidence": ""}},
            {"delay_s": 0.5, "reply": WALK_DONE}]},
    # Empty audio first: the Pi asks for another recording
    "empty_then_walk": {"wavs": ["silence.wav", "walk_forward_then_stop.wav"],
                        "replies": [{"delay_s": 0.2, "reply": {"action": "walk_forward", "seconds": 3, "progress": "unknown",
                                                               "goal_part": "walk forward", "reason": "Goal asks to walk.", "evidence": ""}},
                                    {"delay_s": 0.2, "reply": WALK_DONE}]},
    # The real 2026-12-07 13:28 outcome: Turn_Left -> heading watchdog SAFETY STOP (mock walker reproduces the text)
    "safety_turn_left": {"wavs": [{"transcript": "turn left then stop"}], "walker": ["--safety-on", "Turn_Left"],
                         "replies": [{"delay_s": 0.2, "reply": {"action": "turn_left", "seconds": 0, "progress": "unknown",
                                                                "goal_part": "turn left", "reason": "Goal is a left turn.", "evidence": ""}},
                                     {"delay_s": 0.2, "reply": WALK_DONE}]},
    # Model reply delayed 6 s; the test stops the task meanwhile
    "slow_model": {"wavs": ["walk_forward_then_stop.wav"],
                   "replies": [{"delay_s": 6.0, "reply": {"action": "walk_forward", "seconds": 3, "progress": "unknown",
                                                          "goal_part": "walk forward", "reason": "late", "evidence": ""}}]},
    # A long walk, during which the test drops the operator's connection
    "long_walk": {"wavs": ["walk_forward_then_stop.wav"],
                  "replies": [{"delay_s": 0.2, "reply": {"action": "walk_forward", "seconds": 6, "progress": "unknown",
                                                         "goal_part": "walk forward", "reason": "Goal asks to walk.", "evidence": ""}},
                              {"delay_s": 0.2, "reply": WALK_DONE}]},
    # Observation-only door test (Start Observation Test): no walker process at all, as with the bridge unapplied.
    # Step 1 proposes a turn; the operator moves the robot by hand; step 2 asks for help (alignment finer than 90°);
    # step 3 fails on a rate limit (one attempt only, no retry) and the task keeps waiting for Observe.
    "door_propose": {"no_walker": True, "mode": "propose",
                     "wavs": [{"transcript": "walk to the door and stop thirty centimeters in front of it"}],
                     "replies": [
                         {"delay_s": 0.5, "reply": {"action": "turn_right", "seconds": 0, "progress": "unknown",
                                                    "goal_part": "walk to the door",
                                                    "reason": "Door edge visible at the right of the frame.", "evidence": ""}},
                         {"delay_s": 0.5, "reply": {"action": "need_help", "seconds": 0, "progress": "unknown", "goal_part": "",
                                                    "reason": "Door slightly left of centre; a 90° turn would overshoot.",
                                                    "evidence": ""}},
                         {"delay_s": 0.1, "error": "rate_limited"}]},
    # Observation test recovery: a timeout, Retry Gemini -> proposal; a 503, Retry Gemini with a slow reply -> End test
    # while it is pending (the late reply must be discarded, never shown)
    "propose_retry": {"no_walker": True, "mode": "propose",
                      "wavs": [{"transcript": "take a picture and walk forward one meter"}],
                      "replies": [
                          {"delay_s": 0.4, "error": "timeout"},
                          {"delay_s": 0.4, "reply": {"action": "take_picture", "seconds": 0, "progress": "unknown",
                                                     "goal_part": "take a picture", "reason": "Room ahead is visible.",
                                                     "evidence": ""}},
                          {"delay_s": 0.2, "error": "model_unavailable"},
                          {"delay_s": 4.0, "reply": {"action": "walk_forward", "seconds": 3, "progress": "unknown",
                                                     "goal_part": "walk forward one meter", "reason": "LATE REPLY",
                                                     "evidence": ""}}]},
    # Same mode with a dispatch-capable (mock) walker standing: proposals must still never reach the walker
    "propose_with_walker": {"mode": "propose", "walker": ["--start", "standing"],
                            "wavs": [{"transcript": "walk to the door and stop thirty centimeters in front of it"}],
                            "replies": [{"delay_s": 0.3, "reply": {"action": "walk_forward", "seconds": 3, "progress": "unknown",
                                                                   "goal_part": "walk to the door",
                                                                   "reason": "Door straight ahead.", "evidence": ""}},
                                        {"delay_s": 0.3, "reply": {"action": "turn_left", "seconds": 0, "progress": "unknown",
                                                                   "goal_part": "walk to the door",
                                                                   "reason": "Door to the left.", "evidence": ""}}]},
    # LiDAR odometry + task map, observation test, no walker. The test "moves the robot by hand" by writing the
    # replay scanner pose (rt/pose.json): 30 cm forward, 90° turn in place, 30 cm in the new heading (an L), a 2.5 m
    # jump that must be rejected, a return near S3 that must relocalize, then Stop Task during a scan match.
    "odometry_map": {"no_walker": True, "mode": "propose", "pose_file": True,
                     "wavs": [{"transcript": "walk to the door and stop thirty centimeters in front of it"}],
                     "replies": [{"delay_s": 0.1, "reply": {"action": "observe", "seconds": 0, "progress": "unknown", "goal_part": "",
                                                            "reason": "Waiting for the operator to reposition.", "evidence": ""}}] * 9},
    "rate_limited": {"wavs": ["walk_forward_then_stop.wav"], "replies": [{"delay_s": 0.1, "error": "rate_limited"}]},
    "bad_reply": {"wavs": ["walk_forward_then_stop.wav"],
                  "replies": [{"delay_s": 0.1, "reply": {"action": "walk_forward", "seconds": 30, "progress": "unknown",
                                                         "goal_part": "walk forward", "reason": "too long", "evidence": ""}}]},
}


def prepare(scenario, port, base=None, walker_args=(), agent_extra=None):
    spec = SCENARIOS[scenario]
    run = Path(base or ROOT / "captures" / "replay" / f"{time.strftime('%Y%m%d-%H%M%S')}-{scenario}")
    run.mkdir(parents=True, exist_ok=True)
    (run / "settings.json").write_text(json.dumps({"dashboard_port": port, "servo_port": None, "imu_enabled": False,
                                                   "lidar_port": None, "_note": "replay: no hardware"}))
    rt = run / "rt"
    rt.mkdir(exist_ok=True)
    (run / "replay.json").write_text(json.dumps({"image": str(FIX / "scene.jpg"), "lidar_csv": str(FIX / "scan.csv"),
                                                 "wavs": [w if isinstance(w, dict) else str(FIX / w) for w in spec["wavs"]],
                                                 **({"lidar_pose_file": str(rt / "pose.json")} if spec.get("pose_file") else {})}))
    (run / "model.json").write_text(json.dumps({"replies": spec["replies"]}, indent=1))
    (run / "agent.json").write_text(json.dumps({"walker_fifo": str(rt / "cmd.fifo"), "walker_status": str(rt / "walker_status.json"),
                                                "walker_heartbeat": str(rt / "heartbeat"), "operator_lease_s": 4.0,
                                                **(agent_extra or {}), "_note": "replay run"}))
    env = dict(os.environ, BLUEBOT_CAPTURES=str(run), BLUEBOT_SETTINGS=str(run / "settings.json"),
               BLUEBOT_REPLAY=str(run / "replay.json"), BLUEBOT_AGENT_CONFIG=str(run / "agent.json"),
               BLUEBOT_GEMINI_MOCK=str(run / "model.json"), BLUEBOT_EVENT_SOURCE="", PYTHONUNBUFFERED="1")
    env.pop("GEMINI_API_KEY", None)                    # a replay can never reach Google
    walker = [PY, str(ROOT / "tools" / "mock_walker.py"), "--status", str(rt / "walker_status.json"), "--fifo", str(rt / "cmd.fifo"),
              "--heartbeat", str(rt / "heartbeat"), *spec.get("walker", []), *walker_args]
    return run, env, walker


def start(scenario, port=8790, base=None, walker_args=(), agent_extra=None):
    run, env, walker_cmd = prepare(scenario, port, base, walker_args, agent_extra)
    logs = {"walker": open(run / "mock_walker.log", "w"), "hub": open(run / "hub.log", "w")}
    walker = None if SCENARIOS[scenario].get("no_walker") else \
        subprocess.Popen(walker_cmd, cwd=ROOT, env=env, stdout=logs["walker"], stderr=subprocess.STDOUT)
    hub = subprocess.Popen([PY, "-u", str(ROOT / "hub.py")], cwd=ROOT, env=env, stdout=logs["hub"], stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    for _ in range(150):
        try:
            with urllib.request.urlopen(url + "/api/robot/state", timeout=1) as reply:
                json.loads(reply.read())
                break
        except Exception:  # noqa: BLE001
            if hub.poll() is not None:
                raise RuntimeError("replay hub exited: " + (run / "hub.log").read_text()[-2000:])
            time.sleep(0.2)
    else:
        raise RuntimeError("replay hub did not become ready")
    return {"run": run, "url": url, "walker": walker, "hub": hub, "logs": logs}


def stop(stack):
    for name in ("hub", "walker"):
        p = stack[name]
        if p is not None and p.poll() is None:
            p.send_signal(signal.SIGINT if name == "hub" else signal.SIGTERM)
            try:
                p.wait(8)
            except subprocess.TimeoutExpired:
                p.kill()
    for f in stack["logs"].values():
        f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario", nargs="?", default="turn_picture")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list or a.scenario not in SCENARIOS:
        print("scenarios: " + ", ".join(SCENARIOS))
        return
    stack = start(a.scenario, a.port)
    print(f"REPLAY '{a.scenario}' running (mock walker, fixture sensors, mock model; nothing moves).\n"
          f"  records: {stack['run']}\n"
          f"  On a Mac:  ssh -N -L {a.port}:127.0.0.1:{a.port} <pi-ssh-target>   then open http://localhost:{a.port}/\n"
          f"  Press {'Start Observation Test' if SCENARIOS[a.scenario].get('mode') == 'propose' else 'Start Task'} in the "
          f"right-hand card (then Finish Recording, or wait 10 s). Ctrl+C here to end.", flush=True)
    try:
        while stack["hub"].poll() is None:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stop(stack)


if __name__ == "__main__":
    main()
