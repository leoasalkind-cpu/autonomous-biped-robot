#!/usr/bin/env python3
"""Hand-moved LiDAR odometry bench on the REAL robot sensors, through the real task loop (walker stopped; nothing moves).

    ./launce_blue_bot_agent_server --stop         # or ./hub.sh stop: this bench IS the hub while it runs (same port 8770)
    .venv/bin/python tools/odometry_bench.py          # guided: still, 30 cm by hand, ~90° turn in place, 30 cm again
    .venv/bin/python tools/odometry_bench.py --still 2   # unattended: baseline + 2 stationary stops (timing / noise floor)

It runs hub.py in this process with its real camera and LD19, real Vosk, the real observation-test loop
(agent_task) and the real scan matching. Two things are substituted, and labelled everywhere:
  * the goal: a fixture clip (tests/fixtures/walk_forward_then_stop.wav, real Vosk), since nobody speaks;
  * the model: a deterministic MOCK ("observe"), so no paid call is made.
Open http://localhost:8770/ on a Mac (usual SSH forward) to watch the LiDAR map and the timeline meanwhile.
Records go to captures/odometry_bench/<time>/ (not your normal event history). The report (JSON + table) lists,
per stop: what you did, your tape value, the estimate (or unknown + reason), the map pose and the timing.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "captures" / "odometry_bench" / time.strftime("%Y%m%d-%H%M%S")
FIXTURE = ROOT / "tests" / "fixtures" / "walk_forward_then_stop.wav"
PROTOCOL = [
    ("still", "Leave the robot exactly where it is (stationary check).", None),
    ("hand", "Move the robot 30 cm forward by hand to the next floor mark, WITHOUT rotating it.", "distance"),
    ("hand", "Turn the robot about 90° in place by hand (keep its centre on the mark).", "turn"),
    ("hand", "Move the robot 30 cm forward by hand again (along its new heading).", "distance"),
]


def setup_env(n_replies):
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "model.json").write_text(json.dumps({"replies": [
        {"delay_s": 0.0, "reply": {"action": "observe", "seconds": 0, "progress": "unknown", "goal_part": "",
                                   "reason": "Bench: waiting for the operator's hand move.", "evidence": ""}}] * n_replies}))
    os.environ.update(BLUEBOT_CAPTURES=str(RUN), BLUEBOT_GEMINI_MOCK=str(RUN / "model.json"),
                      BLUEBOT_SETTINGS=str(ROOT / "sensors.agent.local.json"))
    os.environ.pop("GEMINI_API_KEY", None)
    os.environ.pop("BLUEBOT_REPLAY", None)


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:8770" + path, timeout=10) as r:
        return json.loads(r.read())


def wait(pred, timeout):
    end, task = time.time() + timeout, None
    while time.time() < end:
        task = get("/api/robot/state")["task"]
        if task and pred(task):
            return task
        time.sleep(0.1)
    return task


def ask(prompt, unattended):
    if unattended:
        return ""
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def drive(args, hub_mod, server):
    sys.path.insert(0, str(ROOT / "tests"))
    sys.path.insert(0, str(ROOT / "tools"))
    from test_agent_replay import Browser
    for _ in range(200):
        try:
            get("/api/robot/state")
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    hub_mod.agent.source = "Pi agent (hub) [BENCH: fixture goal clip, MOCK model]"
    plan = [("still", "Leave the robot where it is (stationary check).", None)] * args.still if args.still else PROTOCOL
    unattended = bool(args.still)
    op = Browser("http://127.0.0.1:8770", "odometry-bench")
    rows = []
    try:
        time.sleep(1.0)
        print("\nBENCH  real camera + LD19 + Vosk + scan matching; goal from a FIXTURE clip; MOCK model (no paid call).")
        ask("Place the robot on the first floor mark and keep it still. Press Enter to capture the baseline S0… ", unattended)
        _, task = op.post("/api/robot/task/start", {"request_id": f"bench-{time.time():.0f}", "mode": "propose"})
        tid = task["task_id"]
        t = wait(lambda x: x["state"] == "awaiting_observe" or x["state"] in ("failed", "stopped", "needs_help"), 60)
        if t["state"] != "awaiting_observe":
            raise SystemExit(f"Task ended early: {t.get('outcome')}")
        base = t["odometry"]["baseline"]
        print(f"  S0 baseline: {'sweep #' + str(base['sweep']['seq']) if base['captured'] else 'NOT captured: ' + str(base.get('why'))}")
        for n, (kind, instruction, measure) in enumerate(plan, start=2):
            ask(f"\nStop S{n - 1}: {instruction}\n  Press Enter when the robot is still again… ", unattended)
            tape = ""
            if measure == "distance":
                tape = ask("  Tape: centre-to-centre distance moved (m, Enter to skip): ", unattended)
            elif measure == "turn":
                tape = ask("  Measured turn (deg, counterclockwise positive; Enter to skip): ", unattended)
            op.post("/api/robot/task/observe", {"task_id": tid, "moved": kind == "hand", "note": instruction[:120]})
            t = wait(lambda x: (x["state"] == "awaiting_observe" and len(x["steps"]) == n) or x["state"] in ("failed", "stopped"), 60)
            step = t["steps"][-1]
            o, tm = step.get("odometry") or {}, step.get("timing") or {}
            obs = json.loads(Path(get(f"/api/robot/task/{tid}")["steps"][-1]["observation"]["json"]).read_text())
            seg = o.get("segment") or {}
            row = {"stop": f"S{n - 1}", "did": instruction, "tape": tape or None, "status": seg.get("status"),
                   "displacement_m": seg.get("displacement_m"), "yaw_deg_ccw": seg.get("yaw_deg_ccw"),
                   "overlap": seg.get("overlap_fraction"), "reason": seg.get("reason"), "pose": o.get("pose"),
                   "pose_why": o.get("pose_why"), "sweeps": f"#{seg.get('from_sweep', {}).get('seq')}→#{seg.get('to_sweep', {}).get('seq')}",
                   "sweep_wait_s": tm.get("sweep_wait_s"), "match_s": tm.get("match_s"), "match_cpu_s": tm.get("match_cpu_s"),
                   "camera_s": obs["camera"].get("capture_s"), "match_after_camera_s": tm.get("match_wait_after_camera_s"),
                   "odometry_added_s": tm.get("odometry_added_s"), "stop_to_model_request_s": tm.get("stop_to_model_request_s")}
            rows.append(row)
            print("  " + (o.get("text") or "no odometry") + (f" · tape {tape}" if tape else ""))
            if o.get("pose"):
                p = o["pose"]
                print(f"  map pose S{n - 1}: ({p['x']:+.3f}, {p['y']:+.3f}) m, {p['yaw_deg']:+.1f}°")
            print(f"  timing: sweep wait {row['sweep_wait_s']} s · match {row['match_s']} s (cpu {row['match_cpu_s']}) · camera "
                  f"{row['camera_s']} s · match left after camera {row['match_after_camera_s']} s · added before the model "
                  f"{row['odometry_added_s']} s · stop→model request {row['stop_to_model_request_s']} s")
        op.post("/api/robot/task/stop", {"task_id": tid})
        report = {"task_id": tid, "run": str(RUN), "substituted": ["goal: fixture clip " + FIXTURE.name, "model: MOCK"],
                  "map": get(f"/api/robot/task/{tid}/map"), "rows": rows}
        (RUN / "report.json").write_text(json.dumps(report, indent=1))
        print(f"\nReport: {RUN / 'report.json'}  (map: captures/odometry_bench/{RUN.name}/agent/{tid}-map.json)")
        if not unattended:
            ask("Press Enter to stop the bench (the dashboard stays up until then)… ", False)
    finally:
        op.close()
        server.should_exit = True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--still", type=int, default=0, help="unattended: this many stationary stops after the baseline")
    args = ap.parse_args()
    if not FIXTURE.exists():
        raise SystemExit(f"missing fixture {FIXTURE}")
    setup_env((args.still or len(PROTOCOL)) + 2)
    sys.path.insert(0, str(ROOT))
    import devices
    import hub as hub_mod
    import replay as replay_mod
    import uvicorn
    hub_mod.mic_factory = lambda max_s: replay_mod.ReplayMic(max_s, [str(FIXTURE)])   # labelled fixture goal clip
    try:
        lock = devices.acquire("hub", None, "Blue-Bot hub (odometry bench)")
    except devices.DeviceBusy as exc:
        raise SystemExit(f"The hub is running ({exc}). Stop it first: ./hub.sh stop") from None
    server = uvicorn.Server(uvicorn.Config(hub_mod.app, host="127.0.0.1", port=8770, log_level="warning", access_log=False,
                                           ws="websockets-sansio"))
    threading.Thread(target=drive, args=(args, hub_mod, server), daemon=True).start()
    try:
        server.run()
    finally:
        lock.release()


if __name__ == "__main__":
    main()
