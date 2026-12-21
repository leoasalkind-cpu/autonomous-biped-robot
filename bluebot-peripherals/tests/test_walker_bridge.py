#!/usr/bin/env python3
"""The agent against the REAL V19 session controller code (no hardware, nothing moves).

    .venv/bin/python tests/test_walker_bridge.py [/home/leo/bluebot_walk_v13_ism330]

Copies the walker (code + the configured walker_bundle only, agent.local.json; default v19_sess_t17p50) to a scratch folder and runs its own --fake rehearsal
there (simulated bus and IMU; the existing test suites use the same mode), so no log is ever written into the
deployed walker's logs/ (the floor gate reads those). If the deployed walker already has the bridge, the test checks
that its installed module is identical to walker_bridge/agent_bridge.py and runs it as installed; otherwise it
applies walker_bridge/apply_bridge.py to the copy. The replay hub + agent then:
  1. attaches: the session walks from "Enter 2" -> the agent sends Stop_and_Stand and waits for standing
  2. runs the walk_stop task (real Vosk transcript, mock model): Walk_Forward 3.5 s, Pi-enforced stop, standing
  3. walker-side lease: a Walk_Forward with no agent heartbeat is stopped by the walker itself ('agent-lost')
  2b. Start Observation Test with the walker standing and dispatch available: proposals only, ZERO walker commands
  4. walker-side bound: with the heartbeat kept fresh and no stop sent, the walker stops at BLUEBOT_AGENT_MAX_WALK_S ('agent-bound')
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import replay_stack as rs  # noqa: E402
from test_agent_replay import Browser, check, get, wait_task, RESULTS  # noqa: E402

WALKER = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/leo/bluebot_walk_v13_ism330")
sys.path.insert(0, str(ROOT))
import agent_config  # noqa: E402
_LIVE = agent_config.load()
BUNDLE = _LIVE["walker_bundle"]                       # the bundle this machine's hub is configured for
BUNDLE_SHA = _LIVE.get("walker_bundle_sha256")        # its pinned actor sha256 (None = name only)
HUB_PIN = {"walker_bundle": BUNDLE, "walker_bundle_sha256": BUNDLE_SHA}


def copy_walker(dest):
    dest.mkdir(parents=True)
    for p in WALKER.glob("*.py"):
        shutil.copy2(p, dest)
    for p in WALKER.glob("*.json"):
        shutil.copy2(p, dest)
    shutil.copytree(WALKER / "bluebot_deploy", dest / "bluebot_deploy", ignore=shutil.ignore_patterns("__pycache__"))
    (dest / "artifacts" / "walkers").mkdir(parents=True)
    for p in (WALKER / "artifacts").glob("*.*"):
        shutil.copy2(p, dest / "artifacts")
    shutil.copytree(WALKER / "artifacts" / "walkers" / BUNDLE, dest / "artifacts" / "walkers" / BUNDLE)
    shutil.copy2(WALKER / "artifacts" / "walkers" / "verification.json", dest / "artifacts" / "walkers")
    (dest / "logs").mkdir()


def status(rt):
    return json.loads((rt / "walker_status.json").read_text())


def wait_status(rt, pred, timeout):
    end = time.time() + timeout
    while time.time() < end:
        try:
            s = status(rt)
            if pred(s):
                return s
        except (OSError, ValueError):
            pass
        time.sleep(0.05)
    return status(rt)


def main():
    scratch = Path(tempfile.mkdtemp(prefix="walker_bridge_", dir=os.environ.get("TMPDIR")))
    copy = scratch / "walker"
    copy_walker(copy)
    installed = WALKER / "bluebot_deploy" / "agent_bridge.py"
    if installed.exists() and installed.read_bytes() == (ROOT / "walker_bridge" / "agent_bridge.py").read_bytes():
        check("deployed walker has the bridge installed; its module is identical to walker_bridge/agent_bridge.py", True)
    else:
        print("   (deployed walker has no bridge or an older one: testing walker_bridge applied to the scratch copy)")
        out = subprocess.run([sys.executable, str(ROOT / "walker_bridge" / "apply_bridge.py"), "--apply", "--no-backup", str(copy)],
                             capture_output=True, text=True)
        check("bridge applies cleanly to a copy of the deployed walker", out.returncode == 0, out.stdout.strip().splitlines()[-1])
    run, env, _ = rs.prepare("walk_stop", 8790, agent_extra=HUB_PIN)
    model = json.loads((run / "model.json").read_text())        # walk_stop's two replies, then two observation-test proposals
    model["replies"] += [
        {"delay_s": 0.3, "reply": {"action": "walk_forward", "seconds": 3, "progress": "unknown", "goal_part": "walk forward",
                                   "reason": "Path ahead looks clear.", "evidence": ""}},
        {"delay_s": 0.3, "reply": {"action": "turn_right", "seconds": 0, "progress": "unknown", "goal_part": "",
                                   "reason": "Proposal only.", "evidence": ""}}]
    (run / "model.json").write_text(json.dumps(model, indent=1))
    rt = run / "rt"
    wenv = dict(os.environ, BLUEBOT_CMD_FIFO=str(rt / "cmd.fifo"), BLUEBOT_AGENT_STATUS=str(rt / "walker_status.json"),
                BLUEBOT_AGENT_HEARTBEAT=str(rt / "heartbeat"), BLUEBOT_AGENT_MAX_WALK_S="8", BLUEBOT_AGENT_HEARTBEAT_S="3")
    wlog = open(run / "walker.log", "w")
    walker = subprocess.Popen(["python3", "ppo_suspended_test.py", "--fake", "--walker", BUNDLE, "--seconds", "110", "--command", "0.025"],
                              cwd=copy, env=wenv, stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    hlog = open(run / "hub.log", "w")
    hub = subprocess.Popen([rs.PY, "-u", str(ROOT / "hub.py")], cwd=ROOT, env=env, stdout=hlog, stderr=subprocess.STDOUT)
    try:
        s = wait_status(rt, lambda s: s.get("state") == "running", 40)
        check("real walker publishes live status (fake hardware, rehearsal)", s.get("state") == "running" and s.get("fake")
              and s.get("walker") == BUNDLE, f"phase {s.get('phase')} session_t {s.get('session_t')}")
        try:
            sv = json.loads((rt / "servo_status.json").read_text())
        except (OSError, ValueError):
            sv = {}
        fresh = [k for k, v in (sv.get("servos") or {}).items()
                 if v.get("temp_c") is not None and v.get("vin_v") is not None and time.time() - sv.get("wall_ts", 0) < 2]
        check("walker publishes its own servo temperature / voltage samples (bridge v2; fake port, labelled fake)",
              len(fresh) == 8 and sv.get("fake") is True, f"IDs {sorted(fresh)} · e.g. ID 1 {sv.get('servos', {}).get('1')}")
        url = "http://127.0.0.1:8790"
        for _ in range(100):
            try:
                get(url, "/api/robot/state")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        a = Browser(url, "tabA")
        time.sleep(1.0)
        code, task = a.post("/api/robot/task/start", {"request_id": "rw-1"})
        final = wait_task(url, lambda t: t["state"] in ("completed", "stopped", "failed", "needs_help"), 90)
        full = get(url, f"/api/robot/task/{task['task_id']}")
        check("task completed against the real V19 controller code", final["state"] == "completed", str(final["outcome"]))
        segs = status(rt)
        cmds = [(c["command"], c["source"], c["accepted"]) for c in segs["commands"]]
        tid = task["task_id"]
        check("walker recorded hold stop, the walk and the Pi-enforced stop with the agent IDs",
              ("Stop_and_Stand", f"agent#{tid}-hold", True) in cmds and ("Walk_Forward", f"agent#{tid}-s1", True) in cmds
              and ("Stop_and_Stand", f"agent#{tid}-s1-end", True) in cmds, str(cmds))
        o = full["steps"][0]["outcome"]
        check("walk segment walked the requested 3.5 s (segment clock) and stood", 3.4 <= (o["walked_s"] or 0) <= 3.7
              and o["result"] == "standing confirmed", f"walked {o['walked_s']} s, {o['timeline']}")
        # 2b. observation-only test against the standing, dispatch-capable real controller: zero walker commands
        before = status(rt)
        check("walker standing with dispatch available before the observation test",
              before.get("phase") == "standing" and get(url, "/api/robot/state")["capabilities"]["walker"]["available"])
        fifo_before = (run / "walker.log").read_text().count("received")
        _, ptask = a.post("/api/robot/task/start", {"request_id": "rw-propose", "mode": "propose"})
        pid = ptask["task_id"]
        a.post("/api/robot/task/finish_recording", {"task_id": pid})
        p1 = wait_task(url, lambda t: t["state"] == "awaiting_observe" or t["state"] in ("completed", "stopped", "failed", "needs_help"), 60)
        a.post("/api/robot/task/observe", {"task_id": pid, "moved": False})
        p2 = wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == 2) or t["state"] in ("stopped", "failed"), 60)
        a.post("/api/robot/task/stop", {"task_id": pid})
        wait_task(url, lambda t: t["state"] in ("completed", "stopped", "failed", "needs_help"), 10)
        time.sleep(0.5)
        after = status(rt)
        props = [s.get("decision", {}).get("action") for s in p2["steps"]]
        new_cmds = after["commands"][len(before["commands"]):]
        check("Start Observation Test: walk_forward and turn_right proposed, ZERO walker commands recorded by the controller",
              props == ["walk_forward", "turn_right"] and new_cmds == [] and after.get("phase") == "standing",
              f"proposals {props}, new controller commands {new_cmds}")
        pev = [e for e in get(url, f"/api/robot/task/{pid}/events")]
        check("... and no Pi_Command / Stand_Hold event; the walker log shows no new command line",
              not {"Pi_Command", "Stand_Hold", "Walker_Outcome"} & {e["procedure"] for e in pev}
              and (run / "walker.log").read_text().count("received") == fifo_before)
        a.close()
        # 3. lease: no heartbeat is touched (no active task), the walker stops an agent walk on its own
        time.sleep(4)
        n0 = len(status(rt)["auto_stops"])
        subprocess.run(["sh", "-c", f"echo 'Walk_Forward #lease-test' > {rt / 'cmd.fifo'}"], check=True)
        s = wait_status(rt, lambda s: len(s.get("auto_stops") or []) > n0, 6)
        auto = (s.get("auto_stops") or [{}])[-1]
        check("walker-side lease: stale agent heartbeat -> walker sends Stop_and_Stand itself", auto.get("source") == "agent-lost", str(auto))
        s = wait_status(rt, lambda s: s.get("phase") == "standing", 8)
        check("... and reaches standing", s.get("phase") == "standing")
        # 4. bound: keep the heartbeat fresh, send no stop
        stop = threading.Event()

        def beat():
            while not stop.wait(0.3):
                (rt / "heartbeat").touch()
        threading.Thread(target=beat, daemon=True).start()
        time.sleep(0.5)
        subprocess.run(["sh", "-c", f"echo 'Walk_Forward #bound-test' > {rt / 'cmd.fifo'}"], check=True)
        s = wait_status(rt, lambda s: (s.get("auto_stops") or [{}])[-1].get("source") == "agent-bound", 12)
        auto = (s.get("auto_stops") or [{}])[-1]
        check("walker-side bound: agent walk stopped at 8 s by the walker", auto.get("source") == "agent-bound"
              and 7.9 <= auto.get("walked_s", 0) <= 8.1, str(auto))
        stop.set()
        s = wait_status(rt, lambda s: s.get("state") == "ended", 100)
        check("session end reported through the bridge", s.get("state") == "ended" and not s.get("safety_stop"), s.get("end_reason"))
    finally:
        for p in (hub, walker):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(10)
                except subprocess.TimeoutExpired:
                    p.kill()
        wlog.close(), hlog.close()
        shutil.rmtree(scratch, ignore_errors=True)
    print(f"   records: {run}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
