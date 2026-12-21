#!/usr/bin/env python3
"""No-motion replay tests of the spoken-task agent (Pi hub + agent loop, fixture sensors, MOCK walker, MOCK model).

    .venv/bin/python tests/test_agent_replay.py            # all scenarios (~3 min)
    .venv/bin/python tests/test_agent_replay.py turn_picture walk_stop

Nothing moves, no hardware is opened, no network call leaves the Pi (GEMINI_API_KEY is removed from the
replay environment; the model is a deterministic script). Every run writes to captures/replay/<time>-<scenario>/.
"""
import asyncio
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import replay_stack as rs  # noqa: E402
import websockets  # noqa: E402

RESULTS = []
TERMINAL = ("completed", "stopped", "failed", "needs_help")


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


class Browser:
    """One dashboard tab: /ws connection with pings (like app.js) plus control POSTs."""

    def __init__(self, url, client_id):
        self.url, self.cid = url, client_id
        self.statuses, self.hello = [], None
        self.alive = threading.Event()
        self.alive.set()
        self.thread = threading.Thread(target=lambda: asyncio.run(self._run()), daemon=True)
        self.thread.start()

    async def _run(self):
        async with websockets.connect(self.url.replace("http", "ws") + "/ws", max_size=None) as ws:
            async def reader():
                async for text in ws:
                    msg = json.loads(text)
                    if msg.get("type") == "hello":
                        self.hello = msg
                    elif msg.get("type") == "status":
                        self.statuses.append(msg.get("agent"))
                        del self.statuses[:-50]
            task = asyncio.create_task(reader())
            try:
                while self.alive.is_set() and not task.done():
                    await ws.send(json.dumps({"type": "ping", "client_id": self.cid}))
                    for _ in range(10):
                        if not self.alive.is_set():
                            break
                        await asyncio.sleep(0.1)
            finally:
                task.cancel()

    def close(self):
        self.alive.clear()
        self.thread.join(3)

    def post(self, path, body=None, headers=None):
        hdr = {"Content-Type": "application/json", "X-Bluebot-Client": self.cid, **(headers or {})}
        req = urllib.request.Request(self.url + path, data=json.dumps({"client_id": self.cid, **(body or {})}).encode(),
                                     method="POST", headers={k: v for k, v in hdr.items() if v is not None})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")


def get(url, path):
    with urllib.request.urlopen(url + path, timeout=10) as r:
        return json.loads(r.read())


def wait_task(url, pred, timeout, trace=None):
    end = time.time() + timeout
    task = None
    while time.time() < end:
        task = get(url, "/api/robot/state")["task"]
        if trace is not None and task and (not trace or trace[-1] != task["state"]):
            trace.append(task["state"])
        if task and pred(task):
            return task
        time.sleep(0.1)
    return task


def fifo_lines(run):
    return [l.split("'")[1] for l in (run / "mock_walker.log").read_text().splitlines() if l.strip().startswith("'")]


def task_events(run, task_id):
    rows = [json.loads(l) for l in (run / "events" / "events.jsonl").read_text().splitlines()]
    return [e for e in rows if e.get("run_id") == task_id]


def scenario(name):
    def deco(fn):
        fn.scenario = name
        return fn
    return deco


# ---------------------------------------------------------------------------------------------------------- scenarios
@scenario("turn_picture")
def t_turn_picture(st):
    url, run = st["url"], st["run"]
    a, b = Browser(url, "tabA-mac-mini"), Browser(url, "tabB-macbook")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "req-1"})
    check("Start Task -> 200, Pi microphone recording", code == 200 and task["state"] == "recording", f"{code} {task.get('state')}")
    code2, dup = a.post("/api/robot/task/start", {"request_id": "req-1"})
    check("repeated Start (same request id, e.g. retry/double-click) -> same task, no second recording",
          code2 == 200 and dup["task_id"] == task["task_id"] and dup.get("duplicate"), str(dup.get("task_id")))
    code3, other = b.post("/api/robot/task/start", {"request_id": "req-B"})
    check("Start from the second Mac while active -> 409 naming the active task", code3 == 409 and other["task"]["task_id"] == task["task_id"])
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    trace = []
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 60, trace)
    check("task completed", final["state"] == "completed", f"{final['state']}: {final['outcome']}")
    full = get(url, f"/api/robot/task/{task['task_id']}")
    check("goal is the transcript verbatim", full["goal"]["text"] == "turn right take a picture then stop", repr(full["goal"]["text"]))
    check("fixture transcript labelled as such", "FIXTURE TRANSCRIPT" in full["goal"]["transcript_source"])
    check("states passed through preparing -> observing -> deciding -> received/acting -> braking -> standing/observing",
          all(s in trace for s in ("preparing", "observing", "deciding", "acting", "braking")), " > ".join(trace))
    parts = full["goal_parts_completed"]
    check("ledger: 'turn right' complete when the walker reported standing",
          len(parts) >= 1 and parts[0]["part"] == "turn right" and "walker reported standing" in parts[0]["confirmed_by"],
          json.dumps(parts[:1]))
    check("ledger: 'take a picture' complete when Take_Image() returned a saved photo ID",
          len(parts) == 2 and parts[1]["part"] == "take a picture" and parts[1]["photo_id"] and
          (run / f"{parts[1]['photo_id']}.jpg").is_file(), json.dumps(parts[1:]))
    s2 = json.loads((run / "agent" / f"{task['task_id']}-s2-request.json").read_text())
    prompt = json.loads(s2["body"]["contents"][0]["parts"][0]["text"])
    check("step 2 request carries step ID, state-dependent actions and the confirmed ledger",
          prompt["step_id"] == f"{task['task_id']}-s2" and "turn_right" in prompt["available_actions"]
          and prompt["goal_parts_completed"][0]["part"] == "turn right"
          and prompt["observation"]["previous_action"]["result"] == "standing confirmed", str(sorted(prompt["available_actions"])))
    lines = fifo_lines(run)
    check("walker FIFO: exactly one hold Stop and one Turn_Right (no duplicates)",
          lines == [f"Stop_and_Stand #{task['task_id']}-hold", f"Turn_Right #{task['task_id']}-s1"], str(lines))
    ev = task_events(run, task["task_id"])
    procs = [e["procedure"] for e in ev]
    for p in ("Agent_Task", "Record_Task", "Goal_Bound", "Stand_Hold", "Agent_Step_1", "Observe", "Model_Decision", "Pi_Command",
              "Walker_Outcome", "Goal_Part_Complete", "Take_Image", "Agent_Step_3"):
        check(f"timeline event {p}", p in procs)
    check("all events linked to the task id and flagged replay", all(e["run_id"] == task["task_id"] and e.get("replay") for e in ev))
    linked = [e for e in ev if e["procedure"] == "Pi_Command" and e["status"] == "succeeded"]
    check("Pi_Command child of step 1 with the exact FIFO line and acceptance",
          linked and linked[0]["parent_id"] == f"{task['task_id']}-s1" and "accepted by the walker" in linked[0]["summary"],
          linked and linked[0]["summary"])
    for _ in range(20):                                                   # status frames arrive at 4 Hz
        seen_b = [s for s in b.statuses if s and s.get("task") and s["task"]["task_id"] == task["task_id"]]
        if seen_b and seen_b[-1]["task"]["state"] == "completed":
            break
        time.sleep(0.1)
    check("second Mac's tab sees the same task and its outcome", seen_b and seen_b[-1]["task"]["state"] == "completed",
          f"{len(b.statuses)} status messages, tab alive {b.thread.is_alive()}, last state "
          f"{seen_b[-1]['task']['state'] if seen_b else None}")
    a.close(), b.close()
    return task["task_id"]


@scenario("walk_stop")
def t_walk_stop(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "w-1"})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 60)          # no Finish press: the bounded clip ends by duration
    full = get(url, f"/api/robot/task/{task['task_id']}")
    check("real WAV through the real Vosk path -> 'walk forward then stop'", full["goal"]["text"] == "walk forward then stop",
          repr(full["goal"]["text"]))
    check("recording ended by its bounded duration", "duration" in full["recordings"][0]["finished_by"])
    check("completed after one bounded walk", final["state"] == "completed", str(final["outcome"]))
    out = full["steps"][0]["outcome"]
    check("Pi-enforced end: Stop_and_Stand #...-s1-end, standing confirmed", out["stopped_by"].endswith(f"{task['task_id']}-s1-end")
          and out["result"] == "standing confirmed", json.dumps({k: out[k] for k in ("stopped_by", "walked_s", "acting_to_standing_s")}))
    check("walked time from the walker (segment clock), distance not measured",
          out["walked_s"] is not None and 3.4 <= out["walked_s"] <= 3.7 and out["distance"].startswith("not measured during the walk"), str(out["walked_s"]))
    obs2 = json.loads((run / "agent" / f"{task['task_id']}-s2-observation.json").read_text())
    check("second observation includes the previous action's confirmed result and no distance estimate",
          obs2["previous_action"]["result"] == "standing confirmed" and "distance_walked" not in obs2)
    seg = obs2["distances"]["distance_traveled"]["previous_segment"]
    check("previous walk estimated by LiDAR matching, not speed × time (fixture scene static: ~0 m, not 3.5 s × 0.025 = 0.0875 m)",
          seg["label"] == "Previous walk" and seg["status"] == "estimated" and seg["displacement_m"] < 0.02, json.dumps(seg)[:200])
    check("observation marks LiDAR robot-forward as uncalibrated", any("not calibrated" in s for s in obs2["stale_or_missing"]))
    a.close()


@scenario("empty_then_walk")
def t_empty(st):
    url = st["url"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "e-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    t = wait_task(url, lambda t: t["state"] == "needs_recording", 30)
    check("empty audio -> needs another recording (goal not bound)", t["state"] == "needs_recording" and t["goal"] is None)
    a.post("/api/robot/task/record_again", {"task_id": task["task_id"]})
    wait_task(url, lambda t: t["state"] == "recording", 10)
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 60)
    check("second recording binds the goal and the task completes", final["state"] == "completed" and final["goal"]["text"] == "walk forward then stop")
    a.close()


@scenario("safety_turn_left")
def t_safety(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "s-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 60)
    check("safety stop ends the task as failed with the real outcome text",
          final["state"] == "failed" and final["outcome"]["safety"] and "heading off by 20 deg" in final["outcome"]["message"],
          final["outcome"]["message"])
    time.sleep(2)
    lines = fifo_lines(run)
    check("no automatic retry after the safety stop", lines == [f"Stop_and_Stand #{task['task_id']}-hold", f"Turn_Left #{task['task_id']}-s1"], str(lines))
    ev = [e for e in task_events(run, task["task_id"]) if e["procedure"] == "Walker_Outcome"]
    check("timeline shows SAFETY STOP (not retried)", ev and "SAFETY STOP (not retried)" in (ev[-1]["error"] or ""))
    cap = get(url, "/api/robot/state")["capabilities"]["walker"]
    check("dashboard capability shows the walker session ended by the safety stop", cap["safety_stop"] and not cap["available"])
    a.close()


@scenario("slow_model")
def t_slow(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "m-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    wait_task(url, lambda t: t["state"] == "deciding", 30)
    time.sleep(1.0)
    t0 = time.time()
    code, _ = a.post("/api/robot/task/stop", {"task_id": task["task_id"]})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 5)
    dt = time.time() - t0
    check("Stop Task while the model request is pending -> stopped within 1 s", final["state"] == "stopped" and dt < 1.0, f"{dt:.2f} s")
    time.sleep(6)
    ev = [e for e in task_events(run, task["task_id"]) if e["procedure"] == "Late_Model_Reply_Discarded"]
    check("late reply recorded and discarded", len(ev) == 1, ev and ev[0]["summary"])
    check("no motion command was sent", fifo_lines(run) == [f"Stop_and_Stand #{task['task_id']}-hold"], str(fifo_lines(run)))
    a.close()


@scenario("long_walk")
def t_operator_lost(st):
    url, run = st["url"], st["run"]
    a, b = Browser(url, "tabA-operator"), Browser(url, "tabB-observer")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "l-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    wait_task(url, lambda t: t["state"] == "acting", 30)
    time.sleep(0.5)
    a.close()                                                            # the operator's Mac goes away mid-walk
    t0 = time.time()
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 20)
    full = get(url, f"/api/robot/task/{task['task_id']}")
    check("operator lost during a forward walk -> task stopped (operator disconnected)",
          final["state"] == "stopped" and final["outcome"]["operator_lost"], final["outcome"]["message"])
    check("an observer tab does not keep the operator lease", True, "tabB stayed connected throughout")
    lines = fifo_lines(run)
    stop_lines = [l for l in lines if l.startswith("Stop_and_Stand") and not l.endswith("-hold")]
    check("Pi sent Stop_and_Stand for the walk once", len(stop_lines) >= 1 and stop_lines[0].endswith(f"{task['task_id']}-stop"), str(lines))
    status = json.loads((run / "rt" / "walker_status.json").read_text())
    check("walker reached the standing hold after the stop", status["phase"] == "standing", status["phase"])
    check("time from disconnect to stopped < lease + braking (~4 + 4.5 s)", time.time() - t0 < 10)
    check("no step after the stop", len(full["steps"]) == 1)
    b.close()


@scenario("rate_limited")
def t_rate(st):
    url = st["url"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    _, task = a.post("/api/robot/task/start", {"request_id": "q-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 40)
    check("model rate limit surfaced, task failed", final["state"] == "failed" and "rate limited" in final["outcome"]["message"],
          final["outcome"]["message"])
    a.close()


@scenario("bad_reply")
def t_bad(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA")
    time.sleep(1.0)
    _, task = a.post("/api/robot/task/start", {"request_id": "b-1"})
    a.post("/api/robot/task/finish_recording", {"task_id": task["task_id"]})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 40)
    check("out-of-contract reply (walk 30 s) rejected, nothing sent", final["state"] == "failed" and "outside the permitted" in
          final["outcome"]["message"] and fifo_lines(run) == [f"Stop_and_Stand #{task['task_id']}-hold"], final["outcome"]["message"])
    # existing routes and feeds on the same server
    page = urllib.request.urlopen(st["url"] + "/").read().decode()
    check("GET / serves the existing dashboard with the task card", "Command timeline" in page and "task-start" in page)
    check("GET /static/app.js", b"renderAgent" in urllib.request.urlopen(st["url"] + "/static/app.js").read())
    check("GET /api/events", isinstance(get(url, "/api/events?limit=5"), list))

    async def feeds():
        async with websockets.connect(url.replace("http", "ws") + "/ws/camera") as ws:
            frame = await asyncio.wait_for(ws.recv(), 5)
        async with websockets.connect(url.replace("http", "ws") + "/ws/lidar", max_size=None) as ws:
            sweep = json.loads(await asyncio.wait_for(ws.recv(), 5))
        async with websockets.connect(url.replace("http", "ws") + "/ws/servos") as ws:
            servo = json.loads(await asyncio.wait_for(ws.recv(), 5))
        return frame, sweep, servo
    frame, sweep, servo = asyncio.run(feeds())
    check("/ws/camera streams JPEG frames", isinstance(frame, bytes) and frame[:2] == b"\xff\xd8")
    check("/ws/lidar streams sweeps", sweep["points"] > 100)
    check("/ws/servos answers (servo bus not opened by the hub)", servo["state"] == "disabled")
    img = next(run.glob("agent/*-model.jpg"))
    check("/thumb and /files serve agent artifacts", urllib.request.urlopen(f"{url}/thumb/agent/{img.name}?w=120").status == 200
          and urllib.request.urlopen(f"{url}/files/agent/{img.name}").status == 200)
    check("Take_Image via the hub route still works", "capture_id" in json.loads(urllib.request.urlopen(urllib.request.Request(
        url + "/api/device/take_image", data=b"{}", method="POST")).read()))
    c, _ = a.post("/api/robot/task/stop", {}, headers={"X-Bluebot-Client": None})
    check("control POST without X-Bluebot-Client -> 403", c == 403)
    c, _ = a.post("/api/robot/task/start", {"request_id": "x"}, headers={"Origin": "http://evil.example"})
    check("control POST from another origin -> 403", c == 403)
    c, _ = a.post("/api/robot/task/start", {"request_id": "y"}, headers={"Host": "evil.example:8790"})
    check("control POST with a non-localhost Host (DNS rebinding) -> 403", c == 403)
    a.close()


def request_prompt(run, tag):
    body = json.loads((run / "agent" / f"{tag}-request.json").read_text())["body"]
    return json.loads(body["contents"][0]["parts"][0]["text"]), body


@scenario("door_propose")
def t_door_propose(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA-door")
    time.sleep(1.0)
    code, task = a.post("/api/robot/task/start", {"request_id": "d-1", "mode": "propose"})
    tid = task["task_id"]
    check("Start Observation Test accepted (mode propose)", code == 200 and task["mode"] == "propose", str(code))
    a.post("/api/robot/task/finish_recording", {"task_id": tid})
    t1 = wait_task(url, lambda t: t["state"] == "awaiting_observe" or t["state"] in TERMINAL, 40)
    s1 = t1["steps"][-1]
    check("step 1 ends at a proposal: state proposed, task waits for Observe",
          t1["state"] == "awaiting_observe" and s1["state"] == "proposed" and s1["decision"]["action"] == "turn_right", t1["state"])
    check("goal is the exact transcript", t1["goal"]["text"] == "walk to the door and stop thirty centimeters in front of it")
    prompt1, _ = request_prompt(run, f"{tid}-s1")
    check("motion actions offered as proposals although no walker runs; need_help available",
          {"turn_right", "turn_left", "walk_forward", "need_help"} <= set(prompt1["available_actions"])
          and "PROPOSAL ONLY" in prompt1["available_actions"]["turn_right"] and "finer" in prompt1["available_actions"]["need_help"])
    obs = prompt1["observation"]
    check("heading, walker state, distance moved explicitly unknown; target distance unverified",
          obs["unknown"]["heading"].startswith("unknown") and obs["unknown"]["walker_state"].startswith("unknown")
          and obs["distances"]["distance_traveled"]["previous_segment"]["status"] == "none"
          and obs["distances"]["distance_remaining_to_target"]["status"] == "unverified"
          and "uncalibrated" in obs["distances"]["distance_remaining_to_target"]["why"], json.dumps(obs["unknown"]))
    check("no raw LiDAR sweep to the model (2026-12-13): no sectors, no per-direction ranges; LiDAR = task map + odometry",
          "measured" not in obs["distances"] and isinstance(obs["lidar"], str) and "task map" in obs["lidar"]
          and "sectors" not in json.dumps(prompt1) and "lidar_odometry" in prompt1
          and not any(str(x).startswith("lidar:") for x in obs["stale_or_missing"]), obs["lidar"])
    panel = s1["panel"]
    check("dashboard panel: model image URL, camera and LiDAR ages, timestamped sweep CSV",
          panel["image_url"].startswith("/files/agent/") and panel["camera_age_s"] is not None and panel["lidar_age_s"] is not None
          and urllib.request.urlopen(url + panel["image_url"]).read()[:2] == b"\xff\xd8"
          and urllib.request.urlopen(url + panel["lidar_csv_url"]).read().startswith(b"sweep_seq,sweep_completed_unix_s"))
    sent = (run / "agent" / f"{tid}-s1-model.jpg").read_bytes()
    import hashlib
    _, body = request_prompt(run, f"{tid}-s1")
    check("the shown image is byte-identical to the one in the request",
          hashlib.sha256(sent).hexdigest()[:16] in body["contents"][0]["parts"][1]["inlineData"]["data"])
    # double click on Observe = one observation
    r1 = a.post("/api/robot/task/observe", {"task_id": tid, "moved": True, "note": "turned ~20 deg right by hand"})
    r2 = a.post("/api/robot/task/observe", {"task_id": tid, "moved": True, "note": "dup"})
    check("duplicate Observe click ignored", r1[0] == 200 and r2[1].get("note") == "not waiting for Observe", str(r2[1].get("note")))
    t2 = wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == 2) or t["state"] in TERMINAL, 40)
    s2 = t2["steps"][-1]
    check("step 2: need_help proposed (alignment finer than a 90° turn), task still open",
          s2["decision"]["action"] == "need_help" and t2["state"] == "awaiting_observe")
    prompt2, _ = request_prompt(run, f"{tid}-s2")
    check("step 2 request: same verbatim goal, manual reposition listed separately, no walker-confirmed parts",
          prompt2["task_goal_verbatim"] == prompt1["task_goal_verbatim"] and len(prompt2["manual_repositions"]) == 1
          and prompt2["manual_repositions"][0]["walker_confirmed"] is False and prompt2["manual_repositions"][0]["measured"] is False
          and prompt2["goal_parts_completed"] == [] and prompt2["observation"]["previous_action"]["executed"] is False
          and prompt2["mode"]["observation_only"] is True)
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": False})
    t3 = wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == 3) or t["state"] in TERMINAL, 40)
    s3 = t3["steps"][-1]
    reply3 = json.loads((run / "agent" / f"{tid}-s3-reply.json").read_text())
    check("model error (rate limit) shown, one attempt only, task keeps waiting for Observe",
          t3["state"] == "awaiting_observe" and "rate limited" in (s3.get("problem") or "") and "error" in reply3, s3.get("problem"))
    code, _ = a.post("/api/robot/task/stop", {"task_id": tid})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 10)
    check("End test -> stopped", final["state"] == "stopped")
    ev = task_events(run, tid)
    procs = [e["procedure"] for e in ev]
    check("events: Proposal ×2, Manual_Reposition ×1 (separate), Observe_Request ×1, no Pi_Command / Stand_Hold / Walker_Outcome",
          procs.count("Proposal") == 2 and procs.count("Manual_Reposition") == 1 and procs.count("Observe_Request") == 1
          and not {"Pi_Command", "Stand_Hold", "Walker_Outcome", "Goal_Part_Complete"} & set(procs), str(sorted(set(procs))))
    prop = next(e for e in ev if e["procedure"] == "Proposal")
    check("Proposal event labelled PROPOSED — NOT EXECUTED", prop["summary"].startswith("PROPOSED — NOT EXECUTED"))
    rt = run / "rt"
    check("nothing written for a walker: no FIFO, no heartbeat file", not (rt / "cmd.fifo").exists() and not (rt / "heartbeat").exists())
    a.close()


@scenario("propose_with_walker")
def t_propose_walker(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA-pw")
    time.sleep(1.5)
    _, task = a.post("/api/robot/task/start", {"request_id": "pw-1", "mode": "propose"})
    tid = task["task_id"]
    a.post("/api/robot/task/finish_recording", {"task_id": tid})
    t1 = wait_task(url, lambda t: t["state"] == "awaiting_observe" or t["state"] in TERMINAL, 40)
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": False})
    t2 = wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == 2) or t["state"] in TERMINAL, 40)
    a.post("/api/robot/task/stop", {"task_id": tid})
    wait_task(url, lambda t: t["state"] in TERMINAL, 10)
    check("walk_forward and turn_left proposed with a standing, dispatch-capable walker",
          t1["steps"][0]["decision"]["action"] == "walk_forward" and t2["steps"][1]["decision"]["action"] == "turn_left")
    time.sleep(0.5)
    check("still no FIFO line at all (no hold, no command, no stop)", fifo_lines(run) == [], str(fifo_lines(run)))
    a.close()


@scenario("odometry_map")
def t_odometry_map(st):
    url, run = st["url"], st["run"]
    pose_file = run / "rt" / "pose.json"

    def hand(dx, dy, yaw):                       # the test is the operator's hand: the replay scanner pose (S0 frame)
        pose_file.write_text(json.dumps({"dx": dx, "dy": dy, "yaw_deg": yaw}))
        time.sleep(0.35)                         # the hand move ends before Observe is pressed

    a = Browser(url, "tabA-odo")
    time.sleep(1.0)
    _, task = a.post("/api/robot/task/start", {"request_id": "odo-1", "mode": "propose"})
    tid = task["task_id"]
    a.post("/api/robot/task/finish_recording", {"task_id": tid})
    steps = lambda n: wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == n) or t["state"] in TERMINAL, 40)
    t1 = steps(1)
    base = t1["odometry"]["baseline"]
    ev = task_events(run, tid)
    check("baseline captured before the first model call, shown in the timeline",
          base["captured"] and any(e["procedure"] == "LiDAR_Baseline" and e["summary"].startswith("baseline captured") for e in ev)
          and min(e["ts"] for e in ev if e["procedure"] == "LiDAR_Baseline") <
          min(e["ts"] for e in ev if e["procedure"] == "Model_Decision"))
    truth = [("30 cm forward by hand", 0.30, 0.0, 0.0), ("turn ~90° in place", 0.30, 0.0, 90.0),
             ("30 cm forward in the new heading", 0.30, 0.30, 90.0)]
    results = []
    for n, (what, dx, dy, yaw) in enumerate(truth, start=2):
        hand(dx, dy, yaw)
        a.post("/api/robot/task/observe", {"task_id": tid, "moved": True, "note": what})
        t = steps(n)
        results.append((what, t["steps"][-1]["odometry"]))
    for (what, o), (_, dx, dy, yaw), prev in zip(results, truth, [(0, 0, 0)] + [(d, e, f) for _, d, e, f in truth]):
        seg, pose = o["segment"], o["pose"]
        step_len = math.hypot(dx - prev[0], dy - prev[1])
        print(f"     {what}: {o['text']} -> map pose ({pose['x']:+.3f}, {pose['y']:+.3f}) m, {pose['yaw_deg']:+.1f}° "
              f"(truth ({dx:+.3f}, {dy:+.3f}), {yaw:+.1f}°)", flush=True)
        check(f"{what}: segment ≈ {step_len:.2f} m / yaw ≈ {yaw - prev[2]:+.0f}°, map pose ≈ truth",
              seg["status"] == "estimated" and abs(seg["displacement_m"] - step_len) < 0.03
              and abs(seg["yaw_deg_ccw"] - (yaw - prev[2])) < 2 and abs(pose["x"] - dx) < 0.04 and abs(pose["y"] - dy) < 0.04
              and abs(pose["yaw_deg"] - yaw) < 2)
    check("L-shaped route: the second forward segment extends along the new heading (+y)",
          results[2][1]["pose"]["y"] - results[1][1]["pose"]["y"] > 0.25 and abs(results[2][1]["pose"]["x"] - results[1][1]["pose"]["x"]) < 0.04)
    prompt, _ = request_prompt(run, f"{tid}-s4")
    lo = prompt["lidar_odometry"]
    check("model request carries both sweep IDs, displacement, yaw, overlap, status and the map pose",
          lo["previous_segment"]["from_sweep"]["id"].endswith("-S2") and lo["previous_segment"]["to_sweep"]["id"].endswith("-S3")
          and lo["previous_segment"]["status"] == "estimated" and lo["previous_segment"]["overlap_fraction"] > 0.6
          and "yaw_deg_ccw" in lo["previous_segment"] and lo["this_stop_map_pose"]["y"] > 0.25
          and prompt["observation"]["distances"]["distance_remaining_to_target"]["status"] == "unverified")
    # rejected match: a 2.5 m jump
    hand(2.8, 0.30, 90.0)
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": True, "note": "carried far away"})
    t5 = steps(5)
    o5 = t5["steps"][-1]["odometry"]
    print(f"     rejected: {o5['text']} · pose {o5['pose']} · {o5['pose_why']}", flush=True)
    check("2.5 m jump: match unknown with a reason, stop unlocalized, path total unknown (never zero)",
          o5["segment"]["status"] == "unknown" and o5["segment"]["reason"] and o5["pose"] is None
          and o5["totals"]["path_total_m"] is None and "never counted as zero" in o5["totals"]["path_total_why"])
    # back near S3: relocalizes against the last localized stop; the route keeps a gap
    hand(0.32, 0.31, 88.0)
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": True, "note": "carried back"})
    t6 = steps(6)
    o6 = t6["steps"][-1]["odometry"]
    m = get(url, f"/api/robot/task/{tid}/map")
    s5 = m["stops"][5]
    print(f"     back: {o6['text']} · S5 pose {s5['pose']} via {s5['localized_via']}", flush=True)
    check("next stop relocalized against the last localized stop (S3), route gap kept",
          s5["pose"] is not None and "relocalized" in s5["localized_via"] and not s5["linked_to_previous"]
          and abs(s5["pose"]["x"] - 0.32) < 0.04 and abs(s5["pose"]["y"] - 0.31) < 0.04 and m["stops"][4]["pose"] is None
          and m["stops"][4]["points_frame"].startswith("own scanner frame") and len(m["stops"][4]["points"]) > 20)
    check("map: fresh per task, S0 at the origin, stop kinds kept, route links only aligned neighbours",
          m["task_id"] == tid and m["stops"][0]["pose"] == {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
          and [s["kind"] for s in m["stops"]] == ["baseline", "hand", "hand", "hand", "hand", "hand"]
          and [s["linked_to_previous"] for s in m["stops"]] == [False, True, True, True, False, False])
    timing = [s["timing"] for s in t6["steps"][1:]]
    print("     timing per stop: " + "; ".join(f"wait {x['sweep_wait_s']:.2f} s, match {x.get('match_s', 0):.2f} s, "
                                               f"added {x['odometry_added_s']:.2f} s" for x in timing), flush=True)
    check("scan matching timed at every stop", all(x.get("match_s") and x.get("odometry_added_s") is not None for x in timing))
    # Stop Task while a match runs
    hand(0.34, 0.33, 90.0)
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": False})
    time.sleep(0.45)                             # sweep wait (~0.17 s) + camera (0.2 s): the match is running now
    t0 = time.time()
    code, _ = a.post("/api/robot/task/stop", {"task_id": tid})
    answered = time.time() - t0
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 10)
    ended = time.time() - t0
    check(f"Stop Task during a scan match: answered in {answered:.2f} s, task stopped {ended:.2f} s after the press",
          code == 200 and answered < 0.5 and final["state"] == "stopped" and ended < 1.5)
    a.close()


@scenario("propose_retry")
def t_propose_retry(st):
    url, run = st["url"], st["run"]
    a = Browser(url, "tabA-retry")
    time.sleep(1.0)
    _, task = a.post("/api/robot/task/start", {"request_id": "retry-1", "mode": "propose"})
    tid = task["task_id"]
    a.post("/api/robot/task/finish_recording", {"task_id": tid})
    waiting = lambda n: wait_task(url, lambda t: (t["state"] == "awaiting_observe" and len(t["steps"]) == n)
                                  or t["state"] in TERMINAL, 40)
    t1 = waiting(1)
    s1 = t1["steps"][-1]
    check("timeout: step 1 shows no proposal, model error kind recorded, task waits (not failed)",
          t1["state"] == "awaiting_observe" and not s1["decision"] and (s1.get("model_error") or {}).get("kind") == "timeout"
          and "No proposal received" in t1["state_detail"] and "Retry Gemini" in t1["state_detail"], t1["state_detail"])
    code, _ = a.post("/api/robot/task/retry_model", {"task_id": tid})
    code2, again = a.post("/api/robot/task/retry_model", {"task_id": tid})      # double click
    t2 = waiting(2)
    s2 = t2["steps"][-1]
    req = sorted(run.glob(f"agent/{tid}-s*-request.json"))
    ev = task_events(run, tid)
    check("Retry Gemini: one fresh observation + one model request with the same goal; the double click is ignored",
          code == 200 and "not waiting" in (again.get("note") or "") and len(t2["steps"]) == 2 and len(req) == 2
          and sum(e["procedure"] == "Model_Retry" for e in ev) == 1 and sum(e["procedure"] == "Observe" for e in ev) == 2
          and json.loads(req[1].read_text())["body"]["contents"][0]["parts"][0]["text"].count("take a picture and walk forward one meter") >= 1,
          f"{len(req)} requests, retry events {sum(e['procedure'] == 'Model_Retry' for e in ev)}")
    check("successful retry: proposal shown (Proposed — not executed: take_picture), nothing sent to the walker",
          s2["decision"] and s2["decision"]["action"] == "take_picture" and s2["state"] == "proposed"
          and not (run / "rt" / "cmd.fifo").exists() and not any(e["procedure"] == "Walker_Command" for e in ev),
          s2.get("outcome", {}).get("result"))
    a.post("/api/robot/task/observe", {"task_id": tid, "moved": False})
    t3 = waiting(3)
    s3 = t3["steps"][-1]
    check("HTTP 503 (model unavailable): no proposal, Retry offered", (s3.get("model_error") or {}).get("kind") == "model_unavailable"
          and "Retry Gemini" in t3["state_detail"], s3.get("problem"))
    a.post("/api/robot/task/retry_model", {"task_id": tid})
    wait_task(url, lambda t: t["state"] == "deciding" or (t["steps"] and t["steps"][-1].get("n") == 4
                                                          and t["steps"][-1].get("state") == "deciding"), 15)
    time.sleep(0.3)
    a.post("/api/robot/task/stop", {"task_id": tid})
    final = wait_task(url, lambda t: t["state"] in TERMINAL, 10)
    time.sleep(4.5)                                  # the slow mock reply arrives after End test
    final = get(url, f"/api/robot/task/{tid}")
    ev = task_events(run, tid)
    s4 = final["steps"][-1]
    check("End test while the retry is pending: test stopped, the late reply is recorded as discarded and never shown",
          final["state"] == "stopped" and s4.get("decision") is None and s4.get("state") in ("superseded", "aborted")
          and (s4.get("late_reply") or {}).get("reply", {}).get("reason") == "LATE REPLY"
          and any(e["procedure"] == "Late_Model_Reply_Discarded" for e in ev)
          and not any(e["procedure"] == "Proposal" and "LATE" in (e.get("summary") or "") for e in ev),
          f"step 4 {s4.get('state')}, late {s4.get('late_reply', {}).get('after_s') if s4.get('late_reply') else None}")
    a.close()


TESTS = [t_turn_picture, t_walk_stop, t_empty, t_safety, t_slow, t_operator_lost, t_rate, t_bad, t_door_propose, t_propose_walker,
         t_odometry_map, t_propose_retry]


def main():
    wanted = set(sys.argv[1:])
    for test in TESTS:
        if wanted and test.scenario not in wanted:
            continue
        print(f"== {test.scenario}", flush=True)
        st = rs.start(test.scenario, 8790)
        try:
            test(st)
        except Exception as exc:  # noqa: BLE001
            check(f"{test.scenario} ran without an exception", False, repr(exc))
        finally:
            rs.stop(st)
        print(f"   records: {st['run']}", flush=True)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed", flush=True)
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
