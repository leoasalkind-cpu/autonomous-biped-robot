#!/usr/bin/env python3
"""First walk trial, against the DEPLOYED V19 walker code in --fake mode (simulated bus and IMU; nothing moves).

    .venv/bin/python tests/test_walk_trial.py [/home/leo/bluebot_walk_v13_ism330]

The deployed walker (code, bundle, and its installed agent bridge, as is) is copied to a scratch folder and run as
    ppo_suspended_test.py --fake --walker <configured walker_bundle> --seconds 150 --script 3:Stop_and_Stand
(the session stands by itself 3 s after it starts, like the powered command). The replay hub runs the agent with this
machine's trial settings (agent.local.json: run_max_walks 1, walk_seconds [3, 3], no turns) and a mock model that
answers like Gemini would, with the 30 s deadline enforced like the real client (a slower reply is never read).

  A. trial: validated walk_forward(3) -> FIFO `Walk_Forward #<step_id>` exactly once -> the Pi's own
     `Stop_and_Stand #<step_id>-end` at 3 s -> walker reports standing -> task ends "Trial complete" (one model call)
  D. operator Stop during the walk -> `Stop_and_Stand #<task>-stop` at once -> standing, task stopped
  B. model timeout (reply after 31 s, deadline 30 s) -> no walker command at all, walker stays standing
  C. late reply: operator Stop while the request is pending, the reply (walk_forward) arrives afterwards -> discarded,
     no walker command
  E. Observation Test: walk_forward proposed -> no walker command
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))
import agent_config  # noqa: E402
import replay_stack as rs  # noqa: E402
from test_agent_replay import Browser, check, get, wait_task, RESULTS  # noqa: E402
from test_walker_bridge import copy_walker, status, wait_status, WALKER, BUNDLE, HUB_PIN  # noqa: E402
import agent_walker  # noqa: E402

TERMINAL = ("completed", "stopped", "failed", "needs_help")
WALK = {"action": "walk_forward", "seconds": 3, "progress": "unknown", "goal_part": "walk forward",
        "reason": "Path ahead looks clear.", "evidence": ""}


def main():
    live = agent_config.load()
    trial = {k: live[k] for k in ("run_max_walks", "walk_seconds", "allowed_actions", "gemini_timeout_s",
                                  "gemini_model", "gemini_thinking")}
    check("this machine's settings: Start Task gemini-3.5-flash-lite, minimal thinking, 30 s, one 3 s walk, no turns",
          trial == {"run_max_walks": 1, "walk_seconds": [3.0, 3.0], "allowed_actions": ["walk_forward", "take_picture", "observe",
                                                                                         "need_help", "goal_complete"],
                    "gemini_timeout_s": 30.0, "gemini_model": "gemini-3.5-flash-lite", "gemini_thinking": "minimal"}, str(trial))
    scratch = Path(tempfile.mkdtemp(prefix="walk_trial_", dir=os.environ.get("TMPDIR")))
    copy = scratch / "walker"
    copy_walker(copy)
    installed = copy / "bluebot_deploy" / "agent_bridge.py"
    check("deployed walker has the agent bridge installed (tested as installed, not replaced)", installed.exists())
    run, env, _ = rs.prepare("walk_stop", 8791, agent_extra={**{k: trial[k] for k in ("run_max_walks", "walk_seconds", "allowed_actions",
                                                                                       "gemini_timeout_s")}, **HUB_PIN})
    (run / "replay.json").write_text(json.dumps({**json.loads((run / "replay.json").read_text()),
                                                 "wavs": [{"transcript": "walk forward"}]}))
    replies = [{"delay_s": 0.5, "reply": WALK},                     # A
               {"delay_s": 0.5, "reply": WALK},                     # D
               {"delay_s": 31.0, "reply": WALK},                    # B: after the 30 s deadline
               {"delay_s": 6.0, "reply": WALK},                     # C: Stop pressed meanwhile
               {"delay_s": 0.5, "reply": WALK}]                     # E: observation test
    (run / "model.json").write_text(json.dumps({"replies": replies}, indent=1))
    rt = run / "rt"
    wenv = dict(os.environ, BLUEBOT_CMD_FIFO=str(rt / "cmd.fifo"), BLUEBOT_AGENT_STATUS=str(rt / "walker_status.json"),
                BLUEBOT_AGENT_HEARTBEAT=str(rt / "heartbeat"), BLUEBOT_AGENT_MAX_WALK_S="8", BLUEBOT_AGENT_HEARTBEAT_S="3")
    wlog = open(run / "walker.log", "w")
    walker = subprocess.Popen(["python3", "ppo_suspended_test.py", "--fake", "--walker", BUNDLE, "--seconds", "150",
                               "--command", "0.025", "--script", "3:Stop_and_Stand"],
                              cwd=copy, env=wenv, stdout=wlog, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    hlog = open(run / "hub.log", "w")
    hub = subprocess.Popen([rs.PY, "-u", str(ROOT / "hub.py")], cwd=ROOT, env=env, stdout=hlog, stderr=subprocess.STDOUT)
    url = "http://127.0.0.1:8791"
    try:
        s = wait_status(rt, lambda s: s.get("state") == "running" and s.get("phase") == "standing", 60)
        check("walker running (fake) and standing by its own --script 3:Stop_and_Stand", s.get("phase") == "standing" and s.get("fake"),
              f"phase {s.get('phase')} session_t {s.get('session_t')}")
        for _ in range(100):
            try:
                get(url, "/api/robot/state")
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        a = Browser(url, "tabA")
        time.sleep(1.0)
        caps = get(url, "/api/robot/state")["capabilities"]
        check("dashboard: walker dispatch available", caps["walker"]["available"], str(caps["walker"].get("why")))
        w = caps["walker"]
        check(f"configured bundle {BUNDLE}: the walker's status reports that name and the pinned actor sha256, the dashboard shows it",
              s.get("walker") == BUNDLE and w.get("walker") == w.get("configured_bundle") == BUNDLE
              and (not HUB_PIN["walker_bundle_sha256"] or s.get("bundle_sha256") == w.get("configured_bundle_sha256") == HUB_PIN["walker_bundle_sha256"]),
              f"status {s.get('walker')} {str(s.get('bundle_sha256'))[:12]} · configured {w.get('configured_bundle')} "
              f"{str(w.get('configured_bundle_sha256'))[:12]}")
        cfg_rt = {"walker_status": str(rt / "walker_status.json"), "walker_fifo": str(rt / "cmd.fifo"), "walker_heartbeat": str(rt / "hb_probe"),
                  "walker_status_stale_s": 1.5}
        wrong_sha = agent_walker.WalkerLink({**cfg_rt, "walker_bundle": BUNDLE, "walker_bundle_sha256": "0" * 64}).status()
        wrong_name = agent_walker.WalkerLink({**cfg_rt, "walker_bundle": "v19_sess_t17p50" if BUNDLE != "v19_sess_t17p50" else "x",
                                              "walker_bundle_sha256": None}).status()
        check("a different pinned sha256 or bundle name -> dispatch unavailable (nothing would be sent)",
              not wrong_sha["available"] and "sha256" in wrong_sha["why"] and not wrong_name["available"] and "differs" in wrong_name["why"],
              f"{wrong_sha['why']} | {wrong_name['why']}")

        def run_task(rid, mode="run", during=None):
            n0 = len(status(rt)["commands"])
            code, task = a.post("/api/robot/task/start", {"request_id": rid, **({"mode": mode} if mode != "run" else {})})
            tid = task["task_id"]
            if during:
                during(tid)
            final = wait_task(url, lambda t: t["state"] in TERMINAL or (mode == "propose" and t["state"] == "awaiting_observe"), 90)
            if mode == "propose":
                a.post("/api/robot/task/stop", {"task_id": tid})
                final = wait_task(url, lambda t: t["state"] in TERMINAL, 10)
            time.sleep(1.0)
            st = status(rt)
            return tid, final, get(url, f"/api/robot/task/{tid}"), st["commands"][n0:], st

        # A. the trial
        tid, final, full, cmds, st = run_task("trial-A")
        step = f"{tid}-s1"
        walks = [c for c in cmds if c["command"] == "Walk_Forward"]
        ev = get(url, f"/api/robot/task/{tid}/events")
        fifo_walks = [e for e in ev if e["procedure"] == "Pi_Command" and e["status"] == "started"]
        check("A: Walk_Forward #<step_id> written to the FIFO exactly once and accepted once by the controller",
              len(walks) == 1 and walks[0]["source"] == f"agent#{step}" and walks[0]["accepted"]
              and len(fifo_walks) == 1 and f"`Walk_Forward #{step}`" in fifo_walks[0].get("summary", ""),
              f"controller {[(c['command'], c['source']) for c in cmds]} · FIFO {[e.get('summary') for e in fifo_walks]}")
        check("A: the Pi itself sent Stop_and_Stand #<step_id>-end; no other command",
              [(c["command"], c["source"], c["accepted"]) for c in cmds] ==
              [("Walk_Forward", f"agent#{step}", True), ("Stop_and_Stand", f"agent#{step}-end", True)])
        o = full["steps"][0]["outcome"]
        check("A: one 3 s walk segment (walker's segment clock), then the walker reported standing",
              2.9 <= (o.get("walked_s") or 0) <= 3.2 and o["result"] == "standing confirmed" and st.get("phase") == "standing",
              f"walked {o.get('walked_s')} s · {o.get('timeline')}")
        check("A: task ended there: completed 'Trial complete', one step, one model call",
              final["state"] == "completed" and "Trial complete" in final["outcome"]["message"] and len(full["steps"]) == 1,
              final["outcome"]["message"])
        dec = [e for e in ev if e["procedure"] == "Model_Decision" and e["status"] == "succeeded"]
        check("A: timeline shows the model the decision came from", dec and "MOCK" in dec[0].get("source", ""), dec and dec[0].get("source"))

        # D. operator Stop during the walk
        def stop_when_walking(tid):
            wait_task(url, lambda t: t["state"] == "acting" or t["state"] in TERMINAL, 30)
            time.sleep(1.0)
            a.post("/api/robot/task/stop", {"task_id": tid})
        tid, final, full, cmds, st = run_task("trial-D", during=stop_when_walking)
        check("D: operator Stop mid-walk -> Stop_and_Stand #<task>-stop accepted, walker standing, task stopped",
              [(c["command"], c["source"]) for c in cmds] == [("Walk_Forward", f"agent#{tid}-s1"), ("Stop_and_Stand", f"agent#{tid}-stop")]
              and st.get("phase") == "standing" and final["state"] == "stopped",
              f"{[(c['command'], c['source']) for c in cmds]} · walked {(full['steps'][0].get('outcome') or {}).get('walked_s')} s")

        # B. model timeout: no movement
        t0 = time.time()
        tid, final, full, cmds, st = run_task("trial-B")
        err = (full["steps"][0].get("model_error") or {})
        check("B: reply slower than the 30 s deadline -> timeout, task failed, ZERO walker commands, still standing",
              err.get("kind") == "timeout" and final["state"] == "failed" and cmds == [] and st.get("phase") == "standing",
              f"{err.get('message')} · after {time.time() - t0:.0f} s · commands {cmds}")

        # C. late reply after operator Stop: discarded, no movement
        def stop_while_deciding(tid):
            wait_task(url, lambda t: t["state"] == "deciding" or t["state"] in TERMINAL, 30)
            time.sleep(1.5)
            a.post("/api/robot/task/stop", {"task_id": tid})
        n0 = len(status(rt)["commands"])
        tid, final, full, cmds, st = run_task("trial-C", during=stop_while_deciding)
        time.sleep(6.0)                                         # the scripted walk_forward reply arrives meanwhile
        cmds = status(rt)["commands"][n0:]
        ev = get(url, f"/api/robot/task/{tid}/events")
        late = [e for e in ev if e["procedure"] == "Late_Model_Reply_Discarded"]
        st = status(rt)
        check("C: late walk_forward reply after Stop -> discarded and logged, ZERO walker commands, still standing",
              final["state"] == "stopped" and late and "walk_forward" in late[0].get("summary", "") and cmds == []
              and st.get("phase") == "standing" and not any(c["source"].startswith(f"agent#{tid}") for c in st["commands"]),
              late and late[0].get("summary"))

        # E. Observation Test: proposals only
        n0 = len(status(rt)["commands"])

        def finish(tid):
            a.post("/api/robot/task/finish_recording", {"task_id": tid})
        tid, final, full, cmds, st = run_task("trial-E", mode="propose", during=finish)
        check("E: Observation Test proposes walk_forward, ZERO walker commands",
              (full["steps"][0].get("decision") or {}).get("action") == "walk_forward" and status(rt)["commands"][n0:] == [],
              str(status(rt)["commands"][n0:]))
        a.close()
        all_walks = [c for c in status(rt)["commands"] if c["command"] == "Walk_Forward"]
        check("whole session: exactly the two walks of A and D reached the controller", len(all_walks) == 2,
              str([c["source"] for c in all_walks]))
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
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} walk-trial checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
