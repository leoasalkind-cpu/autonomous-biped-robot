"""Agent test description: one Markdown file per Start Task / Observation Test, for sharing and troubleshooting.

Dashboard button "Download test report" -> GET /api/robot/task/<task_id>/report -> agent_test_description_<date>_<time>.md
in the browser's Downloads folder. Read-only: built from the task record, its events (events.jsonl), its per-step
observation / request / reply files, the walker's status file and (when no walker is running) the walker's floor log
of that session. Contains no key, address or audio; file names only, not their contents.
"""
import json
import os
import subprocess
import time
from pathlib import Path

from paths import CAPTURES

AGENT_DIR = CAPTURES / "agent"


def _t(ts):
    try:
        return time.strftime("%H:%M:%S", time.localtime(float(ts))) + f".{int((float(ts) % 1) * 1000):03d}"
    except (TypeError, ValueError):
        return "?"


def _j(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _walker_running():
    try:
        return subprocess.run(["pgrep", "-f", r"ppo_suspended_test\.py"], capture_output=True, timeout=3).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return True


def _walker_log(cfg, task):
    """The walker's floor log of the session that ran during this task: logs are named by the time they were WRITTEN
    (the session's end), so it is the first one written after the task began."""
    logs = Path(os.path.expandvars(cfg.get("walker_dir") or "")).expanduser() / "logs"
    t0 = float(task.get("created_at") or 0)
    best = None
    for p in logs.glob("ppo_floor_*.json"):
        try:
            written = time.mktime(time.strptime("_".join(p.stem.rsplit("_", 2)[-2:]), "%Y%m%d_%H%M%S"))
        except ValueError:
            continue
        if written >= t0 - 5 and (best is None or written < best[0]):
            best = (written, p)
    return best[1] if best else None


def _walker_log_summary(path):
    d = _j(path)
    if not d:
        return ["- walker log unreadable"]
    out = []
    stops = [e.get("reason") for e in d.get("events", []) if e.get("event") == "STOPPED"]
    so = d.get("session_outcome")
    out.append(f"- session: {so.get('text') if isinstance(so, dict) else so}")
    out.append(f"- stop: {stops[0] if stops else 'none (completed)'}")
    ft = d.get("fault_tick")
    if ft:
        out.append(f"- fault tick: session t {ft.get('t')} s, faults {ft.get('faults')}, tilt {ft.get('tilt_deg')} deg, "
                   f"gyro {ft.get('gyro')}")
    sc = d.get("static_check") or {}
    if sc:
        out.append(f"- static check: tilt {sc.get('tilt_deg')} deg, max joint error {sc.get('max_joint_error_deg')} deg")
    cmds = (d.get("session") or {}).get("commands") or []
    for c in cmds:
        out.append(f"- walker command: {c.get('command')} ({c.get('source')}) at session t {c.get('session_t')} s: "
                   + ("accepted" if c.get("accepted") else f"ignored: {c.get('why')}")
                   + (f", acted at {c.get('responded_session_t')} s" if c.get("responded_session_t") is not None else ""))
    ticks = d.get("ticks") or []
    if ticks:
        names = ["L hip roll 8", "L hip pitch 7", "L knee 6", "L ankle 5", "R hip roll 4", "R hip pitch 3", "R knee 2", "R ankle 1"]
        tmax = [max((x["temp_c"][i] for x in ticks if x.get("temp_c") and x["temp_c"][i] is not None), default=None) for i in range(8)]
        amax = [max((x["age_ms"][i] for x in ticks if x.get("age_ms") and x["age_ms"][i] is not None), default=None) for i in range(8)]
        out.append("- servo max temperature C: " + ", ".join(f"{n} {t:g}" for n, t in zip(names, tmax) if t is not None))
        out.append("- servo max feedback age ms: " + ", ".join(f"{n} {a:.0f}" for n, a in zip(names, amax) if a is not None))
        cpu = [sum((x.get("cpu_ms") or {}).values()) for x in ticks]
        out.append(f"- walker CPU per tick: max {max(cpu):.1f} ms (50 Hz budget 20 ms); ticks over 15 ms: {sum(c > 15 for c in cpu)}")
    gate = ((d.get("summary") or {}).get("gate") or {})
    if gate:
        failed = [k for k, v in (gate.get("checks") or {}).items() if not v]
        ov = ((gate.get("counters") or {}).get("overruns") or {}).get("value")
        out.append(f"- walker timing gate: {'PASS' if gate.get('pass') else 'FAIL'}" + (f" · failed: {failed}" if failed else "")
                   + (f" · overruns {ov}" if ov is not None else "") + f" · max feedback age {gate.get('max_age_or_gap_ms', 0):.0f} ms")
    return out


def build(task_id, agent, task_events):
    """-> (markdown text, file name) or (None, None) if the task is unknown."""
    task = agent.get(task_id)
    if not task:
        return None, None
    cfg = agent.cfg
    evs = task_events(task_id)
    created = float(task.get("created_at") or time.time())
    fname = "agent_test_description_" + time.strftime("%Y-%m-%d_%H%M%S", time.localtime(created)) + ".md"
    o = task.get("outcome") or {}
    L = [f"# Agent test description: task {task_id}",
         "",
         f"- created: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(created))} · report written "
         f"{time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"- mode: {'Observation Test (nothing sent to the walker)' if task.get('mode') == 'propose' else 'Start Task'}"
         + (" · REPLAY" if task.get("replay") else ""),
         f"- goal (exact transcript): {(task.get('goal') or {}).get('text')!r}",
         f"- final state: **{task.get('state')}**" + (f" · {o.get('kind')}: {o.get('message')}" if o else "")
         + (" · SAFETY STOP" if o.get("safety") else "") + (" · operator disconnected" if o.get("operator_lost") else ""),
         f"- duration: {((o.get('at') or time.time()) - created):.1f} s",
         f"- model: {task.get('model')}",
         ""]
    L += ["## Settings", "",
          f"- walker bundle: {cfg.get('walker_bundle')} (sha256 pin {str(cfg.get('walker_bundle_sha256'))[:12]}…)",
          f"- actions offered: {', '.join(cfg.get('allowed_actions') or [])}",
          f"- walk seconds {cfg.get('walk_seconds')} · run_max_walks {cfg.get('run_max_walks')} · max steps {cfg.get('max_steps')}"
          f" · LiDAR front block {cfg.get('min_front_clearance_m')} m (0 = off) · observation camera {cfg.get('observation_camera')}"]
    fl = _j(Path(os.path.expandvars(cfg.get("walker_dir") or "")).expanduser() / "floor_limits.json")
    if fl:
        L.append(f"- walker floor limits: forward tilt {fl.get('max_forward_tilt_deg')} deg, roll/back {fl.get('max_tilt_deg')} deg, "
                 f"heading {fl.get('max_heading_error_deg')} deg, rotation {fl.get('max_gyro_rad_s')} rad/s")
    L.append("")
    if task.get("recordings"):
        L += ["## Recordings", ""] + [f"- attempt {r.get('attempt')}: {r.get('text')!r} ({r.get('seconds')} s, finished by "
                                       f"{r.get('finished_by')})" for r in task["recordings"]] + [""]
    L += ["## Steps (what Gemini decided, what was sent, what happened)", ""]
    for s in task.get("steps") or []:
        tag = s.get("tag")
        L.append(f"### Step {s.get('n')} ({tag}): {s.get('state')}")
        obs = _j(AGENT_DIR / f"{tag}-observation.json") or {}
        cam, lid, w = obs.get("camera") or {}, obs.get("lidar") or {}, obs.get("walker") or {}
        if obs:
            L.append(f"- observation at {_t(obs.get('taken_at'))}: camera {cam.get('status')} ({cam.get('source')}, "
                     f"capture {cam.get('capture_s')} s) · walker {w.get('phase')} (session t {w.get('session_t')} s, "
                     f"{w.get('session_remaining_s')} s left) · heading {(obs.get('heading') or {}).get('yaw_deg')}")
            secs = lid.get("sectors") or []
            if secs:
                L.append("- LiDAR nearest per sector (m): " + ", ".join(f"{x.get('label')} {x.get('nearest_m')}" for x in secs))
            if obs.get("stale_or_missing"):
                L.append(f"- stale or missing: {obs.get('stale_or_missing')}")
        L.append(f"- actions offered: {s.get('available_actions')}"
                 + (f" · unavailable: {s.get('unavailable_actions')}" if s.get("unavailable_actions") else ""))
        d = s.get("decision")
        if d:
            L.append(f"- **Gemini decision**: `{d.get('action')}`" + (f" seconds={d.get('seconds')}" if d.get("seconds") else "")
                     + f" → walker command `{d.get('walker_command')}` · {d.get('latency_s')} s · progress {d.get('progress')}"
                     + f" · goal part {d.get('goal_part')!r}")
            L.append(f"  - reason: {d.get('reason')}")
            if d.get("evidence"):
                L.append(f"  - evidence: {d.get('evidence')}")
        if s.get("model_error"):
            L.append(f"- **model error**: {s['model_error']}")
        if s.get("problem"):
            L.append(f"- **problem**: {s['problem']}")
        L.append(f"- Pi command line: `{s.get('command_line')}`" if s.get("command_line") else "- Pi command line: none sent")
        oc = s.get("outcome")
        if oc:
            L.append(f"- outcome: {oc.get('result')} · {oc.get('message') or ''} · timeline {oc.get('timeline')} · walked "
                     f"{oc.get('walked_s')} s · stopped by {oc.get('stopped_by')} · yaw {oc.get('yaw_before_deg')} → "
                     f"{oc.get('yaw_after_deg')}")
        L.append("")
    fails = [e for e in evs if e.get("status") == "failed"]
    L += ["## Errors", ""] + ([f"- {_t(e.get('ts'))} {e.get('procedure')}: {e.get('error') or e.get('summary')}" for e in fails]
                              or ["- none"]) + [""]
    L += ["## Walker", ""]
    st = agent.walker.status()
    L.append(f"- status now: state {st.get('state')}, phase {st.get('phase')}, available {st.get('available')} · "
             f"{st.get('why') or ''}" + (f" · end: {st.get('end_reason')}" if st.get("end_reason") else ""))
    log = _walker_log(cfg, task)
    if log is None:
        L.append("- walker floor log: none found for this task's time")
    else:
        L.append(f"- walker floor log: {log.name}")
        if _walker_running():
            L.append("- (log details skipped: a walker is running; reading its log would load the Pi. Download again after it stops.)")
        else:
            L += _walker_log_summary(log)
    L += ["", "## Event timeline", ""]
    for e in evs:
        txt = e.get("error") or e.get("summary") or e.get("reason") or ""
        dur = f" · {e['duration_s']:.2f} s" if e.get("duration_s") is not None else ""
        L.append(f"- {_t(e.get('ts'))} {e.get('procedure')} **{e.get('status')}**{dur} · {e.get('source')}: {txt}")
    L += ["", f"_Files on the Pi: captures/agent/{task_id}-* (observations, requests, replies, LiDAR, images); task record "
              f"captures/agent/tasks/{task_id}.json._", ""]
    return "\n".join(L), fname
