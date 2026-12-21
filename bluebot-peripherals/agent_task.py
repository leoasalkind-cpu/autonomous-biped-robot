"""Spoken-task agent: the Pi-owned task loop inside the dashboard hub.

Start Task (any dashboard tab) -> one Pi microphone clip -> one offline transcript -> the goal is bound to
this task -> explicit standing hold -> per step: fresh observation -> one model decision (worker thread,
cancellable) -> Pi contract + walker-state checks -> one FIFO command -> acceptance / acting / braking /
standing read back from the walker bridge -> next observation ... until completed, stopped, failed or
needs help.

Identity and duplicates: the Pi creates task and step IDs; a Start request carries a client request ID
(repeat = same task); only one task may be active; each step writes at most one motion command
('<Command> #<task>-s<n>'), and the Pi's own stops use '#<task>-s<n>-end' / '#<task>-stop'.
Operator: the tab that pressed Start must stay connected (pings over /ws); if it is gone for
operator_lease_s the Pi stops the task (walks get Stop_and_Stand at once). The heartbeat file the walker
watches is only touched while that holds, so the walker also stops an agent walk if the hub dies.

Observation-only test (Start Observation Test, mode "propose"): same recording, goal, observation and model
request, but nothing is ever sent to the walker (no hold, no command, no heartbeat). Each step ends at the
model's proposal ("Proposed - not executed"); the operator may move the robot by hand and presses Observe
again ("moved by hand" or "not moved"), which is logged as a manual reposition, separate from walker-confirmed
movement, and starts the next step with the same goal.
"""
import json
import threading
import time
import uuid
from collections import deque
from pathlib import Path

import agent_config
import agent_contract as contract
import agent_gemini
import agent_observe
import agent_odometry
import agent_trace_map
import hallway_context
import lidar_motion
import lidar_odometry
import agent_walker
import events
import walker_session
from paths import CAPTURES

TERMINAL = ("completed", "stopped", "failed", "needs_help")
# dashboard-controlled walker session (walker_launch "dashboard"): the operator's instructions, word for word
SESSION_TEXT = {"starting": "Starting the walker …",
                "calibrating": "Keep Blue-Bot still — calibrating IMU.",
                "await_home": "Feet suspended — home joints.",
                "homing": "Homing all 8 joints gradually …",
                "await_stand": "Robot on floor — check stance.",
                "static_check": "Static check on the floor (2 s, the robot must stay still) …",
                "settling": "Standing hold: settling (no walking) …",
                "ready_record": "Ready — record your task."}
SESSION_STATES = ("starting", "calibrating", "await_home", "homing", "await_stand", "static_check", "settling", "ready_record",
                  "session_open", "ending", "aborting")
FILLER = {"the", "a", "uh", "um", "huh", "hmm", "oh", "ah", "er", "mm"}


class Cancelled(Exception):
    pass


class TaskEnd(Exception):
    def __init__(self, outcome, message, safety=False):
        super().__init__(message)
        self.outcome, self.message, self.safety = outcome, message, safety


class SessionOver(Exception):
    """The dashboard-launched walker ended (or exited) on its own: safety stop, setup check failed, time limit."""


class Busy(RuntimeError):
    def __init__(self, message, task=None):
        super().__init__(message)
        self.task = task


def short(client_id):
    return str(client_id or "?")[:6]


LIDAR_TO_MODEL = ("not sent as a sweep. The LiDAR reaches you only as the LiDAR task map image (path traced so far, robot now, "
                  "walls and obstacles the scans saw) and as lidar_odometry (scan-matching distance and yaw between stops, "
                  "the map pose); hallway.robot / hallway.doors place that pose on the hallway layout.")


def model_observation(obs):
    """The observation as sent to the model (2026-12-13, user request): without the raw LiDAR sweep data (the 45° sector
    ranges, their 'measured' description and the sweep's stale notes). The Pi keeps the full observation for itself
    (dashboard panel, the front-clearance check, the saved observation file)."""
    if not isinstance(obs, dict):
        return obs
    out = {k: v for k, v in obs.items() if k != "lidar"}
    out["lidar"] = LIDAR_TO_MODEL
    if isinstance(obs.get("distances"), dict):
        out["distances"] = {k: v for k, v in obs["distances"].items() if k != "measured"}
    if isinstance(obs.get("stale_or_missing"), list):
        out["stale_or_missing"] = [x for x in obs["stale_or_missing"] if not str(x).startswith("lidar:")]
    return out


def tracking_summary(track):
    """Compact per-segment tracking record (the full per-sweep log is in the -track.csv)."""
    t = track.get("tracking") or {}
    return {"from_seq": track["from_seq"], "to_seq": track["to_seq"], "seen": track["seen"], "processed": track["processed"],
            "skipped_rate": track["skipped_rate"], "gaps": track["gaps"], "gap_sweeps": track["gap_sweeps"],
            "incomplete": track["incomplete"], "match_ms_p50": track["match_ms_p50"], "match_ms_p95": track["match_ms_p95"],
            "rate_hz": track["rate_hz"], "lost": t.get("lost"), "keyframes": t.get("keyframes"), "pose": t.get("pose"),
            "index_url": file_url(track["index_csv"]), "sweeps_url": file_url(track["raw_csv_gz"]),
            "duration_s": track["duration_s"]}


def file_url(path):
    try:
        return "/files/" + Path(path).resolve().relative_to(CAPTURES).as_posix()
    except (TypeError, ValueError, OSError):
        return None


def short_why(text):
    """First sentence, with file paths reduced to their names (dashboard text; the full text is in the record)."""
    import re
    first = str(text or "no reason given").split(". ")[0]
    return re.sub(r"/\S*/([^/\s]+)", r"\1", first)


def clear_goal(text):
    words = [w for w in (text or "").lower().split() if w]
    return len(words) >= 2 and any(w not in FILLER for w in words)


class AgentManager:
    def __init__(self, hub, mic_factory, replay=False):
        self.cfg = agent_config.load()
        self.hub = hub
        self.mic_factory = mic_factory
        self.latest_map = None          # newest task-map image sent to the model (dashboard: hub.trace_map_status)
        try:                            # decode + downscale the hallway layout now (hub start), not during a trial
            hallway_context.load(self.cfg)
        except Exception as exc:  # noqa: BLE001 - reported again (and the step goes on) when a request is built
            print(f"[agent] hallway context not preloaded: {exc!r}", flush=True)
        self.replay = bool(replay)
        self.walker = agent_walker.WalkerLink(self.cfg)
        self.sessions = walker_session.WalkerSession(self.cfg, self.walker, CAPTURES / "walker_sessions")
        self.model = agent_gemini.make_client(self.cfg)                   # Start Task
        mock = getattr(self.model, "mock", False)
        self.propose_model = self.model if mock else agent_gemini.make_client(self.cfg, "propose")   # Observation Test
        self.lock = threading.RLock()
        self.task = None
        self.requests = {}
        self.clients = {}
        self.recent = deque(maxlen=10)
        self.source = "Pi agent (hub)" + (" [REPLAY]" if self.replay else "")
        self.records = CAPTURES / "agent" / "tasks"
        self.records.mkdir(parents=True, exist_ok=True)
        self._recover()
        self._stop = threading.Event()
        threading.Thread(target=self._lease_loop, name="agent-lease", daemon=True).start()

    # ------------------------------------------------------------------ records and events
    def _recover(self):
        """A task that was active when the hub stopped cannot continue: record that honestly."""
        for path in sorted(self.records.glob("*.json"))[-20:]:
            try:
                task = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if task.get("state") not in TERMINAL:
                task.update(state="failed", outcome={"kind": "failed", "message": "The hub restarted while this task was active.",
                                                     "safety": False, "at": time.time()})
                path.write_text(json.dumps(task, indent=1))
                self._event(task, "Agent_Task", "failed", task["task_id"], None, error=task["outcome"]["message"])
            self.recent.append(self._lean(task))

    def _event(self, task, procedure, status, action_id, parent, **kw):
        kw.setdefault("source", self.source)
        events.write(events.make_event(procedure, status, action_id=action_id, parent_id=parent, run_id=task["task_id"], **kw))

    def _save(self, task):
        public = self._public(task)
        tmp = self.records / f".{task['task_id']}.json"
        tmp.write_text(json.dumps(public, indent=1, default=str))
        tmp.replace(self.records / f"{task['task_id']}.json")

    @staticmethod
    def _public(task):
        return {k: v for k, v in task.items() if not k.startswith("_")}

    def _lean(self, task):
        t = self._public(task)
        t["steps"] = [{k: s.get(k) for k in ("n", "tag", "state", "decision", "command_line", "outcome", "observation_summary",
                                             "thumb", "started_at", "ended_at", "late_reply", "available_actions", "panel", "problem", "model_error",
                                             "odometry", "timing")}
                      for s in t.get("steps", [])][-6:]
        if t.get("session_id"):
            live = self.sessions.view(t["session_id"]) if t.get("state") not in TERMINAL else None
            t["session"] = live or t.get("session_final")
        return t

    def _set(self, task, state, detail=None):
        with self.lock:
            task["state"], task["state_detail"], task["state_at"] = state, detail, time.time()

    # ------------------------------------------------------------------ browser presence (operator lease)
    def client_seen(self, client_id):
        if client_id:
            with self.lock:
                self.clients[str(client_id)[:64]] = time.time()
                while len(self.clients) > 200:
                    self.clients.pop(next(iter(self.clients)))

    def _operator_age(self, task):
        seen = self.clients.get(task["operator"])
        return None if seen is None else time.time() - seen

    def _lease_loop(self):
        while not self._stop.wait(0.5):
            task = self.task
            if task is None or task["state"] in TERMINAL:
                continue
            age = self._operator_age(task)
            ok = age is not None and age <= self.cfg["operator_lease_s"]
            task["operator_connected"] = ok
            if task.get("session_id") and not task.get("_agent_active"):
                # walker session setup / standing hold: a closed or refreshed page does not end it (the walker's own
                # step limits and session limit apply); the tab reconnects to the same session
                if ok and not task["_cancel"].is_set():
                    self.walker.touch_heartbeat()
                continue
            if not ok and not task["_cancel"].is_set():
                self.stop(None, task["task_id"], f"operator's browser not seen for {age if age is not None else float('inf'):.1f} s "
                                                 f"(limit {self.cfg['operator_lease_s']:g} s)", kind="operator_lost")
            if ok and not task["_cancel"].is_set() and task["mode"] != "propose":
                self.walker.touch_heartbeat()

    def _model_for(self, mode):
        return self.propose_model if mode == "propose" else self.model

    def _model(self, task):
        return self._model_for(task.get("mode"))

    # ------------------------------------------------------------------ status for every dashboard
    def capabilities(self):
        ok, why = self.model.available()
        st = self.walker.status()
        return {"model": {"ok": ok, "why": why, "label": self.model.label, "mock": self.model.mock},
                "propose_model": {"ok": ok, "why": why, "label": self.propose_model.label, "mock": self.propose_model.mock},
                "walker": {"available": st.get("available"), "why": st.get("why"), "bridge": st.get("bridge"),
                           "phase": st.get("phase"), "walker": st.get("walker"), "fake": st.get("fake"), "mock": st.get("mock"),
                           "session_remaining_s": st.get("session_remaining_s"), "status_age_s": st.get("status_age_s"),
                           "safety_stop": st.get("safety_stop"), "end_reason": st.get("end_reason"),
                           "configured_bundle": self.cfg["walker_bundle"],
                           "configured_bundle_sha256": self.cfg.get("walker_bundle_sha256"),
                           "bundle_sha256": st.get("bundle_sha256")},
                "session": self.session_plan(),
                "replay": self.replay}

    def session_plan(self):
        """What Start Task does now: 'terminal' (use the operator's terminal walker, as before), 'dashboard' (launch one
        walker session from the dashboard) or 'refused' (why). The dashboard flow itself is NOT wired into start() yet
        (work in progress 2026-12-09): with walker_launch unset this always says 'terminal'."""
        if self.cfg.get("walker_launch") != "dashboard":
            return {"mode": "terminal", "why": "walker_launch is not 'dashboard': launch the walker in a terminal"}
        running = walker_session.find_walkers()
        if running:
            return {"mode": "terminal", "why": f"walker already running (pid {running[0]['pid']}): terminal workflow"}
        why = self.sessions.refusal()
        return {"mode": "refused", "why": why} if why else {"mode": "dashboard", "why": None}

    def snapshot(self):
        with self.lock:
            task = self.task
            return {"task": self._lean(task) if task else None, "replay": self.replay,
                    "recent": [{k: t.get(k) for k in ("task_id", "state", "goal", "outcome", "created_at")} for t in list(self.recent)[-5:]]}

    def get_map(self, task_id):
        with self.lock:
            if self.task and self.task["task_id"] == task_id and self.task.get("_map"):
                return self.task["_map"].to_json()
        path = CAPTURES / "agent" / f"{task_id}-map.json"
        return json.loads(path.read_text()) if path.exists() else None

    def get(self, task_id):
        with self.lock:
            if self.task and self.task["task_id"] == task_id:
                return self._public(self.task)
        path = self.records / f"{task_id}.json"
        return json.loads(path.read_text()) if path.exists() else None

    # ------------------------------------------------------------------ operator requests (HTTP handlers; return quickly)
    def start(self, client_id, request_id, mode="run"):
        if not client_id or not request_id:
            raise ValueError("client_id and request_id are required")
        if mode not in ("run", "propose"):
            raise ValueError("mode must be 'run' or 'propose'")
        with self.lock:
            known = self.requests.get(request_id)
            if known:
                return dict(self._lean(self.task) if self.task and self.task["task_id"] == known else self.get(known), duplicate=True)
            if self.task and self.task["state"] not in TERMINAL:
                raise Busy(f"Task {self.task['task_id']} is already active ({self.task['state']}). Stop it first.", self._lean(self.task))
            now = time.time()
            task_id = f"t{time.strftime('%H%M%S')}-{uuid.uuid4().hex[:4]}"
            task = {"task_id": task_id, "created_at": now, "operator": str(client_id)[:64], "request_id": request_id,
                    "state": "starting", "state_detail": None, "state_at": now, "goal": None, "recordings": [], "steps": [],
                    "goal_parts_completed": [], "mode": mode, "manual_repositions": [],
                    "_observe": threading.Event(), "_observe_req": None,
                    "odometry": {"baseline": None, "segments": [], "map_version": 0},
                    "_map": None, "_lidar_prev": None, "_next": None, "_baseline_stop": None, "_tracker": None,
                    "outcome": None, "replay": self.replay, "model": self._model_for(mode).label, "operator_connected": True,
                    "_cancel": threading.Event(), "_again": threading.Event(), "_rec": None, "_motion": None, "_cancel_kind": None}
            task["_map"] = agent_odometry.TaskMap(task_id, CAPTURES / "agent" / f"{task_id}-map.json")   # fresh map per task
            self.requests[request_id] = task_id
            self.client_seen(client_id)
            rec = self.mic_factory(int(self.cfg["recording_max_s"]))      # DeviceBusy etc. propagate to the caller
            task["_rec"] = rec
            self.task = task
            self._set(task, "recording", f"Pi microphone · up to {self.cfg['recording_max_s']} s · press Finish Recording when done")
            task["recording_started_at"] = time.time()
        self._event(task, "Agent_Task", "started", task_id, None,
                    source=f"{'Start Observation Test' if mode == 'propose' else 'Start Task'} button (tab {short(client_id)})",
                    reason=("Observation-only test (proposals only; no walker command): " if mode == "propose" else "Spoken task: ")
                           + "recording the goal on the Pi microphone")
        self._event(task, "Record_Task", "started", f"{task_id}-rec1", task_id, source="Pi microphone (agent task)")
        threading.Thread(target=self._run, args=(task,), name=f"agent-{task_id}", daemon=True).start()
        return self._lean(task)

    def finish_recording(self, client_id, task_id):
        with self.lock:
            task = self._current(task_id)
            rec = task.get("_rec")
            if task["state"] != "recording" or rec is None:
                return dict(self._lean(task), note="not recording")
            self._set(task, "transcribing", f"Finish Recording (tab {short(client_id)}); transcribing on the Pi")
        rec.finish("button")
        return self._lean(task)

    def record_again(self, client_id, task_id):
        with self.lock:
            task = self._current(task_id)
            if task["state"] != "needs_recording":
                return dict(self._lean(task), note="not waiting for a recording")
            self.client_seen(client_id)
            task["_again"].set()
        return self._lean(task)

    def observe_again(self, client_id, task_id, moved, note=""):
        """Observation-only test: the operator asks for a fresh observation and decision, saying whether they moved
        the robot by hand since the last one."""
        if not isinstance(moved, bool):
            raise ValueError("moved must be true or false")
        with self.lock:
            task = self._current(task_id)
            if task["mode"] != "propose":
                raise ValueError("Observe again is only for an observation-only test")
            if task["state"] != "awaiting_observe" or task["_observe"].is_set():
                return dict(self._lean(task), note="not waiting for Observe")
            self.client_seen(client_id)
            task["_observe_req"] = {"moved": moved, "note": str(note or "").strip()[:200], "tab": short(client_id), "at": time.time()}
            task["_observe"].set()
            self._set(task, "observing", "Observe requested" + (" (robot moved by hand)" if moved else " (robot not moved)"))
        return self._lean(task)

    def retry_model(self, client_id, task_id):
        """Observation-only test, after a step ended without a proposal because the model request failed (timeout,
        HTTP 503, network...): one fresh observation and ONE model request with the same bound goal. Nothing is sent
        to the walker. A second click while that runs is ignored (the request is consumed once)."""
        with self.lock:
            task = self._current(task_id)
            if task["mode"] != "propose":
                raise ValueError("Retry Gemini is only for an observation-only test")
            last = task["steps"][-1] if task["steps"] else None
            if task["state"] != "awaiting_observe" or task["_observe"].is_set():
                return dict(self._lean(task), note="not waiting (a request is already running or the test ended)")
            if last is None or last.get("decision") or not last.get("model_error"):
                raise ValueError("the last step has no failed model request to retry")
            self.client_seen(client_id)
            task["_observe_req"] = {"moved": False, "note": "", "tab": short(client_id), "at": time.time(),
                                    "retry_of": last["tag"], "retry_after": last["model_error"]["kind"]}
            task["_observe"].set()
            self._set(task, "observing", f"Retry Gemini: fresh observation, then one model request (after {last['model_error']['kind']})")
        return self._lean(task)

    def stop(self, client_id, task_id=None, reason=None, kind="operator"):
        """Stop Task: immediate. Sends Stop_and_Stand now if an agent walk is in progress; the loop then waits for standing."""
        with self.lock:
            task = self.task
            if task is None or task["state"] in TERMINAL or (task_id and task["task_id"] != task_id):
                return self._lean(task) if task else None
            if task["_cancel"].is_set():
                return dict(self._lean(task), duplicate=True)
            reason = reason or f"Stop Task button (tab {short(client_id)})"
            task["_cancel_kind"], task["_cancel_reason"] = kind, reason
            task["_cancel"].set()
            self._set(task, "stopping", reason)
            motion = task.get("_motion")
            rec = task.get("_rec")
        sent = None
        if motion and motion["command"] == "Walk_Forward" and not motion.get("stop_line") and task["mode"] != "propose":
            try:
                sent = motion["stop_line"] = self.walker.send("Stop_and_Stand", f"{task['task_id']}-stop")
            except Exception as exc:  # noqa: BLE001 - reported; the walker's own lease still stops the walk
                sent = f"FAILED to write Stop_and_Stand: {exc} (walker lease will stop the walk)"
        if rec is not None:
            threading.Thread(target=rec.abort, daemon=True).start()
        self._event(task, "Stop_Task", "info", f"{task['task_id']}-stop", task["task_id"],
                    source=reason if kind != "operator" else f"Stop Task button (tab {short(client_id)})",
                    summary=("Stop_and_Stand sent now: " + sent) if sent else
                    ("Turn in progress: it finishes and stands by itself" if motion else "No motion in progress"))
        return self._lean(task)

    def _current(self, task_id):
        task = self.task
        if task is None or (task_id and task["task_id"] != task_id):
            raise LookupError("No such active task")
        return task

    # ------------------------------------------------------------------ the loop (one thread per task)
    def _check(self, task):
        if task["_cancel"].is_set():
            raise Cancelled()
        limit = self.cfg["propose_max_task_s" if task["mode"] == "propose" else "max_task_s"]
        if time.time() - task["created_at"] > limit:
            raise TaskEnd("needs_help", f"Task time limit {limit:g} s reached")

    def _run(self, task):
        try:
            self._goal(task)
            if task["mode"] == "propose":
                self._propose_loop(task)
            else:
                self._prepare(task)
                self._lidar_baseline(task, task["_ready_at"], task["_ready_how"])
                self._steps(task)
        except Cancelled:
            kind = task.get("_cancel_kind")
            self._end(task, "stopped", task.get("_cancel_reason") or "stopped", operator_lost=kind == "operator_lost")
        except TaskEnd as end:
            self._end(task, end.outcome, end.message, safety=end.safety)
        except Exception as exc:  # noqa: BLE001
            self._end(task, "failed", f"Internal error: {exc!r}")

    def _goal(self, task):
        tid = task["task_id"]
        for attempt in range(1, int(self.cfg["recording_attempts"]) + 1):
            aid = f"{tid}-rec{attempt}"
            if attempt > 1:
                self._set(task, "needs_recording", "No clear speech recognized. Press Record again and speak the task.")
                task["_again"].clear()
                end = time.monotonic() + self.cfg["recording_wait_s"]
                while not task["_again"].wait(0.2):
                    self._check(task)
                    if time.monotonic() > end:
                        raise TaskEnd("needs_help", "No clear spoken goal (waited for another recording)")
                with self.lock:
                    task["_rec"] = self.mic_factory(int(self.cfg["recording_max_s"]))
                    task["recording_started_at"] = time.time()
                    self._set(task, "recording", f"attempt {attempt} · up to {self.cfg['recording_max_s']} s")
                self._event(task, "Record_Task", "started", aid, tid, source="Pi microphone (agent task)")
            rec = task["_rec"]
            t0 = time.monotonic()
            try:
                result = rec.result()
            except Exception as exc:
                self._event(task, "Record_Task", "failed", aid, tid, source="Pi microphone (agent task)", error=str(exc),
                            duration_s=time.monotonic() - t0)
                self._check(task)
                raise TaskEnd("failed", f"Microphone recording failed: {exc}")
            finally:
                task["_rec"] = None
            self._check(task)
            text = result["text"].strip()
            heard = f"“{text}”" if text else "no speech recognized"
            task["recordings"].append({"attempt": attempt, "text": text, "audio_path": result["audio_path"],
                                       "seconds": result.get("seconds"), "finished_by": result.get("finished_by")})
            self._event(task, "Record_Task", "succeeded", aid, tid, source="Pi microphone (agent task)",
                        summary=f"{result.get('seconds')} s ({result.get('finished_by')}), {heard}" +
                                ("" if clear_goal(text) else " · unclear, another recording needed"),
                        duration_s=time.monotonic() - t0,
                        reason=result.get("transcript_source") if "FIXTURE" in str(result.get("transcript_source")) else None,
                        artifacts=[{"kind": "audio", "path": result["audio_path"], "label": "WAV"}] if result["audio_path"] else [])
            if clear_goal(text):
                with self.lock:
                    task["goal"] = {"text": result["text"], "audio_path": result["audio_path"], "bound_at": time.time(),
                                    "transcript_source": result.get("transcript_source", "Vosk offline transcription of this clip"),
                                    "note": "Verbatim transcript, bound to this task. Later speech is never recorded or used."}
                self._event(task, "Goal_Bound", "info", f"{tid}-goal", tid, summary=f"Goal: “{text}”",
                            reason="Transcript of this task's clip; fixed for the rest of the task")
                return
        raise TaskEnd("needs_help", f"No clear spoken goal after {self.cfg['recording_attempts']} recordings")

    def _wait_status(self, task, pred, timeout, allow_cancel=False):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if not allow_cancel and task["_cancel"].is_set():
                raise Cancelled()
            st = self.walker.status()
            hit = pred(st)
            if hit:
                return st, hit
            if st.get("state") == "ended":
                raise TaskEnd("failed", f"Walker session ended: {st.get('end_reason')}", safety=bool(st.get("safety_stop")))
            time.sleep(0.05)
        return self.walker.status(), None

    def _wait_for_walker(self, task, st):
        """2026-12-13: the goal is recorded before the walker runs; wait (walker_wait_s) for the user to start a walker
        session. Each second the walker stands is exposure to its stale-servo stop, so it should not stand through the
        recording and transcription. A leftover 'ended' status from an earlier session is waited through. Returns the
        newest status (available or not); never sends a command."""
        limit = float(self.cfg.get("walker_wait_s") or 0)
        if limit <= 0 or self.replay:
            return st
        tid = task["task_id"]
        t0 = time.monotonic()

        def why(s):
            if s.get("state") == "ended":       # a status file left by an EARLIER walker session, not the one being started
                return (f"no running walker session is publishing its status (the last status file is from an earlier "
                        f"session, {s.get('status_age_s')} s old: {s.get('end_reason')}). Start the walker with the "
                        f"BLUEBOT_AGENT_STATUS=... command the launcher prints")
            return s.get("why")
        self._event(task, "Walker_Wait", "started", f"{tid}-wait", tid,
                    reason=f"Goal recorded; waiting up to {limit:g} s for the walker session (start the walker now: "
                           f"Enter 1, Enter 2). Now: {why(st)}")
        self._set(task, "preparing", f"Goal recorded. Start the walker now (waiting up to {limit:g} s): {why(st)}")
        end, shown = t0 + limit, why(st)
        try:
            while time.monotonic() < end:
                self._check(task)
                st = self.walker.status()
                if st.get("available"):
                    self._event(task, "Walker_Wait", "succeeded", f"{tid}-wait", tid, duration_s=time.monotonic() - t0,
                                summary=f"walker session running (pid {st.get('pid')}, session t {st.get('session_t')} s)")
                    return st
                if why(st) != shown and st.get("state") != "ended":
                    shown = why(st)
                    self._set(task, "preparing", f"Goal recorded. Waiting for the walker: {shown}")
                time.sleep(0.25)
        except (Cancelled, TaskEnd) as exc:
            self._event(task, "Walker_Wait", "failed", f"{tid}-wait", tid, duration_s=time.monotonic() - t0,
                        error=f"wait ended ({'Stop Task' if isinstance(exc, Cancelled) else exc}) before a walker session "
                              f"was seen: {why(st)}")
            raise
        self._event(task, "Walker_Wait", "failed", f"{tid}-wait", tid, duration_s=time.monotonic() - t0,
                    error=f"No walker session within {limit:g} s: {st.get('why')}")
        return st

    def _prepare(self, task):
        """Explicit transition to a controller-confirmed standing hold before the model gets control."""
        tid = task["task_id"]
        self._set(task, "preparing", "Checking the walker's standing hold")
        st = self.walker.status()
        task["dispatch"] = {"enabled": bool(st.get("available")), "why": st.get("why")}
        task["_ready_at"], task["_ready_how"] = time.time(), "walker unavailable: stillness NOT confirmed by the walker"
        if not st.get("available"):
            st = self._wait_for_walker(task, st)
            task["dispatch"] = {"enabled": bool(st.get("available")), "why": st.get("why")}
        if not st.get("available"):
            self._event(task, "Walker_Link", "info", f"{tid}-walker", tid, summary="Dispatch disabled: " + str(st.get("why")),
                        reason="Observations and model decisions still run; no command will be sent")
            return
        if st.get("phase") == "standing" and not st.get("pending"):
            task["_ready_at"], task["_ready_how"] = time.time(), "walker standing hold confirmed"
            self._event(task, "Stand_Hold", "info", f"{tid}-hold", tid, summary=f"Walker already in the standing hold "
                        f"(session t {st.get('session_t')} s, {st.get('session_remaining_s')} s left)")
            return
        t0 = time.monotonic()
        self._event(task, "Stand_Hold", "started", f"{tid}-hold", tid,
                    reason=f"Walker phase {st.get('phase')!r} ({(st.get('segment') or {}).get('why')}); the agent starts from standing only")
        line = None
        if st.get("phase") == "walk":
            seg_why = str((st.get("segment") or {}).get("why"))
            line = self.walker.send("Stop_and_Stand", f"{tid}-hold")
            self._set(task, "preparing", f"Sent `{line}` (walking since: {seg_why}); waiting for standing")
        else:
            self._set(task, "preparing", f"Waiting for the walker to stand (phase {st.get('phase')})")
        limit = self.cfg["stand_timeout_s"] + (self.cfg["turn_timeout_s"] if st.get("phase") in ("turn", "finish") else 4.0)
        st, ok = self._wait_status(task, lambda s: s.get("available") and s.get("phase") == "standing" and not s.get("pending"), limit)
        if not ok:
            self._event(task, "Stand_Hold", "failed", f"{tid}-hold", tid, error=f"No standing hold within {limit:g} s (phase {st.get('phase')})",
                        duration_s=time.monotonic() - t0)
            raise TaskEnd("failed", f"Walker did not reach the standing hold within {limit:g} s")
        task["_ready_at"], task["_ready_how"] = time.time(), "walker standing hold confirmed"
        self._event(task, "Stand_Hold", "succeeded", f"{tid}-hold", tid, duration_s=time.monotonic() - t0,
                    summary=(f"`{line}` → " if line else "") + f"standing confirmed at session t {st.get('session_t')} s")

    def _steps(self, task):
        tid = task["task_id"]
        previous, observe_only, no_progress = None, 0, 0
        for n in range(1, int(self.cfg["max_steps"]) + 2):
            self._check(task)
            if n > self.cfg["max_steps"]:
                raise TaskEnd("needs_help", f"Step limit {self.cfg['max_steps']} reached without completing the goal")
            tag = f"{tid}-s{n}"
            step = {"n": n, "tag": tag, "state": "observing", "started_at": time.time()}
            with self.lock:
                task["steps"].append(step)
            t_step = time.monotonic()
            self._event(task, f"Agent_Step_{n}", "started", tag, tid, reason=f"Goal: “{task['goal']['text']}”")
            try:
                previous, observe_only, no_progress = self._step(task, step, previous, observe_only, no_progress)
            except (Cancelled, TaskEnd) as exc:
                failed = isinstance(exc, Cancelled) or exc.outcome != "completed"
                msg = "stopped: " + (task.get("_cancel_reason") or "") if isinstance(exc, Cancelled) else exc.message
                step["ended_at"] = time.time()
                if step["state"] not in ("standing", "done"):
                    step["state"] = "aborted" if failed else "done"
                self._event(task, f"Agent_Step_{n}", "failed" if failed else "succeeded", tag, tid,
                            duration_s=time.monotonic() - t_step, **({"error": msg} if failed else {"summary": msg}))
                raise
            step["ended_at"] = time.time()
            self._event(task, f"Agent_Step_{n}", "succeeded", tag, tid, duration_s=time.monotonic() - t_step,
                        summary=step.get("outcome_text") or step["state"])

    def _observe(self, task, step, previous):
        tag = step["tag"]
        lstop = self._lidar_stop(task, step)
        self._set(task, "observing", f"Step {step['n']}: camera still, LiDAR scan match, walker state")
        t0 = time.monotonic()
        st = self.walker.status()
        obs, jpeg, files = agent_observe.observe(self.hub, st, self.cfg, task, step["n"], previous, lstop)
        cam, lid = obs["camera"], obs["lidar"]
        summary = (f"camera {cam.get('age_s', '—')} s old · LiDAR {lid.get('age_s', '—')} s old ({lid['status']}) · heading "
                   + (f"{obs['heading']['yaw_deg']:+.1f}° walker IMU" if obs["heading"]["valid"] else "UNKNOWN")
                   + (f" · walker {obs['walker']['phase']}" if obs["walker"]["available"] else " · walker state UNKNOWN")
                   + " · distance moved UNKNOWN · target distance UNVERIFIED"
                   + (f" · stale/missing: {len(obs['stale_or_missing'])}" if obs["stale_or_missing"] else ""))
        step.update(observation=files, observation_summary=summary, observation_taken_at=obs["taken_at"],
                    thumb=files.get("model_image"))
        arts = ([{"kind": "image", "path": files["model_image"], "label": "model input"}] if files.get("model_image") else []) + \
               [{"kind": "file", "path": files["json"], "label": "observation"}] + \
               ([{"kind": "file", "path": files["lidar_csv"], "label": "LiDAR sweep"}] if files.get("lidar_csv") else [])
        head, dist = obs["heading"], obs["distances"]
        step["panel"] = {
            "image_url": file_url(files.get("model_image")), "image_px": cam.get("model_copy_px"), "image_source": cam.get("source"),
            "full_image_url": file_url(files.get("image")), "lidar_csv_url": file_url(files.get("lidar_csv")),
            "camera_age_s": cam.get("age_s"), "lidar_age_s": lid.get("age_s"), "lidar_status": lid.get("status"),
            "lidar_sweep_seq": lid.get("sweep_seq"), "lidar_sweep_at": lid.get("captured_at"), "lidar_frame": lid.get("frame"),
            "lidar_sectors": [{"label": x["label"], "nearest_m": x["nearest_m"]} for x in lid.get("sectors") or []],
            "heading": f"{head['yaw_deg']:+.1f}° ({head['source']})" if head["valid"] else
                       "unknown — no walker IMU reading" + ("" if self.hub.imu_enabled else "; the hub's IMU reader is off"),
            "walker": obs["walker"]["phase"] if obs["walker"]["available"] else
                      "unknown — " + short_why(obs["walker"]["why"]),
            "distances": dist, "observed_at": obs["taken_at"], "odometry_text": (step.get("odometry") or {}).get("text")}
        self._event(task, "Observe", "succeeded" if jpeg else "failed", f"{tag}-obs", tag, duration_s=time.monotonic() - t0,
                    summary=summary, artifacts=arts, **({} if jpeg else {"error": "camera frame missing"}))
        self._check(task)
        return obs, jpeg, st

    def _step(self, task, step, previous, observe_only, no_progress):
        obs, jpeg, st = self._observe(task, step, previous)
        available, unavailable = contract.available_actions(self.cfg, st, camera_ok=obs["camera"]["status"] == "ok")
        step["available_actions"], step["unavailable_actions"] = sorted(available), unavailable
        decision = self._decide(task, step, obs, jpeg, available, unavailable)
        step["decision"] = decision
        act = decision["action"]
        if act == "goal_complete":
            step["state"], step["outcome_text"] = "done", "goal complete"
            raise TaskEnd("completed", f"Goal complete. Evidence: {decision['evidence']}")
        if act == "need_help":
            step["state"] = "done"
            raise TaskEnd("needs_help", f"Model asked for help: {decision['reason']}")
        if decision["progress"] == "no" and previous and previous.get("action") not in ("observe", None):
            no_progress += 1
            if no_progress >= self.cfg["max_no_progress"]:
                raise TaskEnd("needs_help", f"No observable progress in {no_progress} consecutive steps")
        else:
            no_progress = 0
        if act in ("take_picture", "observe"):
            task["_next"] = None
        if act == "take_picture":
            out = self._take_picture(task, step, decision)
            task["_next"] = {"after": time.time(), "move": {"kind": "none", "action": "take_picture()"}}
            return out, 0, no_progress
        if act == "observe":
            observe_only += 1
            if observe_only > self.cfg["max_observe_only"]:
                raise TaskEnd("needs_help", f"More than {self.cfg['max_observe_only']} observation-only steps in a row")
            step["state"], step["outcome_text"] = "done", "sensor-only step (no motion)"
            task["_next"] = {"after": time.time(), "move": {"kind": "none", "action": "observe()"}}
            return {"action": "observe", "result": "no motion"}, observe_only, no_progress
        result = self._execute(task, step, decision, obs)
        task["_next"] = {"after": result["standing_confirmed_unix_s"],
                         "move": {"kind": "walker", "label": "walk" if decision["walker_command"] == "Walk_Forward" else "turn",
                                  "action": contract.describe(decision), "command": step.get("command_line")}}
        if decision["walker_command"] == "Walk_Forward":
            # 2026-12-13 (user): a walk is not a completed goal part just because the walker stood again. The distance
            # walked is measured by LiDAR at the next stop; the model walks again for the remainder until it is reached.
            self._event(task, "Walk_Executed", "info", f"{step['tag']}-walk", step["tag"],
                        summary=f"walked {result.get('walked_s')} s and stood; the distance comes from the LiDAR at the next "
                                "stop (a walk is never marked complete by itself)")
        else:
            self._complete_part(task, step, decision, f"walker reported standing (segment {result['segment']}, session t "
                                                      f"{result['session_t']} s)", measured_turn_deg=result.get("measured_turn_deg"))
        limit = self.cfg.get("run_max_walks")
        if limit and decision["walker_command"] == "Walk_Forward":
            walks = sum(1 for s in task["steps"] if s.get("command_line", "").startswith("Walk_Forward")
                        and (s.get("outcome") or {}).get("result") == "standing confirmed")
            if walks >= limit:
                raise TaskEnd("completed", f"Trial complete: {walks} Walk_Forward segment(s) (run_max_walks {limit}); "
                                           f"walked {result.get('walked_s')} s, stopped by {result.get('stopped_by')}, walker "
                                           f"reported standing at session t {result['session_t']} s. The goal was not evaluated.")
        return result, 0, no_progress

    # ------------------------------------------------------------------ LiDAR stops: baseline, odometry, task map
    def _track_start(self, task, sweep, name):
        """Intermediate-sweep recording + tracking from this stop's sweep until the next stop (never the model)."""
        lidar = getattr(self.hub, "lidar", None)
        if not self.cfg.get("lidar_tracking", True) or lidar is None or not hasattr(lidar, "listeners"):
            return None
        self._track_stop(task)
        try:
            tr = lidar_motion.LiveTracker(lidar, sweep, CAPTURES / "agent" / name, label=name)
        except Exception as exc:  # noqa: BLE001 - tracking is optional; the stop match still runs without it
            print(f"[agent] LiDAR tracking not started: {exc!r}", flush=True)
            return None
        tr.start()
        task["_tracker"] = tr
        return tr

    def _track_stop(self, task):
        tr, task["_tracker"] = task.get("_tracker"), None
        if tr is not None:
            try:
                tr.stop()
            except Exception:  # noqa: BLE001
                pass
        return tr

    def _lidar_capture(self, task, tag, after):
        sweep, info = agent_odometry.wait_fresh_sweep(self.hub, after, task["_cancel"])
        if info.get("cancelled"):
            raise Cancelled()
        csv = agent_observe.save_sweep(sweep, CAPTURES / "agent" / f"{tag}-lidar.csv") if sweep else None
        return sweep, csv, info

    def _lidar_baseline(self, task, after, how):
        """S0: one complete sweep started after the robot became stationary. Map origin (0, 0), heading 0°."""
        tid = task["task_id"]
        tag = f"{tid}-s1"
        t0 = time.monotonic()
        sweep, csv, info = self._lidar_capture(task, tag, after)
        ref = agent_odometry.sweep_ref(f"{tid}-S0", sweep) if sweep else {"id": f"{tid}-S0", "seq": None}
        stop = {"k": 0, "id": f"{tid}-S0", "step_id": tag, "kind": "baseline", "label": "baseline S0", "stationary": how,
                "pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0} if sweep else None,
                "localized_via": "baseline: defines the task map" if sweep else None, "linked_to_previous": False,
                "reason": None if sweep else info.get("why"), "sweep": ref, "csv_url": file_url(csv),
                "points_own": agent_odometry.own_points(sweep) if sweep else [], "_sweep": sweep}
        task["_map"].add(stop)
        if sweep:
            self._track_start(task, sweep, f"{tid}-S0-S1")
        with self.lock:
            task["odometry"]["baseline"] = {"captured": bool(sweep), "sweep": ref, "stationary": how,
                                            "wait_s": info.get("wait_s"), **({} if sweep else {"why": info.get("why")})}
            task["odometry"]["map_version"] = task["_map"].version
            task["_lidar_prev"] = stop
            task["_baseline_stop"] = {"sweep": sweep, "csv": csv, "why": info.get("why"), "odometry": None,
                                      "stop_at": after, "wait_s": info.get("wait_s")}
        arts = [{"kind": "file", "path": csv, "label": "baseline sweep S0"}] if csv else []
        if sweep:
            self._event(task, "LiDAR_Baseline", "succeeded", f"{tid}-S0", tid, duration_s=time.monotonic() - t0, artifacts=arts,
                        summary=f"baseline captured: S0 = sweep #{sweep['seq']} ({sweep.get('points')} points, started "
                                f"{info['wait_s']:.2f} s after the robot was still) · task map origin (0, 0), heading 0°",
                        reason=how)
        else:
            self._event(task, "LiDAR_Baseline", "failed", f"{tid}-S0", tid, duration_s=time.monotonic() - t0,
                        error=f"baseline not captured: {info.get('why')}. Distance traveled stays unknown for this task.")

    def _lidar_stop(self, task, step):
        """This stop's own sweep for the observation, CSV and model, plus a callable that finishes the scan match
        (S_previous -> S_this) started here; agent_observe calls it after the camera still, so the two overlap."""
        if step["n"] == 1 or not task.get("_next"):
            b = task["_baseline_stop"] if step["n"] == 1 else None
            if b is not None:
                step["timing"] = {"stop_at_unix_s": round(b["stop_at"], 3), "sweep_wait_s": b["wait_s"]}
                return b
        tid, m, prev, nxt = task["task_id"], task["_map"], task["_lidar_prev"], task.get("_next")
        if nxt is None:        # cannot happen in the loops; never guess a stop time
            nxt = {"after": time.time(), "move": {"kind": "none", "action": "unknown"}}
        k = len(m.stops)
        sid = f"{tid}-S{k}"
        move = nxt["move"]
        self._set(task, "observing", f"Step {step['n']}: waiting for a complete LiDAR sweep started after the stop")
        sweep, csv, info = self._lidar_capture(task, step["tag"], nxt["after"])
        timing = step["timing"] = {"stop_at_unix_s": round(nxt["after"], 3), "sweep_wait_s": info.get("wait_s")}
        tr = self._track_stop(task)                       # intermediate sweeps up to this stop's sweep
        track = tr.state() if tr is not None else None
        clouds = tr.tracker.keyframe_clouds() if tr is not None else None
        if sweep is not None:
            self._track_start(task, sweep, f"{tid}-S{k}-S{k + 1}")
        prev_sweep = prev.get("_sweep") if prev else None
        reloc_stop = m.last_localized() if prev is not None and prev["pose"] is None else None
        done = box = None
        if sweep is not None and (prev_sweep is not None or reloc_stop is not None):
            done, box = agent_odometry.start_match(prev_sweep, sweep, reloc_stop["_sweep"] if reloc_stop else None,
                                                   tracker=tr.tracker if tr is not None else None)

        def finish():
            t_block = time.monotonic()
            if done is not None:
                while not done.wait(0.05):
                    if task["_cancel"].is_set():
                        raise Cancelled()                 # the worker's late result is discarded
            timing["match_wait_after_camera_s"] = round(time.monotonic() - t_block, 3)
            if sweep is None:
                result = lidar_odometry.unknown(info.get("why") or "no sweep")
            elif prev_sweep is None:
                result = lidar_odometry.unknown(f"the previous stop {prev['id'] if prev else '?'} has no sweep "
                                                f"({(prev or {}).get('reason')})")
            else:
                result = box["result"]
                timing["match_s"], timing["match_cpu_s"] = box["match_s"], box["cpu_s"]
            seg, stop, pose, why = agent_odometry.build_stop(
                prev, k, sid, step["tag"], move, sweep, file_url(csv), result, reloc_stop,
                box.get("reloc") if box is not None and reloc_stop is not None else None,
                track=track, tracking=tracking_summary(track) if track is not None else None, track_clouds=clouds)
            ref, linked = stop["sweep"], stop["linked_to_previous"]
            if track is not None:
                timing["tracking_match_ms_p50"], timing["tracking_rate_hz"] = track["match_ms_p50"], track["rate_hz"]
            if reloc_stop is not None and box is not None and "reloc" in box and not linked:
                timing["reloc_s"] = box["reloc_s"]
            if box is not None and "result" in box:
                vpath = CAPTURES / "agent" / f"{tid}-{seg['segment'].replace('→', '-')}-verify.json"
                try:
                    vpath.write_text(json.dumps({"segment": seg["segment"], "from_seq": seg["from_sweep"].get("seq"),
                                                 "to_seq": ref.get("seq"), "result": box["result"],
                                                 "reloc": box.get("reloc"), "match_s": box.get("match_s"),
                                                 "cpu_s": box.get("cpu_s"), "tracking": track}, indent=1, default=str))
                    seg["verify_url"] = file_url(vpath)
                except OSError:
                    pass
            m.add(stop)
            with self.lock:
                task["_lidar_prev"] = stop
                task["odometry"]["segments"].append(seg)
                task["odometry"]["map_version"] = m.version
                tot = agent_odometry.totals(task["odometry"]["segments"], pose)
                text = agent_odometry.segment_text(seg)
                step["odometry"] = {"text": text, "segment": seg, "pose": pose, "pose_why": None if pose else why, "totals": tot}
            timing["odometry_added_s"] = round((timing.get("sweep_wait_s") or 0) + timing["match_wait_after_camera_s"], 3)
            where = (f" · map pose S{k} ({pose['x']:+.2f}, {pose['y']:+.2f}) m, {pose['yaw_deg']:+.1f}°"
                     + (" [relocalized]" if not linked else "")) if pose else f" · S{k} UNLOCALIZED: {why}"
            arts = [{"kind": "file", "path": csv, "label": f"sweep S{k}"}] if csv else []
            detail = (f" · sweep wait {timing['sweep_wait_s']:.2f} s, match {timing.get('match_s', 0):.2f} s "
                      f"({timing['match_wait_after_camera_s']:.2f} s of it after the camera)")
            if result["status"] == "estimated":
                self._event(task, "LiDAR_Odometry", "succeeded", f"{step['tag']}-odo", step["tag"], artifacts=arts,
                            summary=text + where + detail)
            else:
                self._event(task, "LiDAR_Odometry", "failed", f"{step['tag']}-odo", step["tag"], artifacts=arts,
                            error=text + where + detail)
            return step["odometry"]

        return {"sweep": sweep, "csv": csv, "why": info.get("why"), "odometry": finish}

    def _propose_loop(self, task):
        """Observation-only test: observe -> one model proposal -> wait for the operator. Never touches the walker."""
        tid = task["task_id"]
        task["dispatch"] = {"enabled": False, "why": "observation-only test: proposals are never executed"}
        self._event(task, "Walker_Link", "info", f"{tid}-walker", tid, summary="Observation-only test: no walker command "
                    "will be sent (no standing hold, no FIFO line, no walker heartbeat)",
                    reason="Each model action is shown as Proposed - not executed; the operator moves the robot by hand")
        self._set(task, "observing", "Keep the robot still: capturing the LiDAR baseline (one full sweep)")
        self._lidar_baseline(task, time.time(), "operator keeps the robot still (observation test; not walker-confirmed)")
        previous = None
        for n in range(1, int(self.cfg["propose_max_steps"]) + 2):
            self._check(task)
            if n > self.cfg["propose_max_steps"]:
                raise TaskEnd("needs_help", f"Observation limit {self.cfg['propose_max_steps']} reached")
            tag = f"{tid}-s{n}"
            step = {"n": n, "tag": tag, "state": "observing", "started_at": time.time(), "mode": "propose"}
            with self.lock:
                task["steps"].append(step)
            t_step = time.monotonic()
            self._event(task, f"Agent_Step_{n}", "started", tag, tid, reason=f"Observation only · goal: “{task['goal']['text']}”")
            decision = None
            try:
                obs, jpeg, st = self._observe(task, step, previous)
                available, unavailable = contract.available_actions(self.cfg, st, camera_ok=obs["camera"]["status"] == "ok",
                                                                    propose=True)
                step["available_actions"], step["unavailable_actions"] = sorted(available), unavailable
                try:
                    decision = self._decide(task, step, obs, jpeg, available, unavailable)
                except TaskEnd as exc:           # model error / reply rejected: shown; the operator may observe again
                    step["problem"] = exc.message
            except Cancelled:
                step["ended_at"], step["state"] = time.time(), "aborted"
                self._event(task, f"Agent_Step_{n}", "failed", tag, tid, duration_s=time.monotonic() - t_step,
                            error="stopped: " + (task.get("_cancel_reason") or ""))
                raise
            step["ended_at"] = time.time()
            if decision:
                step["decision"], step["state"] = decision, "proposed"
                step["outcome"] = {"result": "proposed, not executed"}
                step["outcome_text"] = f"Proposed — not executed: {contract.describe(decision)}"
                self._event(task, "Proposal", "info", f"{tag}-prop", tag, source=self._model(task).label,
                            summary=f"PROPOSED — NOT EXECUTED: {contract.describe(decision)} — {decision['reason']}",
                            reason="Observation-only test: nothing is sent to the walker")
                self._event(task, f"Agent_Step_{n}", "succeeded", tag, tid, duration_s=time.monotonic() - t_step,
                            summary=step["outcome_text"])
            else:
                self._event(task, f"Agent_Step_{n}", "failed", tag, tid, duration_s=time.monotonic() - t_step, error=step["problem"])
            if decision:
                waiting = "Proposed — not executed. Move the robot by hand if you want, then press Observe (moved / not moved), or End test."
            elif step.get("model_error"):
                waiting = ("No proposal received. Press Retry Gemini (same goal, fresh observation, one request), or move "
                           "the robot by hand and press Observe, or End test.")
            else:
                waiting = "No proposal this step. Move the robot by hand if you want, then press Observe (moved / not moved), or End test."
            self._set(task, "awaiting_observe", waiting)
            req = self._wait_observe(task)
            manual = None
            if req.get("retry_of"):
                self._event(task, "Model_Retry", "info", f"{tag}-retry", tag, source=f"operator (tab {req['tab']})",
                            summary=f"Retry Gemini after {req['retry_after']}: one fresh observation and one model request, "
                                    "same goal · nothing sent to the walker")
                step.setdefault("outcome", {})["manual_reposition_after"] = None
                task["_next"] = {"after": req["at"], "move": {"kind": "none", "action": "Retry Gemini (no move reported)",
                                                              "note": None}}
                previous = {"step_id": tag, "proposed": None, "executed": False, "walker_confirmed_movement": None,
                            "model_request_failed": req["retry_after"], "note": "operator pressed Retry Gemini"}
                continue
            if req["moved"]:
                manual = {"after_step": tag, "by": "operator, by hand", "note": req["note"] or None, "at": round(req["at"], 3),
                          "measured": False, "walker_confirmed": False}
                with self.lock:
                    task["manual_repositions"].append(manual)
                self._event(task, "Manual_Reposition", "info", f"{tag}-manual", tag, source=f"operator (tab {req['tab']})",
                            summary="Robot moved by hand — not measured, not walker-confirmed"
                                    + (f": “{req['note']}”" if req["note"] else ""))
            else:
                self._event(task, "Observe_Request", "info", f"{tag}-again", tag, source=f"operator (tab {req['tab']})",
                            summary="Robot not moved (operator) · observing again" + (f": “{req['note']}”" if req["note"] else ""))
            step.setdefault("outcome", {})["manual_reposition_after"] = manual
            task["_next"] = {"after": req["at"], "move": {"kind": "hand" if req["moved"] else "still",
                                                          "action": "moved by hand" if req["moved"] else "not moved (operator)",
                                                          "note": req["note"] or None}}
            previous = {"step_id": tag, "proposed": contract.describe(decision) if decision else None, "executed": False,
                        "walker_confirmed_movement": None,
                        "manual_reposition": manual or {"moved": False, "note": req["note"] or None, "reported_by": "operator"}}

    def _wait_observe(self, task):
        while not task["_observe"].wait(0.2):
            self._check(task)
        self._check(task)
        with self.lock:
            req, task["_observe_req"] = task["_observe_req"], None
            task["_observe"].clear()
        return req

    def _complete_part(self, task, step, decision, confirmed_by, **extra):
        part = decision.get("goal_part") or decision["action"].replace("_", " ")
        with self.lock:
            task["goal_parts_completed"].append({"part": part, "step_id": step["tag"], "action": decision["action"],
                                                 "confirmed_by": confirmed_by, "at": round(time.time(), 3), **extra})
        self._event(task, "Goal_Part_Complete", "info", f"{step['tag']}-part", step["tag"],
                    summary=f"\u201c{part}\u201d complete: {confirmed_by}")

    def _take_picture(self, task, step, decision):
        tag = step["tag"]
        self._set(task, "acting", f"Step {step['n']}: Take_Image()")
        step["state"] = "acting"
        t0 = time.monotonic()
        aid = f"{tag}-photo"
        self._event(task, "Take_Image", "started", aid, tag, reason=decision["reason"])
        try:
            shot = self.hub.take_image()
        except Exception as exc:  # noqa: BLE001
            self._event(task, "Take_Image", "failed", aid, tag, error=str(exc), duration_s=time.monotonic() - t0)
            raise TaskEnd("failed", f"Take_Image() failed: {exc}")
        photo_id = shot.get("capture_id")
        from pathlib import Path
        if not photo_id or not Path(shot.get("image_path", "")).is_file():
            raise TaskEnd("failed", "Take_Image() returned no saved photo ID")
        self._event(task, "Take_Image", "succeeded", aid, tag, duration_s=time.monotonic() - t0,
                    summary=f"saved photo ID {photo_id} ({shot.get('width')}×{shot.get('height')})",
                    artifacts=[{"kind": "image", "path": shot["image_path"], "label": photo_id}])
        step["state"], step["outcome_text"] = "done", f"photo {photo_id} saved"
        step["outcome"] = {"result": "photo saved", "photo_id": photo_id, "image_path": shot["image_path"]}
        self._complete_part(task, step, decision, f"Take_Image() returned saved photo ID {photo_id}", photo_id=photo_id)
        return {"action": "take_picture", "result": "photo saved", "photo_id": photo_id}

    def _decide(self, task, step, obs, jpeg, available, unavailable):
        tag = step["tag"]
        self._set(task, "deciding", f"Step {step['n']}: waiting for {self._model(task).label}")
        history = [{"step_id": s["tag"], "decision": s.get("decision") and contract.describe(s["decision"]),
                    "reason": s.get("decision") and s["decision"]["reason"], "outcome": s.get("outcome")}
                   for s in task["steps"][:-1]][-4:]
        payload = {"step_id": tag, "task_goal_verbatim": task["goal"]["text"],
                   "goal_parts_completed": task["goal_parts_completed"],
                   "available_actions": available, "unavailable_actions": unavailable,
                   "observation": model_observation(obs), "recent_steps_oldest_first": history}
        odo = step.get("odometry")
        payload["lidar_odometry"] = agent_odometry.model_block(task["odometry"], odo, self.cfg)
        extra = []
        if self.cfg.get("map_image_to_model", True) and task.get("_map") is not None:
            # 2026-12-13: the task map with the path traced so far (walks straight, turns as arcs) as a second image
            extra, payload["lidar_odometry"]["map_image"] = agent_trace_map.for_model(
                task["_map"], self.cfg, CAPTURES / "agent" / f"{tag}-map.png")
            step["map_image"] = payload["lidar_odometry"]["map_image"]
            mi = step["map_image"]
            if mi.get("file"):                                  # the dashboard shows the newest map (hub.trace_map_status)
                self.latest_map = {"source": f"task {task['task_id']} · step {step['n']}", "png": mi["file"],
                                   "url": file_url(mi["file"]), "at": time.time(),
                                   "traced_path_total_m": mi.get("traced_path_total_m"), "current_stop": mi.get("current_stop")}
        # 2026-12-13: the hallway layout map (operator's floor plan) + the robot's measured place on it, and walk planning
        # (the walker model sets the speed; the model chooses only the walk time)
        hx, hall = hallway_context.for_model(self.cfg, payload["lidar_odometry"].get("this_stop_map_pose"), task["goal"]["text"])
        if hall is not None:
            payload["hallway"] = hall
            step["hallway"] = {k: hall.get(k) for k in ("status", "robot", "target") if k in hall}
            tgt = hall.get("target") or {}
            dist = payload["observation"].get("distances") if isinstance(payload["observation"], dict) else None
            if isinstance(dist, dict) and tgt.get("to_far_side_goal_point"):
                door = hall["doors"][tgt["door"]]
                payload["observation"] = dict(payload["observation"], distances=dict(dist, distance_remaining_to_target={
                    "value_m": tgt["to_far_side_goal_point"]["distance_m"],
                    "status": "estimated: the LiDAR pose of this stop placed on the hallway layout (not camera, not speed × time)",
                    "applies_to": f"the far-side goal point of {door['name']} {door['far_side_goal_point']} (through the "
                                  f"doorway by {hall['pass_through_m']:g} m)", "see": "hallway.target"}))
                unk = dict(payload["observation"].get("unknown") or {})
                unk.pop("distance_remaining_to_target", None)
                payload["observation"]["unknown"] = unk
        payload["walk_planning"] = hallway_context.walk_planning(self.cfg, task["steps"])
        extra = hx + extra                                   # camera, hallway layout map, LiDAR task map
        if step.get("timing") is not None and step["timing"].get("stop_at_unix_s"):
            step["timing"]["stop_to_model_request_s"] = round(time.time() - step["timing"]["stop_at_unix_s"], 3)
        propose = task["mode"] == "propose"
        if propose:
            payload["mode"] = {"observation_only": True,
                               "note": "Your action is a proposal shown to the operator; nothing is executed. goal_parts_completed "
                                       "lists only results the Pi confirmed. The operator may move the robot by hand between steps "
                                       "(manual_repositions): such moves are not measured and not walker-confirmed."}
            payload["manual_repositions"] = task["manual_repositions"]
        prompt = json.dumps(payload, indent=1, default=str)
        schema = contract.response_schema(self.cfg)
        record = CAPTURES / "agent" / f"{tag}-request.json"
        record.write_text(json.dumps({"step_id": tag, "model": self._model(task).label,
                                      "body": agent_gemini.readable(agent_gemini.build_body(prompt, jpeg, schema, extra_images=extra),
                                                                    jpeg or b"", extra_images=extra)}, indent=1))
        step["request_file"] = str(record)
        box, done = {}, threading.Event()
        sent = time.time()

        def worker():
            try:
                box["reply"], box["meta"] = self._model(task).decide(prompt, jpeg, schema, task["_cancel"],
                                                              max_attempts=1 if propose else 2, extra_images=extra)
            except Exception as exc:  # noqa: BLE001
                box["error"] = exc
            finally:
                done.set()
                if step.get("superseded"):                      # the task was stopped meanwhile: record and discard
                    late = round(time.time() - sent, 2)
                    step["late_reply"] = {"after_s": late, "reply": box.get("reply"), "error": str(box.get("error") or "") or None}
                    self._event(task, "Late_Model_Reply_Discarded", "info", f"{tag}-late", tag, source=self._model(task).label,
                                summary=f"Reply arrived {late} s after the request, after the task was stopped; not used"
                                        + (f" (would have been {box['reply'].get('action')})" if box.get("reply") else ""))

        step["state"] = "deciding"
        self._event(task, "Model_Decision", "started", f"{tag}-dec", tag, source=self._model(task).label)
        threading.Thread(target=worker, name=f"model-{tag}", daemon=True).start()
        while not done.wait(0.05):
            if task["_cancel"].is_set():
                step["state"], step["superseded"] = "superseded", True
                self._event(task, "Model_Decision", "failed", f"{tag}-dec", tag, source=self._model(task).label,
                            error="Task stopped while the model request was pending; any late reply is discarded",
                            duration_s=time.time() - sent)
                raise Cancelled()
        latency = round(time.time() - sent, 2)
        reply_file = CAPTURES / "agent" / f"{tag}-reply.json"
        reply_file.write_text(json.dumps({"step_id": tag, "model": self._model(task).label, "latency_s": latency,
                                          "reply": box.get("reply"), "meta": box.get("meta"),
                                          "error": str(box["error"]) if "error" in box else None,
                                          "error_kind": getattr(box.get("error"), "kind", None),
                                          "http_timing": (box.get("meta") or {}).get("http_timing")
                                          or getattr(box.get("error"), "timing", None)}, indent=1, default=str))
        step["reply_file"] = str(reply_file)
        exchange = [{"kind": "file", "path": str(step["request_file"]), "label": "request"},
                    {"kind": "file", "path": str(reply_file), "label": "reply"}]
        if "error" in box:
            exc = box["error"]
            kind = getattr(exc, "kind", "error")
            step["state"] = "model_error"
            tmg = getattr(exc, "timing", None) or {}
            step["model_error"] = {"kind": kind, "message": str(exc), "latency_s": latency,
                                   "failed_phase": tmg.get("failed_phase"), "http_status": tmg.get("http_status")}
            self._event(task, "Model_Decision", "failed", f"{tag}-dec", tag, source=self._model(task).label,
                        error=f"{kind}: {exc}", duration_s=latency, artifacts=exchange)
            raise TaskEnd("failed", f"Model {kind.replace('_', ' ')}: {exc}")
        try:
            decision = contract.validate(box["reply"], self.cfg, available)
        except contract.ContractError as exc:
            step["state"] = "rejected"
            self._event(task, "Model_Decision", "failed", f"{tag}-dec", tag, source=self._model(task).label, duration_s=latency,
                        artifacts=exchange,
                        error=f"Reply rejected by the Pi contract: {exc}. Reply: {json.dumps(box['reply'])[:300]}")
            raise TaskEnd("failed", f"Model reply rejected by the Pi contract: {exc}")
        decision["latency_s"] = latency
        answered = (box.get("meta") or {}).get("model_version")
        decision["model_version"] = answered
        self._event(task, "Model_Decision", "succeeded", f"{tag}-dec", tag,
                    source=self._model(task).label + (f" · answered by {answered}" if answered else ""), duration_s=latency,
                    reason=decision["reason"], artifacts=exchange,
                    summary=f"{contract.describe(decision)}" + (f" for \u201c{decision['goal_part']}\u201d" if decision["goal_part"] else "")
                            + f" · progress {decision['progress']}"
                            + (f" · evidence: {decision['evidence']}" if decision["evidence"] else ""))
        return decision

    def _execute(self, task, step, decision, obs):
        if task["mode"] == "propose":
            raise RuntimeError("internal: dispatch refused in an observation-only test")
        tag, cmd = step["tag"], decision["walker_command"]
        cid = f"{tag}-cmd"
        st = self.walker.status()
        refuse = None
        if not st.get("available"):
            refuse = f"walker unavailable: {st.get('why')}"
        elif st.get("phase") != "standing" or st.get("pending"):
            refuse = f"walker not in the standing hold (phase {st.get('phase')}, pending {st.get('pending')})"
        elif st.get("faults"):
            refuse = f"walker faults: {st['faults']}"
        elif time.time() - obs["taken_at"] > self.cfg["observation_max_age_s"]:
            refuse = f"observation is {time.time() - obs['taken_at']:.0f} s old"
        else:
            need = (decision.get("seconds", 0) + 3 + self.cfg["stand_timeout_s"] / 3) if cmd == "Walk_Forward" else 20.0
            remaining = st.get("session_remaining_s")
            if remaining is not None and remaining < need:
                refuse = f"walker session ends in {remaining:.0f} s; {cmd} needs about {need:.0f} s"
            lid = obs["lidar"]
            if cmd == "Walk_Forward" and lid.get("front_calibrated") and lid.get("front_nearest_m") is not None \
                    and lid["front_nearest_m"] < self.cfg["min_front_clearance_m"]:
                refuse = f"LiDAR front {lid['front_nearest_m']:.2f} m < {self.cfg['min_front_clearance_m']:g} m"
        if refuse:
            step["state"] = "not_sent"
            self._event(task, "Pi_Command", "failed", cid, tag, error=f"Not sent ({cmd}): {refuse}")
            raise TaskEnd("needs_help", f"{cmd} not sent: {refuse}")
        self._check(task)
        yaw0 = (st.get("imu") or {}).get("yaw_deg")
        motion = {"command": cmd, "tag": tag}
        with self.lock:
            if task["_cancel"].is_set():
                raise Cancelled()
            if step.get("command_line"):
                raise TaskEnd("failed", "internal: second dispatch for one step refused")
            task["_motion"] = motion
            try:
                line = self.walker.send(cmd, tag)
            except agent_walker.WalkerUnavailable as exc:
                task["_motion"] = None
                step["state"] = "not_sent"
                self._event(task, "Pi_Command", "failed", cid, tag, error=str(exc))
                raise TaskEnd("needs_help", str(exc)) from None
            step["command_line"], step["state"] = line, "received"
            self._set(task, "received", f"`{line}` written to the walker FIFO (submitted, not yet accepted)")
        t0 = time.monotonic()
        self._event(task, "Pi_Command", "started", cid, tag, summary=f"FIFO `{line}` (submitted)")
        try:
            return self._follow(task, step, decision, motion, cid, t0, yaw0)
        finally:
            with self.lock:
                task["_motion"] = None

    def _follow(self, task, step, decision, motion, cid, t0, yaw0):
        tag, cmd, n = step["tag"], motion["command"], step["n"]
        st, rec = self._wait_status(task, lambda s: self.walker.command_record(s, tag), 2.0, allow_cancel=True)
        if not rec:
            self._safe_stop(task, motion, "end")
            self._event(task, "Pi_Command", "failed", cid, tag, error="The walker recorded no such command within 2 s")
            raise TaskEnd("failed", f"{cmd} submitted but never acknowledged by the walker")
        if not rec.get("accepted"):
            step["state"] = "rejected"
            self._event(task, "Pi_Command", "failed", cid, tag, error=f"Rejected by the walker: {rec.get('why')}")
            raise TaskEnd("needs_help", f"Walker rejected {cmd}: {rec.get('why')}")
        step["state"] = "accepted"
        self._set(task, "accepted", f"{cmd} accepted at session t {rec.get('session_t')} s")
        self._event(task, "Pi_Command", "succeeded", cid, tag, duration_s=time.monotonic() - t0,
                    summary=f"FIFO `{step['command_line']}` → accepted by the walker at session t {rec.get('session_t')} s")
        oid = f"{tag}-out"
        st, seg = self._wait_status(task, lambda s: (s.get("segment") or {}).get("why", "").endswith(f"#{tag})") and s["segment"],
                                    3.0, allow_cancel=True)
        if not seg:
            self._safe_stop(task, motion, "end")
            raise TaskEnd("failed", f"{cmd} accepted but no new segment started")
        seg_i = seg["i"]
        t_act = time.monotonic()
        step["state"] = "acting"
        self._set(task, "acting", f"{cmd}: acting (segment {seg_i}" + (f", Pi stops it after {decision['seconds']:g} s)" if cmd == "Walk_Forward" else
                                                                         ", the walker finishes and stands by itself)"))
        self._event(task, "Walker_Outcome", "started", oid, tag, summary=f"acting: segment {seg_i} {seg['kind']}")
        limit = (decision["seconds"] + 3.0 + self.cfg["stand_timeout_s"]) if cmd == "Walk_Forward" else self.cfg["turn_timeout_s"]
        timeline, walked, phase = [f"acting (segment {seg_i})"], None, "walk"
        while True:
            st = self.walker.status()
            if st.get("state") == "ended":
                why = st.get("end_reason")
                safety = bool(st.get("safety_stop"))
                step["state"] = "aborted"
                step["outcome"] = {"result": "safety stop" if safety else "walker ended", "message": why,
                                   "after_s": round(time.monotonic() - t_act, 2), "command": step["command_line"]}
                self._event(task, "Walker_Outcome", "failed", oid, tag, duration_s=time.monotonic() - t_act,
                            error=("SAFETY STOP (not retried): " if safety else "Walker ended: ") + str(why))
                raise TaskEnd("failed", ("Safety stop during " if safety else "Walker ended during ") + f"{cmd}: {why}", safety=safety)
            if not st.get("bridge") or (st.get("status_age_s") or 0) > self.cfg["walker_status_stale_s"] or \
                    not agent_walker.pid_alive(st.get("pid")):
                step["state"] = "aborted"
                self._event(task, "Walker_Outcome", "failed", oid, tag, error=f"Walker state lost during motion: {st.get('why')}")
                raise TaskEnd("failed", f"Walker state lost during {cmd}: {st.get('why')}")
            seg_now = (st.get("segment") or {}).get("i")
            cur = st.get("phase") if seg_now == seg_i else "superseded"
            if cur != phase:
                phase = cur
                label = {"stopping": "braking"}.get(cur, cur)
                if label in ("braking", "standing", "finish", "turn"):
                    step["state"] = label if label in ("braking", "standing") else "acting"
                    timeline.append(f"{label} at +{time.monotonic() - t_act:.2f} s")
                    self._set(task, step["state"], f"{cmd}: {label}")
                if label == "braking" and walked is None and cmd == "Walk_Forward":
                    walked = st.get("segment_t")          # walking time on the walker's segment clock (walks only)
            if cmd == "Walk_Forward" and cur == "walk" and not motion.get("end_line") and not motion.get("stop_line") \
                    and (st.get("segment_t") or 0) >= decision["seconds"]:
                motion["end_line"] = self.walker.send("Stop_and_Stand", f"{tag}-end")
                timeline.append(f"Pi bound {decision['seconds']:g} s → `{motion['end_line']}`")
            if cur == "standing":
                break
            if cur == "superseded":
                raise TaskEnd("failed", f"Walker started another segment during {cmd}")
            if time.monotonic() - t_act > limit:
                self._safe_stop(task, motion, "end")
                step["state"] = "aborted"
                self._event(task, "Walker_Outcome", "failed", oid, tag, error=f"No standing hold within {limit:g} s ({timeline})")
                raise TaskEnd("failed", f"{cmd}: no standing confirmation within {limit:g} s")
            time.sleep(0.05)
        stops = [c for c in st.get("commands") or [] if c.get("command") == "Stop_and_Stand" and c.get("segment") == seg_i and c.get("accepted")]
        auto = [a for a in st.get("auto_stops") or [] if a.get("segment") == seg_i]
        stop_by = stops[0]["source"] if stops else ("turn finish (automatic)" if cmd != "Walk_Forward" else "?")
        yaw1 = (st.get("imu") or {}).get("yaw_deg")
        outcome = {"result": "standing confirmed", "command": step["command_line"], "segment": seg_i,
                   "acting_to_standing_s": round(time.monotonic() - t_act, 2), "walked_s": walked, "stopped_by": stop_by,
                   "walker_auto_stops": auto, "yaw_before_deg": yaw0, "yaw_after_deg": yaw1,
                   "measured_turn_deg": None if yaw0 is None or yaw1 is None else round(((yaw1 - yaw0 + 180) % 360) - 180, 1),
                   "distance": "not measured during the walk (LiDAR estimate between stops at the next observation)",
                   "standing_confirmed_unix_s": round(time.time(), 3), "session_t": st.get("session_t"), "timeline": timeline}
        step["outcome"], step["state"] = outcome, "standing"
        text = (f"{' → '.join(timeline)} · stopped by {stop_by}" + (f" · walked {walked:.2f} s" if walked else "")
                + (f" · measured yaw {yaw0:+.1f}° → {yaw1:+.1f}°" if yaw0 is not None and yaw1 is not None else "")
                + " · distance not measured")
        step["outcome_text"] = f"{cmd}: standing confirmed"
        self._event(task, "Walker_Outcome", "succeeded", oid, tag, duration_s=time.monotonic() - t_act, summary=text)
        self._set(task, "standing", f"Step {n}: standing confirmed")
        if task["_cancel"].is_set():
            raise Cancelled()
        return {"action": decision["action"], **outcome}

    def _safe_stop(self, task, motion, suffix):
        if motion["command"] == "Walk_Forward" and not motion.get("stop_line"):
            try:
                motion["stop_line"] = self.walker.send("Stop_and_Stand", f"{motion['tag']}-{suffix}")
            except Exception:  # noqa: BLE001 - the walker lease and bound still apply
                pass

    def _end(self, task, outcome, message, safety=False, operator_lost=False):
        self._track_stop(task)
        with self.lock:
            task["outcome"] = {"kind": outcome, "message": message, "safety": safety, "operator_lost": operator_lost, "at": time.time()}
            self._set(task, outcome, message)
            rec = task.get("_rec")
        if rec is not None:
            try:
                rec.abort()
            except Exception:  # noqa: BLE001
                pass
        label = {"completed": "COMPLETED", "stopped": "STOPPED", "failed": "FAILED", "needs_help": "NEEDS HELP"}[outcome]
        detail = {"summary": f"{label}: {message}"} if outcome == "completed" else {
            "summary": label + (" · safety stop, not retried" if safety else "") + (" · operator disconnected" if operator_lost else ""),
            "error": f"{label}: {message}"}
        self._event(task, "Agent_Task", "succeeded" if outcome == "completed" else "failed", task["task_id"], None,
                    duration_s=time.time() - task["created_at"], **detail)
        self._save(task)
        with self.lock:
            self.recent.append(self._lean(task))
