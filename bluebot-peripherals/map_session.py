"""Hand-moved LiDAR map test run by the hub (agent_map_sim.py drives it; the dashboard shows its map).

Same LiDAR odometry as a spoken task's stops, so the result is what the agent would get:
  start   S0 = the first complete sweep that started after the request (robot still) -> task map origin; the live
          tracker (lidar_motion.LiveTracker) starts and follows every sweep while the operator moves the robot by hand;
  stop    tracking stops at the request; the first complete sweep started after it is verified against the previous
          stop with the tracker's pose as the guess, or against the tracker's latest keyframe (lidar_track.
          verify_endpoint, via agent_odometry.start_match), then the stop is added (agent_odometry.build_stop) and
          the map with the traced path is drawn (agent_trace_map). Tracking restarts from the new stop.
Without intermediate tracking a ~1 m hand move between two isolated scans often fails the 0.65 overlap gate (what a
scan sees changes too much); with it, the final scan is matched against a nearby keyframe. No walker command, no model
call. Files: <captures>/map_test/<id>/ map_<k>.png / .jpg (the exact image a model request carries), task_map.json,
S<k>.csv, the tracker's per-segment sweep logs, session.json.
"""
import json
import threading
import time

import agent_odometry
import agent_trace_map
import lidar_motion
import lidar_odometry
from agent_observe import save_sweep
from paths import CAPTURES

ACTIONS = ("walk_forward", "turn_left", "turn_right", "moved by hand")


class MapSession:
    def __init__(self, hub, cfg=lambda: {}, busy=lambda: None, file_url=lambda p: None):
        self.hub, self.cfg, self.busy, self.file_url = hub, cfg, busy, file_url
        self.lock = threading.Lock()          # one request at a time
        self.version = 0
        self.state, self.message = "idle", "No map test. Run agent_map_sim.py on the Pi."
        self.id = self.dir = self.map = self.prev = self.tracker = None
        self.k, self.odometry, self.latest, self.max_t = 0, None, None, None

    # ------------------------------------------------------------------ helpers
    def _set(self, state, message):
        self.state, self.message = state, message
        self.version += 1

    def _sweep(self, after, name):
        sweep, info = agent_odometry.wait_fresh_sweep(self.hub, after, threading.Event())
        csv = save_sweep(sweep, self.dir / f"{name}.csv") if sweep else None
        return sweep, csv, info

    def _track(self, sweep, name):
        lidar = getattr(self.hub, "lidar", None)
        if lidar is None or not hasattr(lidar, "listeners"):
            self.tracker = None
            return
        self.tracker = lidar_motion.LiveTracker(lidar, sweep, self.dir / name, label=name)
        self.tracker.start()

    def _stop_tracking(self):
        tr, self.tracker = self.tracker, None
        if tr is not None and tr.stopped_at is None:
            tr.stop()
        return tr

    def _draw(self):
        k = self.k
        png = self.dir / f"map_{k}.png"
        out = agent_trace_map.render(self.map, self.cfg(), png)
        jpg = self.dir / f"map_{k}.jpg"
        jpg.write_bytes(out["jpeg"])
        s = out["summary"]
        self.latest = {"source": f"map test {self.id} · stop S{k}", "png": str(png), "jpg": str(jpg),
                       "url": self.file_url(png), "at": time.time(), "summary": s,
                       "traced_path_total_m": s["traced_path_total_m"], "current_stop": s["current_stop"]}
        return out

    def _save(self):
        (self.dir / "session.json").write_text(json.dumps({
            "id": self.id, "state": self.state, "message": self.message, "stops": self.k + 1 if self.map else 0,
            "odometry": self.odometry, "max_translation_m": self.max_t,
            "note": "hand-moved LiDAR map test (hub): no walker command, no model call"}, indent=1, default=str))

    # ------------------------------------------------------------------ control (hub threadpool; blocking)
    def start(self, max_translation_m=None):
        why = self.busy()
        if why:
            raise ValueError(f"map test refused: {why}")
        if not self.lock.acquire(blocking=False):
            raise ValueError(f"map test busy ({self.state})")
        try:
            self._stop_tracking()
            self.id = time.strftime("%Y%m%d-%H%M%S")
            self.dir = CAPTURES / "map_test" / self.id
            self.dir.mkdir(parents=True, exist_ok=True)
            self.map = agent_odometry.TaskMap(f"m{self.id[-6:]}", self.dir / "task_map.json")
            self.odometry = {"baseline": None, "segments": [], "map_version": 0}
            self.k, self.prev, self.latest = 0, None, None
            self.max_t = None if max_translation_m is None else float(max_translation_m)
            clicked = time.time()
            self._set("capturing", "S0: waiting for a complete sweep that started after the request (keep still)")
            sweep, csv, info = self._sweep(clicked, "S0")
            if sweep is None:
                self._set("error", f"S0 not captured: {info.get('why')}")
                raise RuntimeError(self.message)
            sid = f"{self.map.task_id}-S0"
            stop = {"k": 0, "id": sid, "step_id": f"{self.map.task_id}-s1", "kind": "baseline", "label": "baseline S0",
                    "stationary": "operator request (map test)", "pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
                    "localized_via": "baseline: defines the task map", "linked_to_previous": False, "reason": None,
                    "sweep": agent_odometry.sweep_ref(sid, sweep), "csv_url": self.file_url(csv),
                    "points_own": agent_odometry.own_points(sweep), "_sweep": sweep}
            self.map.add(stop)
            self.prev = stop
            self.odometry["baseline"] = {"captured": True, "sweep": stop["sweep"], "stationary": stop["stationary"],
                                         "wait_s": info.get("wait_s")}
            self.odometry["map_version"] = self.map.version
            self._track(sweep, "S0-S1")
            self._draw()
            self._set("tracking", f"S0 = sweep #{sweep['seq']}. Move the robot by hand; the LiDAR is tracking"
                                  + ("" if self.tracker else " (NO live tracker: hub LiDAR has no listeners)"))
            self._save()
            return self.result(None, "baseline S0 = task map origin (0, 0), heading 0°")
        finally:
            self.lock.release()

    def stop(self, action="moved by hand", note=None):
        if self.state != "tracking":
            raise ValueError(f"start the map test first (state: {self.state})")
        if not self.lock.acquire(blocking=False):
            raise ValueError(f"map test busy ({self.state})")
        try:
            action = str(action or "moved by hand")[:40]
            clicked = time.time()
            tr = self._stop_tracking()
            track = tr.state() if tr is not None else None
            clouds = tr.tracker.keyframe_clouds() if tr is not None else None
            k = self.k + 1
            self._set("capturing", f"S{k}: tracking stopped; waiting for a complete sweep that started after the request")
            sweep, csv, info = self._sweep(clicked, f"S{k}")
            prev, m = self.prev, self.map
            reloc_stop = m.last_localized() if prev["pose"] is None else None
            t0 = time.monotonic()
            box = {}
            if sweep is not None and (prev.get("_sweep") is not None or reloc_stop is not None):
                self._set("matching", f"S{k} = sweep #{sweep['seq']}; verifying against S{k - 1}")
                done, box = agent_odometry.start_match(prev.get("_sweep"), sweep, reloc_stop["_sweep"] if reloc_stop else None,
                                                       tracker=tr.tracker if tr is not None else None,
                                                       max_translation_m=self.max_t)
                done.wait()
            if sweep is None:
                result = lidar_odometry.unknown(info.get("why") or "no sweep")
            else:
                result = box.get("result") or lidar_odometry.unknown(f"the previous stop {prev['id']} has no sweep")
            label = "walk" if action == "walk_forward" else "turn" if action.startswith("turn") else None
            move = ({"kind": "walker", "label": label, "action": f"{action}()", "note": note or "moved by hand (map test)"}
                    if label else {"kind": "hand", "action": "moved by hand", "note": note})
            tracking = None
            if track is not None:
                t = track.get("tracking") or {}
                tracking = {"from_seq": track["from_seq"], "to_seq": track["to_seq"], "processed": track["processed"],
                            "rate_hz": track["rate_hz"], "lost": t.get("lost"), "keyframes": t.get("keyframes")}
            seg, stop, pose, why = agent_odometry.build_stop(prev, k, f"{m.task_id}-S{k}", f"{m.task_id}-s{k + 1}", move,
                                                              sweep, self.file_url(csv), result, reloc_stop,
                                                              box.get("reloc") if reloc_stop is not None else None,
                                                              track=track, tracking=tracking, track_clouds=clouds)
            m.add(stop)
            self.k, self.prev = k, stop
            self.odometry["segments"].append(seg)
            self.odometry["map_version"] = m.version
            totals = agent_odometry.totals(self.odometry["segments"], pose)
            text = agent_odometry.segment_text(seg) + f" · match {time.monotonic() - t0:.1f} s"
            if pose is None:
                text += f" · S{k} UNLOCALIZED: {why}"
            if sweep is not None:
                self._track(sweep, f"S{k}-S{k + 1}")
            self._draw()
            self._set("tracking", f"S{k} added ({'localized' if pose else 'UNLOCALIZED'}). Move the robot by hand for the next stop.")
            self._save()
            odo = {"text": agent_odometry.segment_text(seg), "segment": seg, "pose": pose,
                   "pose_why": None if pose else why, "totals": totals}
            return self.result(odo, text)
        finally:
            self.lock.release()

    def end(self):
        self._stop_tracking()
        if self.state in ("tracking", "error"):
            self._set("done", f"Map test {self.id} ended with {self.k + 1} stop(s).")
            if self.dir is not None:
                self._save()
        return self.status()

    # ------------------------------------------------------------------ views
    def result(self, odo, text):
        lt = self.latest or {}
        return {"id": self.id, "k": self.k, "text": text, "odometry": odo, "lidar_odometry": agent_odometry.model_block(
                    self.odometry, odo, self.cfg()), "map_image": {"status": "drawn", "file": lt.get("png"), **(lt.get("summary") or {})},
                "png": lt.get("png"), "jpg": lt.get("jpg"), "url": lt.get("url"), "state": self.state,
                "tracked": self.tracker is not None}

    def status(self):
        lt = self.latest or {}
        return {"state": self.state, "message": self.message, "id": self.id, "version": self.version,
                "stops": (self.k + 1) if self.map else 0, "url": lt.get("url"),
                "traced_path_total_m": lt.get("traced_path_total_m"), "tracking": self.tracker is not None}
