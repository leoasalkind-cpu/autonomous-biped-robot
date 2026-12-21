"""LiDAR odometry between stops and the per-task LiDAR map, for the spoken-task agent (Pi hub).

One full stationary LD19 sweep per stop: S0 is the task baseline (map origin (0, 0), heading 0°). Between stops the
live tracker (lidar_motion.LiveTracker) records every intermediate sweep and tracks selected ones against keyframes;
at the next stop its accumulated pose is the starting guess for lidar_track.verify_endpoint(S_k-1, S_k, tracker),
which also refines bounded coarse-search candidates, rejects ambiguous or weak matches, and logs the failed check
with its value and threshold. That one verified match is used three ways: the "previous segment" estimate the model sees, the sidebar text, and the map pose
S_k = S_k-1 ∘ estimate. Matching runs in a low-priority worker thread (never on the hub's event loop) and is
cancellable from the task thread, so Stop Task stays responsive; a late result is discarded.

Frames: the scanner's own frame (lidar_odometry: +x = the LD19 0° mark, +y and yaw counterclockwise). The task map
frame is the S0 scanner frame. The robot-forward direction of the LiDAR is not calibrated, and a displaced mount moves
the scanner during a turn in place, so every pose here is the SCANNER's pose, not the robot centre's.

A failed match is never counted as zero and never replaced by commanded speed × time: the stop is unlocalized, its
raw scan is kept, and the map resumes only once a later sweep is aligned to a stop whose map pose is known (the next
stop is also matched against the last localized stop when its predecessor is unlocalized).
"""
import json
import math
import os
import threading
import time

import lidar_odometry
import lidar_track

SWEEP_MARGIN_S = 0.02       # a sweep's first packet arrives ~3 ms after its first point is measured; be conservative
SWEEP_TIMEOUT_S = 3.0
LABELS = {"walker": None, "hand": "Previous manual move", "still": "No move (operator)",
          "none": "Previous step (no movement commanded)", "baseline": "Baseline"}


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def compose(pose, est):
    """Map pose of the current stop from the previous stop's map pose and estimate(previous, current)."""
    th = math.radians(pose["yaw_deg"])
    return {"x": round(pose["x"] + math.cos(th) * est["dx_m"] - math.sin(th) * est["dy_m"], 4),
            "y": round(pose["y"] + math.sin(th) * est["dx_m"] + math.cos(th) * est["dy_m"], 4),
            "yaw_deg": round(wrap_deg(pose["yaw_deg"] + est["yaw_deg_ccw"]), 2)}


def own_points(sweep):
    """One ray per degree, 0.08-12 m, in the scanner's own frame (the matcher's points)."""
    try:
        return [[round(float(x), 3), round(float(y), 3)] for x, y in lidar_odometry.points(sweep)]
    except (ValueError, TypeError, KeyError):
        return []


def to_map(points, pose):
    th = math.radians(pose["yaw_deg"])
    c, s = math.cos(th), math.sin(th)
    return [[round(pose["x"] + c * x - s * y, 3), round(pose["y"] + s * x + c * y, 3)] for x, y in points]


def sweep_ref(stop_id, sweep):
    return {"id": stop_id, "seq": sweep.get("seq"), "completed_unix_s": round(sweep["ts"], 3),
            "started_unix_s": round(sweep["t0"], 3) if sweep.get("t0") else None}


def wait_fresh_sweep(hub, after, cancel, timeout=SWEEP_TIMEOUT_S):
    """The first complete sweep whose acquisition started after `after` (wall time). -> (sweep, info).
    Polls the live stream the dashboard already uses; no second reader. Raises nothing; checks `cancel`."""
    t0 = time.monotonic()
    while True:
        lidar = hub.lidar
        sweep = getattr(lidar, "latest", None)
        if sweep and sweep.get("complete") and sweep.get("t0") is not None and sweep["t0"] - SWEEP_MARGIN_S >= after:
            return sweep, {"wait_s": round(time.monotonic() - t0, 3), "after_unix_s": round(after, 3)}
        if cancel.is_set():
            return None, {"cancelled": True}
        if time.monotonic() - t0 > timeout:
            newest = (f"newest sweep #{sweep.get('seq')} " + ("started before the stop" if sweep.get("complete") else
                      f"incomplete ({sweep.get('coverage_deg')}° covered)")) if sweep else "no sweep at all"
            return None, {"wait_s": round(time.monotonic() - t0, 3),
                          "why": f"no complete LiDAR sweep started after the stop within {timeout:g} s "
                                 f"(LiDAR {getattr(lidar, 'state', '?')}; {newest})"}
        time.sleep(0.01)


def _estimate(prev, cur):
    t, c = time.perf_counter(), time.thread_time()
    try:
        result = lidar_odometry.estimate(prev, cur)
    except Exception as exc:  # noqa: BLE001 - reported as unknown, never as zero
        result = lidar_odometry.unknown(f"matcher error: {exc!r}")
    return result, round(time.perf_counter() - t, 3), round(time.thread_time() - c, 3)


def _verify(prev, cur, tracker=None, max_translation_m=None):
    t, c = time.perf_counter(), time.thread_time()
    try:
        result = lidar_track.verify_endpoint(prev, cur, tracker, max_translation_m)
    except Exception as exc:  # noqa: BLE001 - reported as unknown, never as zero
        result = lidar_odometry.unknown(f"matcher error: {exc!r}")
    return result, round(time.perf_counter() - t, 3), round(time.thread_time() - c, 3)


def start_match(prev, cur, reloc=None, tracker=None, max_translation_m=None):
    """Worker thread (lower CPU priority than the hub and the walker): verify_endpoint(prev, cur, tracker), then, only
    if given, verify_endpoint(reloc, cur) to relocalize against the last stop with a known map pose (no tracking
    across an unlocalized stop, so that is a bounded coarse search). -> (done Event, box dict).
    max_translation_m: None = the matcher's own bound (lidar_track.TH, 1 m; the agent uses this); the hand-moved map
    test (agent_map_sim.py) passes a larger one for its ~1 m moves."""
    box, done = {}, threading.Event()

    def work():
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)   # this thread only (Linux)
        except (AttributeError, OSError):
            pass
        try:
            if prev is not None:
                box["result"], box["match_s"], box["cpu_s"] = _verify(prev, cur, tracker, max_translation_m)
            if reloc is not None:
                box["reloc"], box["reloc_s"], box["reloc_cpu_s"] = _verify(reloc, cur, None, max_translation_m)
        finally:
            done.set()
    threading.Thread(target=work, name="lidar-match", daemon=True).start()
    return done, box


def segment_label(move):
    if move["kind"] == "walker":
        return "Previous walk" if move.get("label") == "walk" else "Previous turn"
    return LABELS.get(move["kind"], "Previous segment")


def segment_text(seg):
    head = seg["label"]
    if seg["status"] == "estimated":
        return (f"{head}: estimated {seg['displacement_m']:.2f} m between stops, yaw {seg['yaw_deg_ccw']:+.1f}° "
                f"(sweeps #{seg['from_sweep']['seq']} → #{seg['to_sweep']['seq']}, overlap {seg['overlap_fraction']:.2f})")
    return f"{head}: distance unknown — {seg['reason']}"


def public(result):
    keep = ("status", "reason", "displacement_m", "dx_m", "dy_m", "yaw_deg_ccw", "overlap_fraction", "match_error_m",
            "overlap_fwd", "overlap_rev", "method", "failed", "tracked_vs_final")
    out = {k: result.get(k) for k in keep if k in result}
    for k, nd in (("displacement_m", 3), ("dx_m", 3), ("dy_m", 3), ("yaw_deg_ccw", 2)):
        if out.get(k) is not None:
            out[k] = round(out[k], nd)
    return out


def build_stop(prev, k, sid, step_tag, move, sweep, csv_url, result, reloc_stop=None, reloc_result=None,
               track=None, tracking=None, track_clouds=None):
    """One stop S_k of the task map from the verified scan match S_prev -> S_k (agent_task._lidar_stop and the
    hand-moved map test agent_map_sim.py use this same function). result: the match (or lidar_odometry.unknown);
    reloc_result: the match against reloc_stop (the last localized stop, only when prev is unlocalized); track: the
    LiveTracker state (its intermediate poses draw the traced path); tracking: its compact summary for the segment;
    track_clouds: the tracker's keyframe point sets (lidar_track.Tracker.keyframe_clouds), fused into the map picture.
    -> (segment, stop, pose or None, why or None). The pose is composed from prev, else from the relocalization;
    a failed match is never counted as zero."""
    ref = sweep_ref(sid, sweep) if sweep else {"id": sid, "seq": None}
    seg = {"segment": f"{prev['id'].rsplit('-', 1)[-1]}→S{k}" if prev else f"?→S{k}",
           "label": segment_label(move), "move": move,
           "from_sweep": (prev or {}).get("sweep") or {"id": (prev or {}).get("id"), "seq": None}, "to_sweep": ref,
           **public(result),
           "frame": "previous stop's LiDAR frame (+x = its 0° mark, yaw counterclockwise); the scanner's motion"}
    if tracking is not None:
        seg["tracking"] = tracking
    pose = via = why = None
    linked = False
    if result["status"] == "estimated" and prev is not None and prev["pose"] is not None:
        pose, via, linked = compose(prev["pose"], result), prev["id"], True
    elif reloc_stop is not None and reloc_result is not None:
        seg["relocalization"] = {"against": reloc_stop["id"], **public(reloc_result)}
        if reloc_result["status"] == "estimated":
            pose, via = compose(reloc_stop["pose"], reloc_result), f"{reloc_stop['id']} (relocalized)"
        else:
            why = f"relocalization against {reloc_stop['id']} also failed: {reloc_result.get('reason')}"
    if pose is None and why is None:
        why = (f"the previous stop {prev['id']} is unlocalized and no localized stop exists to relocalize against"
               if prev is not None and prev["pose"] is None and result["status"] == "estimated" else result.get("reason"))
    stop = {"k": k, "id": sid, "step_id": step_tag, "kind": move["kind"], "label": seg["label"],
            "action": move.get("action"), "note": move.get("note"), "pose": pose, "localized_via": via,
            "linked_to_previous": linked, "reason": None if pose else why, "sweep": ref, "csv_url": csv_url,
            "points_own": own_points(sweep) if sweep else [], "_sweep": sweep,
            "_track_path": (track or {}).get("path") if linked else None,
            "_track_clouds": track_clouds if linked else None}
    return seg, stop, pose, why


def model_block(odometry, odo, cfg=None):
    """payload['lidar_odometry'] of a model request (agent_task._decide and agent_map_sim.py). odometry: the task's
    {'baseline', 'segments', ...}; odo: this step's odometry (None at the baseline step); cfg: for the robot-front calibration."""
    off = (cfg or {}).get("lidar_forward_offset_deg")
    front = (f"robot front at S0 = +y when lidar_forward_offset_deg is 270 (now {off:g}: front {((-float(off)) % 360):g}° "
             "counterclockwise from +x)" if off is not None else "robot-forward uncalibrated")
    return {
        "map_frame": f"task map: origin (0, 0) = the LiDAR scanner at the baseline sweep S0, +x = its 0° mark, yaw "
                     f"counterclockwise; {front}. Poses are the scanner's, from scan matching between stationary stops.",
        "baseline": odometry["baseline"],
        "previous_segment": odo["segment"] if odo else None,
        "this_stop_map_pose": (odo["pose"] or {"status": "unlocalized", "why": odo["pose_why"]}) if odo else
                              ({"x": 0.0, "y": 0.0, "yaw_deg": 0.0} if (odometry["baseline"] or {}).get("captured")
                               else {"status": "unlocalized", "why": "no baseline sweep"}),
        "totals": odo["totals"] if odo else None,
        "note": "Distance traveled comes only from this estimate; unknown means unknown (never zero, never speed × time). "
                "Distance remaining to the target is a separate, unverified field."}


class TaskMap:
    """Stops of one task: map pose (or unlocalized), kind, raw points in the scanner's own frame. Saved as JSON."""

    def __init__(self, task_id, path):
        self.task_id, self.path, self.stops, self.version = task_id, path, [], 0
        self.lock = threading.Lock()

    def last_localized(self):
        return next((s for s in reversed(self.stops) if s["pose"] is not None and s.get("_sweep")), None)

    def add(self, stop):
        with self.lock:
            self.stops.append(stop)
            self.version += 1
        self.save()

    def to_json(self):
        with self.lock:
            stops = []
            for s in self.stops:
                pub = {k: v for k, v in s.items() if not k.startswith("_") and k != "points_own"}
                if s["pose"] is not None:
                    pub["points"], pub["points_frame"] = to_map(s["points_own"], s["pose"]), "task map"
                else:
                    pub["points"], pub["points_frame"] = s["points_own"], "own scanner frame (unaligned raw scan)"
                stops.append(pub)
            return {"task_id": self.task_id, "version": self.version, "stops": stops,
                    "frame": "task map: origin and 0° = the LiDAR scanner at S0 (its 0° mark; robot-forward uncalibrated). "
                             "x/y metres, yaw counterclockwise. Poses are the scanner's, estimated by scan matching.",
                    "route_label": "estimated path between stops"}

    def save(self):
        try:
            tmp = self.path.with_name("." + self.path.name)
            tmp.write_text(json.dumps(self.to_json(), separators=(",", ":")))
            tmp.replace(self.path)
        except OSError:
            pass


def totals(segments, current_pose):
    """Path length over all segments (only if every one was estimated) and the net displacement from S0."""
    missing = [f"{s['from_sweep']['id'].rsplit('-', 1)[-1]}→{s['to_sweep']['id'].rsplit('-', 1)[-1]}"
               for s in segments if s["status"] != "estimated"]
    path = None if missing else round(sum(s["displacement_m"] for s in segments), 3)
    return {"path_total_m": path,
            "path_total_status": "estimated" if path is not None else "unknown",
            **({"path_total_why": "segment " + ", ".join(missing) + " unknown; a missing segment is never counted as zero"}
               if missing else {}),
            "net_from_baseline_m": round(math.hypot(current_pose["x"], current_pose["y"]), 3) if current_pose else None,
            "net_from_baseline_status": "estimated" if current_pose else "unknown (this stop is unlocalized)"}
