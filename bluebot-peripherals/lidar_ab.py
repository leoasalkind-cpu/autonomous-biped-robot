"""LiDAR-only A→B test (dashboard): Capture A, move the robot by hand, Capture B. No walker command, no model call.

Capture A: the first complete LD19 sweep that started after the click (robot still) -> A.csv; the live tracker starts
           (every intermediate sweep recorded and indexed, selected ones tracked; see lidar_motion).
Capture B: tracking stops at the click; the first complete sweep started after the click -> B.csv; then
           lidar_track.verify_endpoint(A, B, tracker) in a low-priority thread. The result (displacement, yaw, both
           overlaps, accepted or the failed check with value and threshold) and the timing go to result.json.
A tape measurement can be attached afterwards for evaluation only; the matcher never reads it.
Files: <captures>/lidar_ab/<id>/ A.csv, B.csv, AB-track.csv, AB-sweeps.csv.gz, result.json.
"""
import csv
import json
import math
import os
import threading
import time
from pathlib import Path

import agent_odometry
import lidar_motion
import lidar_odometry
import lidar_track
from agent_observe import save_sweep
from paths import CAPTURES


class ABTest:
    def __init__(self, hub, busy=lambda: None, on_change=lambda: None):
        self.hub, self.busy, self.on_change = hub, busy, on_change
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.version = 0
        self._reset_state()
        self.loaded_path = []
        try:
            self.load_last()
        except Exception as exc:  # noqa: BLE001 - a damaged old record only means the panel starts empty
            print(f"[lidar_ab] last result not loaded: {exc!r}", flush=True)

    def load_last(self):
        """Show the newest finished test again after a hub restart (read-only: files are not rewritten)."""
        root = CAPTURES / "lidar_ab"
        for d in sorted(root.glob("*/"), reverse=True) if root.exists() else []:
            rec = d / "result.json"
            if not (rec.exists() and (d / "A.csv").exists() and (d / "B.csv").exists()):
                continue
            data = json.loads(rec.read_text())
            if not data.get("result"):
                continue
            self.id, self.dir = data["id"], d
            self.a, self.b, self.result, self.tape = data["a"], data["b"], data["result"], data.get("tape")
            self._a_sweep = lidar_odometry.read_sweep(d / "A.csv")
            self._b_sweep = lidar_odometry.read_sweep(d / "B.csv")
            self.track_final = data.get("tracking")
            path = []
            if (d / "AB-track.csv").exists():
                with open(d / "AB-track.csv", newline="") as f:
                    for row in csv.DictReader(f):
                        if row["action"] == "processed" and row["dx_m"]:
                            path.append({"seq": int(row["seq"]), "ok": row["ok"] == "True", "dx_m": float(row["dx_m"]),
                                         "dy_m": float(row["dy_m"]), "yaw_deg_ccw": float(row["yaw_deg"])})
            self.loaded_path = path
            r = self.result
            self.state = "done"
            self.message = ((f"ACCEPTED: {100 * r['displacement_m']:.1f} cm, yaw {r['yaw_deg_ccw']:+.1f}°"
                             if r.get("status") == "estimated" else f"UNKNOWN (rejected): {r.get('reason')}")
                            + f" · test {self.id} reloaded from disk after a hub restart")
            return

    def _reset_state(self):
        self.id = self.dir = None
        self.state, self.message = "idle", "Press Capture A with the robot still."
        self.a = self.b = self.result = self.tape = None
        self._a_sweep = self._b_sweep = self.tracker = None
        self.track_final = None
        self.loaded_path = []

    def _bump(self, state=None, message=None):
        with self.lock:
            if state:
                self.state = state
            if message is not None:
                self.message = message
            self.version += 1
        self.on_change()

    # ------------------------------------------------------------------ control (called from the hub's threadpool)
    def capture_a(self):
        why = self.busy()
        if why:
            raise ValueError(f"LiDAR A→B test refused: {why}")
        if self.state in ("capturing_a", "capturing_b", "matching"):
            raise ValueError(f"busy ({self.state})")
        self.stop_tracking()
        self.cancel = threading.Event()
        with self.lock:
            self._reset_state()
            self.id = time.strftime("%Y%m%d-%H%M%S")
            self.dir = CAPTURES / "lidar_ab" / self.id
            self.dir.mkdir(parents=True, exist_ok=True)
        clicked = time.time()
        self._bump("capturing_a", "Capture A: waiting for a complete sweep that started after the click (keep still)")
        threading.Thread(target=self._do_a, args=(clicked, self.cancel), daemon=True, name="lidar-ab-a").start()
        return self.status()

    def capture_b(self):
        if self.state != "tracking":
            raise ValueError("Capture A first (state: " + self.state + ")")
        clicked = time.time()
        self._bump("capturing_b", "Capture B: tracking stopped; waiting for a complete sweep that started after the click")
        threading.Thread(target=self._do_b, args=(clicked, self.cancel), daemon=True, name="lidar-ab-b").start()
        return self.status()

    def reset(self):
        self.cancel.set()
        self.stop_tracking()
        with self.lock:
            self._reset_state()
        self._bump()
        return self.status()

    def set_tape(self, cm):
        if self.result is None:
            raise ValueError("no A→B result yet")
        cm = float(cm)
        if not 0 <= cm <= 500:
            raise ValueError("tape value out of range (0-500 cm)")
        self.tape = {"cm": cm, "entered_unix_s": round(time.time(), 3), "use": "evaluation only; not used by the matcher"}
        if self.result.get("status") == "estimated":
            self.tape["error_cm"] = round(100 * self.result["displacement_m"] - cm, 1)
        self._save()
        self._bump()
        return self.status()

    def stop_tracking(self):
        tr = self.tracker
        if tr is not None and tr.stopped_at is None:
            self.track_final = tr.stop()

    # ------------------------------------------------------------------ workers
    def _sweep(self, after, cancel, name):
        sweep, info = agent_odometry.wait_fresh_sweep(self.hub, after, cancel)
        if sweep is None:
            return None, None, info
        csv = save_sweep(sweep, self.dir / f"{name}.csv")
        return sweep, csv, info

    def _do_a(self, clicked, cancel):
        sweep, csv, info = self._sweep(clicked, cancel, "A")
        if cancel.is_set():
            return
        if sweep is None:
            self._bump("error", f"Capture A failed: {info.get('why')}")
            return
        self._a_sweep = sweep
        self.a = {"seq": sweep["seq"], "started_unix_s": round(sweep["t0"], 3), "completed_unix_s": round(sweep["ts"], 3),
                  "clicked_unix_s": round(clicked, 3), "wait_s": info["wait_s"], "csv": str(csv), "points": sweep.get("points")}
        self.tracker = lidar_motion.LiveTracker(self.hub.lidar, sweep, self.dir / "AB", label=self.id)
        self.tracker.start()
        self._save()
        self._bump("tracking", f"A = sweep #{sweep['seq']}. Move the robot by hand, let go, then press Capture B. "
                               "Intermediate sweeps are being recorded and tracked.")

    def _do_b(self, clicked, cancel):
        self.track_final = self.tracker.stop() if self.tracker else None
        sweep, csv, info = self._sweep(clicked, cancel, "B")
        if cancel.is_set():
            return
        if sweep is None:
            self._bump("error", f"Capture B failed: {info.get('why')}")
            return
        self._b_sweep = sweep
        self.b = {"seq": sweep["seq"], "started_unix_s": round(sweep["t0"], 3), "completed_unix_s": round(sweep["ts"], 3),
                  "clicked_unix_s": round(clicked, 3), "wait_s": info["wait_s"], "csv": str(csv), "points": sweep.get("points")}
        self._bump("matching", f"B = sweep #{sweep['seq']}; verifying the endpoint")
        box = {}

        def work():
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
            except (AttributeError, OSError):
                pass
            t, c = time.perf_counter(), time.thread_time()
            box["r"] = lidar_track.verify_endpoint(self._a_sweep, sweep, self.tracker.tracker if self.tracker else None)
            box["wall_s"], box["cpu_s"] = round(time.perf_counter() - t, 3), round(time.thread_time() - c, 3)
        th = threading.Thread(target=work, daemon=True, name="lidar-ab-match")
        th.start()
        th.join()
        if cancel.is_set():
            return
        r = box["r"]
        r["timing"] = {"b_sweep_wait_s": info["wait_s"], "verify_wall_s": box["wall_s"], "verify_cpu_s": box["cpu_s"],
                       "click_to_result_s": round(time.time() - clicked, 3),
                       "tracking_match_ms_p50": (self.track_final or {}).get("match_ms_p50"),
                       "tracking_match_ms_p95": (self.track_final or {}).get("match_ms_p95"),
                       "tracking_rate_hz": (self.track_final or {}).get("rate_hz")}
        self.result = r
        self._save()
        if r["status"] == "estimated":
            msg = (f"ACCEPTED: {100 * r['displacement_m']:.1f} cm, yaw {r['yaw_deg_ccw']:+.1f}° "
                   f"(overlap A→B {r['overlap_rev']:.2f}, B→A {r['overlap_fwd']:.2f})")
        else:
            msg = f"UNKNOWN (rejected): {r['reason']}"
        self._bump("done", msg)

    # ------------------------------------------------------------------ views
    def _save(self):
        if self.dir is None:
            return
        rec = {"id": self.id, "a": self.a, "b": self.b, "tracking": self._track_public(), "result": self.result,
               "tape": self.tape, "note": "LiDAR-only A→B test: no walker command and no model call"}
        (self.dir / "result.json").write_text(json.dumps(rec, indent=1, default=float))

    def _track_public(self):
        st = self.track_final or (self.tracker.state() if self.tracker else None)
        if st is None:
            return None
        return {k: v for k, v in st.items() if k != "path"}

    def status(self):
        r = self.result
        return {"id": self.id, "state": self.state, "message": self.message, "version": self.version,
                "busy_reason": self.busy(), "a_seq": (self.a or {}).get("seq"), "b_seq": (self.b or {}).get("seq"),
                "tracking": self._track_public(),
                "result": None if r is None else {k: r.get(k) for k in (
                    "status", "method", "reason", "failed", "displacement_m", "dx_m", "dy_m", "yaw_deg_ccw", "overlap_fwd",
                    "overlap_rev", "match_error_m", "tracked_vs_final", "guess", "timing", "ms")},
                "tape": self.tape}

    def detail(self):
        out = self.status()
        out["a"], out["b"] = self.a, self.b
        pa = agent_odometry.own_points(self._a_sweep) if self._a_sweep else []
        pb = agent_odometry.own_points(self._b_sweep) if self._b_sweep else []
        out["points"] = {"a": pa, "b_raw": pb, "b_aligned": None}
        r = self.result
        if r is not None and r.get("status") == "estimated":
            out["points"]["b_aligned"] = agent_odometry.to_map(pb, {"x": r["dx_m"], "y": r["dy_m"], "yaw_deg": r["yaw_deg_ccw"]})
            out["b_pose"] = {"x": r["dx_m"], "y": r["dy_m"], "yaw_deg": r["yaw_deg_ccw"]}
        if r is not None:
            out["attempts"] = (r.get("direct") or {}).get("attempts", []) + (r.get("local") or {}).get("attempts", [])
        st = self.track_final or (self.tracker.state() if self.tracker else None)
        if self.tracker is None and self.loaded_path:
            st = {"path": self.loaded_path}
        out["path"] = [{"x": p["dx_m"], "y": p["dy_m"], "yaw_deg": p["yaw_deg_ccw"], "ok": p["ok"], "seq": p["seq"]}
                       for p in (st or {}).get("path", [])]
        if self.dir is not None:
            out["files"] = {n: f"/files/lidar_ab/{self.id}/{n}" for n in ("A.csv", "B.csv", "AB-track.csv",
                                                                          "AB-sweeps.csv.gz", "result.json")
                            if (self.dir / n).exists()}
        return out
