"""Live LiDAR motion tracking between two stops, on the hub (one low-priority thread; the LD19 reader is unchanged).

LiveTracker(lidar, stop_sweep, prefix) starts at a stop's stationary sweep and, until stop():
  * RECORDS every sweep the reader publishes (listener on the reader thread -> bounded deque, no polling gaps):
      <prefix>-track.csv       one row per sweep: seq, start / completion time, coverage, complete, gap_before (seq jump),
                               recorded, processed or why skipped, and for processed sweeps the match result
                               (ok / failed check, value, threshold, overlap both ways, tracked pose, keyframe).
      <prefix>-sweeps.csv.gz   the raw sweeps (same columns as the stop CSVs), up to RECORD_MAX_SWEEPS per segment;
                               after that only processed sweeps are kept (the index says which).
  * TRACKS selected sweeps with lidar_track.Tracker (keyframe matching): only the NEWEST complete sweep is processed,
    and only once the processing interval has passed, so nothing queues up. The interval adapts to the measured
    match time on this Pi: interval = max(MIN_INTERVAL_S, p95 match time / DUTY), i.e. tracking uses at most about
    DUTY of one core (at 10 Hz sweeps and ~15-40 ms matches this is every sweep to every second sweep).
Stationary: each sweep is matched to the current keyframe, so standing still never accumulates apparent travel.
The model is never called from here; the stop boundaries (and their Gemini calls) are unchanged.
"""
import collections
import csv
import gzip
import os
import threading
import time
from pathlib import Path

import numpy as np

import lidar_track

MIN_INTERVAL_S = 0.10          # never faster than the LD19 sweep rate
DUTY = 0.30                    # tracking may use about this fraction of one core
JITTER_S = 0.03                # sweep arrival jitter allowance (10 Hz sweeps arrive 0.1 s +- a few ms apart)
RECORD_MAX_SWEEPS = 1800       # raw intermediate sweeps kept per segment (3 min at 10 Hz)
INDEX_FIELDS = ["seq", "started_unix_s", "completed_unix_s", "coverage_deg", "complete", "points", "gap_before",
                "recorded", "action", "match_ms", "ok", "failed_check", "failed_value", "failed_threshold",
                "overlap_fwd", "overlap_rev", "dx_m", "dy_m", "yaw_deg", "keyframe_seq", "new_keyframe", "lost"]


class LiveTracker(threading.Thread):
    def __init__(self, lidar, stop_sweep, prefix, label=""):
        super().__init__(daemon=True, name="lidar-track")
        self.lidar, self.label = lidar, label
        self.prefix = Path(prefix)
        self.prefix.parent.mkdir(parents=True, exist_ok=True)
        self.tracker = lidar_track.Tracker(stop_sweep)
        self.inbox = collections.deque(maxlen=200)          # bounded: the reader never waits on us
        self.wake = threading.Event()
        self.halt = threading.Event()
        self.lock = threading.Lock()
        self.started_wall = time.time()
        self.stop_seq = stop_sweep.get("seq")
        self.last_seq = self.stop_seq
        self.seen = self.recorded = self.skipped = self.gaps = self.gap_sweeps = self.incomplete = 0
        self.match_ms = collections.deque(maxlen=50)
        self.interval = MIN_INTERVAL_S
        self.last_processed = 0.0
        self.path_rows = []                                 # tracked poses of processed sweeps (for the dashboard)
        self.index_path = Path(f"{self.prefix}-track.csv")
        self.raw_path = Path(f"{self.prefix}-sweeps.csv.gz")
        self._index = open(self.index_path, "w", newline="")
        self._iw = csv.DictWriter(self._index, fieldnames=INDEX_FIELDS)
        self._iw.writeheader()
        self._raw = gzip.open(self.raw_path, "wt", compresslevel=1, newline="")
        self._rw = csv.writer(self._raw)
        self._rw.writerow(["sweep_seq", "sweep_completed_unix_s", "sweep_started_unix_s", "angle_deg_sensor_frame",
                           "distance_mm", "intensity"])
        self.stopped_at = None
        lidar.listeners.append(self._listen)

    # reader thread: O(1)
    def _listen(self, sweep):
        self.inbox.append(sweep)
        self.wake.set()

    def stop(self, timeout=2.0):
        """Stop tracking (the stop boundary). Returns the final state; files are closed."""
        if self.stopped_at is None:
            self.stopped_at = time.time()
        try:
            self.lidar.listeners.remove(self._listen)
        except ValueError:
            pass
        self.halt.set()
        self.wake.set()
        if self.is_alive() and threading.current_thread() is not self:
            self.join(timeout)
        return self.state()

    def run(self):
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
        except (AttributeError, OSError):
            pass
        try:
            while not self.halt.is_set():
                self.wake.wait(0.5)
                self.wake.clear()
                batch = []
                while self.inbox:
                    batch.append(self.inbox.popleft())
                if not batch:
                    continue
                newest = None
                rows = []
                for sw in batch:
                    row = self._log_seen(sw)
                    rows.append((sw, row))
                    if sw.get("complete"):
                        newest = sw
                now = time.monotonic()
                for sw, row in rows:
                    if sw is newest and now - self.last_processed >= self.interval - JITTER_S and not self.halt.is_set():
                        self._process(sw, row)
                        self.last_processed = now
                    elif row["action"] == "":
                        row["action"] = "skipped (rate)" if sw.get("complete") else "skipped (incomplete)"
                        self.skipped += sw.get("complete", False)
                    self._iw.writerow(row)
        finally:
            for f in (self._index, self._raw):
                try:
                    f.close()
                except OSError:
                    pass

    def _log_seen(self, sw):
        seq = sw.get("seq")
        gap = (seq - self.last_seq - 1) if (seq is not None and self.last_seq is not None) else 0
        if gap > 0:
            self.gaps += 1
            self.gap_sweeps += gap
        self.last_seq = seq if seq is not None else self.last_seq
        self.seen += 1
        if not sw.get("complete"):
            self.incomplete += 1
        rec = self.recorded < RECORD_MAX_SWEEPS
        if rec:
            self._write_raw(sw)
        return {"seq": seq, "started_unix_s": None if sw.get("t0") is None else round(sw["t0"], 3),
                "completed_unix_s": round(sw["ts"], 3), "coverage_deg": sw.get("coverage_deg"),
                "complete": bool(sw.get("complete")), "points": sw.get("points"), "gap_before": max(gap, 0),
                "recorded": rec, "action": ""}

    def _write_raw(self, sw):
        self.recorded += 1
        ts, t0 = round(sw["ts"], 3), (None if sw.get("t0") is None else round(sw["t0"], 3))
        inten = sw.get("i") or [0] * len(sw["a"])
        self._rw.writerows([sw["seq"], ts, t0, a, d, i] for a, d, i in zip(sw["a"], sw["d"], inten))

    def _process(self, sw, row):
        if not row["recorded"]:
            self._write_raw(sw)
            row["recorded"] = "processed only"
        r = self.tracker.step(sw)
        self.match_ms.append(r["ms"])
        p95 = float(np.percentile(self.match_ms, 95))
        self.interval = max(MIN_INTERVAL_S, p95 / 1000.0 / DUTY)
        f = r["failed"] or {}
        row.update(action="processed", match_ms=r["ms"], ok=r["ok"], failed_check=f.get("check"),
                   failed_value=f.get("value"), failed_threshold=f.get("threshold"), overlap_fwd=r["overlap_fwd"],
                   overlap_rev=r["overlap_rev"], dx_m=r["pose"]["dx_m"], dy_m=r["pose"]["dy_m"],
                   yaw_deg=r["pose"]["yaw_deg_ccw"], keyframe_seq=r["keyframe_seq"],
                   new_keyframe=bool(r.get("new_keyframe")), lost=r["lost"])
        with self.lock:
            self.path_rows.append({"seq": sw["seq"], "t": round(sw["ts"], 3), "ok": r["ok"], **r["pose"]})

    def state(self):
        ms = list(self.match_ms)
        with self.lock:
            path = list(self.path_rows)
        return {"tracking": self.tracker.state(), "seen": self.seen, "recorded": self.recorded,
                "skipped_rate": self.skipped, "incomplete": self.incomplete, "gaps": self.gaps, "gap_sweeps": self.gap_sweeps,
                "processed": self.tracker.processed, "match_ms_p50": round(float(np.median(ms)), 1) if ms else None,
                "match_ms_p95": round(float(np.percentile(ms, 95)), 1) if ms else None,
                "interval_s": round(self.interval, 3), "rate_hz": round(1 / self.interval, 2),
                "from_seq": self.stop_seq, "to_seq": self.last_seq, "index_csv": str(self.index_path),
                "raw_csv_gz": str(self.raw_path), "path": path[-400:],
                "duration_s": round((self.stopped_at or time.time()) - self.started_wall, 2)}


def read_sweeps(path_gz):
    """All sweeps of a <prefix>-sweeps.csv.gz, as the hub's {seq, ts, t0, a, d} dicts (for offline replay)."""
    out, cur = [], None
    with gzip.open(path_gz, "rt", newline="") as f:
        for row in csv.DictReader(f):
            seq = int(row["sweep_seq"])
            if cur is None or cur["seq"] != seq:
                cur = {"seq": seq, "ts": float(row["sweep_completed_unix_s"]),
                       "t0": float(row["sweep_started_unix_s"]) if row["sweep_started_unix_s"] else None,
                       "a": [], "d": [], "complete": True}
                out.append(cur)
            cur["a"].append(float(row["angle_deg_sensor_frame"]))
            cur["d"].append(float(row["distance_mm"]))
    return out
