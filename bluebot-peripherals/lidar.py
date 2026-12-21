"""Continuous D300 / LD19 reader owned by the hub.

One thread reads the configured serial port at 230400 baud, verifies packet CRCs,
groups points into 360° sweeps and publishes the latest sweep. Record_Lidar
recordings are fed from the same packets, so recording never interrupts the live
plot and no second reader ever opens the port. Bearings stay in the LiDAR's own
frame (as reported by the sensor) until the mounting direction is calibrated.
"""
import csv
import threading
import time
from collections import deque

BAUD = 230400


class Recording:
    def __init__(self, seconds, temp_path):
        self.seconds = seconds
        self.handle = open(temp_path, "w", newline="")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(["host_elapsed_s", "sensor_time_ms", "angle_deg", "distance_mm", "intensity"])
        self.start = self.last_packet = time.monotonic()
        self.max_gap = 0.0
        self.count = 0
        self.done = threading.Event()
        self.error = None

    def add(self, now, stamp, points):
        self.max_gap = max(self.max_gap, now - self.last_packet)
        self.last_packet = now
        elapsed = round(now - self.start, 5)
        for angle, mm, intensity in points:
            self.writer.writerow([elapsed, stamp, round(angle, 3), mm, intensity])
        self.count += 1

    def finish(self, error=None):
        self.max_gap = max(self.max_gap, time.monotonic() - self.last_packet)
        self.error = error
        self.handle.close()
        self.done.set()


class Lidar(threading.Thread):
    def __init__(self, port, on_sweep):
        self.listeners = []           # callables(latest) run on the reader thread after every sweep (keep them cheap)
        super().__init__(daemon=True, name="lidar")
        self.port = port
        self.on_sweep = on_sweep              # called from this thread with no arguments
        self.stop_event = threading.Event()
        self.state = "starting"               # starting | live | stale | error | stopped
        self.error = None
        self.latest = None                    # dict for the newest complete sweep
        self.sweep_seq = 0
        self.sweep_times = deque(maxlen=40)
        self.packet_times = deque(maxlen=1200)
        self.last_packet_wall = None
        self.last_packet_mono = None
        self.gap_window = deque(maxlen=1200)  # (monotonic, gap) for the last ~3 s
        self.speed_deg_s = None
        self.crc_errors = 0
        self.recordings = []
        self.lock = threading.Lock()
        self.ownership = None

    # ---------------------------------------------------------------- public

    def sweep_hz(self):
        times = [t for t in self.sweep_times if time.monotonic() - t < 3]
        return round((len(times) - 1) / (times[-1] - times[0]), 2) if len(times) > 2 and times[-1] > times[0] else 0.0

    def packet_rate(self):
        times = [t for t in self.packet_times if time.monotonic() - t < 3]
        return round((len(times) - 1) / (times[-1] - times[0]), 1) if len(times) > 2 and times[-1] > times[0] else 0.0

    def longest_recent_gap(self, window=10):
        cutoff = time.monotonic() - window
        gaps = [gap for t, gap in self.gap_window if t >= cutoff]
        return round(max(gaps), 3) if gaps else None

    def record(self, seconds, temp_path):
        """Record `seconds` of the live stream to `temp_path`. Blocks until done."""
        if self.state not in ("live", "stale"):
            raise RuntimeError(f"LiDAR is not streaming ({self.state}): "
                               f"{(self.error or {}).get('error', 'no data yet')} Port: {self.port}")
        recording = Recording(seconds, temp_path)
        with self.lock:
            self.recordings.append(recording)
        if not recording.done.wait(seconds + 5):
            with self.lock:
                if recording in self.recordings:
                    self.recordings.remove(recording)
                    recording.finish("Recording did not complete.")
        if recording.error:
            raise RuntimeError(recording.error)
        if not recording.count:
            raise RuntimeError(f"No valid LD19 packets on {self.port} at {BAUD} baud.")
        return recording

    def stop(self):
        self.stop_event.set()

    # ---------------------------------------------------------------- thread

    def run(self):
        import devices
        import serial
        while not self.stop_event.is_set():
            try:
                if not self.port:
                    raise RuntimeError("Set lidar_port in sensors.local.json to the verified LiDAR adapter.")
                self.ownership = devices.acquire("LiDAR", self.port, "Blue-Bot hub live scan")
                with serial.Serial(self.port, BAUD, timeout=0.05, exclusive=True) as link:
                    link.reset_input_buffer()
                    self.error = None
                    self._loop(link)
            except Exception as exc:
                self.state = "error"
                self.error = {"ts": time.time(), "error": f"{exc} (lidar_port {self.port}, {BAUD} baud)"}
                self._end_recordings(f"LiDAR stream failed: {exc}")
            finally:
                if self.ownership:
                    self.ownership.release()
                    self.ownership = None
            self.stop_event.wait(2)
        self._end_recordings("Hub is stopping.")
        self.state = "stopped"

    def _loop(self, link):
        from sensors import decode, packets
        buffer = bytearray()
        sweep, previous_start = [], None
        sweep_t0, from_wrap = None, False      # wall time of the sweep's first packet; True once a sweep starts at the 0° wrap
        while not self.stop_event.is_set():
            data = link.read(max(1, min(link.in_waiting, 4096)))
            now = time.monotonic()
            if data:
                buffer.extend(data)
                for frame in packets(buffer):
                    decoded = decode(frame)
                    if decoded is None:
                        continue
                    speed, start, stamp, points = decoded
                    if self.last_packet_mono is not None:
                        self.gap_window.append((now, now - self.last_packet_mono))
                    self.last_packet_mono, self.last_packet_wall = now, time.time()
                    self.packet_times.append(now)
                    self.speed_deg_s = speed
                    self.state = "live"
                    with self.lock:
                        for recording in self.recordings:
                            recording.add(now, stamp, points)
                    if previous_start is not None and start < previous_start and sweep:
                        self._publish(sweep, now, sweep_t0, from_wrap)
                        sweep, from_wrap = [], True
                    previous_start = start
                    if not sweep:
                        sweep_t0 = self.last_packet_wall
                    sweep.extend(points)
            elif self.last_packet_mono and now - self.last_packet_mono > 0.5:
                self.state = "stale"
            self._expire_recordings(now)

    def _publish(self, sweep, now, t0=None, from_wrap=False):
        """t0: arrival (wall) of the sweep's first packet, so every point was measured after about t0 - 3 ms;
        ts: arrival of the packet that closed it. complete: the sweep started at the 0° wrap and covers >= 340 of the
        360 one-degree bins (a dropped packet removes ~10)."""
        self.sweep_seq += 1
        self.sweep_times.append(now)
        coverage = len({int(p[0]) % 360 for p in sweep})
        self.latest = {"seq": self.sweep_seq, "ts": time.time(), "t0": t0, "points": len(sweep), "coverage_deg": coverage,
                       "complete": bool(from_wrap and coverage >= 340 and t0 is not None),
                       "a": [round(p[0], 2) for p in sweep], "d": [p[1] for p in sweep], "i": [p[2] for p in sweep]}
        for listener in list(self.listeners):      # e.g. the LiDAR motion tracker: every sweep, no polling gaps
            try:
                listener(self.latest)
            except Exception:  # noqa: BLE001 - a listener must never stop the reader
                pass
        self.on_sweep()

    def _expire_recordings(self, now):
        with self.lock:
            finished = [r for r in self.recordings if now - r.start >= r.seconds]
            for recording in finished:
                self.recordings.remove(recording)
                recording.finish()

    def _end_recordings(self, message):
        with self.lock:
            for recording in self.recordings:
                recording.finish(message)
            self.recordings.clear()
