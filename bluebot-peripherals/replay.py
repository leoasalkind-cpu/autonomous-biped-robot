"""Replay devices for the hub: recorded fixtures instead of the camera, LiDAR and microphone.

Selected with BLUEBOT_REPLAY=<replay.json>:
    {"image": "tests/fixtures/scene.jpg",           # served as the live preview (labelled REPLAY) and as every still
     "lidar_csv": "tests/fixtures/scan.csv",        # a Record_Lidar CSV, replayed as live sweeps
     "wavs": ["tests/fixtures/task.wav",            # one per recording attempt (the last one repeats); real Vosk transcription
              {"transcript": "turn right take a picture then stop"}]}   # or a LABELLED fixture transcript (no audio, Vosk not run)
Relative paths are relative to the replay.json file. Nothing here opens real hardware. Transcription
uses the real offline path (sensors.transcribe_wav).
"""
import csv
import math
import io
import json
import shutil
import threading
import time
import uuid
from collections import deque
from pathlib import Path

from paths import CAPTURES


def load(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for key in ("image", "lidar_csv"):
        cfg[key] = str((path.parent / cfg[key]).resolve())
    cfg["wavs"] = [w if isinstance(w, dict) else str((path.parent / w).resolve()) for w in cfg["wavs"]]
    return cfg


class ReplayCamera(threading.Thread):
    def __init__(self, on_frame, image):
        super().__init__(daemon=True, name="replay-camera")
        from PIL import Image, ImageDraw
        self.on_frame, self.image = on_frame, image
        with Image.open(image) as photo:
            photo = photo.convert("RGB")
            photo.thumbnail((1024, 768))
            ImageDraw.Draw(photo).rectangle((0, 0, 230, 26), fill=(90, 40, 150))
            ImageDraw.Draw(photo).text((8, 7), "REPLAY fixture - not live", fill=(255, 255, 255))
            out = io.BytesIO()
            photo.save(out, format="JPEG", quality=80)
            self.frame = out.getvalue()
        self.state, self.latest, self.seq, self.viewers = "starting", None, 0, 0
        self.last_pause_s, self.last_frame_wall, self.rotation, self.error = None, None, 0, None
        self.controls, self.properties = {}, {"replay": True, "fixture": Path(image).name}
        self.times = deque(maxlen=30)
        self.halt = threading.Event()

    def run(self):
        self.state = "live"
        while not self.halt.wait(0.1):
            self.seq += 1
            now = time.monotonic()
            self.last_frame_wall = time.time()
            self.latest = (self.seq, now, self.last_frame_wall, self.frame)
            self.times.append(now)
            self.on_frame()

    def fps(self):
        t = self.times
        return (len(t) - 1) / (t[-1] - t[0]) if len(t) > 2 and t[-1] > t[0] else 0.0

    def capture_still(self, path):
        time.sleep(0.2)
        shutil.copyfile(self.image, path)
        self.last_pause_s = 0.2
        return {"preview_pause_s": 0.2}

    def focus_probe(self, controls, frames):
        raise RuntimeError("Replay camera: focus probe unavailable")

    def stop(self):
        self.halt.set()


class _Recording:
    def __init__(self, seconds):
        self.count, self.max_gap, self.seconds = 0, 0.0, seconds


def moved_sweep(angles, ranges_mm, dx, dy, yaw_deg):
    """The fixture scene seen from a scanner moved by (dx, dy) metres and yaw_deg (counterclockwise) in the original
    scanner frame (lidar_odometry's convention: 0° bearing = +x, LD19 bearings run clockwise). Points are re-projected;
    occlusion changes are not modelled. Replay only: this is the test's ground truth, never an estimate."""
    import numpy as np
    a = np.asarray(angles, float)
    d = np.asarray(ranges_mm, float) / 1000.0
    keep = d > 0
    th = -np.deg2rad(a[keep])
    p = d[keep, None] * np.column_stack((np.cos(th), np.sin(th)))
    y = math.radians(yaw_deg)
    rot = np.array([[math.cos(y), -math.sin(y)], [math.sin(y), math.cos(y)]])
    q = (p - np.array([dx, dy])) @ rot
    a2 = (-np.degrees(np.arctan2(q[:, 1], q[:, 0]))) % 360.0
    d2 = np.linalg.norm(q, axis=1) * 1000.0
    order = np.argsort(a2)
    return [round(float(x), 2) for x in a2[order]], [int(round(float(x))) for x in d2[order]]


class ReplayLidar(threading.Thread):
    def __init__(self, on_sweep, csv_path, pose_file=None):
        super().__init__(daemon=True, name="replay-lidar")
        self.on_sweep, self.port, self.error = on_sweep, f"replay fixture {Path(csv_path).name}", None
        self.listeners = []
        self.state, self.latest, self.speed_deg_s, self.recordings, self.last_packet_wall = "starting", None, 3600, [], None
        rows = list(csv.DictReader(open(csv_path)))
        self.sweeps, cur, last = [], [], None
        for r in rows:
            a = float(r["angle_deg"])
            if last is not None and a < last - 180 and len(cur) > 100:
                self.sweeps.append(cur)
                cur = []
            cur.append((a, int(r["distance_mm"]), int(r["intensity"])))
            last = a
        if cur:
            self.sweeps.append(cur)
        self.seq = 0
        self.halt = threading.Event()
        self.pose_file = Path(pose_file) if pose_file else None    # {"dx": m, "dy": m, "yaw_deg": deg}: a test "moves the robot"
        self.pose = None

    def _pose(self):
        if self.pose_file is None:
            return None
        try:
            pose = json.loads(self.pose_file.read_text())
        except (OSError, ValueError):
            return None
        return pose if any(pose.get(k) for k in ("dx", "dy", "yaw_deg")) else None

    def run(self):
        self.state = "live"
        t0 = time.time()
        while not self.halt.wait(0.1):
            sweep = self.sweeps[self.seq % len(self.sweeps)]
            self.seq += 1
            self.last_packet_wall = now = time.time()
            a, d = [round(p[0], 2) for p in sweep], [p[1] for p in sweep]
            self.pose = pose = self._pose()
            if pose:
                a, d = moved_sweep(a, d, pose.get("dx", 0.0), pose.get("dy", 0.0), pose.get("yaw_deg", 0.0))
            self.latest = {"seq": self.seq, "ts": now, "t0": t0, "points": len(a), "replay": True, "complete": True,
                           "coverage_deg": len({int(x) % 360 for x in a}), "a": a, "d": d,
                           "i": [0] * len(a) if pose else [p[2] for p in sweep],
                           **({"replay_pose": pose} if pose else {})}
            t0 = now
            for listener in list(self.listeners):
                try:
                    listener(self.latest)
                except Exception:  # noqa: BLE001
                    pass
            self.on_sweep()

    def sweep_hz(self):
        return 10.0

    def packet_rate(self):
        return 0.0

    def longest_recent_gap(self, window=10):
        return 0.1

    def record(self, seconds, temp_path):
        rec = _Recording(seconds)
        with open(temp_path, "w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["host_elapsed_s", "sensor_time_ms", "angle_deg", "distance_mm", "intensity"])
            start = time.monotonic()
            while time.monotonic() - start < seconds:
                sweep = self.latest
                if sweep:
                    for a, d, i in zip(sweep["a"], sweep["d"], sweep["i"]):
                        w.writerow([round(time.monotonic() - start, 5), 0, a, d, i])
                    rec.count += len(sweep["a"]) // 12
                time.sleep(0.1)
        return rec

    def stop(self):
        self.halt.set()


class ReplayMic:
    """Same interface as sensors.MicRecording, fed from a fixture WAV. Labelled; no microphone opened."""
    used = 0

    def __init__(self, max_seconds, wavs):
        self.max_seconds, self.finished_by = max_seconds, None
        self.source = wavs[min(ReplayMic.used, len(wavs) - 1)]
        ReplayMic.used += 1
        self.done = threading.Event()
        self.started = time.time()

    def finish(self, by="button"):
        self.finished_by = self.finished_by or by
        self.done.set()

    def abort(self):
        self.finish("aborted")

    def result(self):
        self.done.wait(self.max_seconds)
        if self.finished_by == "aborted":
            raise RuntimeError("Recording aborted.")
        import sensors
        if isinstance(self.source, dict):           # labelled fixture transcript: no audio exists for this phrase
            return {"text": self.source["transcript"], "speech_detected": True, "audio_path": None,
                    "transcript_source": "FIXTURE TRANSCRIPT (replay; no recording of this phrase exists, so Vosk was not run)",
                    "seconds": round(time.time() - self.started, 2), "max_seconds": self.max_seconds,
                    "finished_by": (self.finished_by or "duration") + " (replay fixture transcript)"}
        CAPTURES.mkdir(parents=True, exist_ok=True)
        path = CAPTURES / f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:12]}.wav"
        shutil.copyfile(self.source, path)
        text = sensors.transcribe_wav(path)
        return {"text": text, "speech_detected": bool(text), "audio_path": str(path), "replay_fixture": Path(self.source).name,
                "transcript_source": f"Vosk offline transcription of replay fixture audio {Path(self.source).name}",
                "seconds": round(time.time() - self.started, 2), "max_seconds": self.max_seconds,
                "finished_by": (self.finished_by or "duration") + " (replay fixture audio)"}
