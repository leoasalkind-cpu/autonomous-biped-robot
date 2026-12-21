#!/usr/bin/env python3
"""Hub map session (map_session.MapSession) with live tracking between stops: no hardware, no hub process. A fake LD19
publishes synthetic 10 Hz sweeps of a cluttered room while a simulated robot is carried 1 m forward, along a quarter
circle to the left, and 1 m forward again; the real LiveTracker, endpoint verification, task map and drawing run on
them. Files go to a temporary folder.

    .venv/bin/python tests/test_map_session.py
"""
import math
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import map_session  # noqa: E402

R = []


def check(name, ok, detail=""):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail != "" else ""), flush=True)


WALLS = [((-2, -0.5), (2.5, -0.5)), ((2.5, -0.5), (2.5, 4)), ((2.5, 4), (-2, 4)), ((-2, 4), (-2, -0.5))]
for x, y, w, h in ((1.8, 0.2, 0.4, 0.3), (-1.5, 0.5, 0.3, 0.6), (1.9, 2.8, 0.3, 0.3), (-1.2, 3.2, 0.5, 0.25), (0.3, 0.0, 0.2, 0.2)):
    WALLS += [((x, y), (x + w, y)), ((x + w, y), (x + w, y + h)), ((x + w, y + h), (x, y + h)), ((x, y + h), (x, y))]


def ray(px, py, a):
    dx, dy, best = math.cos(a), math.sin(a), None
    for (x1, y1), (x2, y2) in WALLS:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((x1 - px) * ey - (y1 - py) * ex) / den
        u = ((x1 - px) * dy - (y1 - py) * dx) / den
        if t > 0 and 0 <= u <= 1 and (best is None or t < best):
            best = t
    return best


class FakeLidar:
    """hub.lidar as the hub has it: .latest (newest sweep) and .listeners (called on every sweep)."""
    def __init__(self):
        self.latest, self.listeners, self.seq = None, [], 0
        self.pose = (1.0, 1.0, 90.0)              # world x, y, robot heading (deg CCW); scanner +y = robot front
        self.run = True
        random.seed(2)
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            t0 = time.time()
            x, y, h = self.pose
            psi = math.radians(h - 90)
            a, d = [], []
            for i in range(450):
                raw = i * 0.8 + random.uniform(0, 0.3)
                r = ray(x, y, psi - math.radians(raw))
                a.append(raw)
                d.append(0 if r is None or r > 12 else int(round((r + random.gauss(0, 0.006)) * 1000)))
            self.seq += 1
            sw = {"seq": self.seq, "t0": t0, "ts": time.time(), "a": a, "d": d, "i": [200] * len(a), "complete": True,
                  "points": len(a), "coverage_deg": 360}
            self.latest = sw
            for f in list(self.listeners):
                f(sw)
            time.sleep(max(0.0, 0.1 - (time.time() - t0)))


def carry(lidar, poses_fn, seconds):
    """move the simulated robot along poses_fn(s), s 0..1, over `seconds` (the operator carrying it)"""
    t0 = time.time()
    while True:
        s = min(1.0, (time.time() - t0) / seconds)
        lidar.pose = poses_fn(s)
        if s >= 1.0:
            break
        time.sleep(0.02)
    time.sleep(0.4)                                   # let go: robot still


with tempfile.TemporaryDirectory() as tmp:
    map_session.CAPTURES = Path(tmp)
    lidar = FakeLidar()
    hub = type("Hub", (), {"lidar": lidar})()
    s = map_session.MapSession(hub, cfg=lambda: {"lidar_forward_offset_deg": 270}, file_url=lambda p: f"/files/{Path(p).name}")
    time.sleep(0.3)
    r0 = s.start(max_translation_m=1.5)
    check("S0 captured, tracking started", r0["state"] == "tracking" and r0["tracked"] and Path(r0["png"]).is_file(), r0["text"])
    carry(lidar, lambda u: (1.0, 1.0 + u, 90.0), 2.5)                                  # 1 m forward
    r1 = s.stop("walk_forward")
    carry(lidar, lambda u: (0.5 + 0.5 * math.cos(math.radians(90 * u)), 2.0 + 0.5 * math.sin(math.radians(90 * u)),
                            90.0 + 90 * u), 3.0)                                       # quarter circle left, r 0.5 m
    r2 = s.stop("turn_left")
    carry(lidar, lambda u: (0.5 - u, 2.5, 180.0), 2.5)                                 # 1 m forward (now facing -x)
    r3 = s.stop("walk_forward")
    s.end()
    lidar.run = False
    segs = r3["map_image"]["segments"]
    print("   " + " | ".join(f"{g['segment']} {g['shape']} {g['traced_m']} m yaw {g.get('yaw_deg_ccw')}" for g in segs))
    check("all three stops localized", all(x["odometry"]["pose"] for x in (r1, r2, r3)), [x["text"] for x in (r1, r2, r3)])
    check("segments drawn from the tracked motion", [g["shape"] for g in segs] == ["tracked"] * 3, [g["shape"] for g in segs])
    check("walk 1: ~1.00 m", abs(segs[0]["traced_m"] - 1.0) < 0.06, segs[0]["traced_m"])
    check("turn: ~quarter circle (pi/4 = 0.785 m), yaw ~+90°", abs(segs[1]["traced_m"] - math.pi / 4) < 0.08
          and abs(segs[1]["yaw_deg_ccw"] - 90) < 4, (segs[1]["traced_m"], segs[1]["yaw_deg_ccw"]))
    check("walk 2: ~1.00 m", abs(segs[2]["traced_m"] - 1.0) < 0.06, segs[2]["traced_m"])
    tot = r3["map_image"]["traced_path_total_m"]
    check("combined traced total ~2.79 m", tot is not None and abs(tot - (2 + math.pi / 4)) < 0.15, tot)
    p3 = r3["odometry"]["pose"]
    check("S3 lands ~(-1.5, +1.5) m from S0 (front = +y), facing left", abs(p3["x"] + 1.5) < 0.08 and abs(p3["y"] - 1.5) < 0.08
          and abs(p3["yaw_deg"] - 90) < 4, p3)
    st = s.status()
    check("status for the dashboard", st["state"] == "done" and st["stops"] == 4 and st["url"].endswith("map_3.png"), st)
    check("model JPEG + PNG written per stop", all((Path(tmp) / "map_test" / r3["id"] / f"map_{k}.{e}").is_file()
                                                   for k in range(4) for e in ("png", "jpg")))

print("ALL MAP-SESSION TESTS PASSED" if all(R) else "SOME MAP-SESSION TESTS FAILED")
sys.exit(0 if all(R) else 1)
