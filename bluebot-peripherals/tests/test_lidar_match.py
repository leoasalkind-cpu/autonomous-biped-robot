#!/usr/bin/env python3
"""LiDAR matching between stops: regression pairs, ambiguity, intermediate-sweep tracking, endpoint verification,
the dashboard's LiDAR-only A→B test. Nothing moves, no hardware is opened, no model call is made.

    .venv/bin/python tests/test_lidar_match.py            # all parts (the dashboard part needs chromium)
    .venv/bin/python tests/test_lidar_match.py --no-ui

1. real saved pairs: stationary pairs (t032903 S0→S1, bench) accepted near zero by estimate() and by the endpoint
   verifier; the failed t032903 30 cm pair (fixture, endpoints only) stays UNKNOWN with the failing check, its value
   and threshold logged, and its closest attempt is the ~0.78 m the scans support, never the 0.30 m tape value.
2. ambiguity (ray-cast synthetic rooms): a symmetric empty room and a featureless corridor -> unknown, both matchers.
3. tracked moves (ray-cast room with moving-scanner skew in every sweep, 10 Hz): 30 cm straight, 90° turn in place,
   a 78 cm push with 10° yaw; tracking lost (sweeps blocked by a hand) -> coarse search, correct or unknown.
4. live stream through lidar_motion.LiveTracker at real time: stationary sweeps never accumulate travel, nothing
   queues (only the newest sweep is matched), every sweep is indexed with its seq and timestamps, gaps are counted.
5. dashboard (Chromium + replay hub): Map & heading -> LiDAR A→B -> Capture A, a hand move (replay pose), Capture B:
   overlaid scans, cm, yaw, overlap both ways, accepted; tape value stored for evaluation only.
Times are measured on this machine (the Pi) and printed.
"""
import asyncio
import gzip
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import lidar_motion  # noqa: E402
import lidar_odometry  # noqa: E402
import lidar_track  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "odometry" / "t032903-db0e"
BENCH = ROOT / "captures" / "odometry_bench" / "20261208-020933" / "agent"
RESULTS = []
REPORT = {}


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def fmt(r):
    if r.get("status") == "estimated":
        return (f"{100 * r['displacement_m']:.1f} cm (dx {100 * r['dx_m']:+.1f}, dy {100 * r['dy_m']:+.1f}), yaw "
                f"{r['yaw_deg_ccw']:+.2f}°, overlap {r.get('overlap_fwd', r.get('overlap_fraction', 0)):.2f}/"
                f"{r.get('overlap_rev', r.get('overlap_fraction', 0)):.2f}")
    return f"UNKNOWN: {r.get('reason')}"


# ---------------------------------------------------------------------------------------------- synthetic world
def segments(poly, closed=True):
    pts = list(poly) + ([poly[0]] if closed else [])
    return [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]


def box(x0, y0, x1, y1):
    return segments([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


ROOM = (segments([(0, 0), (5, 0), (5, 2.2), (4.4, 2.2), (4.4, 4), (0, 4)]) + box(1.0, 0.6, 1.6, 1.0)
        + box(3.2, 2.8, 3.6, 3.5) + [((2.2, 3.4), (2.9, 3.0))] + box(0.4, 2.9, 0.46, 2.96) + box(4.0, 0.9, 4.3, 1.4))
SYMMETRIC = segments([(0, 0), (4, 0), (4, 3), (0, 3)])
CORRIDOR = [((-30, 0), (30, 0)), ((-30, 1.4), (30, 1.4))]


def raycast(world, poses, rng, n=480, noise_m=0.006):
    """One LD19-like sweep: n rays, bearing clockwise from the 0° mark; poses = one (x, y, yaw) per ray
    (interpolated across the sweep when the scanner moves)."""
    seg = np.array([[a[0], a[1], b[0], b[1]] for a, b in world], float)
    a_deg = (np.arange(n) * 360.0 / n + rng.uniform(0, 0.5)) % 360
    poses = np.asarray(poses, float)
    ox, oy, oyaw = poses[:, 0], poses[:, 1], poses[:, 2]
    th = oyaw - np.deg2rad(a_deg)                               # bearing clockwise -> world angle
    dx, dy = np.cos(th)[:, None], np.sin(th)[:, None]
    ex, ey = (seg[:, 2] - seg[:, 0])[None], (seg[:, 3] - seg[:, 1])[None]
    den = dx * ey - dy * ex
    wx, wy = seg[None, :, 0] - ox[:, None], seg[None, :, 1] - oy[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (wx * ey - wy * ex) / den
        u = (wx * dy - wy * dx) / den
    hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf).min(axis=1)
    d = t + rng.normal(0, noise_m, n)
    d = np.where(np.isfinite(t) & (t < 12.0), d, 0.0)
    return a_deg, d * 1000.0


class World:
    def __init__(self, world, seed=1):
        self.world, self.rng, self.seq, self.t = world, np.random.default_rng(seed), 1000, 1_800_000_000.0

    def sweep(self, p_start, p_end=None, block=None):
        p_end = p_start if p_end is None else p_end
        f = np.linspace(0, 1, 480)[:, None]
        poses = (1 - f) * np.asarray(p_start, float) + f * np.asarray(p_end, float)
        a, d = raycast(self.world, poses, self.rng)
        if block is not None:                                  # a hand over the scanner: most rays hit it at ~10 cm
            m = self.rng.random(len(d)) < block
            d[m] = 100 + self.rng.normal(0, 5, m.sum())
        self.seq += 1
        self.t += 0.1
        return {"seq": self.seq, "ts": self.t, "t0": self.t - 0.1, "a": list(a), "d": list(d), "complete": True,
                "points": int((d > 0).sum()), "coverage_deg": 360}


def truth(p0, p1):
    """lidar_odometry convention: pose of the scanner at p1 in p0's scanner frame."""
    c, s = math.cos(-p0[2]), math.sin(-p0[2])
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    return c * dx - s * dy, s * dx + c * dy, math.degrees(p1[2] - p0[2])


def err(r, tr):
    return (100 * math.hypot(r["dx_m"] - tr[0], r["dy_m"] - tr[1]),
            abs((r["yaw_deg_ccw"] - tr[2] + 180) % 360 - 180))


# ---------------------------------------------------------------------------------------------- 1. real pairs
def part_real():
    print("1. real saved pairs (Pi timing per call)")
    s0, s1, s2 = (lidar_odometry.read_sweep(FIX / f"S{k}.csv") for k in range(3))
    meta = json.loads((FIX / "meta.json").read_text())
    check("t032903 fixture: endpoints only, sweep IDs and timestamps recorded, no intermediate sweeps",
          [s0["seq"], s1["seq"], s2["seq"]] == [12858, 13843, 14659] and "none saved" in meta["intermediate_sweeps"],
          f"#{s0['seq']} → #{s1['seq']} → #{s2['seq']} ({s2['seq'] - s1['seq'] - 1} sweeps between S1 and S2 not saved)")
    pairs = [("t032903 S0→S1 (stationary)", s0, s1)]
    bench = sorted(BENCH.glob("*-lidar.csv")) if BENCH.exists() else []
    if len(bench) >= 2:
        pairs.append(("bench S1→S2 (stationary)", lidar_odometry.read_sweep(bench[0]), lidar_odometry.read_sweep(bench[1])))
    for name, a, b in pairs:
        t = time.perf_counter()
        e = lidar_odometry.estimate(a, b)
        te = time.perf_counter() - t
        t = time.perf_counter()
        v = lidar_track.verify_endpoint(a, b)
        tv = time.perf_counter() - t
        REPORT.setdefault("real", []).append({"pair": name, "estimate": fmt(e), "verify": fmt(v), "estimate_s": round(te, 2),
                                              "verify_s": round(tv, 2)})
        check(f"{name}: accepted near zero by estimate() and the endpoint verifier",
              e["status"] == "estimated" and e["displacement_m"] < 0.01 and abs(e["yaw_deg_ccw"]) < 1
              and v["status"] == "estimated" and v["displacement_m"] < 0.01 and abs(v["yaw_deg_ccw"]) < 1,
              f"estimate {fmt(e)} ({te:.2f} s) · verify {fmt(v)} ({tv:.2f} s)")
    t = time.perf_counter()
    e = lidar_odometry.estimate(s1, s2)
    te = time.perf_counter() - t
    t = time.perf_counter()
    v = lidar_track.verify_endpoint(s1, s2)
    tv = time.perf_counter() - t
    f = v.get("failed") or {}
    near = (v.get("direct") or {}).get("closest") or {}
    d_near = (near.get("pose") or {}).get("displacement_m")
    REPORT["t032903_S1_S2"] = {"estimate": fmt(e), "verify": fmt(v), "failed": f, "closest": near,
                               "estimate_s": round(te, 2), "verify_s": round(tv, 2), "tape_cm_eval_only": 30.0}
    check("t032903 S1→S2 (tape 30.0 cm, eval only): stays UNKNOWN in both; failing check, value and threshold logged",
          e["status"] == "unknown" and v["status"] == "unknown" and f.get("check") and f.get("value") is not None
          and f.get("threshold"), f"{f.get('check')}: {f.get('value')} (needs {f.get('threshold')}) · {tv:.2f} s")
    check("t032903 S1→S2: closest attempt is the ~0.78 m the scans support, never the 0.30 m tape value",
          d_near is not None and 0.70 < d_near < 0.85,
          f"closest {d_near and round(100 * d_near, 1)} cm, yaw {(near.get('pose') or {}).get('yaw_deg_ccw')}°, overlap "
          f"{near.get('overlap_fwd')}/{near.get('overlap_rev')}")


# ---------------------------------------------------------------------------------------------- 2. ambiguity
def part_ambiguity():
    print("2. ambiguity (synthetic, ray-cast)")
    w = World(SYMMETRIC, seed=3)
    a, b = w.sweep((2.0, 1.5, 0.0)), w.sweep((2.2, 1.5, 0.0))
    e, v = lidar_odometry.estimate(a, b), lidar_track.verify_endpoint(a, b)
    check("symmetric empty room (180° look-alike), 20 cm move: unknown in estimate() and the verifier",
          e["status"] == "unknown" and v["status"] == "unknown", f"estimate: {e.get('reason')} · verify: {v.get('reason')}")
    w = World(CORRIDOR, seed=4)
    a, b = w.sweep((0.0, 0.7, 0.0)), w.sweep((0.3, 0.7, 0.0))
    e, v = lidar_odometry.estimate(a, b), lidar_track.verify_endpoint(a, b)
    check("featureless corridor (motion along it unobservable), 30 cm: unknown in estimate() and the verifier",
          e["status"] == "unknown" and v["status"] == "unknown", f"estimate: {e.get('reason')} · verify: {v.get('reason')}")
    tr = lidar_track.Tracker(a)
    for k in range(1, 21):
        tr.step(w.sweep((0.015 * (k - 1), 0.7, 0.0), (0.015 * k, 0.7, 0.0)))
    v = lidar_track.verify_endpoint(a, b, tr)
    check("corridor with intermediate tracking: still unknown (a tracked guess never overrides a degenerate match)",
          v["status"] == "unknown", f"{v.get('reason')}")


# ---------------------------------------------------------------------------------------------- 3. tracked moves
def run_move(name, path, sweeps_moving, seed, block=None, stationary_after=3):
    """path: list of (x, y, yaw) waypoints; the scanner moves linearly between them over sweeps_moving sweeps."""
    w = World(ROOM, seed=seed)
    p0, p1 = path[0], path[-1]
    stop_a = w.sweep(p0)
    tr = lidar_track.Tracker(stop_a)
    ms = []
    for _ in range(3):
        ms.append(tr.step(w.sweep(p0))["ms"])
    seg = np.linspace(0, 1, sweeps_moving + 1)
    pts = np.array(path, float)
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1) + np.abs(np.diff(pts[:, 2])) * 0.3)]
    cum /= cum[-1]

    def at(f):
        return [float(np.interp(f, cum, pts[:, i])) for i in range(3)]
    for k in range(sweeps_moving):
        sw = w.sweep(at(seg[k]), at(seg[k + 1]), block=block(k) if block else None)
        ms.append(tr.step(sw)["ms"])
    for _ in range(stationary_after):
        ms.append(tr.step(w.sweep(p1))["ms"])
    final = w.sweep(p1)
    t = time.perf_counter()
    v = lidar_track.verify_endpoint(stop_a, final, tr)
    tv = time.perf_counter() - t
    t = time.perf_counter()
    e = lidar_odometry.estimate(stop_a, final)
    te = time.perf_counter() - t
    gt = truth(p0, p1)
    st = tr.state()
    row = {"move": name, "truth": f"{100 * math.hypot(gt[0], gt[1]):.1f} cm, yaw {gt[2]:+.1f}°", "verify": fmt(v),
           "method": v.get("method"), "estimate_old": fmt(e), "tracking": f"{st['ok']}/{st['processed']} ok, "
           f"{st['keyframes']} keyframes, lost {st['lost']}", "track_ms_p50": round(float(np.median(ms)), 1),
           "track_ms_max": round(float(np.max(ms)), 1), "verify_s": round(tv, 2), "estimate_old_s": round(te, 2)}
    if v["status"] == "estimated":
        row["error"] = "%.1f cm, %.2f°" % err(v, gt)
    REPORT.setdefault("synthetic", []).append(row)
    return v, e, gt, st, row


def part_tracked():
    print("3. tracked moves (synthetic room, moving-scanner skew, 10 Hz)")
    v, e, gt, st, row = run_move("30 cm straight (2 s)", [(1.8, 2.0, 0.0), (2.1, 2.0, 0.0)], 20, seed=11)
    ok = v["status"] == "estimated" and err(v, gt)[0] < 2.0 and err(v, gt)[1] < 1.0
    check("30 cm straight: estimated within 2 cm / 1°, tracked guess agrees with the final match", ok
          and (v.get("tracked_vs_final") or {}).get("dt_m", 1) < 0.03, f"{row['verify']} · err {row.get('error')} · "
          f"{row['tracking']} · track p50 {row['track_ms_p50']} ms · verify {row['verify_s']} s")
    v, e, gt, st, row = run_move("90° turn in place (2 s)", [(2.1, 2.0, 0.0), (2.1, 2.0, math.pi / 2)], 20, seed=12)
    check("90° turn in place: estimated within 2 cm / 1.5°", v["status"] == "estimated" and err(v, gt)[0] < 2.0
          and err(v, gt)[1] < 1.5, f"{row['verify']} · err {row.get('error')} · {row['tracking']} · verify {row['verify_s']} s")
    v, e, gt, st, row = run_move("78 cm push with 10° yaw (3 s)", [(1.5, 1.8, 0.0), (2.25, 2.0, math.radians(10))], 30, seed=13)
    check("78 cm push + 10° yaw: estimated within 3 cm / 1.5°", v["status"] == "estimated" and err(v, gt)[0] < 3.0
          and err(v, gt)[1] < 1.5, f"{row['verify']} · err {row.get('error')} · {row['tracking']} · old estimate(): "
          f"{row['estimate_old']}")
    v, e, gt, st, row = run_move("30 cm with the scanner blocked by a hand (lost)", [(1.8, 2.0, 0.0), (2.1, 2.0, 0.0)], 20,
                                 seed=14, block=lambda k: 0.8, stationary_after=0)
    good = v["status"] == "estimated" and err(v, gt)[0] < 3.0
    check("tracking lost (hand over the scanner): flagged, bounded coarse search, result correct or unknown, never wrong",
          st["lost"] and (good or v["status"] == "unknown") and "coarse" in (v.get("method") or v.get("reason") or "coarse"),
          f"{row['tracking']} · {row['verify']} · method {v.get('method')}")


# ---------------------------------------------------------------------------------------------- 4. live stream
class FakeLidar(threading.Thread):
    """Publishes sweeps at 10 Hz on its own thread, like the LD19 reader (listeners called in the publish path)."""

    def __init__(self, world, pose_at, seconds, drop=()):
        super().__init__(daemon=True)
        self.world, self.pose_at, self.seconds, self.drop = world, pose_at, seconds, set(drop)
        self.listeners, self.latest, self.published = [], None, []

    def run(self):
        t0 = time.monotonic()
        k = 0
        while (now := time.monotonic() - t0) < self.seconds:
            sw = self.world.sweep(self.pose_at(k * 0.1), self.pose_at((k + 1) * 0.1))
            k += 1
            if sw["seq"] in self.drop:
                continue
            self.latest = sw
            self.published.append(sw["seq"])
            for f in list(self.listeners):
                f(sw)
            time.sleep(max(0.0, k * 0.1 - (time.monotonic() - t0)))


def part_stream(tmp):
    print("4. live stream through LiveTracker (real time on this Pi)")
    w = World(ROOM, seed=21)
    p0 = (1.8, 2.0, 0.0)
    stop = w.sweep(p0)
    lid = FakeLidar(w, lambda t: p0, 8.0, drop={stop["seq"] + 30, stop["seq"] + 31})
    lt = lidar_motion.LiveTracker(lid, stop, tmp / "still", label="still")
    lt.start()
    lid.start()
    lid.join()
    time.sleep(0.3)
    st = lt.stop()
    pose = st["tracking"]["pose"]
    rows = list(__import__("csv").DictReader(open(st["index_csv"])))
    REPORT["stationary_stream"] = {k: st[k] for k in ("seen", "processed", "skipped_rate", "gaps", "gap_sweeps", "match_ms_p50",
                                                      "match_ms_p95", "rate_hz", "interval_s")} | {"pose": pose}
    check("8 s stationary at 10 Hz: no apparent travel (< 1 cm, < 0.5°), one keyframe",
          math.hypot(pose["dx_m"], pose["dy_m"]) < 0.01 and abs(pose["yaw_deg_ccw"]) < 0.5 and st["tracking"]["keyframes"] == 1,
          f"tracked pose {pose} · {st['processed']} matched of {st['seen']}")
    check("no queue: the last published sweep was the last one handled; rate from measured match time",
          st["to_seq"] == lid.published[-1] and st["processed"] + st["skipped_rate"] + st["incomplete"] == st["seen"]
          and abs(st["interval_s"] - max(lidar_motion.MIN_INTERVAL_S, st["match_ms_p95"] / 1000 / lidar_motion.DUTY)) < 0.05,
          f"p50 {st['match_ms_p50']} ms, p95 {st['match_ms_p95']} ms -> every {st['interval_s']} s ({st['rate_hz']} Hz), "
          f"{st['skipped_rate']} skipped for rate")
    with gzip.open(st["raw_csv_gz"], "rt") as fh:
        raw_seqs = {int(line.split(",", 1)[0]) for line in list(fh)[1:]}
    check("every sweep indexed with seq + start/completion time; the 2-sweep gap is visible; raw sweeps recorded",
          len(rows) == st["seen"] and all(r["seq"] and r["started_unix_s"] and r["completed_unix_s"] for r in rows)
          and st["gaps"] == 1 and st["gap_sweeps"] == 2 and raw_seqs == {int(r["seq"]) for r in rows},
          f"{len(rows)} rows, gaps {st['gaps']} ({st['gap_sweeps']} sweeps), raw {len(raw_seqs)} sweeps")
    replay = lidar_motion.read_sweeps(st["raw_csv_gz"])
    check("recorded segment replays offline (lidar_motion.read_sweeps)", len(replay) == len(raw_seqs) and len(replay[0]["a"]) > 300)
    # a 30 cm push in the middle of a live stream
    w = World(ROOM, seed=22)
    p0, p1 = (1.8, 2.0, 0.0), (2.1, 2.0, math.radians(3))

    def pose_at(t):
        f = min(1.0, max(0.0, (t - 1.0) / 2.0))
        return tuple(a + f * (b - a) for a, b in zip(p0, p1))
    stop = w.sweep(p0)
    lid = FakeLidar(w, pose_at, 4.5)
    lt = lidar_motion.LiveTracker(lid, stop, tmp / "push", label="push")
    lt.start()
    lid.start()
    lid.join()
    st = lt.stop()
    final = w.sweep(p1)
    t = time.perf_counter()
    v = lidar_track.verify_endpoint(stop, final, lt.tracker)
    tv = time.perf_counter() - t
    gt = truth(p0, p1)
    REPORT["live_push"] = {"verify": fmt(v), "method": v.get("method"), "verify_s": round(tv, 2), "rate_hz": st["rate_hz"],
                           "processed": st["processed"], "seen": st["seen"], "lost": st["tracking"]["lost"]}
    check("30 cm push in a live stream: tracked, then verified within 2 cm / 1°",
          v["status"] == "estimated" and err(v, gt)[0] < 2.0 and err(v, gt)[1] < 1.0 and not st["tracking"]["lost"],
          f"{fmt(v)} · {v.get('method')} · {st['processed']}/{st['seen']} sweeps matched · verify {tv:.2f} s")


# ---------------------------------------------------------------------------------------------- 5. dashboard
class Tab:
    ids = itertools.count(1)

    def __init__(self, dbg, url):
        req = urllib.request.Request(f"http://127.0.0.1:{dbg}/json/new", method="PUT")
        self.info, self.url = json.loads(urllib.request.urlopen(req).read()), url

    async def __aenter__(self):
        import websockets
        self.ws = await websockets.connect(self.info["webSocketDebuggerUrl"], max_size=None)
        await self.call("Emulation.setDeviceMetricsOverride", width=1600, height=1000, deviceScaleFactor=1, mobile=False)
        await self.call("Page.navigate", url=self.url)
        return self

    async def __aexit__(self, *a):
        await self.ws.close()

    async def call(self, method, **params):
        i = next(self.ids)
        await self.ws.send(json.dumps({"id": i, "method": method, "params": params}))
        while True:
            m = json.loads(await self.ws.recv())
            if m.get("id") == i:
                return m.get("result")

    async def js(self, expr):
        r = await self.call("Runtime.evaluate", expression=expr, returnByValue=True, userGesture=True)
        return r["result"].get("value")

    async def shot(self, path, clip=None):
        import base64
        r = await self.call("Page.captureScreenshot", format="png", **({"clip": clip} if clip else {}))
        Path(path).write_bytes(base64.b64decode(r["data"]))


AB_JS = """JSON.stringify({msg:document.getElementById('ab-msg')?.textContent, res:document.getElementById('ab-result')?.innerText,
 a:!document.getElementById('ab-a').disabled, b:!document.getElementById('ab-b').disabled,
 panel:!document.getElementById('ab-panel').hidden, label:document.getElementById('map-label').textContent,
 tape:!document.getElementById('ab-tape').hidden})"""


async def ui(url, pose_file, shots):
    async with Tab(9342, url) as tab:
        async def state():
            raw = await tab.js(AB_JS)
            return json.loads(raw) if raw else {}

        async def until(pred, timeout=20):
            end, s = time.time() + timeout, {}
            while time.time() < end:
                try:
                    s = await state()
                except Exception:  # noqa: BLE001 - page still loading
                    s = {}
                if s and pred(s):
                    return s
                await asyncio.sleep(0.25)
            return s

        def move(dx, dy, yaw, seconds):
            """The operator's hand: the replay scanner pose changes gradually (one step per sweep)."""
            p0 = json.loads(pose_file.read_text()) if pose_file.exists() else {"dx": 0, "dy": 0, "yaw_deg": 0}
            n = max(1, int(seconds / 0.1))
            for k in range(1, n + 1):
                f = k / n
                pose_file.write_text(json.dumps({"dx": p0.get("dx", 0) + f * (dx - p0.get("dx", 0)),
                                                 "dy": p0.get("dy", 0) + f * (dy - p0.get("dy", 0)),
                                                 "yaw_deg": p0.get("yaw_deg", 0) + f * (yaw - p0.get("yaw_deg", 0))}))
                time.sleep(0.1)
            time.sleep(0.4)

        for _ in range(80):                       # app.js loaded and the first /ws status rendered
            if (await tab.js("document.getElementById('stage')?.textContent || ''") or "").startswith("stage ") and \
                    "—" not in await tab.js("document.getElementById('stage').textContent"):
                break
            await asyncio.sleep(0.25)
        await tab.js("document.getElementById('map-mode-ab').click()")
        s = await until(lambda s: s["panel"] and s["a"])
        check("Map & heading → LiDAR A→B: panel shown, Capture A enabled, Capture B disabled", s.get("panel") and s.get("a")
              and not s.get("b"), s.get("msg"))
        results = []
        for name, (dx, dy, yaw) in (("stationary", (0.0, 0.0, 0.0)), ("30 cm straight", (0.30, 0.0, 0.0)),
                                    ("turn in place 90°", (0.30, 0.0, 90.0))):
            await tab.js("document.getElementById('ab-a').click()")
            s = await until(lambda s: s["b"], 10)
            await asyncio.sleep(1.0)
            await asyncio.get_running_loop().run_in_executor(None, move, dx, dy, yaw, 2.0)
            await tab.js("document.getElementById('ab-b').click()")
            s = await until(lambda s: "ACCEPTED" in (s.get("res") or "") or "UNKNOWN" in (s.get("res") or ""), 20)
            await asyncio.sleep(1.0)
            s = await state()
            results.append((name, s))
            await tab.shot(shots / f"ab_{name.split()[0]}.png")
        det = json.loads(urllib.request.urlopen(url.rstrip("/") + "/api/lidar/ab").read())
        for (name, s), want in zip(results, ((0, 0), (30, 0), (0, 90))):
            res = s.get("res") or ""
            check(f"A→B {name}: accepted; panel shows cm, yaw, overlap both ways, method, Pi time", "ACCEPTED" in res
                  and "cm · yaw" in res and "A→B" in res and "B→A" in res and "Pi time" in res and "method" in res,
                  res.replace("\n", " | ")[:230])
        r = det["result"]
        check("turn in place: ≈ 0 cm, ≈ +90° (replay truth)", abs(100 * r["displacement_m"]) < 2 and abs(r["yaw_deg_ccw"] - 90) < 1.5,
              f"{100 * r['displacement_m']:.1f} cm, {r['yaw_deg_ccw']:+.1f}°")
        check("overlay data: A, B aligned, tracked path, B pose; files with sweep IDs", det["points"]["a"]
              and det["points"]["b_aligned"] and det.get("b_pose") and len(det["path"]) > 3
              and {"A.csv", "B.csv", "AB-track.csv", "AB-sweeps.csv.gz", "result.json"} <= set(det["files"]),
              f"{len(det['path'])} tracked poses · A #{det['a']['seq']} B #{det['b']['seq']}")
        await tab.js("document.getElementById('ab-tape-cm').value='31.0';document.getElementById('ab-tape')"
                     ".dispatchEvent(new Event('submit',{cancelable:true}))")
        s = await until(lambda s: "tape (eval only)" in (s.get("res") or ""), 5)
        saved = json.loads(urllib.request.urlopen(url.rstrip("/") + "/api/lidar/ab").read())
        check("tape value stored for evaluation only (result unchanged)", saved["tape"] and saved["tape"]["cm"] == 31.0
              and saved["result"]["displacement_m"] == r["displacement_m"], json.dumps(saved["tape"]))
        await tab.shot(shots / "ab_panel.png")
        mount = json.loads(await tab.js("JSON.stringify({lidar:document.getElementById('lidar-frame-label').textContent,"
                                        "res:document.getElementById('ab-result').innerText})"))
        check("mounting offset 270 (LD19 0° mark = robot right): live circle in the robot frame, arrows = robot front, "
              "A→B numbers unchanged", mount["lidar"].startswith("Robot frame · front up") and "= robot right" in mount["res"]
              and "arrows = the robot's front" in mount["res"], mount["lidar"])
        return results


def part_ui():
    print("5. dashboard A→B (Chromium + replay hub; the replay scanner pose stands in for the hand move)")
    if not shutil.which("chromium"):
        check("chromium available for the dashboard part", False, "skipped")
        return
    import replay_stack as rs
    stack = rs.start("odometry_map", port=8794, agent_extra={"lidar_forward_offset_deg": 270})   # LD19 0° mark → robot right
    pose_file = stack["run"] / "rt" / "pose.json"
    tmpd = Path(tempfile.mkdtemp(prefix="abui_"))
    chrome = subprocess.Popen(["chromium", "--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=9342",
                               f"--user-data-dir={tmpd}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    shots = ROOT / "captures" / "lidar_ab_ui"
    shots.mkdir(parents=True, exist_ok=True)
    try:
        for _ in range(50):
            try:
                urllib.request.urlopen("http://127.0.0.1:9342/json/version", timeout=1)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.2)
        asyncio.run(ui("http://localhost:8794/", pose_file, shots))
        ev = [json.loads(x) for x in (stack["run"] / "events" / "events.jsonl").read_text().splitlines()] \
            if (stack["run"] / "events" / "events.jsonl").exists() else []
        check("no model call and no walker command during the A→B test",
              not any(e["procedure"] in ("Model_Decision", "Walker_Command", "Agent_Task") for e in ev),
              f"{len(ev)} events, procedures: {sorted({e['procedure'] for e in ev})}")
        print(f"   screenshots: {shots}/ab_stationary.png, ab_30.png, ab_turn.png, ab_panel.png", flush=True)
    finally:
        chrome.terminate()
        rs.stop(stack)
        shutil.rmtree(tmpd, ignore_errors=True)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="lidar_match_"))
    try:
        part_real()
        part_ambiguity()
        part_tracked()
        part_stream(tmp)
        if "--no-ui" not in sys.argv:
            part_ui()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out = ROOT / "captures" / "lidar_match_report.json"
    out.write_text(json.dumps(REPORT, indent=1, default=str))
    print(f"\n   report: {out}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} LiDAR matching checks passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
