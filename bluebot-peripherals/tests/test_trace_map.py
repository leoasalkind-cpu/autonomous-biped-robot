#!/usr/bin/env python3
"""Task map with the traced path (agent_trace_map) and the hand-moved map test (agent_map_sim --replay). No hardware,
no network: synthetic LD19 sweeps of a cluttered room along an I -> r -> L path go through the agent's own matcher.
Everything is written to a temporary folder.

    .venv/bin/python tests/test_trace_map.py
"""
import json
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import agent_odometry as O  # noqa: E402
import agent_trace_map as T  # noqa: E402

R = []
CFG = {"lidar_forward_offset_deg": 270}      # LD19 0° mark toward the robot's right: front = scanner +y


def check(name, ok, detail=""):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail != "" else ""), flush=True)


def stop(k, pose, linked=True, action=None, track=None, reason=None):
    return {"id": f"t-S{k}", "pose": pose, "linked_to_previous": linked, "action": action, "kind": "walker",
            "reason": reason, "points_own": [], "_track_path": track, "localized_via": None if linked else "t-S0 (relocalized)"}


def P(x, y, yaw):
    return {"x": x, "y": y, "yaw_deg": yaw}


# ---- geometry -----------------------------------------------------------------------------------------------------------
irl = [stop(0, P(0, 0, 0), False, "baseline"), stop(1, P(0, 1, 0), action="walk_forward"),
       stop(2, P(-0.5, 1.5, 90), action="turn_left"), stop(3, P(-1.5, 1.5, 90), action="walk_forward")]
segs, sm = T.trace(irl, CFG)
check("I -> r -> L: straight, arc, straight", [g["shape"] for g in segs] == ["straight", "arc", "straight"], [g["shape"] for g in segs])
check("quarter circle r = 0.5 m is pi/4 long", abs(segs[1]["traced_m"] - math.pi / 4) < 0.005, segs[1]["traced_m"])
dev = max(abs(math.dist(p, (-0.5, 1.0)) - 0.5) for p in segs[1]["points"])
check("the arc stays on the circle (< 1 cm)", dev < 0.01, round(dev, 4))
check("traced total 1 + pi/4 + 1", abs(sm["traced_path_total_m"] - (2 + math.pi / 4)) < 0.005, sm["traced_path_total_m"])
sr, _ = T.trace([stop(0, P(0, 0, 0), False), stop(1, P(0.5, 0.5, -90), action="turn_right")], CFG)
check("right turn: mirrored arc", sr[0]["shape"] == "arc" and abs(sr[0]["traced_m"] - math.pi / 4) < 0.005, sr[0]["shape"])
sp, _ = T.trace([stop(0, P(0, 0, 0), False), stop(1, P(0.03, 0.03, 90), action="turn_left")], CFG)
check("turn in place (scanner moved 4 cm)", sp[0]["shape"] == "turn in place", sp[0]["shape"])
unk = [irl[0], irl[1], stop(2, None, False, "turn_left", reason="overlap 0.41 < 0.65"), stop(3, P(-1.5, 1.5, 90), False, "walk_forward")]
su, smu = T.trace(unk, CFG)
check("failed match: segments unknown, total unknown (never zero)",
      [g["shape"] for g in su] == ["straight", "unknown", "unknown"] and smu["traced_path_total_m"] is None
      and smu["known_segments_sum_m"] == 1.0, smu.get("traced_path_why"))
rows = [{"ok": True, "dx_m": -0.5 + 0.5 * math.cos(a), "dy_m": 0.5 * math.sin(a), "yaw_deg_ccw": math.degrees(a)}
        for a in [i * math.pi / 40 for i in range(1, 19)]]
st, _ = T.trace([stop(0, P(0, 0, 0), False), stop(1, P(-0.52, 0.49, 90), action="turn_left", track=rows)], CFG)
check("tracked poses drawn, ending on the verified stop pose", st[0]["shape"] == "tracked" and st[0]["points"][-1] == (-0.52, 0.49))
sn, smn = T.trace(irl, {"lidar_forward_offset_deg": None})
check("robot front uncalibrated: no arc is invented", sn[1]["shape"].startswith("straight") and not smn["robot_front_calibrated"])

# ---- fused LiDAR map: tracker keyframes placed with the path's drift correction ------------------------------------------
wall = [(1.0, y / 20) for y in range(-20, 21)]            # a wall 1 m to the scanner's +x, plus a person 0.3 m behind
person = [(-0.3, y / 50) for y in range(-5, 6)]
kf_rows = [{"ok": True, "seq": i, "dx_m": 0.0, "dy_m": i * 0.1, "yaw_deg_ccw": 0.0} for i in range(1, 11)]
kfs = [{"seq": i, "dx_m": 0.0, "dy_m": i * 0.1, "yaw_deg_ccw": 0.0, "points": wall + person} for i in (3, 6, 9)]
p_end = P(0.05, 1.0, 0)                                   # verified 5 cm right of where the tracker ended (drift)
pc = T.segment_clouds(P(0, 0, 0), p_end, kf_rows, kfs)
xs = [round(x, 3) for c in pc for x, _ in c]
check("keyframe clouds: drift spread along the path (wall at x = 1 + 0.05 * fraction)",
      sorted(set(xs)) == [1.015, 1.03, 1.045], sorted(set(xs)))
check("keyframe returns within KF_NEAR_M of the scanner are left out of the picture",
      all(len(c) == len(wall) for c in pc), [len(c) for c in pc])
fs = [dict(stop(0, P(0, 0, 0), False), points_own=wall + person),
      dict(stop(1, p_end, action="walk_forward", track=kf_rows), points_own=wall, _track_clouds=kfs)]
check("map_clouds: both stop sweeps (whole) + 3 keyframes; 'current' = the latest stop's sweep only",
      [len(c) for c in T.map_clouds(fs, CFG)] == [len(wall) + len(person), len(wall)] + [len(wall)] * 3
      and [len(c) for c in T.map_clouds(fs, {**CFG, "map_cloud": "current"})] == [len(wall)])
check("an unlinked stop's keyframes are not fused", len(T.map_clouds([fs[0], dict(fs[1], linked_to_previous=False)], CFG)) == 2)

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    m = O.TaskMap("t", tmp / "m.json")
    m.stops = fs
    check("the fused map renders", len(T.for_model(m, CFG, tmp / "fused.png")[0]) == 1)
    m.stops = unk
    extra, info = T.for_model(m, CFG, tmp / "unknown.png")
    check("for_model: one captioned JPEG + the summary", len(extra) == 1 and extra[0][1][:2] == b"\xff\xd8"
          and (tmp / "unknown.png").is_file() and info["traced_path_status"] == "unknown", info["status"])
    m.stops = []
    check("an empty map still renders", len(T.for_model(m, CFG, tmp / "empty.png")[0]) == 1)

    # ---- hand-moved test, replayed on synthetic sweeps -----------------------------------------------------------------
    random.seed(1)
    walls = [((-2, -0.5), (2.5, -0.5)), ((2.5, -0.5), (2.5, 4)), ((2.5, 4), (-2, 4)), ((-2, 4), (-2, -0.5))]
    for x, y, w, h in ((1.8, 0.2, 0.4, 0.3), (-1.5, 0.5, 0.3, 0.6), (1.9, 2.8, 0.3, 0.3), (-1.2, 3.2, 0.5, 0.25), (0.3, 0.0, 0.2, 0.2)):
        walls += [((x, y), (x + w, y)), ((x + w, y), (x + w, y + h)), ((x + w, y + h), (x, y + h)), ((x, y + h), (x, y))]

    def ray(px, py, a):
        dx, dy, best = math.cos(a), math.sin(a), None
        for (x1, y1), (x2, y2) in walls:
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            if abs(den) < 1e-12:
                continue
            t = ((x1 - px) * ey - (y1 - py) * ex) / den
            u = ((x1 - px) * dy - (y1 - py) * dx) / den
            if t > 0 and 0 <= u <= 1 and (best is None or t < best):
                best = t
        return best

    src = tmp / "src"
    for k, (x, y, h) in enumerate([(1.0, 1.0, 90), (1.0, 2.0, 90), (0.5, 2.5, 180), (-0.5, 2.5, 180)]):  # 1 m, quarter left r 0.5, 1 m
        psi, d = math.radians(h - 90), src / f"point_{k:02d}"
        d.mkdir(parents=True)
        lines = []
        for i in range(450):
            raw = i * 0.8 + random.uniform(0, 0.3)
            r = ray(x, y, psi - math.radians(raw))                       # LD19 bearings run clockwise
            mm = 0 if r is None or r > 12 else int(round((r + random.gauss(0, 0.006)) * 1000))
            lines.append(f"{k + 1},{1000 + k:.3f},{999.9 + k:.3f},{raw:.2f},{mm},200")
        (d / "lidar_last_sweep.csv").write_text("sweep_seq,sweep_completed_unix_s,sweep_started_unix_s,angle_deg_sensor_frame,"
                                                "distance_mm,intensity\n" + "\n".join(lines) + "\n")
    out = subprocess.run([sys.executable, "-u", str(ROOT / "agent_map_sim.py"), "--replay", str(src), "--out-root", str(tmp / "out")],
                         capture_output=True, text=True, timeout=600, cwd=ROOT)
    tdir = tmp / "out" / "agent_map_test_1"
    maps = sorted(p.name for p in tdir.glob("map_test_*.png")) if tdir.is_dir() else []
    check("map_test_0 .. map_test_3 saved", maps == [f"map_test_{k}.png" for k in range(4)], maps or out.stdout[-400:] + out.stderr[-400:])
    if maps:
        req = json.loads((tdir / "gemini_request_3.json").read_text())["body"]
        parts = req["contents"][0]["parts"]
        mi = json.loads(parts[0]["text"])["lidar_odometry"]["map_image"]
        got = [(s["shape"], s["traced_m"]) for s in mi["segments"]]
        check("scan-matched segments: 1.00 m straight, quarter-circle arc, 1.00 m straight",
              [g[0] for g in got] == ["straight", "arc", "straight"] and abs(got[0][1] - 1) < 0.03 and abs(got[2][1] - 1) < 0.03
              and abs(got[1][1] - math.pi / 4) < 0.03, got)
        check("traced total ~2.79 m at the last stop", abs(mi["traced_path_total_m"] - (2 + math.pi / 4)) < 0.05, mi["traced_path_total_m"])
        check("the request carries the hallway layout and the LiDAR task map, each captioned (prompt, caption, image x2)",
              [("text" if "text" in p else "image") for p in parts] == ["text", "text", "image", "text", "image"]
              and "hallway layout map" in parts[1]["text"] and "LiDAR task map" in parts[3]["text"],
              [("text" if "text" in p else "image") for p in parts])
        replies = [json.loads((tdir / f"gemini_reply_{k}.json").read_text())["decision"]["action"] for k in range(3)]
        check("the scripted model called walk_forward, turn_left, walk_forward (validated by the contract)",
              replies == ["walk_forward", "turn_left", "walk_forward"], replies)

print("ALL TRACE-MAP TESTS PASSED" if all(R) else "SOME TRACE-MAP TESTS FAILED")
sys.exit(0 if all(R) else 1)
