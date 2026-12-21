#!/usr/bin/env python3
"""Offline replay of one recorded LiDAR segment: stop sweep A, the intermediate sweeps, stop sweep B.

    .venv/bin/python tools/replay_segment.py captures/lidar_ab/<id>                 # a dashboard A→B test
    .venv/bin/python tools/replay_segment.py --a S1.csv --sweeps <prefix>-sweeps.csv.gz --b S2.csv
    options: --every N (track every Nth intermediate sweep; default 1 = all), --rows (print every tracked sweep)

Runs lidar_track.Tracker over the recorded intermediate sweeps (sweep IDs and timestamps from the file; gaps are
reported) and then lidar_track.verify_endpoint(A, B, tracker), exactly as the hub does, without the hub. Read-only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lidar_motion  # noqa: E402
import lidar_odometry  # noqa: E402
import lidar_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", help="a captures/lidar_ab/<id> folder (A.csv, AB-sweeps.csv.gz, B.csv)")
    ap.add_argument("--a")
    ap.add_argument("--sweeps")
    ap.add_argument("--b")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--rows", action="store_true")
    args = ap.parse_args()
    if args.dir:
        d = Path(args.dir)
        args.a, args.sweeps, args.b = args.a or d / "A.csv", args.sweeps or d / "AB-sweeps.csv.gz", args.b or d / "B.csv"
    if not (args.a and args.b):
        ap.error("need A and B (a folder, or --a and --b)")
    a, b = lidar_odometry.read_sweep(args.a), lidar_odometry.read_sweep(args.b)
    mids = [s for s in lidar_motion.read_sweeps(args.sweeps) if a["seq"] < s["seq"] < b["seq"]] if args.sweeps else []
    seqs = [s["seq"] for s in mids]
    gaps = [(p, q) for p, q in zip([a["seq"]] + seqs, seqs + [b["seq"]]) if q - p > 1]
    print(f"A #{a['seq']} → B #{b['seq']}: {len(mids)} intermediate sweeps recorded; "
          f"{sum(q - p - 1 for p, q in gaps)} missing in {len(gaps)} gap(s)" + (f": {gaps[:8]}" if gaps else ""))
    tr = lidar_track.Tracker(a)
    t0 = time.perf_counter()
    for i, s in enumerate(mids):
        if i % args.every:
            continue
        r = tr.step(s)
        if args.rows:
            p = r["pose"]
            print(f"  #{r['seq']}: {'ok ' if r['ok'] else 'FAIL'} {p['dx_m']:+.3f} {p['dy_m']:+.3f} m {p['yaw_deg_ccw']:+6.1f}° "
                  f"kf #{r['keyframe_seq']}{' NEW' if r.get('new_keyframe') else ''}{' LOST' if r['lost'] else ''} "
                  f"{r['ms']:.0f} ms" + (f" · {r['failed']['check']}: {r['failed']['value']} ({r['failed']['threshold']})"
                                          if r["failed"] else ""))
    track_s = time.perf_counter() - t0
    st = tr.state()
    print(f"tracking: {st['ok']}/{st['processed']} ok, {st['keyframes']} keyframes, lost {st['lost']} "
          f"({st['lost_events']} event(s)), tracked pose {st['pose']}, {track_s:.2f} s")
    t0 = time.perf_counter()
    v = lidar_track.verify_endpoint(a, b, tr if mids else None)
    print(f"endpoint ({time.perf_counter() - t0:.2f} s): " + (
        f"ESTIMATED {100 * v['displacement_m']:.1f} cm, yaw {v['yaw_deg_ccw']:+.2f}°, overlap A→B {v['overlap_rev']:.2f} "
        f"B→A {v['overlap_fwd']:.2f} · {v['method']}" if v["status"] == "estimated" else f"UNKNOWN — {v['reason']}"))
    if v.get("tracked_vs_final"):
        print(f"tracked vs final: {v['tracked_vs_final']}")
    print(json.dumps({k: v.get(k) for k in ("failed", "guess")}, default=str))


if __name__ == "__main__":
    main()
