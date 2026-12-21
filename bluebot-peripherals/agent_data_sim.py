"""Record a sequence of sensor observations by hand, to replay what the agent would see.

Run on the Pi (robot standing still, NO walker running, you move the robot by hand between points):

    cd ~/bluebot-peripherals && .venv/bin/python -u agent_data_sim.py

At each point press Enter (optionally type a short note first, e.g. "1 m ahead"). The script runs every
sensor command except the microphone:
  - Get_Direction_from_IMU  (heading, positive left; zeroed at point 1, so later points are relative to point 1)
  - Take_Image              (full-resolution still + the ~1600 px copy Take_Image returns)
  - Record_Lidar            (a few seconds of LD19 points)
and also saves what the agent's model would receive: the 1024 px image and the 8 LiDAR sectors in the robot frame.
Type end_agent_sim to finish. Everything goes to agent_data_simulations/agent_data_test_<N>/point_<NN>/.
"""
import argparse
import atexit
import csv
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from pathlib import Path

os.environ.setdefault("BLUEBOT_EVENT_SOURCE", f"agent_data_sim.py (terminal, pid {os.getpid()})")

import agent_config  # noqa: E402
import agent_observe  # noqa: E402
import imaging  # noqa: E402
import sensors  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "agent_data_simulations"
END_WORD = "end_agent_sim"


def next_test_dir():
    OUT_ROOT.mkdir(exist_ok=True)
    numbers = [int(m.group(1)) for p in OUT_ROOT.iterdir()
               if p.is_dir() and (m := re.fullmatch(r"agent_data_test_(\d+)", p.name))]
    path = OUT_ROOT / f"agent_data_test_{max(numbers, default=0) + 1}"
    path.mkdir()
    return path


def walker_running():
    """A running walker would be starved by the full-resolution still (stale-servo stop), so we never capture then."""
    out = subprocess.run(["pgrep", "-f", r"ppo_suspended_test\.py"], capture_output=True, text=True).stdout.split()
    return [pid for pid in out if pid != str(os.getpid())]


def hub_running():
    import hub_client
    import urllib.request
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{hub_client.port()}/api/robot/contract", timeout=2).read()
        return True
    except Exception:
        return False


def request_imu():
    """Ask the hub's body-tilt display to hand over the IMU (it yields to 'IMU.request' from a live process), then wait
    until the IMU lock is free. The request file is removed when this script exits; a stale one (dead pid) is ignored."""
    import devices
    req = devices.LOCK_DIR / "IMU.request"
    devices.LOCK_DIR.mkdir(parents=True, exist_ok=True)
    req.write_text(json.dumps({"pid": os.getpid(), "who": f"agent_data_sim.py pid {os.getpid()} (heading for the sensor "
                                                         "sequence)", "wall_ts": time.time()}))
    atexit.register(lambda: req.unlink(missing_ok=True))
    end = time.time() + 6
    while True:
        try:
            devices.acquire("IMU", None, "agent_data_sim.py (checking the IMU is free)").release()
            return None
        except devices.DeviceBusy as exc:
            if time.time() > end:
                return str(exc)
            time.sleep(0.2)


def read_heading(reset):
    """Through the hub when it owns the IMU; in this process when the hub's IMU reader is off (agent mode) or no hub."""
    try:
        return {**sensors.Get_Direction_from_IMU(reset), "read_by": "Get_Direction_from_IMU"}
    except RuntimeError as exc:
        if "IMU reader is off" not in str(exc):
            raise
        return {**sensors.heading_direct(reset), "read_by": "Get_Direction_from_IMU (direct; the hub's IMU reader is off)"}


def last_full_sweep(csv_path, end_wall):
    """The last complete 360-degree sweep of a Record_Lidar CSV, in the shape agent_observe.lidar_sectors expects."""
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    sweeps, cur, prev = [], [], None
    for r in rows:
        a = float(r["angle_deg"])
        if prev is not None and a < prev - 180:          # angle wrapped: a new rotation started
            sweeps.append(cur)
            cur = []
        cur.append(r)
        prev = a
    if not sweeps:                                        # never wrapped: use what there is
        sweeps = [cur]
    sweep = sweeps[-1]
    last_t = float(rows[-1]["host_elapsed_s"])
    t_end = float(sweep[-1]["host_elapsed_s"])
    return {"a": [float(r["angle_deg"]) for r in sweep], "d": [int(r["distance_mm"]) for r in sweep],
            "i": [int(r["intensity"]) for r in sweep], "seq": len(sweeps), "points": len(sweep),
            "ts": end_wall - (last_t - t_end), "t0": end_wall - (last_t - float(sweep[0]["host_elapsed_s"]))}


def capture_point(n, note, test_dir, cfg, lidar_seconds):
    pdir = test_dir / f"point_{n:02d}"
    if pdir.exists():
        shutil.rmtree(pdir)                               # a retry of this point replaces the failed attempt
    pdir.mkdir()
    rec = {"point": n, "note": note, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "started_unix": round(time.time(), 3),
           "readings": {}, "errors": {}}
    view = {"point": n, "note": note,
            "what": "what the agent's model would receive at this point (image + LiDAR sectors + heading)"}

    # 1. IMU heading (first, while the robot is surely still). Point 1 sets the zero.
    print("  IMU heading ...", end=" ", flush=True)
    try:
        t0 = time.time()
        h = read_heading(reset=(n == 1))
        h["seconds"] = round(time.time() - t0, 2)
        h["note"] = "zero set here (point 1)" if n == 1 else "relative to the robot's front at point 1"
        rec["readings"]["imu"] = h
        (pdir / "imu_heading.json").write_text(json.dumps(h, indent=1))
        view["heading"] = {"yaw_deg": h["heading_deg"], "positive": "left", "reference": "robot front at point 1",
                           "reference_age_s": h.get("reference_age_s")}
        print(f"{h['heading_deg']:+.1f} deg (positive left)")
    except Exception as exc:
        rec["errors"]["imu"] = f"{type(exc).__name__}: {exc}"
        print("FAILED")

    # 2. Camera: full-resolution still (Take_Image), its 1600 px copy, and the 1024 px model copy.
    print("  camera still ...", end=" ", flush=True)
    try:
        t0 = time.time()
        shot = sensors.Take_Image()
        full = Path(shot["image_path"])
        shutil.copy2(full, pdir / "camera_full_res.jpg")
        ov = imaging.overview(full)
        shutil.copy2(ov["sent_path"], pdir / "camera_1600.jpg")
        data, size = agent_observe.model_jpeg(full, int(cfg["camera_model_px"]))
        (pdir / "agent_camera_model.jpg").write_bytes(data)
        rec["readings"]["camera"] = {**shot, "overview_px": [ov["sent_width"], ov["sent_height"]], "model_px": list(size),
                                     "seconds": round(time.time() - t0, 2)}
        view["camera"] = {"file": "agent_camera_model.jpg", "px": list(size),
                          "source": f"downscaled from the {shot['width']}x{shot['height']} still (a real task sends the "
                                    "1024x768 live preview frame; same field of view)"}
        print(f"{shot['width']}x{shot['height']} saved")
    except Exception as exc:
        rec["errors"]["camera"] = f"{type(exc).__name__}: {exc}"
        print("FAILED")

    # 3. LiDAR recording, plus the agent's 8 sectors from its last full sweep.
    print(f"  LiDAR {lidar_seconds} s (keep still) ...", end=" ", flush=True)
    try:
        t0 = time.time()
        lid = sensors.Record_Lidar(lidar_seconds)
        end_wall = time.time()
        shutil.copy2(lid["csv_path"], pdir / "lidar_recording.csv")
        sweep = last_full_sweep(lid["csv_path"], end_wall)
        agent_observe.save_sweep(sweep, pdir / "lidar_last_sweep.csv")
        sectors = agent_observe.lidar_sectors(sweep, time.time(), cfg["lidar_forward_offset_deg"])
        (pdir / "lidar_sectors.json").write_text(json.dumps(sectors, indent=1))
        rec["readings"]["lidar"] = {**lid, "seconds_taken": round(time.time() - t0, 2), "last_sweep_points": sweep["points"]}
        view["lidar"] = sectors
        front = sectors.get("front_nearest_m")
        print(f"{lid['packets']} packets, front nearest {front if front is not None else '-'} m")
    except Exception as exc:
        rec["errors"]["lidar"] = f"{type(exc).__name__}: {exc}"
        print("FAILED")

    rec["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (pdir / "readings.json").write_text(json.dumps(rec, indent=1))
    (pdir / "agent_view.json").write_text(json.dumps(view, indent=1))
    return rec, view


def write_summary(test_dir, info, points):
    lines = [f"# {test_dir.name}", "",
             f"- started {info['started_at']} · hub {'running' if info['hub_running'] else 'not running (devices read directly)'}",
             f"- LiDAR {info['lidar_seconds']} s per point · LiDAR front offset {info['lidar_forward_offset_deg']} deg · "
             f"model image {info['camera_model_px']} px", "- heading: positive = left, zero = robot front at point 1", "",
             "| point | time | note | heading (deg) | front nearest (m) | errors |", "|---|---|---|---|---|---|"]
    for rec, view in points:
        head = view.get("heading", {}).get("yaw_deg")
        front = (view.get("lidar") or {}).get("front_nearest_m")
        errs = "; ".join(f"{k}: {v}" for k, v in rec["errors"].items()) or "none"
        lines.append(f"| {rec['point']} | {rec['started_at'][11:]} | {rec['note'] or ''} | "
                     f"{'' if head is None else f'{head:+.1f}'} | {'' if front is None else front} | {errs} |")
    (test_dir / "test_summary.md").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar-seconds", type=int, default=3, help="LiDAR recording per point, 1-60 s (default 3)")
    args = ap.parse_args()
    sensors.duration(args.lidar_seconds)

    if walker_running():
        print("A walker (ppo_suspended_test.py) is running. Stop it first: this script takes full-resolution stills,\n"
              "which starve the walker's servo reads (stale-servo safety stop). Nothing was recorded.")
        return 1
    cfg = agent_config.load()
    imu_busy = request_imu()
    if imu_busy:
        print(f"Warning: the IMU is still busy ({imu_busy}); headings will fail until it is free.")
    test_dir = next_test_dir()
    info = {"test": test_dir.name, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "hub_running": hub_running(),
            "lidar_seconds": args.lidar_seconds, "lidar_forward_offset_deg": cfg["lidar_forward_offset_deg"],
            "camera_model_px": cfg["camera_model_px"], "sensor_settings": str(sensors.settings_file())}
    (test_dir / "test_info.json").write_text(json.dumps(info, indent=1))
    print(f"Saving to {test_dir}")
    print(f"Hub {'running: camera/LiDAR go through it' if info['hub_running'] else 'not running: devices are read directly'}.")
    print("Point 1 sets the heading zero: have the robot still and facing its start direction.")

    points, n = [], 1
    try:
        while True:
            try:
                text = input(f"\nPoint {n}: place the robot, then press Enter (optional note first; "
                             f"type {END_WORD} to finish): ").strip()
            except EOFError:
                break
            if text == END_WORD:
                break
            if walker_running():
                print("  A walker is running now: not recording (it would cause a stale-servo stop). Stop it, then press Enter.")
                continue
            print(f"  Recording point {n}, keep the robot still ...")
            rec, view = capture_point(n, text, test_dir, cfg, args.lidar_seconds)
            if rec["errors"]:
                for k, v in rec["errors"].items():
                    print(f"  ERROR {k}: {v}")
                print(f"  NOT all readings were saved for point {n}. Fix the cause, then press Enter to record point {n} "
                      "again (it replaces this attempt).")
                points = [p for p in points if p[0]["point"] != n] + [(rec, view)]
                write_summary(test_dir, info, points)
                continue
            points = [p for p in points if p[0]["point"] != n] + [(rec, view)]
            write_summary(test_dir, info, points)
            print("All sensor readings saved, move to the next point")
            n += 1
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).")
    except Exception:
        traceback.print_exc()
    write_summary(test_dir, info, points)
    ok = sum(1 for rec, _ in points if not rec["errors"])
    print(f"\nDone: {ok} point(s) saved in {test_dir}")
    print(f"Summary: {test_dir / 'test_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
