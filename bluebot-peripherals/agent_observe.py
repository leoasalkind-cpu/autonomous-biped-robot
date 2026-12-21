"""One fresh observation for the spoken-task agent, taken while the robot stands.

Uses the hub's own device owners (no second camera / LiDAR reader), so the live dashboard keeps its
feeds: the camera still is the verified Take_Image path (preview pauses ~1.1 s), LiDAR sectors come
from the newest live sweep. Heading and joints come from the walker's status while it owns the IMU
and the servo bus. Every field carries its age; missing or stale fields are listed explicitly.
"""
import io
import json
import time
from pathlib import Path

import heading
import mapstate
from paths import CAPTURES

SECTOR_NAMES = ("front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left")


def wrap360(deg):
    return deg % 360.0


def lidar_sectors(sweep, now, offset_deg):
    """8 sectors of 45 degrees: nearest return (m) and point count. LD19 angles run clockwise seen from above."""
    if not sweep:
        return {"status": "missing", "why": "no LiDAR sweep received"}
    known = offset_deg is not None
    buckets = [[] for _ in range(8)]
    for angle, mm in zip(sweep["a"], sweep["d"]):
        if not mm:
            continue                                     # 0 = no return
        rel = wrap360(angle - (offset_deg or 0.0))
        buckets[int(((rel + 22.5) % 360) // 45)].append(mm / 1000.0)
    sectors = []
    for i, b in enumerate(buckets):
        centre = i * 45
        sectors.append({"centre_deg": centre, "label": SECTOR_NAMES[i] if known else f"sensor {centre}°",
                        "nearest_m": round(min(b), 3) if b else None, "returns": len(b)})
    out = {"status": "ok", "units": "metres (nearest return per 45° sector); null = no return in range",
           "frame": ("robot frame: 0° = robot front, angles clockwise (lidar_forward_offset_deg "
                     f"{offset_deg:g})") if known else
                    "LiDAR sensor frame: 0° = sensor zero mark, clockwise. Robot-forward direction NOT calibrated.",
           "front_calibrated": known, "sweep_seq": sweep.get("seq"), "captured_at": sweep.get("ts"),
           "age_s": round(now - sweep["ts"], 2) if sweep.get("ts") else None, "points": sweep.get("points"),
           "sectors": sectors}
    if known:
        out["front_nearest_m"] = sectors[0]["nearest_m"]
    return out


def model_jpeg(path, edge):
    from PIL import Image
    with Image.open(path) as photo:
        photo.draft("RGB", (edge, edge))
        photo = photo.convert("RGB")
        photo.thumbnail((edge, edge))
        out = io.BytesIO()
        photo.save(out, format="JPEG", quality=85)
        return out.getvalue(), photo.size


def fresh_preview(hub, after, timeout_s):
    """The newest live-preview frame captured after `after` (wall time), waiting up to timeout_s; None if none came."""
    cam = getattr(hub, "camera", None)
    end = time.time() + timeout_s
    while cam is not None:
        latest = getattr(cam, "latest", None)
        if latest and latest[2] >= after:
            return latest
        if time.time() >= end:
            return None
        time.sleep(0.03)
    return None


def camera(hub, cfg, tag):
    t0 = time.time()
    if cfg.get("observation_camera", "preview") == "preview":
        # 2026-12-11: the per-step image is the live preview frame (1024x768, already streaming), NOT a full-resolution still.
        # A 4656x3496 still took 1.87 s of heavy work on the Pi and stalled the walker's 50 Hz loop (all servo reads aged past
        # 120 ms: SAFETY STOP "stale servo 5 130 ms" at 15:43:16, inside the still). The model only receives 1024 px anyway.
        latest = fresh_preview(hub, t0, 2.0)
        if latest is None:
            return {"status": "missing", "why": "no live preview frame within 2 s (camera stalled or stopped)"}, None
        path = CAPTURES / "agent" / f"{tag}-preview.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(latest[3])
        data, size = model_jpeg(path, int(cfg["camera_model_px"]))
        copy = CAPTURES / "agent" / f"{tag}-model.jpg"
        copy.write_bytes(data)
        return {"status": "ok", "source": "IMX519 live preview frame 1024×768 (taken after the stop; no full-resolution still, "
                                         "which stalls the walker)", "captured_at": round(latest[2], 3),
                "age_s": round(time.time() - latest[2], 2), "capture_s": round(time.time() - t0, 2), "path": str(path),
                "model_copy": str(copy), "model_copy_px": list(size)}, data
    try:
        shot = hub.take_image()
        source = f"IMX519 still {shot['width']}×{shot['height']} (Take_Image path; live preview paused {shot.get('preview_pause_s', 0):.2f} s)"
        path, captured = shot["image_path"], time.time()
        error = None
    except Exception as exc:                                     # fall back to the newest live preview frame, labelled
        latest = getattr(hub.camera, "latest", None)
        error = f"still failed: {exc}"
        if not latest:
            return {"status": "missing", "why": error}, None
        path = CAPTURES / f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-preview.jpg"
        path.write_bytes(latest[3])
        captured, source = latest[2], "live preview frame 1024×768 (still failed)"
    data, size = model_jpeg(path, int(cfg["camera_model_px"]))
    copy = CAPTURES / "agent" / f"{tag}-model.jpg"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(data)
    return {"status": "ok", "source": source, "captured_at": round(captured, 3), "age_s": round(time.time() - captured, 2),
            "capture_s": round(time.time() - t0, 2), "path": str(path), "model_copy": str(copy), "model_copy_px": list(size),
            **({"note": error} if error else {})}, data


def walker_fields(status):
    w = {"available": status.get("available"), "why": status.get("why"), "phase": status.get("phase"),
         "standing": status.get("standing"), "session_t": status.get("session_t"),
         "session_remaining_s": status.get("session_remaining_s"), "status_age_s": status.get("status_age_s"),
         "segment": status.get("segment"), "faults": status.get("faults"), "walker": status.get("walker"),
         "mode": "MOCK walker (replay)" if status.get("mock") else ("V19 walker, simulated hardware (--fake)" if status.get("fake")
                                                                      else "V19 walker" if status.get("bridge") else "none")}
    imu = status.get("imu") if status.get("available") else None
    if imu and imu.get("yaw_deg") is not None:
        head = {"valid": (imu.get("sample_age_ms") or 1e9) <= 100, "yaw_deg": imu["yaw_deg"], "positive": "left",
                "source": "walker IMU (measured)", "reference": imu.get("reference"), "sample_age_ms": imu.get("sample_age_ms"),
                "tilt_deg": imu.get("tilt_deg"), "heading_error_vs_walker_reference_deg": status.get("heading_error_deg")}
    else:
        head = {"valid": False, "why": "walker IMU heading unavailable (" + (status.get("why") or "no IMU field") + ")"}
    joints = status.get("joints") if status.get("available") else None
    joints = dict(joints, names=status.get("joint_names"), source="walker servo reads") if joints else \
        {"status": "missing", "why": "no joint data: the walker owns the servo bus and reports none right now"}
    return w, head, joints


def save_sweep(sweep, path):
    """The exact LiDAR sweep the sectors came from. The LD19 stream gives one wall-clock time per completed sweep
    (about 0.1 s of rotation), not per point."""
    if not sweep or "a" not in sweep:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as out:
        out.write("sweep_seq,sweep_completed_unix_s,sweep_started_unix_s,angle_deg_sensor_frame,distance_mm,intensity\n")
        t0 = f"{sweep['t0']:.3f}" if sweep.get("t0") else ""
        for a, d, i in zip(sweep["a"], sweep["d"], sweep.get("i") or [None] * len(sweep["a"])):
            out.write(f"{sweep.get('seq')},{sweep.get('ts'):.3f},{t0},{a},{d},{'' if i is None else i}\n")
    return str(path)


def traveled(odo):
    """Distance traveled, from LiDAR scan matching between stops only (agent_odometry); never from commanded time."""
    method = ("LiDAR scan matching of this stop's full stationary sweep against the previous stop's "
              "(lidar_odometry.estimate); never commanded speed × time. It is the LiDAR scanner's motion, which "
              "differs from the robot centre's if the mount is offset (e.g. during a turn in place).")
    if not odo:
        return {"method": method, "previous_segment": {"status": "none", "why": "first observation of the task (baseline S0)"},
                "path_total_m": 0.0, "path_total_status": "estimated", "net_from_baseline_m": 0.0,
                "net_from_baseline_status": "estimated"}
    seg = odo["segment"]
    return {"method": method,
            "previous_segment": {k: seg.get(k) for k in ("label", "status", "reason", "displacement_m", "dx_m", "dy_m",
                                                          "yaw_deg_ccw", "overlap_fraction", "from_sweep", "to_sweep")
                                 if seg.get(k) is not None},
            **odo["totals"], "this_stop_map_pose": odo["pose"] or {"status": "unlocalized", "why": odo.get("pose_why")}}


def distances(lidar, offset_deg, walker, previous_moves, odo=None):
    """What distance is measured, from where, and what is not (sent to the model and shown on the dashboard).
    Distance traveled (between stops) and distance remaining to the target are separate fields."""
    ok = lidar.get("status") == "ok"
    target_why = []
    if offset_deg is None:
        target_why.append("LiDAR forward offset uncalibrated (lidar_forward_offset_deg is null), so no sector is known to "
                          "face the robot's front")
    target_why.append("no LiDAR reading has been associated with the object in the camera image (no camera-LiDAR "
                      "association exists on the Pi)")
    return {
        "measured": ({"what": "nearest LiDAR return in each 45° sector (metres); readings of 0 (no echo) are ignored",
                      "measured_from": "the LiDAR's rotation centre, not the robot's front edge or feet",
                      "frame": lidar["frame"], "sweep_seq": lidar.get("sweep_seq"),
                      "sweep_completed_unix_s": lidar.get("captured_at"), "age_s": lidar.get("age_s")}
                     if ok else {"what": "nothing: " + str(lidar.get("why"))}),
        "camera": "no depth measurement (single camera); image size is not converted to distance",
        "distance_traveled": traveled(odo),
        "distance_remaining_to_target": {"value_m": None, "status": "unverified",
                                         "applies_to": "the marked door (or any goal target) seen in the camera",
                                         "why": "; ".join(target_why)},
        "manual_repositions_so_far": previous_moves,
    }


def observe(hub, walker_status, cfg, task, step, previous, stop=None):
    """stop (agent_task._lidar_stop): this stop's own full sweep (acquired after the stop), its CSV, why it is missing,
    and `odometry`, a callable that waits for the scan match running meanwhile (it overlaps the camera still)."""
    now = time.time()
    tag = f"{task['task_id']}-s{step}"
    cam, jpeg = camera(hub, cfg, tag)
    stop = stop or {}
    sweep = stop.get("sweep")
    odo = stop["odometry"]() if stop.get("odometry") else None
    lidar = lidar_sectors(sweep, time.time(), cfg["lidar_forward_offset_deg"])
    if sweep is None and stop.get("why"):
        lidar["why"] = stop["why"]
    if sweep is not None:
        lidar["acquired"] = "complete sweep started after the stop (robot standing / held still)"
        lidar["sweep_started_at"] = sweep.get("t0")
    sweep_csv = stop.get("csv")
    walker, head, joints = walker_fields(walker_status)
    hub_imu = heading.peek() if hub.imu_enabled else {"state": "off", "why": "hub IMU reader off: the walker owns the IMU"}
    pose = mapstate.pose(hub.placement, {"state": "off"})
    obs = {
        "observation_id": f"{tag}-obs", "task_id": task["task_id"], "step": step, "taken_at": round(now, 3),
        "task_elapsed_s": round(now - task["created_at"], 1),
        "goal": task["goal"],
        "camera": {k: v for k, v in cam.items() if k not in ("path", "model_copy")},
        "lidar": lidar,
        "heading": head, "hub_imu": {"state": hub_imu.get("state"), **({"why": hub_imu["why"]} if "why" in hub_imu else {})},
        "joints": joints,
        "walker": walker,
        "map": {"position": "manually placed, not tracked", "placed_bearing_deg": pose["placed_bearing_deg"],
                "note": "placed bearing is operator input, not a measured heading"},
        "previous_action": previous,
        "distances": distances(lidar, cfg["lidar_forward_offset_deg"], walker, len(task.get("manual_repositions") or []), odo),
        "unknown": {k: v for k, v in {
            "heading": None if head["valid"] else "unknown: " + head.get("why", "no valid reading"),
            "walker_state": None if walker["available"] else "unknown: " + str(walker["why"]),
            "distance_traveled": None if not odo or odo["segment"]["status"] == "estimated" else
                                 "unknown for the previous segment: " + str(odo["segment"].get("reason")),
            "distance_remaining_to_target": "unverified (see distances.distance_remaining_to_target)"}.items() if v},
    }
    stale = []
    if cam["status"] != "ok":
        stale.append("camera: " + cam.get("why", "missing"))
    if lidar["status"] != "ok":
        stale.append("lidar: " + lidar.get("why", "missing"))
    elif (lidar.get("age_s") or 99) > 2 and not lidar.get("acquired"):
        stale.append(f"lidar: sweep {lidar['age_s']} s old")
    elif not lidar["front_calibrated"]:
        stale.append("lidar: robot-forward direction not calibrated (sensor frame)")
    if not head["valid"]:
        stale.append("heading: " + head.get("why", "stale"))
    if joints.get("status") == "missing":
        stale.append("joints: " + joints["why"])
    if not walker["available"]:
        stale.append("walker: " + str(walker["why"]))
    obs["stale_or_missing"] = stale
    files = {"image": cam.get("path"), "model_image": cam.get("model_copy"), "lidar_csv": sweep_csv}
    path = CAPTURES / "agent" / f"{tag}-observation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obs, indent=1))
    files["json"] = str(path)
    return obs, jpeg, files
