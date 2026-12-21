"""Robot pose on the map: manually placed position plus IMU-relative rotation.

Map frame: metres, x to the right, y up, origin at (0, 0). Bearings are degrees
counter-clockwise from +x, matching the IMU's "positive = left".

Translation is NOT estimated. x/y stay where the operator placed the robot until a
validated translation source (leg odometry, LiDAR scan matching, ...) is chosen.

Floor plan (optional), captures/map/map.json:
    {"image": "floorplan.png",          # file in captures/map/
     "meters_per_pixel": 0.01,          # scale of the image
     "origin_px": [120, 840],           # image pixel (column, row) of map (0, 0)
     "rotation_deg": 0}                 # CCW rotation of the image's +column axis from map +x
"""
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
from paths import CAPTURES  # noqa: E402
MAP_DIR = CAPTURES / "map"
STATE = MAP_DIR / "placement.json"
PLAN = MAP_DIR / "map.json"


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def load_placement():
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {"x": 0.0, "y": 0.0, "bearing_deg": 90.0, "placed_at": None, "imu_reference": None,
                "imu_heading_at_placement": None, "default": True}


def save_placement(x, y, bearing_deg, imu):
    for name, value in (("x", x), ("y", y), ("bearing_deg", bearing_deg)):
        if not isinstance(value, (int, float)) or value != value or abs(value) > 1000:
            raise ValueError(f"{name} must be a number within ±1000.")
    placement = {"x": round(float(x), 3), "y": round(float(y), 3), "bearing_deg": round(wrap(float(bearing_deg)), 2),
                 "placed_at": time.time(), "default": False,
                 # If the IMU is running, remember its reading so later turns are relative to this moment.
                 "imu_reference": imu.get("zeroed_at") if imu.get("state") == "ok" else None,
                 "imu_heading_at_placement": imu.get("heading_deg") if imu.get("state") == "ok" else None}
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    temp = STATE.with_name(".placement.json")
    temp.write_text(json.dumps(placement, indent=2))
    temp.replace(STATE)
    return placement


def load_plan():
    try:
        plan = json.loads(PLAN.read_text())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        return {"error": f"captures/map/map.json is not valid JSON: {exc}"}
    image = MAP_DIR / str(plan.get("image", ""))
    if image.parent != MAP_DIR or not image.is_file():
        return {"error": f"Floor-plan image {plan.get('image')!r} not found in captures/map/."}
    try:
        return {"url": "/files/map/" + image.name, "meters_per_pixel": float(plan["meters_per_pixel"]),
                "origin_px": [float(v) for v in plan["origin_px"]], "rotation_deg": float(plan.get("rotation_deg", 0))}
    except (KeyError, TypeError, ValueError) as exc:
        return {"error": f"map.json needs meters_per_pixel and origin_px: {exc}"}


def pose(placement, imu):
    """Current map pose. Position is always the placed one; heading follows the IMU when valid."""
    out = {"x": placement["x"], "y": placement["y"], "placed_bearing_deg": placement["bearing_deg"],
           "placed_at": placement["placed_at"], "default_placement": placement.get("default", False),
           "position_source": "manually placed (not tracked)"}
    state = imu.get("state")
    if state not in ("ok", "stale") or imu.get("heading_deg") is None:
        out.update(bearing_deg=placement["bearing_deg"], heading_source="placed bearing only",
                   heading_valid=False, heading_note={"not_initialized": "Heading not initialized",
                                                      "error": "IMU error", "calibrating": "IMU calibrating"}
                   .get(state, "IMU heading unavailable"))
        return out
    if placement.get("imu_reference") is not None and placement["imu_reference"] == imu.get("zeroed_at"):
        turned = imu["heading_deg"] - placement["imu_heading_at_placement"]
        note = "placed bearing + IMU turn since placement"
    else:
        turned = imu["heading_deg"]
        note = "placed bearing + IMU turn since zeroing (assumes the robot faced the placed bearing when zeroed)"
    out.update(bearing_deg=round(wrap(placement["bearing_deg"] + turned), 2), turned_deg=round(wrap(turned), 2),
               heading_source=note, heading_valid=state == "ok",
               heading_note=None if state == "ok" else "IMU heading stale")
    return out
