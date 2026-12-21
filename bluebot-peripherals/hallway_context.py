"""Hallway navigation context for the spoken-task agent's model (2026-12-13, the user's new_agent_context_files/).

The folder (cfg hallway_context_dir, or env BLUEBOT_HALLWAY_CONTEXT; default new_agent_context_files/ next to this file):
    context.json              hallway frame, start pose, hallway size, walls, doors ("rooms"), goal (pass through the door)
    README.md                 free text for the model (what the robot is, the route, house rules)
    <context.json map_image>  the hallway layout map (floor plan with dimensions), sent as a captioned image every step

What the Pi adds every step (for_model), from the LiDAR pose only:
    robot     the LiDAR scanner's position and the robot front's heading in hallway coordinates. The task map (S0 = the
              scanner at the baseline sweep, +x = its 0° mark) is placed on the hallway with context.json "start"; the
              robot's front is lidar_forward_offset_deg (cfg, the calibrated value) from the 0° mark.
    doors     per door: distance to the doorway centre, how far the scanner is past the door's wall line, whether it is
              inside the doorway's span, and passed_through (past the wall line by at least goal.pass_through_m);
              plus the distance and relative bearing to the door's far-side goal point.
    target    the door named in the spoken goal ("room 3" / "door 3" -> door 3), when one is recognised.
An unlocalized stop (LiDAR pose unknown) gives status "unknown" and no distances: never a guess, never dead reckoning.
Diagnostics/model input only: nothing here commands motion; the model still chooses every action.
"""
import io
import json
import math
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "new_agent_context_files"
IMAGE_MAX_PX = 1400            # the layout image is downscaled to this longest side for the request
PASS_THROUGH_DEFAULT_M = 0.30  # used only if context.json has no goal.pass_through_m

MODEL_CAPTION = ("The next image is the hallway layout map (a floor plan with dimensions, drawn by the operator; not a camera "
                 "image and not measured). It is the reference for the space: hallway walls, Door 3 and Door 4 and their sizes, "
                 "in hallway coordinates (metres; origin (0, 0) = middle of the hallway entrance, x to the right, y forward "
                 "along the hallway). The robot started at (0, 0) facing +y, which is the first stop S0 of the LiDAR task map, "
                 "with the same orientation (up = forward along the hallway on both maps). The Pi's measured position of the "
                 "robot on this layout is in `hallway.robot` and the per-door distances in `hallway.doors`.")

_WORDS = {"three": "3", "tree": "3", "free": "3", "four": "4", "for": "4", "fore": "4", "floor": "4",
          "two": "2", "to": "2", "too": "2", "one": "1", "won": "1"}


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def folder(cfg=None):
    d = os.environ.get("BLUEBOT_HALLWAY_CONTEXT") or (cfg or {}).get("hallway_context_dir")
    return Path(d) if d else DEFAULT_DIR


def load(cfg=None):
    """-> context dict (with '_image_jpeg', '_image_name', '_readme', '_dir'), or None when the folder or context.json is
    absent (the agent then runs exactly as before). Raises ValueError on a malformed context.json."""
    d = folder(cfg)
    f = d / "context.json"
    if not f.is_file():
        return None
    ctx = json.loads(f.read_text())
    ctx["_dir"] = str(d)
    rd = d / "README.md"
    ctx["_readme"] = rd.read_text().strip() if rd.is_file() else None
    ctx["_image_jpeg"], ctx["_image_name"] = None, ctx.get("map_image")
    img = d / str(ctx.get("map_image") or "")
    if ctx.get("map_image") and img.is_file():
        ctx["_image_jpeg"] = _layout_jpeg(img)
    return ctx


_IMAGE_CACHE = {}


def _layout_jpeg(img):
    """The downscaled layout JPEG, decoded and resized once per file version: decoding the 2720x2400 original costs
    ~0.55 s of CPU on the Pi, and the request is built while the walker holds its standing pose (its 20 ms ticks overran
    at 20:02:37 on 2026-12-13 when this ran every step)."""
    st = img.stat()
    key = (str(img.resolve()), st.st_mtime_ns, st.st_size)
    if key not in _IMAGE_CACHE:
        def shrink():
            from PIL import Image
            im = Image.open(img).convert("RGB")
            im.thumbnail((IMAGE_MAX_PX, IMAGE_MAX_PX))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
            return buf.getvalue()
        from agent_trace_map import low_priority
        data = low_priority(shrink)
        _IMAGE_CACHE.clear()
        _IMAGE_CACHE[key] = data
    return _IMAGE_CACHE[key]


def target_door(goal_text, ctx):
    """The door named in the spoken goal: 'room 3', 'door 3', 'room three', Vosk 'room tree' / 'door for' -> '3' / '4'.
    Only a number right after room/door/number counts. -> door key or None."""
    keys = set((ctx or {}).get("rooms", {}))
    for m in re.finditer(r"\b(?:room|door|number)\s+(?:number\s+)?([a-z0-9]+)", (goal_text or "").lower()):
        w = m.group(1)
        k = w if w.isdigit() else _WORDS.get(w)
        if k in keys:
            return k
    return None


def _door_geometry(door_key, room):
    d = room.get("door") or {}
    m = re.search(r"x\s*=\s*(-?[0-9.]+)", str(d.get("wall", "")))
    wall_x = float(m.group(1)) if m else float(room["x"])
    side = -1.0 if wall_x < 0 else 1.0                       # -1: left wall (x < 0), +1: right wall
    y_lo, y_hi = (d.get("y") or [room["y"] - d.get("width_m", 0.75) / 2, room["y"] + d.get("width_m", 0.75) / 2])[:2]
    return wall_x, side, float(y_lo), float(y_hi), (float(room["x"]), float(room["y"]))


def _heading_words(deg):
    for centre, words in ((90, "forward along the hallway (+y, toward the far end)"), (180, "left (-x, toward Door 3's wall)"),
                          (-90, "back toward the entrance (-y)"), (0, "right (+x, toward Door 4's wall)")):
        if abs(_wrap(deg - centre)) <= 45:
            return words
    return "?"


def place(pose, ctx, cfg=None):
    """Task-map pose (scanner at S0 frame) -> hallway pose dict, or None when the pose is unknown."""
    if not pose or pose.get("x") is None:
        return None
    st = ctx.get("start") or {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
    th = math.radians(float(st.get("yaw_deg", 0.0)))
    c, s = math.cos(th), math.sin(th)
    x = float(st.get("x", 0.0)) + c * pose["x"] - s * pose["y"]
    y = float(st.get("y", 0.0)) + s * pose["x"] + c * pose["y"]
    off = (cfg or {}).get("lidar_forward_offset_deg")
    front_ccw = _wrap(-float(off)) if off is not None else float(ctx.get("lidar_front_ccw_deg", 90.0))
    heading = _wrap(float(st.get("yaw_deg", 0.0)) + float(pose.get("yaw_deg", 0.0)) + front_ccw)
    return {"x": round(x, 3), "y": round(y, 3), "front_heading_deg": round(heading, 1), "front_points": _heading_words(heading)}


def robot_and_doors(pose, ctx, cfg=None, goal_text=None):
    """The 'hallway' block's measured part. pose: lidar_odometry this_stop_map_pose (or an unlocalized dict)."""
    rooms = ctx.get("rooms") or {}
    goal = ctx.get("goal") or {}
    need = float(goal.get("pass_through_m", PASS_THROUGH_DEFAULT_M))
    tgt = target_door(goal_text, ctx)
    hp = place(pose, ctx, cfg)
    if hp is None:
        why = (pose or {}).get("why") or "no LiDAR pose for this stop"
        return {"robot": {"status": "unknown", "why": f"LiDAR pose unknown ({why}): position on the hallway not measured; "
                                                       "not estimated from speed or time"},
                "doors": {k: {"name": r.get("name", f"door {k}"), "status": "unknown"} for k, r in rooms.items()},
                "target": ({"door": tgt, "status": "unknown"} if tgt else {"door": None, "why": "no door number recognised in the goal"})}
    hw = (ctx.get("hallway") or {}).get("area") or {}
    robot = {"status": "estimated", "source": "LiDAR scan-matching pose of this stop placed on the hallway layout (start pose "
             "from context.json)", "point": "the LiDAR scanner's rotation centre (not the robot's front edge or feet)", **hp}
    if hw:
        robot["clearance_m"] = {"left_wall": round(hp["x"] - hw["x"][0], 3), "right_wall": round(hw["x"][1] - hp["x"], 3),
                                "end_wall": round(hw["y"][1] - hp["y"], 3), "entrance": round(hp["y"] - hw["y"][0], 3),
                                "note": "from the layout's straight hallway walls (inside the hallway only; a negative "
                                        "value = beyond that wall line, e.g. through a door)"}
    doors = {}
    for k, r in rooms.items():
        wall_x, side, y_lo, y_hi, centre = _door_geometry(k, r)
        past = side * (hp["x"] - wall_x)                    # > 0: past the wall line, into the room
        in_span = y_lo <= hp["y"] <= y_hi
        gx, gy = wall_x + side * need, centre[1]            # far-side goal point: through the doorway by pass_through_m
        dx, dy = gx - hp["x"], gy - hp["y"]
        rel = _wrap(math.degrees(math.atan2(dy, dx)) - hp["front_heading_deg"])
        through = past >= need and in_span
        doors[k] = {
            "name": r.get("name", f"door {k}"), "wall": (r.get("door") or {}).get("wall"),
            "doorway_y_m": [y_lo, y_hi], "doorway_centre": list(centre),
            "distance_to_doorway_centre_m": round(math.hypot(centre[0] - hp["x"], centre[1] - hp["y"]), 3),
            "past_wall_line_m": round(past, 3), "within_doorway_span": in_span,
            "passed_through": through,
            "state": ("passed through into the room" if through else "in the doorway" if past > 0 and in_span
                      else "beyond the wall line outside the doorway span (check the map)" if past > 0 else "in the hallway"),
            "far_side_goal_point": [round(gx, 3), round(gy, 3)],
            "to_far_side_goal_point": {"distance_m": round(math.hypot(dx, dy), 3),
                                       "bearing_from_robot_front_deg": round(rel, 1), "positive": "left"},
        }
    target = {"door": tgt, **({"status": doors[tgt]["state"], "passed_through": doors[tgt]["passed_through"],
                               "to_far_side_goal_point": doors[tgt]["to_far_side_goal_point"]} if tgt in doors else
                              {"why": "no door number recognised in the goal"})}
    return {"robot": robot, "doors": doors, "target": target}


def for_model(cfg, pose, goal_text, ctx=None):
    """-> (extra_images [(caption, jpeg)], hallway block for the prompt) or ([], None) when no hallway context is set up.
    A failure never blocks the step: it returns ([], {'status': 'unavailable', 'why': ...})."""
    try:
        ctx = ctx if ctx is not None else load(cfg)
        if ctx is None:
            return [], None
        goal = ctx.get("goal") or {}
        block = {
            "status": "layout from new_agent_context_files; robot position measured by LiDAR",
            "layout": {k: ctx[k] for k in ("frame", "start", "bounds", "hallway", "walls", "rooms") if k in ctx},
            "goal_rule": goal.get("rule") or ("Enter the named room through its door: pass completely through the doorway "
                                              "to the other side of the wall."),
            "pass_through_m": float(goal.get("pass_through_m", PASS_THROUGH_DEFAULT_M)),
            "operator_notes": ctx.get("_readme"),
            "layout_image": "attached (captioned 'hallway layout map')" if ctx.get("_image_jpeg") else
                            f"not attached: {ctx.get('_image_name')!r} not found in {ctx['_dir']}",
            **robot_and_doors(pose, ctx, cfg, goal_text),
        }
        extra = [(MODEL_CAPTION, ctx["_image_jpeg"])] if ctx.get("_image_jpeg") else []
        return extra, block
    except Exception as exc:  # noqa: BLE001 - optional context; the step goes on without it
        return [], {"status": "unavailable", "why": f"hallway context not loaded: {type(exc).__name__}: {exc}"}


def walk_planning(cfg, steps):
    """The model chooses only the walk time; the walker model sets the speed. -> block for the prompt with the commanded
    speed and the speeds measured by LiDAR on this task's earlier walks (distance per commanded second)."""
    lo, hi = cfg["walk_seconds"]
    measured = []
    for i, s in enumerate(steps[:-1]):
        d = s.get("decision") or {}
        if d.get("action") != "walk_forward" or (s.get("outcome") or {}).get("result") != "standing confirmed":
            continue
        seg = ((steps[i + 1].get("odometry") or {}).get("segment") or {})
        if seg.get("status") == "estimated" and seg.get("displacement_m") is not None and d.get("seconds"):
            measured.append({"step_id": s.get("tag"), "seconds_commanded": d["seconds"],
                             "walked_s": (s.get("outcome") or {}).get("walked_s"), "distance_m": seg["displacement_m"],
                             "m_per_commanded_s": round(seg["displacement_m"] / d["seconds"], 4)})
    v_cmd = cfg.get("walk_speed_m_s")
    mean = round(sum(m["m_per_commanded_s"] for m in measured) / len(measured), 4) if measured else None
    use = mean if mean is not None else v_cmd
    return {
        "speed_set_by": "the walker model (fixed; you cannot change it). You choose only `seconds` for walk_forward.",
        "commanded_speed_m_s": v_cmd,
        "measured_on_this_task": measured[-4:],
        "measured_mean_m_per_commanded_s": mean,
        "seconds_allowed": [lo, hi],
        "how_to_choose_seconds": (f"seconds = wanted distance / speed, within {lo:g}-{hi:g} s. Use the measured speed when "
                                  f"there is one, else the commanded speed" + (f" (now {use:g} m/s: {hi:g} s ≈ "
                                  f"{use * hi:.2f} m, {lo:g} s ≈ {use * lo:.2f} m)" if use else "") +
                                  ". Example: at 0.04 m/s, 5 s ≈ 0.20 m. This is a plan only: the distance actually walked "
                                  "is measured afterwards by LiDAR (lidar_odometry, hallway.robot)."),
    }
