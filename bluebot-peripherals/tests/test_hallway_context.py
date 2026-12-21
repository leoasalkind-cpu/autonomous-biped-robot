#!/usr/bin/env python3
"""Hallway context for the model (hallway_context.py): the layout folder, the robot's LiDAR pose placed on the hallway,
per-door pass-through state, the spoken target, walk planning, and the request body (image order). No hardware,
no network.

    .venv/bin/python tests/test_hallway_context.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import agent_contract as contract  # noqa: E402
import agent_gemini  # noqa: E402
import hallway_context as H  # noqa: E402

R = []
CFG = {"lidar_forward_offset_deg": 270, "walk_seconds": [3.0, 8.0], "walk_speed_m_s": 0.025,
       "allowed_actions": list(contract.ACTIONS), "walker_bundle": "x"}


def check(name, ok, detail=""):
    R.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail != "" else ""), flush=True)


ctx = H.load(CFG)
check("context folder loads: layout image + README", ctx is not None and ctx["_image_jpeg"][:2] == b"\xff\xd8"
      and "Door 3" in (ctx["_readme"] or ""), ctx and ctx.get("_image_name"))
from PIL import Image  # noqa: E402
import io  # noqa: E402
w, h = Image.open(io.BytesIO(ctx["_image_jpeg"])).size
check("layout image downscaled to <= 1400 px", max(w, h) <= H.IMAGE_MAX_PX, (w, h))

for text, want in (("go to room 3", "3"), ("enter door four", "4"), ("go to room for", "4"), ("walk to room tree", "3"),
                   ("go to door number 4 please", "4"), ("walk forward for 3 seconds", None), ("room 7", None)):
    got = H.target_door(text, ctx)
    check(f"spoken target {text!r} -> {want}", got == want, got)

S0 = {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}
b = H.robot_and_doors(S0, ctx, CFG, "go to room 3")
check("start: (0, 0), front points forward along the hallway", b["robot"]["x"] == 0 and b["robot"]["y"] == 0
      and b["robot"]["front_heading_deg"] == 90 and b["robot"]["front_points"].startswith("forward"), b["robot"])
check("start: 0.75 m to each side wall, 2 m to the end wall",
      b["robot"]["clearance_m"]["left_wall"] == 0.75 and b["robot"]["clearance_m"]["right_wall"] == 0.75
      and b["robot"]["clearance_m"]["end_wall"] == 2.0, b["robot"]["clearance_m"])
d3 = b["doors"]["3"]
check("start: door 3 in the hallway, not passed; far-side goal point (-1.05, 1.625)",
      d3["state"] == "in the hallway" and not d3["passed_through"] and d3["far_side_goal_point"] == [-1.05, 1.625], d3)
check("start: door 3 goal point is ahead-left (bearing +33°)", 30 < d3["to_far_side_goal_point"]["bearing_from_robot_front_deg"] < 36,
      d3["to_far_side_goal_point"])
check("target = door 3", b["target"]["door"] == "3" and b["target"]["passed_through"] is False, b["target"])

# after walk 1.6 m and turn left (scanner frame: the task map's +y is forward, a left turn adds +90° yaw)
at = H.robot_and_doors({"x": 0.0, "y": 1.6, "yaw_deg": 90.0}, ctx, CFG, "go to room 3")
check("level with the doors after a left turn: front points left, door 3 goal point dead ahead",
      at["robot"]["front_points"].startswith("left") and abs(at["doors"]["3"]["to_far_side_goal_point"]["bearing_from_robot_front_deg"]) < 3,
      (at["robot"]["front_points"], at["doors"]["3"]["to_far_side_goal_point"]))
mid = H.robot_and_doors({"x": -0.85, "y": 1.6, "yaw_deg": 90.0}, ctx, CFG, "go to room 3")["doors"]["3"]
check("0.10 m past the wall line: in the doorway, not yet through", mid["state"] == "in the doorway" and not mid["passed_through"], mid["state"])
thr = H.robot_and_doors({"x": -1.10, "y": 1.6, "yaw_deg": 90.0}, ctx, CFG, "go to room 3")
check("0.35 m past the wall line inside the span: passed through", thr["doors"]["3"]["passed_through"]
      and thr["target"]["status"] == "passed through into the room", thr["doors"]["3"]["state"])
off = H.robot_and_doors({"x": -1.10, "y": 0.6, "yaw_deg": 90.0}, ctx, CFG, "go to room 3")["doors"]["3"]
check("past the wall line outside the doorway span: never 'passed through'", not off["passed_through"]
      and "outside the doorway span" in off["state"], off["state"])

unk = H.robot_and_doors({"status": "unlocalized", "why": "overlap 0.57 < 0.65"}, ctx, CFG, "go to room 4")
check("unknown LiDAR pose: position and doors unknown, no distances", unk["robot"]["status"] == "unknown"
      and all(d == {"name": d["name"], "status": "unknown"} for d in unk["doors"].values()) and unk["target"]["status"] == "unknown",
      unk["robot"]["why"])

# walk planning: the walker sets the speed; measured m per commanded second from LiDAR
steps = [{"tag": "s1", "decision": {"action": "walk_forward", "seconds": 8.0}, "outcome": {"result": "standing confirmed", "walked_s": 8.1}},
         {"tag": "s2", "odometry": {"segment": {"status": "estimated", "displacement_m": 0.32}}}]
wp = H.walk_planning(CFG, steps)
check("walk planning: commanded 0.025 m/s, measured 0.04 m per commanded s, 3-8 s",
      wp["commanded_speed_m_s"] == 0.025 and wp["measured_mean_m_per_commanded_s"] == 0.04 and wp["seconds_allowed"] == [3.0, 8.0]
      and "8 s ≈ 0.32 m" in wp["how_to_choose_seconds"], wp["how_to_choose_seconds"])
check("walk planning without a measured walk uses the commanded speed", "8 s ≈ 0.20 m" in H.walk_planning(CFG, [])["how_to_choose_seconds"])

# the request: camera, hallway caption + layout, LiDAR caption + map
extra, block = H.for_model(CFG, S0, "go to room 4")
body = agent_gemini.build_body(json.dumps({"hallway": block}), b"\xff\xd8cam", contract.response_schema(CFG),
                               extra_images=extra + [("The next image is the LiDAR task map ...", b"\xff\xd8map")])
kinds = [("text:" + p["text"][:30]) if "text" in p else "image" for p in body["contents"][0]["parts"]]
check("request order: prompt, camera, hallway caption, layout, LiDAR caption, LiDAR map",
      [k.split(":")[0] for k in kinds] == ["text", "image", "text", "image", "text", "image"]
      and "hallway layout" in body["contents"][0]["parts"][2]["text"], kinds)
check("system prompt: room/door rule, pass-through goal, walker sets the speed",
      'Door 3 on the LEFT' in agent_gemini.SYSTEM and "pass completely through the doorway" in agent_gemini.SYSTEM
      and "The walker model sets the walking speed" in agent_gemini.SYSTEM)
missing = H.for_model({**CFG, "hallway_context_dir": "/nonexistent"}, S0, "go to room 3")
check("no context folder: no hallway block, agent as before", missing == ([], None), missing)

print("ALL HALLWAY TESTS PASSED" if all(R) else "SOME HALLWAY TESTS FAILED")
sys.exit(0 if all(R) else 1)
