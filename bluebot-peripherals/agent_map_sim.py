"""Hand-moved test of the agent's LiDAR odometry map: the map Gemini receives at each step, with the traced path.

Run on the Pi (NO walker running; you move the robot by hand between points):

    cd ~/bluebot-peripherals && .venv/bin/python -u agent_map_sim.py
    .venv/bin/python -u agent_map_sim.py --actions walk_forward,turn_left,walk_forward     # the default plan

The script plays the agent's loop with a scripted model in place of Gemini (agent_gemini.MockGemini, no network):
  0. Enter: baseline LiDAR scan S0 (task map origin) -> map_test_0.png
  then for every action of the plan:
  1. the scripted "Gemini" replies with the action (walk_forward / turn_left / turn_right, the agent's own names),
     through the same request the agent sends (prompt + task map image) and the same contract validation;
  2. you move the robot by hand the way that action would (e.g. walk_forward: ~1 m straight ahead; turn_left: a
     quarter circle to the left), let it stand still and press Enter;
  3. the new stop is scan-matched, added to the task map and the map with the traced path is saved as map_test_<k>.png.

With the hub running (normal case) the LiDAR stops run IN THE HUB (map_session.MapSession): its live tracker follows
the robot while you carry it, exactly like a task's stops, so the turn is drawn from the actual motion and the stop is
matched against a nearby keyframe. The dashboard's Map & heading -> "Traced path" view shows every new map.
Without the hub (or with --replay) the stops are matched here, scan to scan, with no intermediate tracking; ~1 m
moves then often fail the matcher's 0.65 overlap check.
After the plan you can type more actions, or end_map_sim to finish. Everything goes to
agent_data_simulations/agent_map_test_<N>/ (maps, sweeps, the exact Gemini requests with image digests, summary.md).

--replay <dir> re-runs the matching and drawing on the sweeps saved by an earlier run (no hardware, no input).
"""
import argparse
import json
import os
import re
import shutil
import threading
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("BLUEBOT_EVENT_SOURCE", f"agent_map_sim.py (terminal, pid {os.getpid()})")

import agent_config  # noqa: E402
import agent_contract as contract  # noqa: E402
import agent_gemini  # noqa: E402
import agent_observe  # noqa: E402
import agent_odometry  # noqa: E402
import agent_trace_map  # noqa: E402
import hallway_context  # noqa: E402
import lidar_odometry  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT_ROOT = ROOT / "agent_data_simulations"
END_WORD = "end_map_sim"
MOVES = ("walk_forward", "turn_left", "turn_right")
HINT = {"walk_forward": "carry it straight ahead (e.g. 1 m), facing the same way",
        "turn_left": "carry it along a quarter circle to the LEFT (it ends facing 90° left)",
        "turn_right": "carry it along a quarter circle to the RIGHT (it ends facing 90° right)"}
GOAL = "Walk forward, turn, walk forward again (hand-moved LiDAR map test)"


def next_test_dir(root=OUT_ROOT):
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(m.group(1)) for p in root.iterdir()
               if p.is_dir() and (m := re.fullmatch(r"agent_map_test_(\d+)", p.name))]
    path = root / f"agent_map_test_{max(numbers, default=0) + 1}"
    path.mkdir()
    return path


# ------------------------------------------------------------------ odometry backends: start() / stop(action) -> stop dict
class HubOdometry:
    """The hub's map session (map_session.MapSession): live tracking between stops, as in a task."""
    name = "hub (live LiDAR tracking between stops, as in a task)"

    def __init__(self, port, max_t):
        self.url, self.max_t = f"http://127.0.0.1:{port}/api/robot/map_test", max_t

    def _post(self, data, timeout=60):
        req = urllib.request.Request(self.url, data=json.dumps(data).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "X-Bluebot-Client": "agent_map_sim"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            try:
                msg = json.loads(exc.read()).get("error")
            except Exception:  # noqa: BLE001
                msg = None
            raise RuntimeError(msg or f"hub error {exc.code}") from None

    def _out(self, r):
        return {"text": r["text"], "lidar_odometry": {**r["lidar_odometry"], "map_image": r["map_image"]},
                "jpeg": Path(r["jpg"]).read_bytes(), "png": r["png"],
                "csv": str(Path(r["png"]).parent / f"S{r['k']}.csv"), "tracked": r.get("tracked")}

    def start(self):
        return self._out(self._post({"op": "start", "max_translation_m": self.max_t}))

    def stop(self, action):
        return self._out(self._post({"op": "stop", "action": action}))

    def end(self):
        try:
            self._post({"op": "end"}, timeout=10)
        except Exception:  # noqa: BLE001
            pass


class LocalOdometry:
    """Matched in this process, scan to scan (no intermediate tracking): no hub, or --replay of saved sweeps."""

    def __init__(self, test_dir, cfg, max_t, lidar_seconds, replay=None):
        self.dir, self.cfg, self.max_t, self.seconds, self.replay = test_dir, cfg, max_t, lidar_seconds, replay
        self.name = f"local, scan to scan, NO intermediate tracking{' (replay of ' + str(replay) + ')' if replay else ''}"
        self.files = sorted(Path(replay).glob("point_*/lidar_last_sweep.csv")) if replay else None
        if replay and not self.files:
            raise SystemExit(f"--replay: no point_*/lidar_last_sweep.csv in {replay}")
        self.tid = time.strftime("m%H%M%S")
        self.map = agent_odometry.TaskMap(self.tid, test_dir / "task_map.json")
        self.odometry = {"baseline": None, "segments": [], "map_version": 0}
        self.k, self.prev = -1, None

    def _scan(self, k):
        if self.replay:
            if k >= len(self.files):
                return None
            sweep = lidar_odometry.read_sweep(self.files[k])
            sweep["t0"] = sweep["ts"] - 0.1
            return sweep
        import agent_data_sim
        import sensors
        lid = sensors.Record_Lidar(self.seconds)
        return agent_data_sim.last_full_sweep(lid["csv_path"], time.time())

    def _finish(self, odo, text):
        self.odometry["map_version"] = self.map.version
        extra, mi = agent_trace_map.for_model(self.map, self.cfg, self.dir / f".map_{self.k}.png")
        return {"text": text, "lidar_odometry": {**agent_odometry.model_block(self.odometry, odo, self.cfg), "map_image": mi},
                "jpeg": extra[0][1] if extra else None, "png": mi.get("file"), "csv": None, "tracked": False}

    def start(self):
        self.k = 0
        sweep = self._scan(0)
        if sweep is None:
            raise RuntimeError("no sweep for S0")
        self.sweep = sweep
        sid = f"{self.tid}-S0"
        stop = {"k": 0, "id": sid, "step_id": f"{self.tid}-s1", "kind": "baseline", "label": "baseline S0",
                "stationary": "operator pressed Enter", "pose": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0},
                "localized_via": "baseline: defines the task map", "linked_to_previous": False, "reason": None,
                "sweep": agent_odometry.sweep_ref(sid, sweep), "csv_url": None,
                "points_own": agent_odometry.own_points(sweep), "_sweep": sweep}
        self.map.add(stop)
        self.prev = stop
        self.odometry["baseline"] = {"captured": True, "sweep": stop["sweep"], "stationary": stop["stationary"]}
        return self._finish(None, "baseline S0 = task map origin (0, 0), heading 0°")

    def stop(self, action):
        k = self.k + 1
        sweep = self._scan(k)
        if sweep is None:
            return None
        self.sweep, prev, m = sweep, self.prev, self.map
        move = {"kind": "walker", "label": "walk" if action == "walk_forward" else "turn", "action": f"{action}()",
                "note": "moved by hand in agent_map_sim.py"}
        reloc_stop = m.last_localized() if prev["pose"] is None else None
        t0 = time.monotonic()
        done, box = agent_odometry.start_match(prev.get("_sweep"), sweep, reloc_stop["_sweep"] if reloc_stop else None,
                                               max_translation_m=self.max_t)
        done.wait()
        result = box.get("result") or lidar_odometry.unknown("no result")
        seg, stop, pose, why = agent_odometry.build_stop(prev, k, f"{self.tid}-S{k}", f"{self.tid}-s{k + 1}", move, sweep,
                                                          None, result, reloc_stop, box.get("reloc"))
        m.add(stop)
        self.k, self.prev = k, stop
        self.odometry["segments"].append(seg)
        odo = {"text": agent_odometry.segment_text(seg), "segment": seg, "pose": pose, "pose_why": None if pose else why,
               "totals": agent_odometry.totals(self.odometry["segments"], pose)}
        text = odo["text"] + f" · match {time.monotonic() - t0:.1f} s" + (f" · S{k} UNLOCALIZED: {why}" if pose is None else "")
        return self._finish(odo, text)

    def end(self):
        pass


# ------------------------------------------------------------------ the scripted model
def scripted_reply(action, cfg):
    return {"reply": {"action": action, "seconds": float(cfg["walk_seconds"][0]) if action == "walk_forward" else 0,
                      "reason": f"scripted test step: {action}", "evidence": "", "progress": "unknown",
                      "goal_part": action.replace("_", " ")}}


def model_request(test_dir, client, cfg, tag, k, parts, stopped):
    """The request the agent sends Gemini at this stop (prompt + task map image) and the scripted reply, validated.
    -> decision, or None when the script has no reply left."""
    available, unavailable = contract.available_actions(cfg, {}, camera_ok=False, propose=True)
    payload = {"step_id": tag, "task_goal_verbatim": GOAL, "goal_parts_completed": parts,
               "available_actions": available, "unavailable_actions": unavailable,
               "observation": {"note": "map test: no camera image and no walker; the robot is moved by hand"},
               "lidar_odometry": stopped["lidar_odometry"],
               "mode": {"observation_only": True, "note": "hand-moved LiDAR map test"}}
    hx, hall = hallway_context.for_model(cfg, stopped["lidar_odometry"].get("this_stop_map_pose"), GOAL)
    if hall is not None:                       # the same hallway block and layout image as the agent (agent_task._decide)
        payload["hallway"] = hall
    payload["walk_planning"] = hallway_context.walk_planning(cfg, [])
    extra = hx + ([(agent_trace_map.MODEL_CAPTION, stopped["jpeg"])] if stopped.get("jpeg") else [])
    prompt = json.dumps(payload, indent=1, default=str)
    schema = contract.response_schema(cfg)
    body = agent_gemini.readable(agent_gemini.build_body(prompt, None, schema, extra_images=extra), b"", extra_images=extra)
    (test_dir / f"gemini_request_{k}.json").write_text(json.dumps({"step_id": tag, "model": client.label, "body": body}, indent=1))
    if client.calls >= len(client.replies):
        return None
    reply, meta = client.decide(prompt, None, schema, threading.Event(), max_attempts=1, extra_images=extra)
    decision = contract.validate(reply, cfg, available)
    (test_dir / f"gemini_reply_{k}.json").write_text(json.dumps({"step_id": tag, "reply": reply, "decision": decision,
                                                                 "meta": meta}, indent=1, default=str))
    return decision


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actions", default="walk_forward,turn_left,walk_forward",
                    help="the scripted model's actions, in order (walk_forward, turn_left, turn_right)")
    ap.add_argument("--lidar-seconds", type=int, default=2, help="local mode: LiDAR recording per stop (last full sweep used)")
    ap.add_argument("--max-move-m", type=float, default=1.5,
                    help="scan-match translation bound per segment (the agent uses the matcher's 1.0 m; hand moves of "
                         "~1 m need more; default 1.5)")
    ap.add_argument("--replay", help="re-run on the sweeps saved in this earlier test folder (no hardware, no input)")
    ap.add_argument("--local", action="store_true", help="match here even if the hub runs (no intermediate tracking)")
    ap.add_argument("--out-root", default=str(OUT_ROOT), help=f"folder for agent_map_test_<N> (default {OUT_ROOT})")
    args = ap.parse_args()
    plan = [a.strip() for a in args.actions.split(",") if a.strip()]
    bad = [a for a in plan if a not in MOVES]
    if bad:
        raise SystemExit(f"unknown action(s) {bad}; use {', '.join(MOVES)}")
    hub = False
    if not args.replay:
        import agent_data_sim
        if agent_data_sim.walker_running():
            print("A walker (ppo_suspended_test.py) is running. Stop it first. Nothing was recorded.")
            return 1
        hub = not args.local and agent_data_sim.hub_running()
    cfg = agent_config.load()
    test_dir = next_test_dir(Path(args.out_root))
    if hub:
        import hub_client
        odo_src = HubOdometry(hub_client.port(), args.max_move_m)
    else:
        odo_src = LocalOdometry(test_dir, cfg, args.max_move_m, args.lidar_seconds, args.replay)
    script = test_dir / "mock_gemini_script.json"
    script.write_text(json.dumps({"replies": [scripted_reply(a, cfg) for a in plan]}, indent=1))
    client = agent_gemini.MockGemini(str(script))
    info = {"test": test_dir.name, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "plan": plan, "odometry": odo_src.name,
            "lidar_forward_offset_deg": cfg.get("lidar_forward_offset_deg"), "max_translation_m": args.max_move_m,
            "replay_of": args.replay, "model": client.label}
    (test_dir / "test_info.json").write_text(json.dumps(info, indent=1))
    print(f"Saving to {test_dir}")
    print(f"Odometry: {odo_src.name}")
    if hub:
        print("Dashboard: Map & heading -> 'Traced path' shows each new map.")
    elif not args.replay:
        print("WARNING: hub not running: no tracking between stops; ~1 m moves may fail the 0.65 overlap check.")
    print(f"Plan (scripted Gemini): {' -> '.join(plan)}; LiDAR front offset {cfg.get('lidar_forward_offset_deg')}°; "
          f"scan-match bound {args.max_move_m} m")
    rows, parts, k, decision = [], [], 0, None

    def ask(text):
        if args.replay:
            print(text + " [replay]")
            return ""
        try:
            return input(text).strip()
        except EOFError:
            return END_WORD

    try:
        while True:
            if k == 0:
                prompt = "\nStop S0: put the robot at its start, facing forward, keep it still, then press Enter: "
            else:
                prompt = (f"\nGemini called {decision['action']}() -> move the robot by hand: {HINT[decision['action']]}. "
                          f"Let it stand still, then press Enter (or {END_WORD}): ")
            if ask(prompt) == END_WORD:
                break
            print(f"  LiDAR stop S{k} (keep still) ...", flush=True)
            stopped = odo_src.start() if k == 0 else odo_src.stop(decision["action"])
            if stopped is None:
                print("  replay: no more saved sweeps")
                break
            if k:
                if decision["action"] not in parts:
                    parts.append(decision["action"])
            pdir = test_dir / f"point_{k:02d}"
            pdir.mkdir(exist_ok=True)
            if stopped.get("csv") and Path(stopped["csv"]).is_file():
                shutil.copy2(stopped["csv"], pdir / "lidar_last_sweep.csv")
            elif isinstance(odo_src, LocalOdometry):
                agent_observe.save_sweep(odo_src.sweep, pdir / "lidar_last_sweep.csv")
            if stopped.get("png"):
                shutil.copy2(stopped["png"], test_dir / f"map_test_{k}.png")
                if isinstance(odo_src, LocalOdometry):
                    Path(stopped["png"]).unlink(missing_ok=True)
            mi = stopped["lidar_odometry"]["map_image"]
            tot = mi.get("traced_path_total_m")
            print(f"  {stopped['text']}")
            print(f"  map_test_{k}.png saved · traced path {'unknown' if tot is None else f'{tot:.2f} m'}"
                  + (f" ({mi.get('traced_path_why')})" if mi.get("traced_path_why") else ""))
            rows.append({"k": k, "text": stopped["text"], "map": f"map_test_{k}.png", "traced_m": tot,
                         "segment": (mi.get("segments") or [None])[-1] if k else None})
            tag = f"{test_dir.name}-s{k + 1}"
            decision = model_request(test_dir, client, cfg, tag, k, parts, stopped)
            k += 1
            if decision is None:
                if args.replay:
                    if k >= len(odo_src.files):
                        break
                    nxt = "walk_forward"
                else:
                    nxt = ask(f"\nPlan done. Next action for Gemini ({', '.join(MOVES)}) or {END_WORD}: ")
                    while nxt not in MOVES + (END_WORD,):
                        nxt = ask(f"  type one of {', '.join(MOVES)} or {END_WORD}: ")
                    if nxt == END_WORD:
                        break
                client.replies.append(scripted_reply(nxt, cfg))
                decision = model_request(test_dir, client, cfg, tag, k - 1, parts, stopped)
    except KeyboardInterrupt:
        print("\nStopped (Ctrl+C).")
    except Exception:
        traceback.print_exc()
    finally:
        odo_src.end()
    lines = [f"# {test_dir.name}", "", f"- started {info['started_at']} · plan {' -> '.join(plan)} · model {client.label}",
             f"- odometry: {odo_src.name}",
             f"- LiDAR front offset {info['lidar_forward_offset_deg']}° · scan-match bound {args.max_move_m} m", "",
             "| stop | map | odometry | traced total (m) | segment shape |", "|---|---|---|---|---|"]
    for r in rows:
        sg = r["segment"] or {}
        lines.append(f"| S{r['k']} | {r['map']} | {r['text']} | {'' if r['traced_m'] is None else r['traced_m']} | "
                     f"{sg.get('shape', '')} {'' if sg.get('traced_m') is None else str(sg.get('traced_m')) + ' m'} |")
    (test_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nDone: {len(rows)} map(s) in {test_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
