"""Blue-Bot hub: the one long-running owner of the camera, LiDAR and IMU, and the dashboard server.

Run on the Pi:  ./launce_blue_bot_agent_server   (agent settings; or .venv/bin/python hub.py / ./hub.sh start)
Then forward port 8770 to the Mac and open http://localhost:8770/

The hub reads the servo bus with read-only commands only (servobus.py) and never sends
move, torque or configuration commands to the servos. The spoken-task agent (agent_task.py) runs in
this process: it sends high-level commands only through the operator-launched walker's command FIFO
(see AGENT.md), never homes, powers or starts the walker.
"""
import asyncio
import json
import os
import sys
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("BLUEBOT_EVENT_SOURCE", f"Dashboard hub (pid {os.getpid()})")

import uvicorn  # noqa: E402
from starlette.applications import Starlette  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402
from starlette.responses import FileResponse, JSONResponse, Response  # noqa: E402
from starlette.routing import Mount, Route, WebSocketRoute  # noqa: E402
from starlette.staticfiles import StaticFiles  # noqa: E402
from starlette.websockets import WebSocket, WebSocketDisconnect  # noqa: E402

import camera as camera_mod  # noqa: E402
import devices  # noqa: E402
import events  # noqa: E402
import health  # noqa: E402
import lidar as lidar_mod  # noqa: E402
import mapstate  # noqa: E402
import robotmodel  # noqa: E402
import servos as servos_mod  # noqa: E402
import servo_health  # noqa: E402
import agent_config  # noqa: E402
import body_tilt  # noqa: E402
import lidar_ab  # noqa: E402
import map_session  # noqa: E402
import heading  # noqa: E402
import hub_client  # noqa: E402
import sensors  # noqa: E402
import agent_task  # noqa: E402
import agent_report  # noqa: E402
import replay as replay_mod  # noqa: E402

ROOT = Path(__file__).resolve().parent
from paths import CAPTURES  # noqa: E402
STATIC = ROOT / "dashboard"
SERVE_SUFFIXES = {".jpg", ".jpeg", ".png", ".wav", ".csv", ".json", ".jsonl", ".gz"}
STAGE = 6
# BLUEBOT_REPLAY=<replay.json>: fixture camera / LiDAR / microphone, labelled REPLAY everywhere (see replay.py)
REPLAY = replay_mod.load(os.environ["BLUEBOT_REPLAY"]) if os.environ.get("BLUEBOT_REPLAY") else None


# ---------------------------------------------------------------- device ownership

class Notifier:
    """Wake every waiting browser task when a device thread has something new."""

    def __init__(self):
        self.loop = None
        self.event = asyncio.Event()

    def notify_threadsafe(self):
        if self.loop:
            self.loop.call_soon_threadsafe(self._notify)

    def _notify(self):
        event, self.event = self.event, asyncio.Event()
        event.set()


class Hub:
    def __init__(self):
        self.camera_lock = threading.Lock()
        self.lidar_lock = threading.Lock()
        self.imu_lock = threading.Lock()
        self.last_still = None      # {"ts", "path", "width", "height"}
        self.last_scan = None       # {"ts", "path", ...}
        self.camera_error = None
        self.lidar_error = None
        self.pi = None
        self.history = health.History()
        if REPLAY:
            self.camera = replay_mod.ReplayCamera(lambda: None, REPLAY["image"])
            self.lidar = replay_mod.ReplayLidar(lambda: None, REPLAY["lidar_csv"], REPLAY.get("lidar_pose_file"))
        else:
            self.camera = camera_mod.Camera(lambda: None, rotation=int(sensors.setting("camera_rotation", 0)))
            self.lidar = lidar_mod.Lidar(sensors.setting("lidar_port"), lambda: None)
        self.placement = mapstate.load_placement()
        self.plan = mapstate.load_plan()
        acfg = agent_config.load()
        # imu_enabled false: the hub never opens the SPI IMU (heading calls and Zero heading are refused).
        self.imu_enabled = sensors.setting("imu_enabled", True) is not False
        # Body pitch / roll for the 3D view: the hub reads the mounted IMU only while its own telemetry holds the servo
        # bus (so a starting walker always finds the IMU free), never in replay, and not when the heading reader owns it.
        tilt_on = sensors.setting("body_tilt_from_imu", True) is not False and not REPLAY and not self.imu_enabled
        tilt_off_why = ("replay: no hardware" if REPLAY else
                        f"imu_enabled is true in {sensors.settings_file().name}: the hub's heading reader owns the IMU"
                        if self.imu_enabled else None)
        self.body_tilt = body_tilt.BodyTilt(acfg["walker_dir"], enabled=tilt_on, off_why=tilt_off_why)
        # The walker (agent bridge v2) publishes its own servo samples next to its status file while it owns the bus.
        self.telemetry = servos_mod.Telemetry(sensors.setting("servo_port"),
                                              feed_path=Path(acfg["walker_status"]).with_name("servo_status.json"),
                                              guard=lambda: walker_handover_refusal(acfg["walker_dir"]),
                                              after_acquire=self.body_tilt.allow,
                                              before_release=self.body_tilt.yield_now)
        self.servo_limits = servo_health.load_limits(acfg["walker_dir"], acfg["walker_bundle"], self.telemetry.ids)
        self.servo_tracker = servo_health.Tracker(self.servo_limits, on_alert=lambda a: servo_alert_event(a))
        self.frames = Notifier()
        self.sweeps = Notifier()
        self.servo_updates = Notifier()

    def start_devices(self, loop):
        self.frames.loop = self.sweeps.loop = self.servo_updates.loop = loop
        self.camera.on_frame = self.frames.notify_threadsafe
        self.lidar.on_sweep = self.sweeps.notify_threadsafe
        self.telemetry.on_update = self.servo_updates.notify_threadsafe
        self.camera.start()
        self.lidar.start()
        self.telemetry.start()
        self.body_tilt.start()

    def stop_devices(self):
        self.camera.stop()
        self.lidar.stop()
        self.telemetry.stop()
        self.body_tilt.stop_event.set()
        self.camera.join(5)
        self.lidar.join(5)
        self.telemetry.join(5)
        self.body_tilt.join(3)

    def take_image(self):
        with self.camera_lock:
            try:
                with sensors.capture(".jpg") as (temp, path):
                    timing = self.camera.capture_still(str(temp))
                width, height = sensors.jpeg_size(path)  # verify the saved file, not the request
            except Exception as exc:
                self.camera_error = {"ts": time.time(), "error": str(exc)}
                raise
        self.camera_error = None
        result = {"image_path": str(path), "capture_id": sensors.capture_id(path), "width": width,
                  "height": height, **timing}
        self.last_still = {"ts": time.time(), "path": str(path), "width": width, "height": height,
                           "preview_pause_s": timing["preview_pause_s"]}
        return result

    def record_lidar(self, seconds):
        """Save `seconds` of the live stream; the live plot keeps updating."""
        try:
            with sensors.capture(".csv") as (temp, path):
                recording = self.lidar.record(seconds, temp)
        except Exception as exc:
            self.lidar_error = {"ts": time.time(), "error": str(exc)}
            raise
        self.lidar_error = None
        result = {"csv_path": str(path), "seconds": seconds, "packets": recording.count,
                  "points": recording.count * 12, "longest_packet_gap_s": round(recording.max_gap, 3)}
        self.last_scan = {"ts": time.time(), **result}
        return result

    def imu(self, reset_reference):
        if not self.imu_enabled:
            raise RuntimeError(f"The hub's IMU reader is off (imu_enabled false in {sensors.settings_file().name}); "
                               "the SPI IMU was not opened.")
        with self.imu_lock:
            return sensors.heading_direct(reset_reference)


hub = Hub()
agent = None          # agent_task.AgentManager, created when the server starts (lifespan)


def mic_factory(max_seconds):
    if REPLAY:
        return replay_mod.ReplayMic(max_seconds, REPLAY["wavs"])
    return sensors.start_mic_recording(max_seconds, "agent task recording (hub)")


# ---------------------------------------------------------------- browser fan-out

class Client:
    """Per-browser outbox. Events queue (bounded); status keeps only the newest frame."""

    def __init__(self, socket):
        self.socket = socket
        self.events = deque()
        self.status = None
        self.wake = asyncio.Event()
        self.dropped = False

    def offer(self, message, droppable=False):
        if self.dropped:
            return
        if droppable:
            self.status = message
        elif len(self.events) >= 400:
            self.dropped = True  # far behind: close it; it reconnects to a fresh snapshot
        else:
            self.events.append(message)
        self.wake.set()

    async def next(self):
        while True:
            if self.dropped:
                return None
            if self.events:
                return self.events.popleft()
            if self.status is not None:
                message, self.status = self.status, None
                return message
            self.wake.clear()
            await self.wake.wait()


clients = set()
recent = deque(maxlen=1000)


def broadcast(message, droppable=False):
    text = json.dumps(message, separators=(",", ":"))
    for client in list(clients):
        client.offer(text, droppable)


def file_url(path):
    try:
        relative = Path(path).resolve().relative_to(CAPTURES)
    except (ValueError, OSError):
        return None
    return "/files/" + relative.as_posix()


def decorate(event):
    for item in event.get("artifacts") or []:
        item["url"] = file_url(item.get("path", ""))
    return event


class Tail:
    """Follow captures/events/events.jsonl across appends and rotation."""

    def __init__(self):
        self.inode = None
        self.offset = 0
        self.partial = b""

    def poll(self):
        try:
            stat = events.LOG.stat()
        except FileNotFoundError:
            return []
        if stat.st_ino != self.inode:
            first = self.inode is None
            self.inode, self.partial = stat.st_ino, b""
            self.offset = stat.st_size if first else 0
        if stat.st_size < self.offset:
            self.offset = 0
        if stat.st_size == self.offset:
            return []
        with events.LOG.open("rb") as handle:
            handle.seek(self.offset)
            data = handle.read()
        self.offset += len(data)
        lines = (self.partial + data).split(b"\n")
        self.partial = lines.pop()
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out


def source_states():
    now = time.time()
    peek = heading.peek()
    imu = {"state": {"ok": "live", "stale": "stale", "error": "error", "calibrating": "starting",
                     "not_initialized": "not_initialized"}[peek["state"]], **peek}
    if peek["state"] in ("ok", "stale"):
        imu["last_update"] = now - peek["sample_age_s"]
    if not hub.imu_enabled:
        imu = {"state": "off", "error": f"Hub IMU reader off (imu_enabled false in {sensors.settings_file().name})"}
    cam = hub.camera
    camera = {"state": {"live": "live", "capturing": "live", "starting": "starting", "error": "error",
                        "stopped": "disconnected"}[cam.state],
              "capturing": cam.state == "capturing", "fps": cam.fps(), "target_fps": camera_mod.PREVIEW_FPS,
              "preview_size": camera_mod.PREVIEW_SIZE, "viewers": cam.viewers, "last_pause_s": cam.last_pause_s,
              "last_update": cam.last_frame_wall, "rotation": cam.rotation,
              "error": hub.camera_error or cam.error,
              "last_still": hub.last_still and {**hub.last_still, "url": file_url(hub.last_still["path"])}}
    lid = hub.lidar
    lidar = {"state": {"live": "live", "stale": "stale", "starting": "starting", "error": "error",
                       "stopped": "disconnected"}[lid.state],
             "sweep_hz": lid.sweep_hz(), "packet_rate": lid.packet_rate(), "speed_deg_s": lid.speed_deg_s,
             "longest_gap_10s": lid.longest_recent_gap(), "recording": len(lid.recordings),
             "last_update": lid.last_packet_wall, "port": lid.port,
             "error": lid.error or hub.lidar_error,
             "last_scan": hub.last_scan and {**hub.last_scan, "url": file_url(hub.last_scan["csv_path"])}}
    snap = hub.telemetry.snapshot()
    fresh = [r["ts"] for r in snap["rows"] if r["ts"]]
    servos = {"state": {"live": "live", "no_response": "error", "error": "error", "starting": "starting",
                        "disabled": "awaiting", "stopped": "disconnected", "walker": "live",
                        "busy": "awaiting"}[snap["state"]],
              "detail": ("Read-only telemetry. No move, torque or configuration commands are ever sent. "
                         f"Bus read by: {snap['owner'] or 'nobody'}."),
              "error": snap["error"] or ({"error": "No servo replied. Is servo power on?"}
                                         if snap["state"] == "no_response" else None),
              "last_update": max(fresh) if fresh else None, "cycle_hz": snap["cycle_hz"], "pose": snap["pose"]}
    pi = {"state": "live" if hub.pi else "starting", "last_update": hub.pi and hub.pi["ts"]}
    return {"camera": camera, "lidar": lidar, "imu": imu, "servos": servos, "pi": pi,
            "events": {"state": "live", "detail": f"Following {events.LOG.relative_to(ROOT) if ROOT in events.LOG.parents else events.LOG}"}}


def walker_handover_refusal(walker_dir):
    """The hub opens the servo bus only if the installed walker asks for it before opening the port (agent bridge
    v2); an older walker would find the port busy and refuse to start."""
    hp = Path(walker_dir) / "bluebot_deploy" / "hardware_pi.py"
    try:
        if "claim_servo_bus" in hp.read_text():
            return None
    except OSError:
        return None if REPLAY else f"{hp} unreadable: servo bus left closed for the walker"
    return f"walker at {walker_dir} has no servo-bus hand-over (apply walker_bridge v2): servo bus left closed for the walker"


def servo_alert_event(alert):
    """A servo measurement turned red: one event (inside the running task, if any, so its timeline shows it)."""
    run_id = None
    try:
        snap = agent.snapshot() if agent is not None else None
        task = snap and snap.get("task")
        if task and task.get("state") not in ("completed", "stopped", "failed", "needs_help"):
            run_id = task.get("task_id")
    except Exception:  # noqa: BLE001
        pass
    events.publish("Servo_Alert", "failed", run_id=run_id, source="hub servo health",
                   reason=f"{alert['joint']} (ID {alert['id']}) {alert['measure']} {alert['value']:g} {alert['unit']}",
                   summary=f"{alert['label']}; threshold {alert['threshold']}")


def servo_health_status():
    snap = hub.telemetry.snapshot()
    rows = snap["rows"]
    evals, alerts = hub.servo_tracker.evaluate(rows)
    for r in rows:
        r["eval"] = evals.get(r["id"])
    lim = hub.servo_limits
    return {"pi": hub.pi, "servos": rows, "servo_alerts": alerts, "servo_recovered": hub.servo_tracker.recovered[-3:],
            "servo_bus": {"state": snap["state"], "owner": snap["owner"], "feed": snap["feed"],
                          "handover": snap["handover"]},
            "servo_limits": {"servo": lim["servo"], "voltage": lim["voltage"], "stale_s": lim["stale_s"],
                             "sources": lim["sources"], "missing": lim["missing"]}}


def _task_busy():
    try:
        snap = agent.snapshot() if agent is not None else None
    except Exception:  # noqa: BLE001
        return None
    task = snap and snap.get("task")
    if task and task.get("state") not in ("completed", "stopped", "failed", "needs_help"):
        return f"task {task.get('task_id')} is running ({task.get('state')})"
    return None


def _ab_busy():
    return _task_busy() or (f"map test {map_test.id} is running (agent_map_sim.py)" if map_test.state in
                            ("capturing", "tracking", "matching") else None)


def _map_busy():
    return _task_busy() or (f"LiDAR A→B test is running ({ab_test.state})" if ab_test.state in
                            ("capturing_a", "tracking", "capturing_b", "matching") else None)


ab_test = lidar_ab.ABTest(hub, busy=_ab_busy)
map_test = map_session.MapSession(hub, cfg=lambda: agent.cfg if agent is not None else {}, busy=_map_busy,
                                  file_url=lambda p: file_url(p))


def trace_map_status():
    """The newest task map with the traced path (a task step's model image or a map-test stop), for the dashboard."""
    cands = [m for m in (map_test.latest, getattr(agent, "latest_map", None) if agent is not None else None) if m]
    if not cands:
        return None
    m = max(cands, key=lambda c: c["at"])
    return {k: m.get(k) for k in ("source", "url", "at", "traced_path_total_m", "current_stop")} | {"version": int(1000 * m["at"])}


def lidar_mount():
    """The one LD19 mounting setting (agent settings: lidar_forward_offset_deg = the raw LD19 bearing, clockwise, at
    which the robot's front lies; null = not calibrated). The dashboard draws robot-front arrows and the live circle
    with it; raw CSV bearings and scan-matching results never change."""
    cfg = agent.cfg if agent is not None else {}
    off = cfg.get("lidar_forward_offset_deg")
    return {"forward_offset_deg": off, "setting": "lidar_forward_offset_deg", "file": cfg.get("config_file")}


def body_orientation():
    """Body pitch / roll for the 3D view: the walker's own IMU while it runs, else the hub's read of the mounted IMU
    (walker stopped), else unknown with the reason. Display only."""
    out = {"pitch_deg": None, "roll_deg": None, "source": None, "fresh": False}
    ws = agent.walker.status() if agent is not None else {}
    if ws.get("bridge") and ws.get("state") == "running" and not ws.get("why"):
        imu = ws.get("imu") or {}
        age = ws.get("status_age_s")
        if imu.get("pitch_deg") is not None:
            return {**out, "pitch_deg": imu["pitch_deg"], "roll_deg": imu.get("roll_deg"), "fresh": True,
                    "age_s": age, "still": None, "kind": "walker",
                    "source": "walker IMU (agent bridge)" + (" — REPLAY / mock walker" if ws.get("replay") else "")}
        return {**out, "kind": "unknown", "tilt_deg": imu.get("tilt_deg"),
                "why": "walker running; its status has no pitch/roll (re-apply the updated agent bridge to publish them)"}
    snap = hub.body_tilt.snapshot()
    if snap["fresh"]:
        return {**out, **snap, "kind": "hub_imu",
                "source": "mounted IMU, read by the hub (walker stopped)" + ("" if snap.get("still") else " — MOVING: tilt unreliable")}
    return {**out, "kind": "unknown", "state": snap["state"], "why": snap["why"] or f"IMU reader {snap['state']}"}


def status_message():
    sources = source_states()
    return {"type": "status", "server_time": time.time(), "stage": STAGE, "sources": sources, "replay": bool(REPLAY),
            "agent": agent_status(),
            "lidar_ab": ab_test.status(),
            "map_test": map_test.status(),
            "trace_map": trace_map_status(),
            "lidar_mount": lidar_mount(),
            "body": body_orientation(),
            "health": servo_health_status(),
            "map": {"pose": mapstate.pose(hub.placement, sources["imu"]), "plan": hub.plan}}


async def background():
    tail = Tail()
    last_health = 0.0
    while True:
        try:
            for event in tail.poll():
                decorate(event)
                recent.append(event)
                broadcast({"type": "event", "event": event})
            if time.monotonic() - last_health > 5:
                last_health = time.monotonic()
                hub.pi = await asyncio.to_thread(health.read_pi)
                hub.plan = mapstate.load_plan()
                hub.history.record(hub.pi)
            broadcast(status_message(), droppable=True)
        except Exception as exc:  # keep the loop alive; show the problem in the log
            print(f"hub background: {exc!r}", file=sys.stderr)
        await asyncio.sleep(0.25)


# ---------------------------------------------------------------- HTTP routes

def error_response(exc):
    code = 409 if isinstance(exc, devices.DeviceBusy) else 400 if isinstance(exc, ValueError) else 500
    return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=code)


async def body(request):
    try:
        data = await request.json()
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


async def device_take_image(request):
    try:
        return JSONResponse(await run_in_threadpool(hub.take_image))
    except Exception as exc:
        return error_response(exc)


async def device_record_lidar(request):
    seconds = (await body(request)).get("seconds", 10)
    try:
        sensors.duration(seconds)
        return JSONResponse(await run_in_threadpool(hub.record_lidar, seconds))
    except Exception as exc:
        return error_response(exc)


async def device_imu(request):
    reset = (await body(request)).get("reset_reference", False)
    if type(reset) is not bool:
        return error_response(ValueError("reset_reference must be true or false."))
    try:
        return JSONResponse(await run_in_threadpool(hub.imu, reset))
    except Exception as exc:
        return error_response(exc)


async def zero_heading(request):
    def run():
        with events.action("Zero_Heading", source="Dashboard button (browser)",
                           reason="Robot reported still; reference set to current front") as act:
            result = hub.imu(True)
            act.finish(f"Reference set. {result['heading_deg']:+.1f}°")
            return result
    try:
        return JSONResponse(await run_in_threadpool(run))
    except Exception as exc:
        return error_response(exc)


async def place_robot(request):
    data = await body(request)

    def run():
        source = str(data.get("source") or "HTTP API /api/map/place")[:80]
        with events.action("Place_Robot", source=source,
                           reason="Operator set the robot's known map position") as act:
            placement = mapstate.save_placement(data.get("x"), data.get("y"), data.get("bearing_deg"), heading.peek())
            hub.placement = placement
            act.finish(f"x {placement['x']:.2f} m, y {placement['y']:.2f} m, bearing {placement['bearing_deg']:.0f}°"
                       + ("" if placement["imu_reference"] else " (IMU not running; heading follows once zeroed)"))
            return placement
    try:
        return JSONResponse(await run_in_threadpool(run))
    except Exception as exc:
        return error_response(exc)


async def post_event(request):
    data = await body(request)
    allowed = {"procedure", "status", "action_id", "parent_id", "run_id", "source", "reason", "summary",
               "error", "duration_s", "artifacts", "demo", "ts", "replay"}
    unknown = set(data) - allowed - {"v", "event_id"}
    try:
        if unknown:
            raise ValueError(f"Unknown fields: {sorted(unknown)}")
        event = events.make_event(data.pop("procedure", None), data.pop("status", None),
                                  **{k: v for k, v in data.items() if k in allowed})
    except (TypeError, ValueError, KeyError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    events.write(event)
    return JSONResponse({"ok": True, "event_id": event["event_id"], "action_id": event["action_id"]})


async def get_events(request):
    limit = min(int(request.query_params.get("limit", 200)), 1000)
    return JSONResponse(list(recent)[-limit:])


async def get_health_history(request):
    minutes = min(float(request.query_params.get("minutes", 120)), 60 * 24 * 14)
    return JSONResponse(await asyncio.to_thread(health.read_history, minutes))


def safe_capture(path_text):
    path = (CAPTURES / path_text).resolve()
    if CAPTURES not in path.parents or path.suffix.lower() not in SERVE_SUFFIXES \
            or any(part.startswith(".") for part in path.relative_to(CAPTURES).parts) or not path.is_file():
        return None
    return path


async def files(request):
    path = safe_capture(request.path_params["path"])
    if path is None:
        return Response("Not found", status_code=404)
    return FileResponse(path)


_thumbs = OrderedDict()


def make_thumb(path, width):
    from PIL import Image
    import io
    key = (str(path), path.stat().st_mtime, width)
    if key in _thumbs:
        _thumbs.move_to_end(key)
        return _thumbs[key]
    with Image.open(path) as photo:
        photo.draft("RGB", (width, width))
        photo = photo.convert("RGB")
        photo.thumbnail((width, width))
        out = io.BytesIO()
        photo.save(out, format="JPEG", quality=80)
    _thumbs[key] = out.getvalue()
    while len(_thumbs) > 48:
        _thumbs.popitem(last=False)
    return _thumbs[key]


async def thumb(request):
    path = safe_capture(request.path_params["path"])
    if path is None or path.suffix.lower() not in (".jpg", ".jpeg"):
        return Response("Not found", status_code=404)
    width = max(64, min(int(request.query_params.get("w", 480)), 1280))
    data = await run_in_threadpool(make_thumb, path, width)
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


async def camera_socket(socket: WebSocket):
    """Binary JPEG preview frames. A slow browser simply skips frames."""
    await socket.accept()
    hub.camera.viewers += 1
    sent = 0

    async def drain():
        while True:
            await socket.receive_text()

    reader = asyncio.create_task(drain())
    try:
        while not reader.done():
            latest = hub.camera.latest
            if latest is None or latest[0] == sent:
                waiter = asyncio.create_task(hub.frames.event.wait())
                await asyncio.wait({waiter, reader}, timeout=2, return_when=asyncio.FIRST_COMPLETED)
                waiter.cancel()
                continue
            sent = latest[0]
            await socket.send_bytes(latest[3])
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader.cancel()
        hub.camera.viewers -= 1


async def lidar_socket(socket: WebSocket):
    """Newest complete sweep as JSON. A slow browser skips sweeps."""
    await socket.accept()
    sent = 0

    async def drain():
        while True:
            await socket.receive_text()

    reader = asyncio.create_task(drain())
    try:
        while not reader.done():
            latest = hub.lidar.latest
            if latest is None or latest["seq"] == sent:
                waiter = asyncio.create_task(hub.sweeps.event.wait())
                await asyncio.wait({waiter, reader}, timeout=2, return_when=asyncio.FIRST_COMPLETED)
                waiter.cancel()
                continue
            sent = latest["seq"]
            await socket.send_text(json.dumps(latest, separators=(",", ":")))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader.cancel()


async def camera_info(request):
    """Controls and properties reported by the hub's live Picamera2 instance (read-only)."""
    cam = hub.camera
    return JSONResponse({"state": cam.state, "controls": cam.controls, "properties": cam.properties})


async def camera_focus_probe(request):
    """Development aid: apply focus controls only, return per-frame focus metadata."""
    data = await body(request)
    try:
        rows = await run_in_threadpool(hub.camera.focus_probe, data.get("controls", {}), data.get("frames", 30))
        return JSONResponse({"rows": rows})
    except Exception as exc:
        return error_response(exc)


async def robot_model(request):
    model = await run_in_threadpool(robotmodel.load)
    return JSONResponse(model, status_code=500 if "error" in model else 200)


async def servo_socket(socket: WebSocket):
    """Newest servo snapshot after each poll cycle (about 10 Hz). A slow browser skips cycles."""
    await socket.accept()
    sent = -1

    async def drain():
        while True:
            await socket.receive_text()

    reader = asyncio.create_task(drain())
    try:
        while not reader.done():
            if hub.telemetry.seq == sent:
                waiter = asyncio.create_task(hub.servo_updates.event.wait())
                await asyncio.wait({waiter, reader}, timeout=1, return_when=asyncio.FIRST_COMPLETED)
                waiter.cancel()
                if hub.telemetry.seq == sent:
                    sent = -2  # nothing new for 1 s: still send, so the browser sees stale ages
                    await socket.send_text(json.dumps({**hub.telemetry.snapshot(), "server_time": time.time()}))
                continue
            sent = hub.telemetry.seq
            await socket.send_text(json.dumps({**hub.telemetry.snapshot(), "server_time": time.time()}))
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        reader.cancel()


rendered_reports = deque(maxlen=300)
first_reports = OrderedDict()        # client_id -> its first 3 reports (kept even when the tab stays open)


async def post_rendered_pose(request):
    """Browsers report the joint angles they actually rendered (verification aid)."""
    data = await body(request)
    data = {k: data.get(k) for k in ("client_id", "page_loaded_at", "model_ready_at", "first_data_at", "first_applied_at",
                                     "snapshot_seq", "snapshot_server_time", "label", "raw", "rendered_rad", "test")}
    data["received_at"] = time.time()
    rendered_reports.append(data)
    firsts = first_reports.setdefault(str(data.get("client_id")), [])
    if len(firsts) < 3:
        firsts.append(data)
    while len(first_reports) > 100:
        first_reports.popitem(last=False)
    return JSONResponse({"ok": True})


async def get_rendered_pose(request):
    return JSONResponse({"first_per_tab": first_reports, "recent": list(rendered_reports)})


# ---------------------------------------------------------------- spoken-task agent (control routes)

_caps = {"at": 0.0, "value": None}


def agent_status():
    if agent is None:
        return None
    if time.monotonic() - _caps["at"] > 1.0:
        _caps["value"], _caps["at"] = agent.capabilities(), time.monotonic()
    return {**agent.snapshot(), "capabilities": _caps["value"]}


LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]", "::1"}


def control_refusal(request):
    """Control routes accept only same-origin requests from this machine's loopback (an SSH port forward
    arrives on loopback too). The custom header makes any cross-site browser request need a CORS preflight,
    which this server never grants; the Host check defeats DNS rebinding."""
    from urllib.parse import urlsplit
    host = (request.headers.get("host") or "").rsplit(":", 1)[0]
    origin = request.headers.get("origin")
    client = request.client.host if request.client else ""
    if client not in ("127.0.0.1", "::1"):
        return "control requests are accepted from loopback only"
    if host not in LOCAL_HOSTS:
        return f"Host {host!r} is not localhost"
    if origin and (urlsplit(origin).hostname or "") not in {"localhost", "127.0.0.1", "::1"}:
        return f"Origin {origin!r} is not localhost"
    if request.headers.get("x-bluebot-client") is None:
        return "missing X-Bluebot-Client header"
    return None


async def control(request, fn):
    why = control_refusal(request)
    if why:
        return JSONResponse({"error": f"Refused: {why}"}, status_code=403)
    data = await body(request)
    client_id = str(data.get("client_id") or request.headers.get("x-bluebot-client") or "")[:64]
    try:
        return JSONResponse(await run_in_threadpool(fn, client_id, data))
    except agent_task.Busy as exc:
        return JSONResponse({"error": str(exc), "task": exc.task}, status_code=409)
    except devices.DeviceBusy as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except LookupError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:  # noqa: BLE001 - e.g. microphone not found: show it
        return JSONResponse({"error": str(exc) or type(exc).__name__}, status_code=500)


def _start_task(c, d):
    if ab_test.state in ("capturing_a", "tracking", "capturing_b", "matching"):
        ab_test.reset()                     # a task takes over the LiDAR: the A→B test in progress is cancelled
    if map_test.state in ("tracking", "error"):
        map_test.end()                      # a task takes over the LiDAR: the map test's tracking stops
    return agent.start(c, str(d.get("request_id") or "")[:64], str(d.get("mode") or "run"))


async def task_start(request):
    return await control(request, _start_task)


async def lidar_ab_get(request):
    return JSONResponse(await run_in_threadpool(ab_test.detail))


def _ab_capture(c, d):
    which = str(d.get("which") or "").upper()
    if which == "A":
        return ab_test.capture_a()
    if which == "B":
        return ab_test.capture_b()
    if which == "RESET":
        return ab_test.reset()
    raise ValueError("which must be A, B or reset")


async def lidar_ab_capture(request):
    return await control(request, _ab_capture)


def _map_test(c, d):
    op = str(d.get("op") or "")
    if op == "start":
        mt = d.get("max_translation_m")
        return map_test.start(None if mt is None else min(max(float(mt), 0.3), 3.0))
    if op == "stop":
        return map_test.stop(str(d.get("action") or "moved by hand"), str(d.get("note") or "")[:120] or None)
    if op == "end":
        return map_test.end()
    raise ValueError("op must be start, stop or end")


async def map_test_control(request):
    return await control(request, _map_test)


async def map_test_get(request):
    return JSONResponse(map_test.status())


async def lidar_ab_tape(request):
    return await control(request, lambda c, d: ab_test.set_tape(d.get("cm")))


async def task_finish_recording(request):
    return await control(request, lambda c, d: agent.finish_recording(c, d.get("task_id")))


async def task_record_again(request):
    return await control(request, lambda c, d: agent.record_again(c, d.get("task_id")))


def task_events(task_id):
    """Every event of one agent task (run_id = the Pi's task ID, and its descendants), oldest first, read from the
    event log itself so a refresh or a hub restart can rebuild the run. The log is only read."""
    found, ids = [], {task_id}
    try:
        lines = events.LOG.read_text().splitlines()
    except FileNotFoundError:
        return []
    for line in lines:
        if task_id not in line:
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("run_id") == task_id or ev.get("action_id") == task_id or ev.get("parent_id") in ids:
            ids.add(ev.get("action_id"))
            found.append(decorate(ev))
    return found


async def task_events_route(request):
    task_id = request.path_params["task_id"]
    if not task_id or len(task_id) > 40 or not all(c.isalnum() or c == "-" for c in task_id):
        return JSONResponse({"error": "bad task id"}, status_code=400)
    return JSONResponse(await run_in_threadpool(task_events, task_id))


async def task_report_route(request):
    """Markdown test report for one task, sent as a download (agent_test_description_<date>.md)."""
    task_id = request.path_params["task_id"]
    if not task_id or len(task_id) > 40 or not all(c.isalnum() or c == "-" for c in task_id):
        return JSONResponse({"error": "bad task id"}, status_code=400)
    text, fname = await run_in_threadpool(agent_report.build, task_id, agent, task_events)
    if text is None:
        return JSONResponse({"error": "no such task"}, status_code=404)
    return Response(text, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{fname}"',
                             "Cache-Control": "no-store"})


async def task_map_route(request):
    task_id = request.path_params["task_id"]
    if not task_id or len(task_id) > 40 or not all(c.isalnum() or c == "-" for c in task_id):
        return JSONResponse({"error": "bad task id"}, status_code=400)
    data = await run_in_threadpool(agent.get_map, task_id)
    if data is None:
        return JSONResponse({"error": "no map for that task"}, status_code=404)
    return JSONResponse(data)


async def task_observe(request):
    return await control(request, lambda c, d: agent.observe_again(c, d.get("task_id"), d.get("moved"), d.get("note") or ""))


async def task_retry_model(request):
    return await control(request, lambda c, d: agent.retry_model(c, d.get("task_id")))


async def task_stop(request):
    return await control(request, lambda c, d: agent.stop(c, d.get("task_id")) or {"note": "no active task"})


async def task_get(request):
    task = await run_in_threadpool(agent.get, request.path_params["task_id"])
    return JSONResponse(task) if task else JSONResponse({"error": "not found"}, status_code=404)


async def robot_contract(request):
    import agent_contract
    return JSONResponse(agent_contract.contract(agent.cfg))


async def robot_state(request):
    return JSONResponse({**(await run_in_threadpool(agent_status)), "config_file": agent.cfg.get("config_file"),
                         "walker_files": {"status": str(agent.walker.status_path), "fifo": str(agent.walker.fifo),
                                          "heartbeat": str(agent.walker.heartbeat_path)},
                         "settings_file": sensors.settings_file().name,
                         "owners": {"servo_bus": hub.telemetry.owner or ("hub read-only telemetry (hands over to the walker)"
                                                                    if hub.telemetry.port else "not opened by the hub"),
                                    "imu": "hub SPI reader (on request)" if hub.imu_enabled else "not opened by the hub",
                                    "camera": "hub" + (" (replay fixture)" if REPLAY else ""),
                                    "lidar": "hub" + (" (replay fixture)" if REPLAY else ""),
                                    "microphone": "hub during a task recording; otherwise free (lock 'microphone')"}})


class RevalidatedStatic(StaticFiles):
    """Dashboard files: the browser must re-check (ETag, usually a 304) instead of reusing a stale app.js for hours."""
    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


async def index(request):
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


async def socket_endpoint(socket: WebSocket):
    await socket.accept()
    client = Client(socket)
    clients.add(client)
    try:
        await socket.send_text(json.dumps({**status_message(), "type": "hello", "events": list(recent)[-600:]}))

        async def drain():
            while True:
                text = await socket.receive_text()  # pings from the page: {"type": "ping", "client_id": ...}
                try:
                    message = json.loads(text)
                except ValueError:
                    continue
                if isinstance(message, dict) and message.get("type") == "ping" and agent is not None:
                    agent.client_seen(message.get("client_id"))

        reader = asyncio.create_task(drain())
        try:
            while True:
                message = await client.next()
                if message is None:
                    await socket.close(code=4000, reason="Browser fell behind; reconnecting")
                    return
                await socket.send_text(message)
        finally:
            reader.cancel()
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        clients.discard(client)


@asynccontextmanager
async def lifespan(app):
    global agent
    agent = agent_task.AgentManager(hub, mic_factory, replay=bool(REPLAY))
    for event in events.read_recent(1000):
        recent.append(decorate(event))
    task = asyncio.create_task(background())
    hub.start_devices(asyncio.get_running_loop())
    yield
    task.cancel()
    ab_test.stop_tracking()
    hub.stop_devices()


routes = [
    Route("/", index),
    Route("/api/device/take_image", device_take_image, methods=["POST"]),
    Route("/api/device/record_lidar", device_record_lidar, methods=["POST"]),
    Route("/api/device/imu", device_imu, methods=["POST"]),
    Route("/api/heading/zero", zero_heading, methods=["POST"]),
    Route("/api/events", post_event, methods=["POST"]),
    Route("/api/camera/info", camera_info),
    Route("/api/robot_model", robot_model),
    Route("/api/debug/rendered_pose", post_rendered_pose, methods=["POST"]),
    Route("/api/debug/rendered_pose", get_rendered_pose, methods=["GET"]),
    Route("/api/map/place", place_robot, methods=["POST"]),
    Route("/api/camera/focus_probe", camera_focus_probe, methods=["POST"]),
    Route("/api/events", get_events, methods=["GET"]),
    Route("/api/health/history", get_health_history),
    Route("/api/robot/contract", robot_contract),
    Route("/api/robot/state", robot_state),
    Route("/api/robot/task/start", task_start, methods=["POST"]),
    Route("/api/robot/task/finish_recording", task_finish_recording, methods=["POST"]),
    Route("/api/robot/task/record_again", task_record_again, methods=["POST"]),
    Route("/api/robot/task/observe", task_observe, methods=["POST"]),
    Route("/api/robot/task/retry_model", task_retry_model, methods=["POST"]),
    Route("/api/lidar/ab", lidar_ab_get),
    Route("/api/lidar/ab/capture", lidar_ab_capture, methods=["POST"]),
    Route("/api/lidar/ab/tape", lidar_ab_tape, methods=["POST"]),
    Route("/api/robot/map_test", map_test_get),
    Route("/api/robot/map_test", map_test_control, methods=["POST"]),
    Route("/api/robot/task/stop", task_stop, methods=["POST"]),
    Route("/api/robot/task/{task_id}/events", task_events_route),
    Route("/api/robot/task/{task_id}/report", task_report_route),
    Route("/api/robot/task/{task_id}/map", task_map_route),
    Route("/api/robot/task/{task_id}", task_get),
    Route("/files/{path:path}", files),
    Route("/thumb/{path:path}", thumb),
    WebSocketRoute("/ws", socket_endpoint),
    WebSocketRoute("/ws/camera", camera_socket),
    WebSocketRoute("/ws/lidar", lidar_socket),
    WebSocketRoute("/ws/servos", servo_socket),
    Mount("/static", RevalidatedStatic(directory=STATIC), name="static"),
]
app = Starlette(routes=routes, lifespan=lifespan)


def main():
    try:
        instance = devices.acquire("hub" if not REPLAY else f"hub-replay-{hub_client.port()}", None,
                                   "Blue-Bot hub" + (" (REPLAY)" if REPLAY else ""))
    except devices.DeviceBusy as exc:
        sys.exit(f"Another hub is already running: {exc}")
    port = hub_client.port()
    servo = ("read-only telemetry while no walker runs; the walker's own samples while it owns the bus"
             if hub.telemetry.port else "not opened (servo_port unset); walker samples when published")
    print(f"Blue-Bot hub stage {STAGE} on http://127.0.0.1:{port}/  " + ("REPLAY (fixtures, mock walker) " if REPLAY else "") +
          f"settings {sensors.settings_file().name}; "
          f"servo bus: {servo}; IMU reader: {'on request' if hub.imu_enabled else 'off'}; no motion commands", flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", access_log=False, ws="websockets-sansio")
    finally:
        instance.release()


if __name__ == "__main__":
    main()
