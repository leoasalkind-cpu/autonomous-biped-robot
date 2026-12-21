"""Read-only servo telemetry thread owned by the hub.

While no walker runs, this thread owns the servo bus (servo_port in the hub's settings) and only ever
sends the three read commands in servobus.py. It polls all positions about 10 times a second and
temperature/voltage every ~2 s, converts positions to MuJoCo hinge angles using servo_calibration.json,
and keeps each joint's last reading when a servo stops replying. It never moves, loads, unloads or
configures a servo.

Hand-over: the V19 walker (agent bridge v2) writes '<lock dir>/servo bus.request' and waits for the
'servo bus' flock before it opens the port. Between servo polls this thread sees the request, closes the
port and then releases the lock, so the two never have the port open together. While the walker owns the
bus, the same rows are filled from the walker's own samples (servo_status.json, written by the walker's
agent bridge); the hub takes the bus back only after the walker has exited and released the lock.
"""
import json
import math
import os
import threading
import time
from pathlib import Path

import servobus

ROOT = Path(__file__).resolve().parent
CALIBRATION = ROOT / "servo_calibration.json"
# Dashboard-only display corrections (radians, subtracted from the calibrated angle). The walking
# calibration and the raw readings are never changed; see servo_dashboard_corrections.json.
CORRECTIONS = ROOT / "servo_dashboard_corrections.json"
POSITION_HZ = 10
HEALTH_EVERY_S = 2.0
FRESH_S = 0.5             # joint angle older than this is stale
NO_RESPONSE_AFTER = 3     # consecutive failures before a servo is "No response"
RETRY_SILENT_S = 1.0      # poll unresponsive servos at most this often
RETRY_BUS_S = 2.0         # while someone else owns the bus: how often to try to take it back
FEED_EVERY_S = 0.2        # walker feed (servo_status.json) poll period
FEED_STALE_S = 2.0        # walker feed file older than this: the walker is not publishing


FRAME = {}


def load_calibration():
    try:
        data = json.loads(CALIBRATION.read_text())
        FRAME.clear()
        FRAME.update(data.get("frame") or {})
        return {int(k): v for k, v in data["servos"].items()}, None
    except FileNotFoundError:
        return {}, "servo_calibration.json missing; showing raw readings only"
    except (OSError, ValueError, KeyError) as exc:
        return {}, f"servo_calibration.json unreadable: {exc}"


class Telemetry(threading.Thread):
    def __init__(self, port, ids=range(1, 9), on_update=lambda: None, feed_path=None, guard=None,
                 after_acquire=None, before_release=None):
        super().__init__(daemon=True, name="servo-telemetry")
        self.port = port
        self.ids = list(ids)
        self.on_update = on_update
        self.stop_event = threading.Event()
        # starting | live | no_response | error | disabled | stopped | walker (fed by the walker) | busy (other owner)
        self.state = "starting"
        self.error = None
        self.servos = {sid: {"id": sid, "raw": None, "deg": None, "pos_ts": None, "temp_c": None, "volt_v": None,
                             "temp_ts": None, "volt_ts": None, "fails": 0, "last_try": 0.0, "error": None,
                             "source": None} for sid in self.ids}
        self.feed_path = feed_path
        self.guard = guard            # callable -> None if the hub may open the bus, else the reason it may not
        self.feed = None              # last walker feed meta: pid, fake, age
        self.owner = None             # who reads the bus now (text for the dashboard)
        self.handover = None          # last hand-over to the walker: {"to", "ts", "closed_in_s"}
        self.calibration, self.calibration_error = load_calibration()
        self.calibration_mtime = None
        self.corrections, self.corrections_mtime = {}, None
        self.cycle_hz = 0.0
        self.seq = 0
        self.run_id = time.time()       # distinguishes hub runs; seq restarts at 0 on every run
        self.ownership = None
        # hooks around holding the bus (the hub's body-tilt IMU reader may run only while the hub holds the bus)
        self.after_acquire, self.before_release = after_acquire, before_release

    def stop(self):
        self.stop_event.set()

    # ---------------------------------------------------------------- thread

    def run(self):
        import devices
        while not self.stop_event.is_set():
            busy = None
            refused = self.guard() if (self.port and self.guard) else None
            if refused:
                busy = refused
            elif self.port and devices.claim_request("servo bus") is None:
                try:
                    self.ownership = devices.acquire("servo bus", self.port, "Blue-Bot hub read-only telemetry "
                                                     "(hands the bus to the walker on request)")
                    with servobus.open_bus(self.port) as link:
                        self.error, self.owner = None, "hub (read-only telemetry)"
                        if self.after_acquire:
                            self.after_acquire()
                        self._loop(link)
                    # the port is closed here; the lock is released just below, only after the close
                except devices.DeviceBusy as exc:
                    busy = str(exc)
                except Exception as exc:
                    self.state = "error"
                    self.error = {"ts": time.time(), "error": f"{exc} (servo_port {self.port})"}
                finally:
                    if self.ownership:
                        if self.before_release:
                            try:
                                self.before_release()     # e.g. close the IMU before a walker can get the bus
                            except Exception:
                                pass
                        self.ownership.release()
                        self.ownership = None
                        if self.handover and self.handover.get("closed_in_s") is None:
                            self.handover["closed_in_s"] = round(time.time() - self.handover["ts"], 3)
            elif self.port:
                busy = f"servo bus requested by {devices.claim_request('servo bus') or 'another process'}"
            # someone else owns the bus (or none is configured): follow the walker's feed, retry the bus later
            end = time.monotonic() + RETRY_BUS_S
            while not self.stop_event.is_set() and time.monotonic() < end:
                fresh = self._ingest_feed()
                if fresh:
                    self.state, self.error = "walker", None
                    self.owner = "V19 walker (its own samples via the agent bridge)" + (" — FAKE walker" if self.feed.get("fake") else "")
                elif busy:
                    self.state = "busy"
                    self.owner = busy
                    self.error = {"ts": time.time(), "error": f"{busy}; no walker servo feed"}
                elif not self.port:
                    self.state, self.owner = "disabled", None
                    self.error = {"ts": time.time(), "error": "servo_port not set and no walker servo feed: servo bus not read"}
                self.on_update()
                if self.port and not busy and self.state != "walker":
                    break                         # bus free (error case): retry after one short wait
                self.stop_event.wait(FEED_EVERY_S)
            if self.port and not busy and self.state == "error":
                self.stop_event.wait(RETRY_BUS_S)
        self.state = "stopped"

    def _ingest_feed(self):
        """Copy the walker's newest samples (servo_status.json) into the rows. True if the feed is live."""
        if not self.feed_path:
            return False
        try:
            from pathlib import Path as _P
            d = json.loads(_P(self.feed_path).read_text())
            pid, wall, mono = int(d["pid"]), float(d["wall_ts"]), float(d["mono"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        alive = os.path.exists(f"/proc/{pid}")
        age = time.time() - wall
        self.feed = {"pid": pid, "alive": alive, "fake": bool(d.get("fake")), "age_s": round(age, 2),
                     "source": d.get("source"), "path": str(self.feed_path)}
        if not alive or age > FEED_STALE_S:
            return False

        def to_wall(stamp):
            return None if stamp is None else wall - (mono - float(stamp))
        for key, smp in (d.get("servos") or {}).items():
            try:
                sid = int(key)
            except ValueError:
                continue
            servo = self.servos.get(sid)
            if servo is None:
                continue
            pos_ts, temp_ts, volt_ts = to_wall(smp.get("pos_mono")), to_wall(smp.get("temp_mono")), to_wall(smp.get("vin_mono"))
            if smp.get("counts") is not None and pos_ts and (servo["pos_ts"] or 0) < pos_ts:
                raw = int(smp["counts"])
                servo.update(raw=raw, deg=round(raw * servobus.DEG_PER_UNIT, 2), pos_ts=pos_ts, fails=0, error=None)
            if smp.get("temp_c") is not None and temp_ts and (servo["temp_ts"] or 0) < temp_ts:
                servo.update(temp_c=float(smp["temp_c"]), temp_ts=temp_ts)
            if smp.get("vin_v") is not None and volt_ts and (servo["volt_ts"] or 0) < volt_ts:
                servo.update(volt_v=round(float(smp["vin_v"]), 3), volt_ts=volt_ts)
            servo["source"] = "walker"
        self.seq += 1
        return True

    def _loop(self, link):
        period = 1 / POSITION_HZ
        health_index = 0
        last_health = 0.0
        import devices
        while not self.stop_event.is_set():
            who = devices.claim_request("servo bus")
            if who:                               # the walker wants the bus: close the port now (run() then unlocks)
                self.handover = {"to": who, "ts": time.time(), "closed_in_s": None}
                self.state, self.owner = "busy", f"handing over to {who}"
                return
            started = time.monotonic()
            self._reload_calibration()
            for sid in self.ids:
                self._poll_position(link, sid, started)
            if started - last_health >= HEALTH_EVERY_S / len(self.ids):
                last_health = started
                self._poll_health(link, self.ids[health_index % len(self.ids)])
                health_index += 1
            responding = [s for s in self.servos.values() if s["fails"] < NO_RESPONSE_AFTER and s["pos_ts"]]
            self.state = "live" if responding else "no_response"
            self.seq += 1
            self.on_update()
            elapsed = time.monotonic() - started
            self.cycle_hz = round(1 / max(elapsed, period), 1)
            self.stop_event.wait(max(0.0, period - elapsed))

    def _poll_position(self, link, sid, now):
        servo = self.servos[sid]
        if servo["fails"] >= NO_RESPONSE_AFTER and now - servo["last_try"] < RETRY_SILENT_S:
            return
        servo["last_try"] = now
        try:
            raw = servobus.position_units(link, sid)
        except servobus.NoResponse as exc:
            servo["fails"] += 1
            servo["error"] = str(exc)
            return
        servo.update(raw=raw, deg=round(raw * servobus.DEG_PER_UNIT, 2), pos_ts=time.time(), fails=0, error=None,
                     source="hub")

    def _poll_health(self, link, sid):
        servo = self.servos[sid]
        if servo["fails"] >= NO_RESPONSE_AFTER:
            return
        try:
            volts = servobus.voltage_v(link, sid)
            volt_ts = time.time()
            temp = servobus.temperature_c(link, sid)
        except servobus.NoResponse as exc:
            servo["error"] = str(exc)
            return
        servo.update(volt_v=volts, volt_ts=volt_ts, temp_c=float(temp), temp_ts=time.time(), source="hub")

    def _reload_calibration(self):
        try:
            mtime = CALIBRATION.stat().st_mtime
        except OSError:
            mtime = None
        if mtime != self.calibration_mtime:
            self.calibration_mtime = mtime
            self.calibration, self.calibration_error = load_calibration()
        try:
            cmtime = CORRECTIONS.stat().st_mtime
        except OSError:
            cmtime = None
        if cmtime != self.corrections_mtime:
            self.corrections_mtime = cmtime
            try:
                data = json.loads(CORRECTIONS.read_text()) if cmtime else {}
                self.corrections = {k: float(v["offset_rad"]) for k, v in data.get("joints", {}).items()}
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.corrections = {}
                self.calibration_error = f"servo_dashboard_corrections.json unreadable, ignored: {exc}"

    # ---------------------------------------------------------------- views

    def snapshot(self):
        """Rows for the health table and joint angles for the 3D view."""
        now = time.time()
        rows, joints = [], {}
        for sid in self.ids:
            s = dict(self.servos[sid])
            cal = self.calibration.get(sid, {})
            age = None if s["pos_ts"] is None else now - s["pos_ts"]
            if self.state in ("disabled", "error", "starting", "busy"):
                status = self.state
            elif s["pos_ts"] is None or s["fails"] >= NO_RESPONSE_AFTER:
                status = "no_response"
            elif age > FRESH_S:
                status = "stale"
            else:
                status = "ok"
            angle = None
            issues = []
            if not cal:
                issues.append("no calibration entry")
            else:
                if cal.get("neutral_counts") is None and cal.get("zero_deg") is None:
                    issues.append("neutral missing")
                if cal.get("sign") not in (1, -1):
                    issues.append("sign unverified")
                if s["raw"] is not None and not issues:
                    if cal.get("neutral_counts") is not None:
                        # Imported formula: sign * (counts - neutral_counts) * 0.24 deg, plus the neutral's qpos.
                        angle = (cal["sign"] * math.radians((s["raw"] - cal["neutral_counts"]) * servobus.DEG_PER_UNIT)
                                 + cal.get("neutral_qpos_rad", 0.0))
                    else:
                        angle = cal["sign"] * math.radians(s["deg"] - cal["zero_deg"])
            joint = cal.get("joint")
            calibrated = angle
            correction = self.corrections.get(joint, 0.0) if joint else 0.0
            if angle is not None:
                angle -= correction
            row = {"device": f"HTD-35H ID {sid}", "joint": f"{cal.get('servo_name', '?')} → model {joint or '?'}",
                   "id": sid, "mujoco_joint": joint, "raw": s["raw"], "measured_deg": s["deg"],
                   "physical_name": cal.get("servo_name"), "source": s["source"],
                   "temperature_c": s["temp_c"], "supply_voltage_v": s["volt_v"], "current_a": None, "power_w": None,
                   "temperature_ts": s["temp_ts"], "voltage_ts": s["volt_ts"],
                   "status": status, "ts": s["pos_ts"],
                   "health_ts": max([t for t in (s["temp_ts"], s["volt_ts"]) if t] or [None]) if (s["temp_ts"] or s["volt_ts"]) else None,
                   "angle_rad": None if angle is None else round(angle, 4),
                   "calibrated_angle_rad": None if calibrated is None else round(calibrated, 4),
                   "dashboard_correction_rad": round(correction, 4),
                   "calibration": ", ".join(issues) if issues else ("verified" if cal.get("verified") else "provisional"),
                   "neutral_counts": cal.get("neutral_counts"), "sign": cal.get("sign"),
                   "physical_joint": cal.get("physical_joint"), "flags": cal.get("flags", []),
                   "animate": bool(cal.get("animate")) and angle is not None,
                   "detail": s["error"] if status == "no_response" else None}
            rows.append(row)
            if joint and row["animate"]:
                joints[joint] = {"angle_rad": row["angle_rad"], "status": status, "ts": s["pos_ts"],
                                 "verified": bool(cal.get("verified"))}
        all_measured = (len(joints) == len(self.ids)
                        and all(j["status"] == "ok" and j["verified"] for j in joints.values()))
        return {"state": self.state, "error": self.error, "cycle_hz": self.cycle_hz, "rows": rows, "joints": joints,
                "pose": "measured" if all_measured else "partial" if joints else "reference",
                "calibration_error": self.calibration_error, "seq": self.seq, "run_id": self.run_id,
                "frame": dict(FRAME), "owner": self.owner, "feed": self.feed, "handover": self.handover}
