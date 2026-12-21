"""Body pitch / roll for the dashboard's 3D robot view, from the mounted ISM330DHCX (SPI0 CE0), read by the hub ONLY
while no walker runs. Read-only, display only; nothing here commands the robot.

Calibration: the walker's own hardware_config.json `imu.sensor_to_robot` (rows = robot x forward, y left, z up in
sensor axes; frame_verified). Convention = the walker's pitch_roll_deg (ppo_suspended_test.py):
    down = -(R @ a) / |a|        pitch = atan2(down_x, -down_z)  (+ = leaning FORWARD / nose down)
                                 roll  = atan2(-down_y, -down_z) (+ = right side down)
The accelerometer gives tilt only while the robot is still: each estimate says whether the window was still
(|a| within 1 +- 0.08 g and every axis std < 0.02 g, the walker's start-up rule).

Ownership: takes the shared bluebot 'IMU' device lock (the walker's ISM330 reader takes the same lock and refuses if
it is held). The walker claims the servo bus BEFORE it opens the IMU. Invariant: this reader holds the IMU only while
the hub's own servo telemetry holds the servo-bus lock. The telemetry calls allow() after it takes the bus and
yield_now() before it lets the bus go (yield_now waits until the IMU is closed), so by the time any walker gets the
bus, the IMU is free. With no hub-held bus (no servo_port, bus error, walker running) this reader never opens the IMU.
While a walker runs, its own status file carries the pitch / roll (agent bridge).
"""
import collections
import json
import math
import struct
import threading
import time
from pathlib import Path

import numpy as np

import devices

SPI_DEVICE = "/dev/spidev0.0"
WHO_AM_I = 0x6B
CTRL1_XL, CTRL3_C, STATUS, OUTX_L_A = 0x10, 0x12, 0x1E, 0x28
XL_104HZ_4G = 0x48          # accelerometer ODR 104 Hz, +-4 g (the gyro is left as it was)
A_LSB_G = 0.000122
WINDOW_S = 0.5
STILL_STD_G, NORM_TOL_G = 0.02, 0.08


def load_mount(walker_dir):
    """(R, note) from the walker's hardware_config.json, or (None, why)."""
    path = Path(walker_dir) / "hardware_config.json"
    try:
        imu = json.loads(path.read_text())["imu"]
        R = np.array(imu["sensor_to_robot"], float)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, f"IMU mounting calibration not readable ({path}: {exc})"
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0:
        return None, f"{path.name} imu.sensor_to_robot is not a proper rotation"
    if not imu.get("frame_verified"):
        return None, f"{path.name}: imu.frame_verified is not true"
    date = (imu.get("verification") or {}).get("date")
    return R, f"{path} imu.sensor_to_robot (verified {date or '?'})"


def pitch_roll(R, accel_sensor):
    a = np.asarray(accel_sensor, float)
    down = -(R @ a) / np.linalg.norm(a)
    return math.degrees(math.atan2(down[0], -down[2])), math.degrees(math.atan2(-down[1], -down[2])), down


class BodyTilt(threading.Thread):
    def __init__(self, walker_dir, enabled=True, off_why=None):
        super().__init__(daemon=True, name="body-tilt")
        self.enabled, self.off_why = enabled, off_why
        self.R, self.mount_note = load_mount(walker_dir)
        self.state, self.why = "starting", None
        self.latest = None                    # {pitch_deg, roll_deg, down, still, norm_g, std_g, ts, mono}
        self.stop_event = threading.Event()
        self.release = threading.Event()      # yield_now(): close at once
        self.closed = threading.Event()
        self.closed.set()
        self.gate = threading.Lock()          # allow / yield_now vs. opening the IMU
        self.permit = False                   # True only while the hub's telemetry holds the servo bus

    def allow(self):
        """The hub's telemetry now holds the servo bus: the IMU may be read."""
        with self.gate:
            self.permit = True
            self.release.clear()

    def yield_now(self, timeout=2.0):
        """Called by the servo telemetry BEFORE it releases the bus: forbid opening and wait until the IMU is closed."""
        with self.gate:
            self.permit = False
            self.release.set()
        return self.closed.wait(timeout)

    def _walker_wants(self):
        """Who wants the IMU: the walker (asks for the servo bus) or a tool that asks for the IMU itself
        (agent_data_sim.py writes 'IMU.request' while it records headings). None if nobody."""
        return devices.claim_request("servo bus") or devices.claim_request("IMU")

    def run(self):
        while not self.stop_event.is_set():
            if not self.enabled:
                self.state, self.why = "off", self.off_why or "body_tilt_from_imu is false in the settings"
            elif self.R is None:
                self.state, self.why = "uncalibrated", self.mount_note
            elif (who := self._walker_wants()):
                self.state, self.why = "walker", f"IMU handed over to {who}"
            elif not self.permit:
                self.state, self.why = "no_bus", ("the hub does not hold the servo bus (walker running, or bus not "
                                                  "readable), so it leaves the IMU closed")
            else:
                try:
                    self._read()
                except devices.DeviceBusy as exc:
                    self.state, self.why = "busy", str(exc)
                except Exception as exc:  # noqa: BLE001 - shown on the dashboard, retried
                    self.state, self.why = "error", f"{type(exc).__name__}: {exc}"
            self.stop_event.wait(1.0)

    def _read(self):
        import spidev
        with self.gate:
            if not self.permit:
                return
            own = devices.acquire("IMU", SPI_DEVICE, "Blue-Bot hub body tilt (display only; released for the walker)")
            self.closed.clear()
        spi = None
        saved = None
        try:
            spi = spidev.SpiDev()
            spi.open(0, 0)
            spi.mode, spi.max_speed_hz = 0, 1_000_000
            rd = lambda reg, n=1: bytes(spi.xfer2([reg | 0x80] + [0] * n)[1:])   # noqa: E731
            who = rd(0x0F)[0]
            if who != WHO_AM_I:
                raise RuntimeError(f"WHO_AM_I {who:#04x}, expected {WHO_AM_I:#04x}")
            saved = {r: rd(r)[0] for r in (CTRL3_C, CTRL1_XL)}
            spi.xfer2([CTRL3_C, saved[CTRL3_C] | 0x44])
            spi.xfer2([CTRL1_XL, XL_104HZ_4G])
            time.sleep(0.05)
            buf = collections.deque()
            last_pub = 0.0
            self.state, self.why = "live", None
            while not (self.stop_event.is_set() or self.release.is_set() or not self.permit):
                if self._walker_wants():
                    break
                if rd(STATUS)[0] & 1:
                    a = np.array(struct.unpack("<3h", rd(OUTX_L_A, 6)), float) * A_LSB_G
                    now = time.monotonic()
                    buf.append((now, a))
                    while buf and buf[0][0] < now - WINDOW_S:
                        buf.popleft()
                    if now - last_pub >= 0.1 and len(buf) >= 10:
                        last_pub = now
                        A = np.array([x[1] for x in buf])
                        mean, std = A.mean(0), float(A.std(0).max())
                        norm = float(np.linalg.norm(mean))
                        p, r, down = pitch_roll(self.R, mean)
                        self.latest = {"pitch_deg": round(p, 2), "roll_deg": round(r, 2), "down_robot": [round(float(v), 4) for v in down],
                                       "still": std < STILL_STD_G and abs(norm - 1) < NORM_TOL_G, "norm_g": round(norm, 3),
                                       "std_g": round(std, 4), "samples": len(buf), "ts": time.time(), "mono": now}
                time.sleep(0.008)
        finally:
            try:
                if spi is not None:
                    if saved:
                        for reg, val in saved.items():
                            spi.xfer2([reg, val])
                    spi.close()
            finally:
                own.release()
                self.closed.set()
                self.state = "walker" if self._walker_wants() else ("starting" if self.permit else "no_bus")

    def snapshot(self):
        """For the hub status: the IMU estimate if fresh, else state + why."""
        L = self.latest
        age = None if L is None else time.monotonic() - L["mono"]
        fresh = L is not None and age < 1.0 and self.state == "live"
        return {"state": self.state, "why": self.why, "fresh": fresh, "age_s": None if age is None else round(age, 2),
                **({k: L[k] for k in ("pitch_deg", "roll_deg", "still", "norm_g", "std_g", "down_robot")} if fresh else {}),
                "calibration": self.mount_note if self.R is not None else None,
                "source": "mounted ISM330DHCX accelerometer, read by the hub while the walker is stopped"}
