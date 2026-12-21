"""Relative heading from a continuously sampled ISM330DHCX on SPI0 CE0."""
import atexit
import math
import struct
import threading
import time
from contextlib import closing

import numpy as np
from scipy.spatial.transform import Rotation

from devices import owned

SPI_DEVICE = "/dev/spidev0.0"

_lock = threading.Lock()
_worker = None


def reading(spi, register, size=1):
    return bytes(spi.xfer2([register | 0x80] + [0] * size)[1:])


def sample(spi):
    deadline = time.monotonic() + 0.05
    while time.monotonic() < deadline:
        if reading(spi, 0x1e)[0] & 3 == 3:
            raw = struct.unpack("<6h", reading(spi, 0x22, 12))
            if max(map(abs, raw)) >= 32760:
                raise RuntimeError("IMU saturated. Hold still and re-zero.")
            return time.monotonic(), np.array(raw[:3]) * 0.00875, np.array(raw[3:]) * 0.000061
        time.sleep(0.0015)
    raise RuntimeError("No fresh IMU sample within 50 ms.")


class Heading:
    def __init__(self, axis):
        self.axis = axis
        self.ready = threading.Event()
        self.stop = threading.Event()
        self.state = threading.Lock()
        self.result = None
        self.error = None
        self.created = time.time()
        self.gap_max = 0.0  # longest interval between gyro samples, seconds
        self.samples = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        try:
            self.track()
        except Exception as exc:
            with self.state:
                self.error = str(exc)
        finally:
            self.ready.set()

    def track(self):
        import spidev
        axis = self.axis
        if axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            raise ValueError("forward_axis must be +x, -x, +y, -y, +z or -z.")
        forward = np.eye(3)["xyz".index(axis[1])] * (1 if axis[0] == "+" else -1)
        with owned("IMU", SPI_DEVICE, "IMU heading"), closing(spidev.SpiDev()) as spi:
            spi.open(0, 0)
            spi.mode = 0
            spi.max_speed_hz = 1000000
            identity = reading(spi, 0x0f)[0]
            if identity != 0x6b:
                raise RuntimeError(f"Expected ISM330DHCX ID 0x6b, read {identity:#04x}.")
            # BDU and register increment. 52 Hz, ±2 g and ±250 deg/s.
            saved = {reg: reading(spi, reg)[0] for reg in (0x12, 0x10, 0x11)}
            try:
                for reg, value in ((0x12, saved[0x12] | 0x44), (0x10, 0x30), (0x11, 0x30)):
                    spi.xfer2([reg, value])
                time.sleep(0.1)
                samples = [sample(spi) for _ in range(64)]
                rates = np.array([s[1] for s in samples])
                accel = np.array([s[2] for s in samples])
                if (np.max(np.linalg.norm(rates, axis=1)) > 4 or rates.std(axis=0).max() > 0.35
                        or accel.std(axis=0).max() > 0.02 or abs(np.linalg.norm(accel.mean(axis=0)) - 1) > 0.08):
                    raise RuntimeError("Calibration detected movement. Hold still and re-zero.")
                bias = rates.mean(axis=0)
                up = accel.mean(axis=0)
                up /= np.linalg.norm(up)
                left = np.cross(up, forward)
                if np.linalg.norm(left) < 0.5:
                    raise ValueError("Configured forward_axis points vertically. Check the board mounting.")
                left /= np.linalg.norm(left)
                rotation = Rotation.from_matrix(np.stack((np.cross(left, up), left, up)))
                previous, old_rate, _ = samples[-1]
                began = previous
                while not self.stop.is_set():
                    now, rate, _ = sample(spi)
                    dt = now - previous
                    if dt > 0.05:
                        raise RuntimeError("IMU sampling gap exceeded 50 ms. Re-zero while stationary.")
                    self.gap_max = max(self.gap_max, dt)
                    self.samples += 1
                    step = np.deg2rad((old_rate + rate) * 0.5 - bias) * dt
                    rotation = rotation * Rotation.from_rotvec(step)
                    x, y, _ = rotation.apply(forward)
                    yaw = math.degrees(math.atan2(y, x)) if math.hypot(x, y) >= 0.2 else None
                    with self.state:
                        self.result = (now, yaw, now - began)
                    self.ready.set()
                    previous, old_rate = now, rate
            finally:
                for reg, value in saved.items():
                    spi.xfer2([reg, value])


def get_heading(axis, reset_reference):
    """Get robot forward yaw relative to its stationary starting pose. Positive means left.
    Hold still for the first call or when resetting. Keep this Python process running between calls.
    """
    global _worker
    with _lock:
        if _worker and reset_reference:
            _worker.stop.set()
            _worker.thread.join(4)
            if _worker.thread.is_alive():
                raise RuntimeError("IMU thread still shutting down. Retry in a moment.")
            _worker = None
        if _worker is None:
            _worker = Heading(axis)
            _worker.thread.start()
        if not _worker.ready.wait(5):
            raise TimeoutError("IMU calibration timed out.")
        with _worker.state:
            if _worker.error:
                raise RuntimeError(f"{_worker.error} Retry with reset_reference=true after correcting the cause.")
            when, yaw, age = _worker.result
        if time.monotonic() - when > 0.05:
            raise RuntimeError("Latest heading is stale.")
        if yaw is None:
            raise RuntimeError("Robot forward axis is nearly vertical. Horizontal heading is undefined.")
        return {"heading_deg": round(yaw, 2), "positive": "left", "reference": "front at calibration",
                "reference_age_s": round(age, 2)}


def peek():
    """Heading state for displays. Never starts, zeroes or resets the IMU."""
    with _lock:
        worker = _worker
    if worker is None:
        return {"state": "not_initialized"}
    with worker.state:
        error, result = worker.error, worker.result
    info = {"zeroed_at": worker.created, "longest_gap_s": round(worker.gap_max, 4), "samples": worker.samples}
    if error:
        return {"state": "error", "error": error, **info}
    if result is None:
        return {"state": "calibrating", **info}
    when, yaw, age = result
    sample_age = time.monotonic() - when
    return {"state": "ok" if sample_age <= 0.05 else "stale", "heading_deg": None if yaw is None else round(yaw, 2),
            "reference_age_s": round(age + sample_age, 2), "sample_age_s": round(sample_age, 3), **info}


@atexit.register
def stop_heading():
    with _lock:
        if _worker is not None:
            _worker.stop.set()
            _worker.thread.join(3)
