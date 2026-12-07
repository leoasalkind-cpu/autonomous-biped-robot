"""ISM330DHCX on SPI0 CE0 (/dev/spidev0.0): drop-in replacement for hardware_pi.IMUReader (the removed BNO055).

read() returns exactly what the BNO055 reader returned, in the same units, so ImuFilter, the freshness rule, the tilt /
gyro / heading stops, homing's IMU checks and the watchdogs are unchanged:
    gravity  (3,) m/s^2, SENSOR frame, pointing UP (the BNO055 'gravity' convention; downstream: grav = -R g / |g|)
    gyro     (3,) rad/s, SENSOR frame, bias removed
    euler    (heading_deg, 0, 0): heading CLOCKWISE-positive in [0, 360) like the BNO055 compass (hardware_config
             yaw_sign -1 turns it into CCW yaw); integrated from the gyro about the estimated up direction
    cal      (3, 3, 3, 3) placeholder when requested (the BNO055 calibration status has no equivalent)

The BNO055 fused gravity internally; this chip gives raw acceleration, so gravity is a complementary filter:
the up direction is propagated with the gyro every sample and pulled toward the measured acceleration direction with
time constant TAU_S, only while |a| is within ACC_TRUST_G of 1 g (impacts / swing accelerations are not trusted).

Fail-safe behaviour (every failure raises -> the caller counts a read error and the sample goes stale):
  * single SPI reader: takes the shared bluebot 'IMU' device lock and refuses if any other process has the device open
  * WHO_AM_I must be 0x6b
  * startup bias: 1.0 s of samples must be still (else RuntimeError; nothing can arm)
  * no new sample within FRESH_S (data-ready) -> RuntimeError
  * saturated axis -> RuntimeError
  * the same raw 12 bytes FROZEN_N times in a row (frozen sensor) -> RuntimeError
The chip's rate / range registers are restored when the reader is closed.
"""
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

SPI_DEV = '/dev/spidev0.0'
WHO_AM_I = 0x6B
CTRL1_XL, CTRL2_G, CTRL3_C, STATUS, OUTX_L_G = 0x10, 0x11, 0x12, 0x1E, 0x22
XL_208HZ_4G = 0x58        # ODR 208 Hz, +-4 g
G_208HZ_1000DPS = 0x58    # ODR 208 Hz, +-1000 dps
A_LSB_G = 0.000122        # g / LSB at +-4 g
G_LSB_DPS = 0.035         # dps / LSB at +-1000 dps
G0 = 9.80665
FRESH_S = 0.050           # same 50 ms rule as the controller (safety.imu_max_age_s)
TAU_S = 0.5               # complementary-filter time constant toward the accelerometer
ACC_TRUST_G = 0.15        # accelerometer used for correction only while | |a| - 1 g | < this
FROZEN_N = 5
BIAS_S = 1.0


def _devices():
    p = Path.home() / 'bluebot-peripherals'
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
    import devices
    return devices


class ISM330Reader:
    def __init__(self, device=SPI_DEV, bias_seconds=BIAS_S):
        import spidev
        bus, cs = (int(x) for x in os.path.basename(device).replace('spidev', '').split('.'))
        self.bus_info = {'kind': 'spi', 'dev': device, 'chip': 'ISM330DHCX', 'odr_hz': 208, 'accel_range_g': 4,
                         'gyro_range_dps': 1000, 'gravity': f'complementary filter tau {TAU_S} s', 'reason': 'hardware_config imu.driver'}
        self.own = _devices().acquire('IMU', device, 'BlueBot walking controller (ISM330DHCX)')
        try:
            self.spi = spidev.SpiDev()
            self.spi.open(bus, cs)
            self.spi.mode, self.spi.max_speed_hz = 0, 4_000_000
            who = self._rd(0x0F)[0]
            if who != WHO_AM_I:
                raise RuntimeError(f'IMU WHO_AM_I {who:#04x}, expected {WHO_AM_I:#04x} (ISM330DHCX)')
            self.saved = {r: self._rd(r)[0] for r in (CTRL3_C, CTRL1_XL, CTRL2_G)}
            for r, v in ((CTRL3_C, self.saved[CTRL3_C] | 0x44), (CTRL1_XL, XL_208HZ_4G), (CTRL2_G, G_208HZ_1000DPS)):
                self.spi.xfer2([r, v])
            time.sleep(0.1)
            self.bus_info['ctrl_readback'] = {'CTRL1_XL': hex(self._rd(CTRL1_XL)[0]), 'CTRL2_G': hex(self._rd(CTRL2_G)[0]),
                                              'CTRL3_C': hex(self._rd(CTRL3_C)[0])}
            self._last_raw, self._same = None, 0
            self.last_parts_ms = None
            self._startup(bias_seconds)
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ low level
    def _rd(self, reg, n=1):
        return bytes(self.spi.xfer2([reg | 0x80] + [0] * n)[1:])

    def _sample(self):
        t0 = time.monotonic()
        while True:
            if self._rd(STATUS)[0] & 3 == 3:
                raw = self._rd(OUTX_L_G, 12)
                break
            if time.monotonic() - t0 > FRESH_S:
                raise RuntimeError(f'IMU: no new sample within {FRESH_S * 1000:.0f} ms')
            time.sleep(0.0005)
        v = struct.unpack('<6h', raw)
        if max(map(abs, v)) >= 32760:
            raise RuntimeError('IMU saturated')
        if raw == self._last_raw:
            self._same += 1
            if self._same >= FROZEN_N:
                raise RuntimeError('IMU frozen: identical raw samples')
        else:
            self._same = 0
        self._last_raw = raw
        return time.monotonic(), np.radians(np.array(v[:3]) * G_LSB_DPS), np.array(v[3:]) * A_LSB_G

    def _startup(self, seconds):
        S, t_end = [], time.monotonic() + seconds
        while time.monotonic() < t_end:
            S.append(self._sample())
        w = np.array([s[1] for s in S])
        a = np.array([s[2] for s in S])
        dev = np.degrees(w - w.mean(0))
        gdev, astd, anorm = float(np.linalg.norm(dev, axis=1).max()), a.std(0), float(np.linalg.norm(a.mean(0)))
        if gdev > 4 or astd.max() > 0.02 or abs(anorm - 1) > 0.08:      # thresholds unchanged; the message now names the cause
            k = int(np.argmax(np.linalg.norm(dev, axis=1)))
            raise RuntimeError('IMU start-up: movement detected while measuring gyro bias - hold the robot still and retry '
                               f'[gyro max deviation {gdev:.2f} dps (limit 4.0; largest on sensor {"xyz"[int(np.argmax(np.abs(dev[k])))]}), '
                               f'accel std x/y/z {astd[0]:.4f}/{astd[1]:.4f}/{astd[2]:.4f} g (limit 0.02), '
                               f'accel norm {anorm:.3f} g (limit 1 +- 0.08)]')
        self.bias = w.mean(0)
        self.up = a.mean(0) / np.linalg.norm(a.mean(0))
        self.heading_cw_deg = 0.0
        self.t = S[-1][0]
        self.startup = {'chip_rate_hz_measured': round((len(S) - 1) / (S[-1][0] - S[0][0]), 1), 'bias_dps': np.degrees(self.bias).round(3).tolist(), 'accel_norm_g': round(float(np.linalg.norm(a.mean(0))), 4),
                        'samples': len(S)}

    # ------------------------------------------------------------------ BNO055-compatible interface
    def read(self, with_calibration=True, with_euler=True):
        pc = time.perf_counter
        t0 = pc()
        t, w, a = self._sample()
        t1 = pc()
        w = w - self.bias
        dt = min(max(t - self.t, 0.0), FRESH_S)
        self.t = t
        # up is fixed in the world, so in the body frame it rotates by -w: up <- up - (w x up) dt
        self.up = self.up - np.cross(w, self.up) * dt
        an = float(np.linalg.norm(a))
        if abs(an - 1.0) < ACC_TRUST_G:
            k = dt / (TAU_S + dt)
            self.up = self.up + k * (a / an - self.up)
        self.up /= np.linalg.norm(self.up)
        self.heading_cw_deg = (self.heading_cw_deg - math.degrees(float(w @ self.up)) * dt) % 360.0
        self.last_parts_ms = [round(1000 * (t1 - t0), 2), 0.0, 0.0, None]
        g = tuple(float(x) for x in self.up * G0)
        e = (self.heading_cw_deg, 0.0, 0.0) if with_euler else None
        return g, tuple(float(x) for x in w), e, ((3, 3, 3, 3) if with_calibration else None)

    def close(self):
        try:
            if getattr(self, 'saved', None):
                for r, v in self.saved.items():
                    self.spi.xfer2([r, v])
        finally:
            if getattr(self, 'spi', None):
                self.spi.close()
            if getattr(self, 'own', None):
                self.own.release()
                self.own = None
