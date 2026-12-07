"""Sensor sources for the dry-run. Each returns, per tick:
    imu    = {'stamp', 'gravity_robot'[3] (unit, upright [0,0,-1]), 'gyro_robot'[3] rad/s, 'yaw' rad CCW+}
    servos = [ {'stamp', 'counts', 'temp_c', 'vin_v'} or None ]  in PHYSICAL joint order

MockSensors : synthetic robot (standing crouch, or following the proposed targets like a lagging servo) with
              0.24 deg quantisation and IMU noise - for testing the pipeline without hardware.
PiSensors   : the Pi's verified BNO055 / HTD-35H readers (hardware_pi.py), READ-ONLY via TransmitGuard.

IMU frame conversion (both sources): gravity_robot = -R_sr @ g_sensor / |g_sensor| (BNO055 reports the gravity
vector pointing UP as +9.8 m/s^2 on the axis facing up), gyro_robot = R_sr @ gyro_sensor (rad/s),
yaw = yaw_sign * heading. R_sr (sensor -> robot) and the signs come from hardware_config.json and MUST be
confirmed with the --imu-check mode (tilt the robot by hand, compare with the printed expectations).
"""
import math
import time

import numpy as np


# Expected robot-frame signs, DERIVED FROM THE MUJOCO MODEL (tests/test_against_sim.py re-derives and checks them).
# Robot frame: x forward (toes), y toward the PHYSICAL LEFT leg (servo IDs 5-8), z up; right-handed.
EXPECTED_SIGNS = {
    'upright': 'gravity ~ [0, 0, -1] (standing in the home crouch on a level floor)',
    'nose_down': 'gravity x > 0; gyro y > 0 while pitching down',
    'left_side_down': 'gravity y > 0; gyro x < 0 while rolling toward the physical LEFT leg (IDs 5-8)',
    'turn_ccw': 'gyro z > 0 and yaw increases (counter-clockwise seen from above)',
}


def imu_frame(hw):
    """sensor -> robot rotation (rows = robot x, y, z axes in sensor coordinates). Refuses anything that is
    not a proper rotation: a reflected (left-handed, det -1) matrix, e.g. flipping only Y, is rejected."""
    R = np.array(hw['imu']['sensor_to_robot'], float)
    if R.shape != (3, 3) or not np.allclose(R @ R.T, np.eye(3), atol=1e-3):
        raise ValueError(f'imu.sensor_to_robot is not orthonormal: {R.tolist()}')
    if np.linalg.det(R) < 0:
        raise ValueError('imu.sensor_to_robot has det -1 (left-handed / mirrored). The BNO055 frame is right-handed; '
                         'a single-axis flip cannot be correct. Re-run orientation_test.py.')
    return R


def imu_to_robot(hw, gravity_sensor, gyro_sensor, heading, R=None):
    """BNO055 readings -> robot frame. The SAME rotation is applied to gravity and gyro.
    BNO055 gravity is reported pointing UP (+9.8 on the axis facing up), so the unit DOWN direction is -g/|g|."""
    R = imu_frame(hw) if R is None else R
    g = np.asarray(gravity_sensor, float)
    n = np.linalg.norm(g)
    grav = -(R @ g) / n if n > 1e-6 else np.array([np.nan] * 3)
    scale = math.pi / 180 if hw['imu']['gyro_units'] == 'deg/s' else 1.0
    gyro = R @ (np.asarray(gyro_sensor, float) * scale)
    hd = math.radians(heading) if hw['imu']['heading_units'] == 'deg' else heading
    return grav, gyro, hw['imu']['yaw_sign'] * hd


class ImuFilterV1:
    """ORIGINAL filter (kept unchanged for comparison: tests/test_imu_glitch.py). Replaced by ImuFilter below."""
    """Rejects implausible BNO055 samples BEFORE they reach the observation:
      read failure / None fields, non-finite values, |gravity| outside [8.8, 10.8] m/s^2, |gyro| > 34 rad/s
      (beyond the 2000 deg/s range), and gravity-direction jumps larger than
      the gyro allows (3 deg + 2 x |gyro perpendicular to gravity| x dt; yaw rate cannot tilt gravity). After 5 consecutive mutually consistent "jumps" the filter
      re-anchors (the robot really did tilt). A glitched heading (outside [0, 360] deg, seen on the real BNO055)
      does not discard the sample: the last valid heading is held ('heading_held'). After a sampling gap > 0.25 s the jump reference is
      reset ('reanchored_gap'). Rejected samples are counted by reason; the consumer then holds
      the last valid sample only up to imu_max_age_s, after which the tick is a fault (stale IMU)."""

    G_RANGE, GYRO_MAX, STEP_DEG, REANCHOR_N, GAP_S = (8.8, 10.8), 34.0, 3.0, 5, 0.25

    def __init__(self, hw):
        self.hw, self.R = hw, imu_frame(hw)
        self.last = None              # last accepted (down_unit_sensor, stamp)
        self.cand, self.cand_n = None, 0
        self.last_heading = None
        self.rejects = {}
        self.last_detail = None       # jump test numbers of the latest sample (for the per-attempt IMU trace)

    def _reject(self, why):
        self.rejects[why] = self.rejects.get(why, 0) + 1
        return None, why

    def gyro_ok(self, gyro_s):
        """Gyro validity on its own (used to integrate rotation even when the gravity part is rejected)."""
        if gyro_s is None or len(gyro_s) != 3 or any(x is None for x in gyro_s):
            return None
        scale = math.pi / 180 if self.hw['imu']['gyro_units'] == 'deg/s' else 1.0
        w = np.asarray(gyro_s, float) * scale
        return w if np.all(np.isfinite(w)) and np.linalg.norm(w) <= self.GYRO_MAX else None

    def accept(self, gravity_s, gyro_s, heading, stamp):
        vals = (gravity_s, gyro_s)
        if any(v is None or len(v) != 3 or any(x is None for x in v) for v in vals):
            return self._reject('missing_field')
        g, w = np.asarray(gravity_s, float), np.asarray(gyro_s, float)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(w))):
            return self._reject('non_finite')
        hmax = 360.0 if self.hw['imu']['heading_units'] == 'deg' else 2 * math.pi
        if heading is None or not math.isfinite(heading) or not 0.0 <= heading <= hmax:
            if self.last_heading is None:
                return self._reject('heading_range')
            heading = self.last_heading
            self.rejects['heading_held'] = self.rejects.get('heading_held', 0) + 1
        n = float(np.linalg.norm(g))
        if not self.G_RANGE[0] <= n <= self.G_RANGE[1]:
            return self._reject('gravity_norm')
        scale = math.pi / 180 if self.hw['imu']['gyro_units'] == 'deg/s' else 1.0
        if float(np.linalg.norm(w * scale)) > self.GYRO_MAX:
            return self._reject('gyro_range')
        down = -g / n
        if self.last is not None and stamp - self.last[1] > self.GAP_S:
            # no samples for a while (e.g. between recordings): the jump test assumes continuous sampling, so the old
            # reference is stale - start a new one instead of rejecting the first samples of the new pose
            self.last = None
            self.rejects['reanchored_gap'] = self.rejects.get('reanchored_gap', 0) + 1
        self.last_detail = None
        if self.last is not None:
            dt = max(stamp - self.last[1], 1e-3)
            step = math.degrees(math.acos(float(np.clip(down @ self.last[0], -1, 1))))
            # Only rotation about axes PERPENDICULAR to gravity can move the gravity direction (|d down/dt| = |w_perp|).
            # Using the full |w| let yaw rate inflate the allowance: on 2026-11-21 (ppo_floor_20261121_144606, tick 19)
            # a 6.4 deg backward gravity step against a nose-down gyro was accepted because yaw was 1.4 rad/s.
            wr = w * scale
            w_perp = wr - float(wr @ self.last[0]) * self.last[0]
            allowed = self.STEP_DEG + 2.0 * math.degrees(float(np.linalg.norm(w_perp))) * dt
            self.last_detail = {'step_deg': round(step, 2), 'allowed_deg': round(allowed, 2), 'dt_ms': round(1000 * dt, 1)}
            if step > allowed:
                if self.cand is not None and math.degrees(math.acos(float(np.clip(down @ self.cand, -1, 1)))) < self.STEP_DEG:
                    self.cand_n += 1
                else:
                    self.cand, self.cand_n = down, 1
                if self.cand_n < self.REANCHOR_N:
                    return self._reject('gravity_jump')
                self.rejects['reanchored'] = self.rejects.get('reanchored', 0) + 1
        self.cand, self.cand_n = None, 0
        self.last = (down, stamp)
        self.last_heading = heading
        grav, gyro, yaw = imu_to_robot(self.hw, g, w, heading, self.R)
        return {'stamp': stamp, 'gravity_robot': grav, 'gyro_robot': gyro, 'yaw': yaw,
                'down_sensor': down, 'gyro_sensor': w * scale}, 'ok'


class ImuFilter:
    """BNO055 sample filter, version 2 (temporary reliability fix, 2026-11-21). Same interface as ImuFilterV1.

    Same validity rejections as V1: read failure / missing fields, non-finite values, |gravity| outside [8.8, 10.8] m/s^2,
    |gyro| > 34 rad/s; a glitched heading is replaced by the last valid one. Changed: how a gravity reading is judged
    against the past, and how a new orientation is adopted.

      GYRO-TRACKED REFERENCE  Between accepted samples the last trustworthy gravity direction is propagated with the
        gyro of EVERY attempt (accepted or rejected, the gyro being an independent measurement): d(down)/dt = -w x down.
        A reading is accepted when it agrees with that propagated direction within
            tol = TOL_DEG (2.5) + 0.25 x (rotation integrated since the last accept) + DRIFT_DEG_S (20 deg/s) x elapsed time,
        so genuine fast rotation / falling (gyro and gravity move together) is accepted immediately, and an isolated
        glitch (gravity jumps, gyro does not) is rejected without disturbing the reference: the next valid reading is
        accepted at once (Valid -> Valid -> Glitch -> Valid).
      ADOPTING A NEW LEVEL  A reading inconsistent with the gyro-tracked reference can still be the truth (the BNO055's
        own fusion re-aligning, seen as a 6.5 deg step on 2026-11-21). It is adopted only after REANCHOR_N (3)
        CONSECUTIVE inconsistent readings that agree with each other after gyro propagation (< STEP_DEG 3 deg), spanning
        >= REANCHOR_SPAN_S (15 ms). At 100 Hz
        that is ~30 ms instead of V1's 5 readings (~50 ms, at the 50 ms stale limit). Any valid reading that agrees with
        the gyro-tracked reference in between cancels the candidate.
      NO STALE DATA AS NEW  A reading bit-identical to the previous one (the same register contents read twice, or a
        frozen sensor) is rejected ('repeat'): V1 re-stamped it as fresh, so a frozen BNO055 could have kept the
        controller walking indefinitely on old data. Now freshness = time of the last NEW measurement.
      UNCHANGED SAFETY  An accepted sample keeps the time it was measured; nothing is re-stamped, so the consumer's
        50 ms stale-IMU stop, tilt / rotation stops and watchdog behave exactly as before. While readings are rejected
        no new sample is produced: the controller holds the last trustworthy one only until it is 50 ms old.
    """

    G_RANGE, GYRO_MAX, STEP_DEG, REANCHOR_N, GAP_S = (8.8, 10.8), 34.0, 3.0, 3, 0.25
    TOL_DEG, ROT_GAIN, DRIFT_DEG_S, REANCHOR_SPAN_S = 2.5, 0.25, 20.0, 0.015
    CAND_TOL_DEG = 1.5            # candidates must agree with each other (after gyro propagation) within 1.5 deg
    # Single-bit I2C errors seen on the real BNO055 (2026-11-21 logs): ONE gravity axis off by exactly 1.28 m/s^2 (bit 7,
    # 128 LSB at 0.01 m/s^2), 2.56 (bit 8) or 327.68 (bit 15), the other axes unchanged. Such a reading is never used as
    # evidence for a new level (it is rejected as 'bit_error'), however often it repeats.
    BIT_ERRORS = (1.28, 2.56, 327.68)
    BIT_TOL, OTHER_TOL = 0.30, 0.35
    REANCHOR_MAX_DEG = 12.0       # a new level more than 12 deg from the gyro-tracked reference cannot be adopted: a real
                                  # rotation that large would show on the gyro (fusion steps seen so far: 6.5-8.5 deg)

    def __init__(self, hw):
        self.hw, self.R = hw, imu_frame(hw)
        self.last = None              # last accepted (down_unit_sensor, stamp)
        self.prop = None              # gyro-propagated reference direction (sensor frame)
        self.rot_deg = 0.0            # rotation integrated since the last accept
        self.prev_t, self.prev_w = None, None
        self.cand = []                # consecutive inconsistent readings: [(down propagated to now, raw tuple, stamp)]
        self.prev_raw = None          # previous reading, bit for bit (a repeat carries no new information)
        self.gyro_stamp, self.gyro_last = None, None      # newest NEW valid gyro reading (split freshness)
        self.accepted = None          # last accepted sample dict
        self.last_heading = None
        self.rejects = {}
        self.last_detail = None

    def _reject(self, why):
        self.rejects[why] = self.rejects.get(why, 0) + 1
        return None, why

    def gyro_ok(self, gyro_s):
        if gyro_s is None or len(gyro_s) != 3 or any(x is None for x in gyro_s):
            return None
        scale = math.pi / 180 if self.hw['imu']['gyro_units'] == 'deg/s' else 1.0
        w = np.asarray(gyro_s, float) * scale
        return w if np.all(np.isfinite(w)) and np.linalg.norm(w) <= self.GYRO_MAX else None

    @staticmethod
    def _rotate(v, w, dt):
        """down vector after dt of body rotation w (sensor frame): d(down)/dt = -w x down (exact axis-angle step)."""
        th = float(np.linalg.norm(w)) * dt
        if th < 1e-12:
            return v
        k = w / np.linalg.norm(w)
        th = -th                                          # the vector rotates opposite to the body
        return v * math.cos(th) + np.cross(k, v) * math.sin(th) + k * float(k @ v) * (1 - math.cos(th))

    @staticmethod
    def _ang(a, b):
        return math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))

    def _propagate(self, w, stamp):
        """Advance the reference and the candidates to `stamp` with the gyro (trapezoid of previous and current)."""
        if self.prev_t is not None and w is not None:
            dt = max(stamp - self.prev_t, 0.0)
            wa = 0.5 * (w + self.prev_w) if self.prev_w is not None else w
            if self.prop is not None:
                self.prop = self._rotate(self.prop, wa, dt)
            self.cand = [(self._rotate(d, wa, dt), raw, t) for d, raw, t in self.cand]
            self.rot_deg += math.degrees(float(np.linalg.norm(wa)) * dt)
        if w is not None:
            self.prev_t, self.prev_w = stamp, w

    def _accept(self, down, stamp, heading, g, w, why):
        self.last, self.prop, self.rot_deg, self.cand = (down, stamp), down.copy(), 0.0, []
        self.last_heading = heading
        grav, gyro, yaw = imu_to_robot(self.hw, g, w, heading, self.R)
        self.accepted = {'stamp': stamp, 'gravity_robot': grav, 'gyro_robot': gyro, 'yaw': yaw,
                         'down_sensor': down, 'gyro_sensor': w}
        return dict(self.accepted), why

    def estimate(self):
        """SPLIT FRESHNESS: the last TRUSTED gravity propagated with every NEW valid gyro reading since. 'stamp' stays the
        time of that trusted gravity measurement (never refreshed); 'gyro_stamp' is the newest gyro reading;
        'rot_since_gravity_deg' the rotation integrated since. None until a first sample was accepted."""
        if self.accepted is None or self.prop is None or self.gyro_stamp is None:
            return None
        grav = self.R @ self.prop                          # down (sensor) -> robot frame, as imu_to_robot
        gyro = self.R @ self.gyro_last
        return {**self.accepted, 'gravity_robot': grav, 'gyro_robot': gyro, 'gyro_stamp': self.gyro_stamp,
                'rot_since_gravity_deg': self.rot_deg, 'propagated': self.gyro_stamp > self.accepted['stamp']}

    def accept(self, gravity_s, gyro_s, heading, stamp):
        self.last_detail = None
        try:
            raw0 = (tuple(float(x) for x in gravity_s), tuple(float(x) for x in gyro_s))
        except (TypeError, ValueError):
            raw0 = None
        if raw0 is not None and raw0 == self.prev_raw:   # same register contents: no new gyro or gravity information, so
            return self._reject('repeat')                # neither the reference nor the gyro freshness advance (frozen
        w_ok = self.gyro_ok(gyro_s)                      # sensor -> gyro AND gravity go stale -> stop)
        self._propagate(w_ok, stamp)                     # a valid gyro tracks the reference even if gravity is bad
        if w_ok is not None:
            self.gyro_stamp, self.gyro_last = stamp, w_ok
        vals = (gravity_s, gyro_s)
        if any(v is None or len(v) != 3 or any(x is None for x in v) for v in vals):
            return self._reject('missing_field')
        g, w = np.asarray(gravity_s, float), np.asarray(gyro_s, float)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(w))):
            return self._reject('non_finite')
        hmax = 360.0 if self.hw['imu']['heading_units'] == 'deg' else 2 * math.pi
        if heading is None or not math.isfinite(heading) or not 0.0 <= heading <= hmax:
            if self.last_heading is None:
                return self._reject('heading_range')
            heading = self.last_heading
            self.rejects['heading_held'] = self.rejects.get('heading_held', 0) + 1
        self.prev_raw = (tuple(g.tolist()), tuple(w.tolist()))
        n = float(np.linalg.norm(g))
        if not self.G_RANGE[0] <= n <= self.G_RANGE[1]:
            return self._reject('gravity_norm')
        if w_ok is None:
            return self._reject('gyro_range')
        down = -g / n
        if self.last is None or stamp - self.last[1] > self.GAP_S:
            if self.last is not None:
                self.rejects['reanchored_gap'] = self.rejects.get('reanchored_gap', 0) + 1
            return self._accept(down, stamp, heading, g, w_ok, 'ok')
        elapsed = stamp - self.last[1]
        err = self._ang(down, self.prop)
        tol = self.TOL_DEG + self.ROT_GAIN * self.rot_deg + self.DRIFT_DEG_S * elapsed
        self.last_detail = {'err_deg': round(err, 2), 'tol_deg': round(tol, 2), 'since_ms': round(1000 * elapsed, 1),
                            'cand_n': len(self.cand)}
        if err <= tol:                                   # consistent with gyro-tracked motion
            return self._accept(down, stamp, heading, g, w_ok, 'ok')
        res = g - (-n * self.prop)                      # deviation from the gyro-predicted gravity (sensor frame)
        ax = int(np.argmax(np.abs(res)))
        others = np.delete(np.abs(res), ax)
        if others.max() < self.OTHER_TOL and any(abs(abs(res[ax]) - b) < self.BIT_TOL for b in self.BIT_ERRORS):
            return self._reject('bit_error')             # never a candidate for a new level
        if self.cand and self._ang(down, self.cand[-1][0]) >= self.CAND_TOL_DEG:
            self.cand = []                               # inconsistent with the previous candidate: start over
        self.cand.append((down, raw0, stamp))
        if err > self.REANCHOR_MAX_DEG:
            return self._reject('gravity_jump')          # too large to be a fusion correction without gyro motion
        if len(self.cand) >= self.REANCHOR_N and stamp - self.cand[0][2] >= self.REANCHOR_SPAN_S:
            self.rejects['reanchored'] = self.rejects.get('reanchored', 0) + 1
            return self._accept(down, stamp, heading, g, w_ok, 'ok')
        return self._reject('gravity_jump')


class MockSensors:
    def __init__(self, servo_map, home, follow_targets=True, seed=0):
        self.map, self.rng = servo_map, np.random.default_rng(seed)
        self.q = np.array(home, float)
        self.follow = follow_targets
        self.temps = np.full(8, 38.0)

    def read(self, last_target=None):
        now = time.monotonic()
        if self.follow and last_target is not None:
            self.q += 0.5 * (np.asarray(last_target) - self.q)       # crude lagging servo
        counts = np.rint(self.map.rad_to_counts(self.q + self.rng.normal(0, 0.002, 8))).astype(int)
        roll, pitch = self.rng.normal(0, 0.01, 2)
        imu = {'stamp': now, 'gravity_robot': np.array([math.sin(pitch), -math.sin(roll), -math.cos(roll) * math.cos(pitch)]),
               'gyro_robot': self.rng.normal(0, 0.02, 3), 'yaw': self.rng.normal(0, 0.005)}
        servos = [{'stamp': now, 'counts': int(c), 'temp_c': float(t), 'temp_stamp': now, 'vin_v': 11.4, 'vin_stamp': now}
                  for c, t in zip(counts, self.temps)]
        return imu, servos


def PiSensors(hw, servo_map, asynchronous=True, **kw):
    """Live READ-ONLY sensors (bluebot_deploy.hardware_pi), imported lazily so the Mac needs no Pi libraries.
    asynchronous=True: IMU and servo bus in their own threads (default); False: sequential inside the tick."""
    from . import hardware_pi
    return (hardware_pi.AsyncPiSensors if asynchronous else hardware_pi.PiSensors)(hw, servo_map, **kw)
