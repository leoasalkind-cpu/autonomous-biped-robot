#!/usr/bin/env python3
"""V124c (12-17 16:50, user: "the speed should increase naturally so the robot gets the best natural transition from walking to jogging
to running"): a SELF-PACED speed plan. Pure numpy, no simulator imports: the same code can run on the Pi (table_ref v2).

  LegSpeed  - forward speed from what the Pi has: the newest observation frame (servo angles - home, IMU gravity) and the gait clock's
              stance schedule. Body advance = backward motion of the stance ankle(s) relative to the hip-pitch axis, rotated by the
              body pitch (sagittal 2-link FK, thigh 80.75 mm / shin 98.25 mm as in the MJCF and stop_and_stand_v1). Ticks with no stance
              leg (flight) keep the last value. Low-pass tau_s.
  Governor  - the speed the reference (teacher blend) and the command input use = the estimate + a small lead (the pull to go
              faster), rate-limited, within [slowest walk, v_top]. The robot sets the pace; the gait follows the speed it is actually
              moving at (walk -> jog -> run where the robot itself gets there); after a stumble it falls back to a slower gait.
  Estimator accuracy (speed_est_check.py, v124b_20000k, 12 ramp starts, tau 0.6): bias +0.024 m/s, rms 0.065 vs the 0.25 s true speed."""
import math

import numpy as np

THIGH, SHIN = 0.08075, 0.09825
I_GRAV, I_Q = slice(0, 3), slice(6, 14)      # newest frame of the 106-input observation: gravity(3) gyro(3) q-home(8) 0.1qd(8) action(8)
HIP_KNEE = ((1, 2), (5, 6))                  # (hip pitch, knee) of the left / right leg


def ankle_xz(hip, knee):
    """ankle relative to the hip-pitch axis in the body frame (x forward, z up)"""
    return (-THIGH * math.sin(hip) - SHIN * math.sin(hip + knee), -THIGH * math.cos(hip) - SHIN * math.cos(hip + knee))


def stance_mid(phase, duty, lo=0.08, hi=0.42):
    """(left, right) mid-stance flags from the gait clock: stance-normalised phase u in (lo, hi) (u < 0.5 = stance; phase 0 = left
    touchdown, right leg half a cycle later) - leaves out touchdown and lift-off, where the delayed servo readings are least reliable"""
    out = []
    for off in (0.0, 0.5):
        ph = (phase + off) % 1.0
        u = 0.5 * ph / duty if ph < duty else 0.5 + 0.5 * (ph - duty) / (1.0 - duty)
        out.append(1.0 if lo < u < hi else 0.0)
    return out


class LegSpeed:
    def __init__(self, home, tau_s=0.30, v_init=0.0):
        self.home = np.asarray(home, float)
        self.tau = float(tau_s)
        self.v = float(v_init)
        self.prev = None

    def reset(self, v_init=0.0):
        self.v, self.prev = float(v_init), None

    def update(self, obs, stance, dt):
        """obs: the policy observation (newest frame first); stance: (left, right) expected stance from the gait clock (0/1)"""
        g = np.asarray(obs[I_GRAV], float)
        p = math.atan2(g[0], -g[2])                                    # body pitch, + = nose down
        q = np.asarray(obs[I_Q], float) + self.home
        cp, sp = math.cos(p), math.sin(p)
        x = []
        for h, k in HIP_KNEE:
            xb, zb = ankle_xz(q[h], q[k])
            x.append(xb * cp + zb * sp)                                # world-horizontal (along the body heading)
        x = np.array(x)
        if self.prev is not None:
            st = [l for l in (0, 1) if stance[l] > 0.5]
            if st:
                inst = -float(np.mean([x[l] - self.prev[l] for l in st])) / dt
                inst = max(-0.5, min(1.5, inst))
                self.v += (inst - self.v) * min(1.0, dt / self.tau)
        self.prev = x
        return self.v


class Governor:
    """the speed the reference (teacher blend) and the command input use: follows the robot's estimated speed, lead m/s ahead (the
    pull to go faster), rate-limited (a_max up / d_max down, m/s^2), within [v0, v_top]. Inactive (the start: hold + fade-in) -> v0."""

    def __init__(self, v0, v_top, lead=0.06, a_max=0.30, d_max=0.30):
        self.v0, self.v_top, self.lead, self.a_max, self.d_max = float(v0), float(v_top), float(lead), float(a_max), float(d_max)
        self.v = float(v0)

    def reset(self, v=None):
        self.v = float(self.v0 if v is None else v)

    def update(self, v_est, dt, active=True):
        tgt = min(self.v_top, max(self.v0, v_est + self.lead)) if active else self.v0
        self.v += max(-self.d_max * dt, min(self.a_max * dt, tgt - self.v))
        self.v = min(max(self.v, self.v0), max(self.v0, self.v_top))
        return self.v
