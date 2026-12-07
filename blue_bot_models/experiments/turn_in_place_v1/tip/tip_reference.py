"""Turning-in-place stepping reference for Blue Bot (SIMULATION ONLY here; pure math, portable to the Pi reference.py).

Blue Bot has no hip-yaw servo (8 servos: hip roll, hip pitch, knee, ankle per leg), so a turn in place has to come from
DIFFERENTIAL FORE-AFT STEPPING: one leg performs the forward-walking stride pattern while the other performs the same pattern
backwards. With the feet a track width W apart, a per-leg ground speed of +-v_d turns the body at

    yaw rate  ~=  2 v_d / W           (W = 0.131 m measured between the sole centres in the homed crouch)

    TURN LEFT (yaw +, counter-clockwise seen from above): RIGHT leg strides forward-walking (+v_d), LEFT leg backward (-v_d).

PIVOT TURN (what the scripted baseline uses; see tip_controller.py): with BOTH feet planted, shifting the left ankle +e and the
right ankle -e (fore-aft, relative to the hips) pivots the body about +k x 2e/W (k ~ 0.5 measured: the servos' compliance takes the
rest) - a LEFT turn. A short stepping-in-place cycle then swings each foot back to its home position (in single support moving a
foot does not rotate the body: no joint axis is vertical). `foot_off` (per-leg ankle offset, m) implements the pivot.

TurnReference is SteppingReference (blue_bot_rl/v2/reference.py, read-only) with one addition: a per-leg stride speed
speed_leg = speed + sign_leg * v_turn. targets() is a line-for-line copy of SteppingReference.targets() with the scalar speed
replaced by speed_leg; with v_turn = 0 it returns bit-identical targets (checked in tip_unit_tests.py). Everything else - sway,
lift, swing schedule, clipping to the training limits, the 1 s ramp - is unchanged. `turn_v` is set every tick by the controller
(m/s per leg, + = turn left); `yaw_rate_to_v()` converts a commanded yaw rate.
"""
import math
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[3]
for _p in (PKG / 'repo',):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from blue_bot_rl.v2.reference import LEGS, SteppingReference, _bump, _lift_profile, _smooth_step, leg_ik  # noqa: E402

TRACK_M = 0.131                       # sole-centre separation in the homed crouch (measured, tip_preflight P2 re-checks it)
TURN_SIGN = (-1.0, +1.0)              # (physical LEFT, physical RIGHT) stride sign for a LEFT (+yaw) turn


def yaw_rate_to_v(wz, track=TRACK_M):
    """commanded yaw rate (rad/s, + = left) -> per-leg differential ground speed (m/s)."""
    return 0.5 * track * wz


class TurnReference(SteppingReference):
    def __init__(self, base: SteppingReference, ds_width=1.0):
        super().__init__(base.p, base.home, base.lo, base.hi, base.out_sign)
        self.lo, self.hi = base.lo, base.hi           # share the (ankle-floor-limited) arrays of the env's own reference
        self.turn_s = 0.0                             # turning stroke per leg per step [m], + = turn left (stepping variant)
        self.foot_off = np.zeros(2)                   # PIVOT: fore-aft offset of each ankle from its home position [m] (+ forward),
                                                      # applied at any amplitude (also while standing, amplitude 0)
        self.ds_width = ds_width                      # pivot window = ds_width x the scheduled double-support duration
        s = self.p.swing_frac
        self.delta = min(0.5, ds_width * (1.0 - 2.0 * s) / 2.0 / (1.0 - s))   # share of the stance at each end used to pivot

    def stance_turn_x(self, v):
        """turning stroke position of a STANCE foot at stance progress v in [0, 1]: +1/2 -> -1/2 of the stroke, moved only in the
        double-support windows at both ends of the stance (where both feet are loaded and the pair can pivot), held during single
        support (where moving the stance foot would only translate the body)."""
        d = self.delta
        if v < d:
            g = 0.5 * _smooth_step(v / d)
        elif v > 1.0 - d:
            g = 0.5 + 0.5 * _smooth_step((v - 1.0 + d) / d)
        else:
            g = 0.5
        return 0.5 - g

    @classmethod
    def install(cls, env, **kw):
        """replace the Goal V3 env's inner reference function (the gate / amplitude wrapper of env_goal3 stays in front of it)."""
        tr = cls(env.reference, **kw)
        env._tip_ref = tr
        env._ref_targets = tr.targets
        return tr

    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        p = self.p
        amp = amplitude * (_smooth_step(t / p.ramp_s) if p.ramp_s > 0 else 1.0)
        q = self.home.copy()
        sway = amp * math.radians(p.sway_deg) * math.sin(2 * math.pi * (phase - p.sway_phase))
        for leg, (ir, ip, ik, ia) in enumerate(LEGS):
            stride = amp * p.speed_gain * speed * (1.0 - p.swing_frac) * p.period
            ts = amp * TURN_SIGN[leg] * self.turn_s
            other = 1 - leg
            u = self.swing_u(phase, leg)
            if u is None:
                s = p.swing_frac
                v = ((phase - (0.25 + 0.5 * leg + 0.5 * s)) % 1.0) / (1.0 - s)
                x = stride * (0.5 - v)
                if ts != 0.0:
                    x += ts * self.stance_turn_x(v)
                lift = 0.0
                u_other = self.swing_u(phase, other)
                ext = p.stance_ext_m * _bump(u_other) if u_other is not None else 0.0
                abd = 0.0
            else:
                x = stride * (-0.5 + (u - math.sin(2 * math.pi * u) / (2 * math.pi)))
                if ts != 0.0:
                    x += ts * (-0.5 + (u - math.sin(2 * math.pi * u) / (2 * math.pi)))
                lift = p.lift_m * _lift_profile(u, p.lift_peak)
                ext = 0.0
                abd = math.radians(p.swing_abd_deg) * _bump(u)
            fwd = self.home_fwd + amp * p.foot_fwd_m + x + self.foot_off[leg]
            down = self.home_down - amp * p.crouch_m - amp * lift + amp * ext
            hip, knee = leg_ik(fwd, down)
            q[ip], q[ik] = hip, knee
            q[ia] = -(hip + knee) + amp * math.radians(p.ankle_offset_deg)
            q[ir] = self.home[ir] + sway + amp * abd * self.out_sign[leg]
        clipped = np.clip(q, self.lo, self.hi)
        self.last_clipped = clipped != q
        return clipped
