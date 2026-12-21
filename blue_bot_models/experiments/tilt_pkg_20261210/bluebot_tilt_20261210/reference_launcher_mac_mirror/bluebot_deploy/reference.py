"""Scripted stepping reference for Blue Bot (joint-space targets for the 8 servos). SIMULATION ONLY.

Why a *dynamic* reference
-------------------------
Blue Bot has no ankle-roll joint, and its hip-roll inward travel is limited to 13.4 deg (verified ranges).
With a stance sole flat on the floor the whole-body CoM cannot be brought closer than ~52 mm to that
sole's centre (sole half-width 32.5 mm; scripts/v2_diagnose.py checks this), so Blue Bot CANNOT stand
statically on one foot. Every footstep has to be dynamic: the body is rocked sideways with the hip-roll
servos and the unloaded foot is lifted while the body leans over the other foot.

The reference therefore has three superimposed parts, all functions of a gait phase phi in [0, 1):
  1. lateral sway   : both hip rolls move together (same sign = legs swing the same way under the torso),
                      sway(phi) = sway_amp * sin(2 pi (phi - sway_phase))
  2. swing lift     : the swing leg's ankle is raised by `lift_m` (smooth bump) with a 2-link sagittal
                      IK on Blue Bot's own segment lengths; the ankle keeps the sole parallel to the torso
                      where its limits allow
  3. stride         : for forward walking the stance foot moves back at the commanded speed and the swing
                      foot returns forward (stride = v * (1 - swing_frac) * period); 0 when stepping in place
Physical LEFT swings around phi = 0.25, physical RIGHT around phi = 0.75, so ref(phi + 0.5) is the mirror
image of ref(phi) (compatible with the mirror-symmetric actor).

All targets are clipped to the symmetric TRAINING limits (only ever narrower than the verified limits),
and knees never go below 0 deg.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

# Segment lengths from the MJCF (hip-pitch axis -> knee axis -> ankle axis), identical for both legs.
THIGH = 0.08075
SHIN = 0.09825
# Physical joint order: 0 L roll, 1 L pitch, 2 L knee, 3 L ankle, 4 R roll, 5 R pitch, 6 R knee, 7 R ankle
LEGS = ((0, 1, 2, 3), (4, 5, 6, 7))
SWING_CENTRE = (0.25, 0.75)          # phase of mid-swing for the physical (left, right) leg


@dataclass
class ReferenceParams:
    period: float = 0.60              # s per full left+right cycle
    sway_deg: float = 6.0             # hip-roll sway amplitude (both hips, same sign)
    sway_phase: float = 0.0           # phase lag of the sway relative to the swing schedule (cycles)
    lift_m: float = 0.018             # ankle lift at mid-swing [m]
    swing_frac: float = 0.35          # share of the cycle each foot is scheduled in the air
    swing_abd_deg: float = 0.0        # extra OUTWARD hip roll of the swing leg at mid-swing
    crouch_m: float = 0.0             # lower the hips by this much (both legs) [m]
    foot_fwd_m: float = 0.0           # neutral fore-aft ankle position offset (+ forward) [m]
    ankle_offset_deg: float = 0.0     # added to both ankles (+ = toes down)
    stance_ext_m: float = 0.0         # stance-leg extension at mid-swing of the other leg [m]
    lift_peak: float = 0.5            # where in the swing the lift peaks (< 0.5 = slower, softer descent)
    ramp_s: float = 1.0               # amplitudes ramp in smoothly over this time from home
    speed_gain: float = 1.0           # stride = speed_gain * v * (1 - swing_frac) * period

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls.from_dict(d.get('params', d))


def leg_ik(fwd, down):
    """Ankle-axis position relative to the hip-pitch axis in the sagittal plane (fwd +forward, down +down)
    -> (hip pitch, knee) in the MJCF convention (+ = segment swings backward; knee >= 0 bends)."""
    d2 = fwd * fwd + down * down
    c = (d2 - THIGH ** 2 - SHIN ** 2) / (2 * THIGH * SHIN)
    knee = math.acos(min(max(c, -1.0), 1.0))
    gamma = math.atan2(-fwd, down)
    hip = gamma - math.atan2(SHIN * math.sin(knee), THIGH + SHIN * math.cos(knee))
    return hip, knee


def leg_fk(hip, knee):
    a2 = hip + knee
    return -THIGH * math.sin(hip) - SHIN * math.sin(a2), THIGH * math.cos(hip) + SHIN * math.cos(a2)


def _bump(u):
    """0 -> 1 -> 0 over u in [0, 1] with zero slope at both ends; 0 outside."""
    return 0.5 * (1.0 - math.cos(2 * math.pi * u)) if 0.0 <= u <= 1.0 else 0.0


def _lift_profile(u, peak):
    """0 -> 1 at u = peak -> 0 at u = 1, zero slope at the ends and the peak; 0 outside [0, 1]."""
    if not 0.0 <= u <= 1.0:
        return 0.0
    peak = min(max(peak, 0.1), 0.9)
    if u < peak:
        return 0.5 * (1.0 - math.cos(math.pi * u / peak))
    return 0.5 * (1.0 + math.cos(math.pi * (u - peak) / (1.0 - peak)))


def _smooth_step(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class SteppingReference:
    """ref = SteppingReference(params, home_rad, lo, hi, roll_out_sign); q = ref.targets(phase, speed, t)."""

    def __init__(self, params: ReferenceParams, home_rad, joint_lo, joint_hi, roll_out_sign):
        self.p = params
        self.home = np.asarray(home_rad, float)
        self.lo, self.hi = np.asarray(joint_lo, float), np.asarray(joint_hi, float)
        self.out_sign = np.asarray(roll_out_sign, float)       # +1 if + roll swings that leg outward
        self.home_fwd, self.home_down = leg_fk(self.home[1], self.home[2])
        self.last_clipped = np.zeros(8, bool)

    # ------------------------------------------------------------------ schedule helpers
    def swing_u(self, phase, leg):
        """Progress through this leg's swing in [0, 1], or None during stance."""
        s = self.p.swing_frac
        u = ((phase - SWING_CENTRE[leg] + 0.5) % 1.0 - 0.5) / s + 0.5
        return u if 0.0 <= u <= 1.0 else None

    def swing_flags(self, phase):
        return np.array([self.swing_u(phase, leg) is not None for leg in (0, 1)])

    def desired_clearance(self, phase, t=1e9):
        """Scheduled ankle lift per leg [m] (used for the clearance reward)."""
        amp = _smooth_step(t / self.p.ramp_s) if self.p.ramp_s > 0 else 1.0
        out = np.zeros(2)
        for leg in (0, 1):
            u = self.swing_u(phase, leg)
            if u is not None:
                out[leg] = amp * self.p.lift_m * _lift_profile(u, self.p.lift_peak)
        return out

    # ------------------------------------------------------------------ targets
    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        """Joint targets (rad, physical order, clipped to the training limits) at gait phase `phase`."""
        p = self.p
        amp = amplitude * (_smooth_step(t / p.ramp_s) if p.ramp_s > 0 else 1.0)
        q = self.home.copy()
        sway = amp * math.radians(p.sway_deg) * math.sin(2 * math.pi * (phase - p.sway_phase))
        stride = amp * p.speed_gain * speed * (1.0 - p.swing_frac) * p.period
        for leg, (ir, ip, ik, ia) in enumerate(LEGS):
            other = 1 - leg
            u = self.swing_u(phase, leg)
            # fore-aft ankle position: stance foot moves back linearly, swing foot returns smoothly
            if u is None:
                # stance progress in [0, 1] from this leg's touchdown to its lift-off
                s = p.swing_frac
                v = ((phase - (SWING_CENTRE[leg] + 0.5 * s)) % 1.0) / (1.0 - s)
                x = stride * (0.5 - v)
                lift = 0.0
                u_other = self.swing_u(phase, other)
                ext = p.stance_ext_m * _bump(u_other) if u_other is not None else 0.0
                abd = 0.0
            else:
                x = stride * (-0.5 + (u - math.sin(2 * math.pi * u) / (2 * math.pi)))
                lift = p.lift_m * _lift_profile(u, p.lift_peak)
                ext = 0.0
                abd = math.radians(p.swing_abd_deg) * _bump(u)
            fwd = self.home_fwd + amp * p.foot_fwd_m + x
            down = self.home_down - amp * p.crouch_m - amp * lift + amp * ext
            hip, knee = leg_ik(fwd, down)
            q[ip], q[ik] = hip, knee
            q[ia] = -(hip + knee) + amp * math.radians(p.ankle_offset_deg)   # sole parallel to the torso
            # hip roll: common sway (+ = both legs swing to the robot's right) + outward swing abduction
            q[ir] = self.home[ir] + sway + amp * abd * self.out_sign[leg]
        clipped = np.clip(q, self.lo, self.hi)
        self.last_clipped = clipped != q
        return clipped


def save_reference(path, params: ReferenceParams, report: dict | None = None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'params': params.to_dict(), 'report': report or {}}, indent=2) + '\n')
