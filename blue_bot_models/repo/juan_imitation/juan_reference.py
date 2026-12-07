"""Blue Bot stepping reference retargeted from Juan's walking cycle in TASK SPACE (out/juan_cycle.json). SIMULATION ONLY.

Same interface as blue_bot_rl.v2.reference.SteppingReference (targets / desired_clearance / swing_u / swing_flags),
so it drops into Goal V2's environment unchanged. What comes from Juan and what stays Blue Bot's:
  from Juan (normalised shapes, mirror-averaged over 34 steady cycles):
    - stance / swing timing (swing fraction 0.42) and the phase of lift-off / touchdown
    - fore-aft foot path X(phi) relative to the hip: stance travel and swing return shape
    - lift profile Z(phi) (ground-relative sole height), peak at 56 % of the swing
    - stance-leg body bob, scaled with the SQUARE of the stride ratio (inverted-pendulum geometry: shorter steps bob less)
  Blue Bot's own (retargeting, not copying):
    - leg geometry (reference.leg_ik, 80.75 / 98.25 mm), calibrated home crouch, Goal V2's crouch / foot-forward offsets
    - stride from the commanded speed (0.05 m/s -> ~15 mm, vs Juan's 70 mm stance travel at 0.18-0.42 m/s)
    - lift height lift_m (8.6 mm, vs Juan's 20 mm), lateral sway amplitude (Blue Bot cannot stand on one foot: its
      ~180 mm stance is twice Juan's, see reference.py), optional sway phase shift to match Juan's weight-transfer timing
    - sole parallel to the torso (flat stance), every joint clipped to the environment's limits (ankle >= -19.8 deg)
Juan's joint angles are never used.
"""
import copy
import json
import math
from pathlib import Path

import numpy as np

from blue_bot_rl.v2.reference import LEGS, SWING_CENTRE, SteppingReference, _bump, _smooth_step, leg_ik

CYCLE = Path(__file__).resolve().parent / 'out' / 'juan_cycle.json'


class JuanReference(SteppingReference):
    def __init__(self, params, home_rad, joint_lo, joint_hi, roll_out_sign, cycle=None, sway_shift=0.0, bob_gain=1.0):
        c = json.loads(Path(cycle or CYCLE).read_text())
        p = copy.copy(params)
        p.swing_frac = float(c['swing_frac'])
        p.sway_phase = float(params.sway_phase) + sway_shift
        super().__init__(p, home_rad, joint_lo, joint_hi, roll_out_sign)
        cv = c['curves']
        self.X, self.Z, self.bob = (np.asarray(cv[k], float) for k in ('X', 'Z', 'bob'))
        self.n = len(self.X)
        self.offset = float(c['left_mid_swing_phase']) - SWING_CENTRE[0]     # Juan phase = Blue Bot phase + offset
        self.juan_stance_travel = float(c['stance_travel_mm']) / 1000
        self.bob_gain = bob_gain
        self.cycle = c

    def _curve(self, v, phase_leg):
        f = ((phase_leg + self.offset) % 1.0) * self.n
        i = int(f) % self.n
        w = f - int(f)
        return (1 - w) * v[i] + w * v[(i + 1) % self.n]

    def desired_clearance(self, phase, t=1e9):
        amp = _smooth_step(t / self.p.ramp_s) if self.p.ramp_s > 0 else 1.0
        return np.array([amp * self.p.lift_m * self._curve(self.Z, phase + 0.5 * leg) for leg in (0, 1)])

    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        p = self.p
        amp = amplitude * (_smooth_step(t / p.ramp_s) if p.ramp_s > 0 else 1.0)
        q = self.home.copy()
        sway = amp * math.radians(p.sway_deg) * math.sin(2 * math.pi * (phase - p.sway_phase))
        stride = amp * p.speed_gain * speed * (1.0 - p.swing_frac) * p.period
        ratio2 = (stride / self.juan_stance_travel) ** 2 if self.juan_stance_travel > 0 else 0.0
        leg_len = 0.200                                                   # Juan's leg (bob was divided by it)
        for leg, (ir, ip, ik, ia) in enumerate(LEGS):
            ph = phase + 0.5 * leg                                        # right leg = left leg half a cycle later
            x = stride * self._curve(self.X, ph)
            lift = p.lift_m * self._curve(self.Z, ph)
            bob = self.bob_gain * ratio2 * leg_len * self._curve(self.bob, ph)   # + = stance hip higher
            u = self.swing_u(phase, leg)
            abd = math.radians(p.swing_abd_deg) * _bump(u) if u is not None else 0.0
            fwd = self.home_fwd + amp * p.foot_fwd_m + x
            down = self.home_down - amp * p.crouch_m - amp * lift + amp * bob
            hip, knee = leg_ik(fwd, down)
            q[ip], q[ik] = hip, knee
            q[ia] = -(hip + knee) + amp * math.radians(p.ankle_offset_deg)
            q[ir] = self.home[ir] + sway + amp * abd * self.out_sign[leg]
        clipped = np.clip(q, self.lo, self.hi)
        self.last_clipped = clipped != q
        return clipped


def install(env, **kw):
    """Replace env.reference (Goal V2's SteppingReference) by the Juan-derived one, same params / limits."""
    r = env.reference
    env.reference = JuanReference(r.p, r.home, r.lo, r.hi, r.out_sign, **kw)
    return env.reference
