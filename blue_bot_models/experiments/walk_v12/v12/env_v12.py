"""V12 environment (SIMULATION ONLY) = V11Env (parent's V8 controller stack, Pi profile, return to crouch, V11 measurements) with
  * the V12 scorer R12 (V12 alignment bands + through-stance common-mode leg lean) and
  * the optional SIMULATION-ONLY swing lift (config12 'swing_ff'): during env._actuate only, the reference targets of the leg in its scheduled
    swing are lowered at the ankle point by ff_m x gain x lift_profile(u) x startup ramp through the reference's own 2-link IK (sole kept
    parallel), then the existing residual and joint-limit clip apply as before. The actor observation keeps the NOMINAL reference.
set_stage(H, ff_m, gain) changes the clearance target / lift between episodes (training curriculum); it takes effect at the next reset.
"""
import math

import numpy as np

import blue_bot_rl.v2.reference as REF
from env_v11 import V11Env
from reward12 import R12

import common11 as C11


class _LiftRef:
    """proxy around the env's SteppingReference: identical except that targets() adds the swing lift while env._actuate runs."""

    def __init__(self, ref, owner):
        self.__dict__['_ref'] = ref
        self.__dict__['_owner'] = owner

    def __getattr__(self, k):
        return getattr(self._ref, k)

    def __setattr__(self, k, v):
        setattr(self._ref, k, v)

    def targets(self, phase, speed=0.0, t=1e9, amplitude=1.0):
        q = self._ref.targets(phase, speed=speed, t=t, amplitude=amplitude)
        o = self._owner
        L = o.ff_m * o.ff_gain
        if not o._in_act or L <= 0.0:
            return q
        p = self._ref.p
        amp = amplitude * (REF._smooth_step(t / p.ramp_s) if p.ramp_s > 0 else 1.0)
        q = q.copy()
        for f in (0, 1):
            u = self._ref.swing_u(phase, f)
            if u is None:
                continue
            _ir, ip, ik, ia = REF.LEGS[f]
            fwd, down = REF.leg_fk(q[ip], q[ik])
            hip, knee = REF.leg_ik(fwd, down - amp * L * REF._lift_profile(u, p.lift_peak))
            dh, dk = hip - q[ip], knee - q[ik]
            q[ip], q[ik], q[ia] = hip, knee, q[ia] - (dh + dk)
        o.ff_peak_rad = max(o.ff_peak_rad, float(np.abs(q - self._ref.targets(phase, speed=speed, t=t, amplitude=amplitude)).max()))
        return np.clip(q, self._ref.lo, self._ref.hi)


class V12Env(V11Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.r9 = R12(self.c10, self.env.dt, C11.REF_PERIOD)
        v = self.c10.get('v12', {})
        self.ff_m, self.ff_gain = float(v.get('ff_m', 0.0)), float(v.get('ff_gain', 1.0))
        self._in_act, self.ff_peak_rad = False, 0.0
        e = self.env
        e.reference = _LiftRef(e.reference, self)
        self._ref = e.reference
        orig = e._actuate

        def act(action, _orig=orig):
            self._in_act = True
            try:
                return _orig(action)
            finally:
                self._in_act = False
        e._actuate = act
        self._pending = None

    def set_stage(self, H, ff_m, gain):
        self._pending = (float(H), float(ff_m), float(gain))
        return True

    def get_stage(self):
        return {'H': self.r9.H, 'ff_m': self.ff_m, 'ff_gain': self.ff_gain}

    def reset(self, *a, **k):
        if self._pending is not None:
            H, self.ff_m, self.ff_gain = self._pending
            self.r9.H = H
            self.c10['v11']['clear_target_m'] = H
            self._pending = None
        self.ff_peak_rad = 0.0
        return super().reset(*a, **k)

    def episode_summary9(self):
        out = super().episode_summary9()
        out['ff_m'] = self.ff_m
        out['ff_gain'] = self.ff_gain
        out['ff_peak_deg'] = math.degrees(self.ff_peak_rad)
        return out


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = V12Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
