"""V11 environment (SIMULATION ONLY) = walk_v10 V10Env (the parent's V8 controller stack and observation handling, Pi profile, return to
crouch, hardware factor, sole / own-hip landmarks, friction treatment) with the V11 objective R11 and the extra simulation truth it needs:
  * the gait clock's scheduled swing progress per leg (SteppingReference.swing_u; leg 0 = physical left = foot 0) and the reference's
    own startup amplitude ramp (expected swings + their targets);
  * hip-pitch anchors and sole centers in 3-D (frontal-plane leg angle), hip-roll joints, torso roll;
  * after a WALKING STOP: R11.stop_charge (remaining penalties at their maximum) on top of the -50 stop penalty.
Policy inputs are unchanged (the parent's 116 Pi-available entries). Every V11 measurement is simulation truth (reward / evaluation only).
"""
import math

import numpy as np

import common11 as C11
from env_v10 import V10Env
from reward11 import R11


def smooth_step(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class V11Env(V10Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.r9 = R11(self.c10, self.env.dt, C11.REF_PERIOD)
        e = self.env
        self._ref = e.reference
        self._ramp_s = float(self._ref.p.ramp_s)
        self._roll_idx = (int(e.qpos_idx[0]), int(e.qpos_idx[4]))            # env joint order: 0 = physical left hip roll, 4 = right

    def _state(self):
        st = super()._state()
        e = self.env
        d = e.data
        ph = e.phase()
        su = [self._ref.swing_u(ph, leg) for leg in (0, 1)]
        st['swing_u'] = [-1.0 if u is None else float(u) for u in su]
        st['ramp'] = smooth_step(float(e.episode.t) / self._ramp_s) if self._ramp_s > 0 else 1.0
        st['hip3'] = d.xanchor[self._own_hip].copy()
        st['sole3'] = d.geom_xpos[e._sole].copy()
        g = e.gravity_robot()
        st['roll'] = math.degrees(math.atan2(-g[1], -g[2])) - self._m.get('r0', 0.0) if hasattr(self, '_m') and self._m else 0.0
        st['hip_roll_deg'] = [math.degrees(float(d.qpos[i] - e.servo.joint_offset[k])) for i, k in zip(self._roll_idx, (0, 4))]
        return st

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        m = self._m
        if term and m.get('stop') and m.get('ret') is None and self.c10['v11']['terminal'].get('charge_remaining_on_stop', True):
            ch = self.r9.stop_charge()
            r += ch
            self._a['stop_pen'] += ch
            v = info.get('v9')
            if v is not None:
                v['r_stop'] = self._a['stop_pen']
                v['r_total'] = self._a['r9_paid'] + self._a['stop_pen'] + self._a['ret']
                v['r11_pen_stop_charge'] = self.r9.pen['stop_charge']
                v['r11_pen_clear'] = self.r9.pen['clear']
                v['r11_pen_width'] = self.r9.pen['width']
                v['r11_pen_lean'] = self.r9.pen['lean']
                v['r11_pen_stance'] = self.r9.pen['stance']
                v['swings'] = [dict(s) for s in self.r9.swings]
        return obs, r, term, trunc, info

    def episode_summary9(self):
        out = super().episode_summary9()
        out['swings'] = [dict(s) for s in self.r9.swings]
        out['W0_m'] = self.r9.W0
        out['clear_target_m'] = self.r9.H
        out['terms'] = sorted(self.r9.terms)
        return out


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common11 as _C  # noqa: F401
        inner = V11Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
