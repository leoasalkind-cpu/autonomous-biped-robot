#!/usr/bin/env python3
"""V130 environment (SIMULATION ONLY, 12-19 16:40): "more stable no matter what happens". = V127's env (speedsters/v127_20261218/imit127.py,
unchanged: disturbances push / trip / slip / sag with an adaptive level, recovery freedom, per-episode friction band; actor observation
unchanged, so the V124 Pi launcher runs it) plus a direct reward for getting BACK to the balanced walk after a disturbance (all OFF by
default, so defaults = exactly V127):

V127 finding (REPORT_V127.md): recovery barely improved. Survival at a fixed strength stayed flat for 40M steps; the only signal for
recovering was "no fall" (the one-off fall cost). V130 adds a signal for doing it well:
  k_back      one-off bonus back_s s after each disturbance starts, if the robot is still going AND back in band, judged on the MEAN
              over the last back_win_s s (about half a step; single instants fail ~75 % of the time even in normal walking, 16:55 check):
                mean |pitch - teacher lean| <= back_tilt_deg, mean |roll| <= back_roll_deg, mean roll/pitch rate <= back_w rad/s,
                speed (v_ema) >= back_v_frac x the current speed plan. Thresholds calibrated on undisturbed walking (~90 % pass).
  k_up_rec    per tick during the recovery window (rec_s after a disturbance): k_up_rec x exp(-(tilt / up_sc_deg)^2), tilt = |pitch - teacher
              lean| + |roll| (deg): a dense "get upright" signal only while recovering (V127's global k_tilt 5 hurt normal walking).
Episode info adds back_n (checks done), back_ok (checks passed).
The exploration change (log_std bump, entropy bonus) is in train_v130.py, not here."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V127 = HERE.parent / 'v127_20261218'
sys.path.insert(0, str(V127))
import imit127 as J7  # noqa: E402

J5 = J7.J5
J = J7.J            # imit124
I = J7.I            # imit120
FAMILY = J7.FAMILY
KINDS = J7.KINDS
torsion_for_mu = J7.torsion_for_mu

CFG_EXTRA = dict(k_back=0.0, back_s=1.0, back_win_s=0.3, back_tilt_deg=8.0, back_roll_deg=8.0, back_w=1.5, back_v_frac=0.6,
                 k_up_rec=0.0, up_sc_deg=10.0)
CFG = dict(J7.CFG, **CFG_EXTRA)
W = I.W


def env_class():
    Base = J7.env_class()

    class RunRampEnv130(Base):
        def __init__(self, config=None, v_tgt=None, rsi=True, seed=0):
            super().__init__(config, v_tgt=v_tgt, rsi=rsi, seed=seed)
            for k, v in CFG_EXTRA.items():
                self.c.setdefault(k, v)

        def reset(self, *, seed=None, options=None):
            if hasattr(self, 'c'):
                for k, v in CFG_EXTRA.items():
                    self.c.setdefault(k, v)
            self._back, self._back_n, self._back_ok, self._hist = [], 0, 0, []
            return super().reset(seed=seed, options=options)

        def _start(self, t, kind, s, angle_deg=None):
            super()._start(t, kind, s, angle_deg)
            if not hasattr(self, '_back'):
                self._back, self._back_n, self._back_ok = [], 0, 0
            self._back.append(float(t))

        def _tilt(self):
            g = self.gravity_robot()
            pitch = math.atan2(g[0], -g[2])
            roll = math.atan2(-g[1], -g[2])
            return math.degrees(abs(pitch - float(self.X['pitch_rad']))), math.degrees(abs(roll))

        def step(self, action):
            obs, r, term, trunc, info = super().step(action)
            c = self.c
            P = self.P
            tp_, tr_ = self._tilt()
            w_ = self.gyro_robot()
            if not hasattr(self, '_hist'):
                self._hist = []
            self._hist.append((tp_, tr_, math.hypot(float(w_[0]), float(w_[1]))))
            nwin = max(1, int(round(float(c.get('back_win_s', 0.3)) / self.dt)))
            if len(self._hist) > nwin:
                del self._hist[:-nwin]
            if P is not None and P.get('on'):
                t1 = self.t_now()
                kb, ku = float(c.get('k_back', 0.0)), float(c.get('k_up_rec', 0.0))
                if ku > 0.0 and t1 <= P['rec_until'] and not term:
                    r += ku * math.exp(-((tp_ + tr_) / max(float(c['up_sc_deg']), 1e-3)) ** 2)
                if self._back:
                    keep = []
                    for t0 in self._back:
                        if term:
                            continue                                     # a fall: no bonus (the fall cost applies)
                        if t1 - t0 >= float(c['back_s']):
                            self._back_n += 1
                            H = np.asarray(self._hist, float)
                            tp, tr, wm = float(H[:, 0].mean()), float(H[:, 1].mean()), float(H[:, 2].mean())
                            ok = (tp <= float(c['back_tilt_deg']) and tr <= float(c['back_roll_deg'])
                                  and wm <= float(c['back_w'])
                                  and float(self.stats['v_ema']) >= float(c['back_v_frac']) * float(self.v_tgt))
                            if ok:
                                self._back_ok += 1
                                r += kb
                        else:
                            keep.append(t0)
                    self._back = [] if (term or trunc) else keep
            if 'imit' in info:
                info['imit'].update({'back_n': getattr(self, '_back_n', 0), 'back_ok': getattr(self, '_back_ok', 0)})
            return obs, float(r), term, trunc, info

    return RunRampEnv130


def make_env(rank, seed, v_top=None):
    def _init():
        import speed as V
        import common132  # noqa: F401
        import common13  # noqa: F401
        import dual_env as DE
        from stable_baselines3.common.monitor import Monitor
        Env = env_class()
        e = Env(V.cfg_d('v113'), rsi=True, seed=seed)
        if v_top is not None:
            e.set_vtop(v_top)
        DE.install(e)
        DE.STATE['cfg'] = 'A'
        e.reset(seed=seed)
        return Monitor(e)
    return _init
