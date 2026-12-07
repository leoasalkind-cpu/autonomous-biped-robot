"""V14 environment (SIMULATION ONLY) = V13Env (swing lift 0, toe geometry, V13 scorer) with:
  * the V14 scorer R14 (balance + lane terms), fed the torso's absolute forward pitch and pitch rate (simulation truth, never a policy input);
  * PITCH DISTURBANCES: an instantaneous change of the torso angular velocity about the walking direction's lateral axis (+ = nose down);
    training: random (config14 push.train); evaluation: set_push([...]) with kicks at fixed gait phases and magnitudes (repeatable);
  * an extra balance-stop penalty (tilt / rotation / fall / break while walking) on top of the existing stop penalty;
  * per-episode pitch trace (every 0.1 s) and the applied kicks in the episode summary.
Policy inputs are unchanged (the parent's 116 Pi-available entries with its own fixed in-env scaling)."""
import math

import numpy as np

import common11 as C11
from env_v13 import V13Env
from reward14 import R14

BAL = ('tilt', 'gyro', 'fell', 'broke')


class V14Env(V13Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.r9 = R14(self.c10, self.env.dt, C11.REF_PERIOD)
        self.v14 = self.c10['v14']
        self.push_train = self.v14.get('push')
        self.push_eval = None
        self._prng = None
        self.kicks, self.plan, self.ptrace = [], [], []
        self.bal_pen = 0.0
        self.root_body = None

    # -- Lane B curriculum: the clearance target H (R11 height credit, V13 bonus threshold, weaker-foot payment)
    def set_clear_target(self, H):
        self.r9.H = float(H)
        if 'clear13' in self.r9.v13:
            self.r9.v13['clear13']['target_m'] = float(H)
        return True

    # -- disturbances
    def set_push(self, spec):
        """spec: None or list of {'phase': p, 'mag': rad/s (+ forward), 't_min': s} (evaluation; repeatable)."""
        self.push_eval = None if not spec else [dict(s) for s in spec]
        return True

    def _plan(self):
        if self.eval_cfg is not None:
            return [dict(s, done=False) for s in (self.push_eval or [])]
        P = self.push_train
        if not P:
            return []
        if self._prng is None:
            self._prng = np.random.default_rng([int(getattr(self, 'rank', 0)), 1414])
        r = self._prng
        if r.uniform() >= P['p_episode']:
            return []
        n = int(r.integers(1, P['n_max'] + 1))
        out = []
        for _ in range(n):
            mag = float(r.uniform(*P['mag_rad_s'])) * (1.0 if r.uniform() < P['p_forward'] else -1.0)
            out.append({'t': float(r.uniform(*P['t_window_s'])), 'mag': mag, 'done': False})
        return out

    def kick(self, mag):
        e = self.env
        d = e.data
        if self.root_body is None:
            self.root_body = int(e.root)
        yaw = float(e.yaw())
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        R = d.xmat[self.root_body].reshape(3, 3)
        d.qvel[3:6] += R.T @ (mag * left)                     # free-joint angular velocity is in the body frame

    def _due(self):
        e = self.env
        t = float(e.episode.t)
        if self._m.get('ret') is not None:
            return
        ph = float(e.phase()) % 1.0
        dph = e.dt / C11.REF_PERIOD
        for k in self.plan:
            if k['done']:
                continue
            if 'phase' in k:
                if t >= k['t_min'] and ((ph - k['phase']) % 1.0) < dph:
                    self.kick(k['mag'])
                    k['done'] = True
                    self.kicks.append({'t': t, 'phase': ph, 'mag': k['mag']})
            elif t >= k['t']:
                self.kick(k['mag'])
                k['done'] = True
                self.kicks.append({'t': t, 'phase': ph, 'mag': k['mag']})

    # -- state for the scorer
    def _state(self):
        st = super()._state()
        e = self.env
        g = e.gravity_robot()
        st['pitch_abs'] = math.degrees(math.atan2(g[0], -g[2]))
        st['pitch_rate_dps'] = math.degrees(float(e.gyro_robot()[1]))
        return st

    # -- gym API
    def reset(self, *a, **k):
        self.kicks, self.ptrace, self.bal_pen = [], [], 0.0
        out = super().reset(*a, **k)
        self.plan = self._plan()
        return out

    def step(self, action):
        self._due()
        obs, r, term, trunc, info = super().step(action)
        e = self.env
        t = float(e.episode.t)
        if self._m.get('ret') is None and (not self.ptrace or t - self.ptrace[-1][0] >= 0.1 - 1e-9):
            g = e.gravity_robot()
            self.ptrace.append((round(t, 3), round(math.degrees(math.atan2(g[0], -g[2])), 3)))
        if term and self._m.get('stop') in BAL and self._m.get('ret') is None:
            x = float(self.v14['balance']['bal_stop_extra']) if self.v14.get('lane') else 0.0
            r += x
            self.bal_pen += x
            if 'v9' in info:
                info['v9']['r14_bal_stop'] = self.bal_pen
        if (term or trunc) and 'v9' in info:
            info['v9']['kicks'] = list(self.kicks)
            info['v9']['pitch_trace'] = list(self.ptrace)
            info['v9']['r14_bal_stop'] = self.bal_pen
        return obs, r, term, trunc, info


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = V14Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
