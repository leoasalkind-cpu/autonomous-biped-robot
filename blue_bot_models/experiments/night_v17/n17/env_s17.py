"""V17 hybrid Stop_and_Stand() environment (SIMULATION ONLY).

HybridStop = V15Env (learner mode, 152 inputs, identical observation to v15_v13_straight) with a HANDOFF after the request:
  the V15 learner brakes and steps out as trained; once both feet carry >= accept_bw body weight continuously for accept_s, and at least
  min_after_req_s after the request, the learner's authority lambda fades by smoothstep over handoff_s from 1 to k_post (0 = the pure
  stop_and_stand_v1 stand controller). lambda scales the learner output everywhere (walking composite during the cross-fade and the stand residual).
Handoff measurements (simulation truth): torso speed / acceleration, sole slide and steps in the 0.6 s after the handoff vs the 0.3 s before."""
import math

import numpy as np

from env_s15 import V15Env, smooth


class HybridStop(V15Env):
    def __init__(self, cfg_d, mode='learner'):
        self.h17 = cfg_d['robust']['v10']['s17']
        super().__init__(cfg_d, mode=mode)

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        self.lam = 1.0
        self._acc_t = 0.0
        self.m17 = {'handoff_t': None, 'handoff_after_req_s': None, 'pre': {'v_max': 0.0}, 'post': {'v_max': 0.0, 'acc_max': 0.0, 'slide_mm': 0.0, 'steps': 0},
                    'lam_min': 1.0}
        self._vprev = None
        self._vbuf = []
        self._steps_at_handoff = None
        return obs, info

    def _stop_step(self, action):
        e, H = self.env, self.h17
        t = float(e.episode.t)
        ts = t - self.req_t
        if H.get('enabled', True) and self.m17['handoff_t'] is None:
            loads = np.asarray(e.tracker.loads, float) / e.weight
            if min(loads) >= H['accept_bw']:
                self._acc_t += e.dt
            else:
                self._acc_t = 0.0
            if self._acc_t >= H['accept_s'] - 1e-9 and ts >= H['min_after_req_s'] - 1e-9:
                self.m17['handoff_t'] = t
                self.m17['handoff_after_req_s'] = ts
                self._steps_at_handoff = int(e.tracker.alt_steps)
                self._slide0 = self._sole_xy15()
                self.m17['pre']['v_max'] = max(self._vbuf[-15:] or [0.0])
        if self.m17['handoff_t'] is not None:
            self.lam = 1.0 - (1.0 - H['k_post']) * smooth((t - self.m17['handoff_t']) / H['handoff_s'])
        self.m17['lam_min'] = min(self.m17['lam_min'], self.lam)
        out = super()._stop_step(self.lam * np.asarray(action, np.float64))
        # handoff measurements
        v = e.data.qvel[0:2].copy()
        sp = float(np.linalg.norm(v))
        t2 = float(e.episode.t)
        ho = self.m17['handoff_t']
        self._vbuf.append(sp)
        if ho is not None:
            if ho <= t2 <= ho + 0.6:
                P = self.m17['post']
                P['v_max'] = max(P['v_max'], sp)
                if self._vprev is not None:
                    P['acc_max'] = max(P['acc_max'], float(np.linalg.norm(v - self._vprev)) / e.dt)
                P['slide_mm'] = max(P['slide_mm'], 1000.0 * float(np.linalg.norm(self._sole_xy15() - self._slide0, axis=1).max()))
                P['steps'] = int(e.tracker.alt_steps) - self._steps_at_handoff
        self._vprev = v
        obs, r, term, trunc, info = out
        if term or trunc:
            info = dict(info)
            info['v9']['s17'] = dict(self.m17)
        return obs, r, term, trunc, info


def make_env(cfg_d, rank, seed, mode='learner'):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = HybridStop(cfg_d, mode=mode)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
