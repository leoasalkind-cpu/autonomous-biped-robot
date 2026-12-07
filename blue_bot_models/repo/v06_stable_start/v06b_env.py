"""V06-B Progressive Speed: training environment (SIMULATION ONLY; PREPARED - its launcher refuses to train unless V06-A passed).

The PPO learner is the CRUISING policy (initialised from V05-A 450K, the base inside the promoted V06-A composite); the V06-A
startup correction is FROZEN inside the env and keeps acting in the first 2.5 s exactly as in the promoted V06-A:
    a_applied = clip(a_learner + K w(t) delta_V06A(x), -1, 1),  x built from the learner's normalized obs, t and a_learner
Observation normalisation is frozen at V05-A's statistics (the startup module was trained on them).
Start states and startup costs: V06-A's (robot 0.8 settled + standable + phase 0 p 0.5 + kicks; legacy 0.2; costs at level 1
for t <= 2.5 s) - so raising the speed is paid for if the start gets worse. Everything else is V05Env's (V04 touchdown
objective, correlated actuator randomization, CoM / IMU / latency randomization, stops) with the speed cap set by the
V06-B stage schedule (0.065 -> 0.070 -> 0.075 [-> 0.080 optional]).
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402,F401
import v06_startup as S  # noqa: E402
from v06_env import V06StartupEnv  # noqa: E402


class V06BEnv(V06StartupEnv):
    """Reuses V06StartupEnv's start states, cost terms and bookkeeping; swaps the roles: the learner is the cruise policy,
    the startup correction is the frozen module. No continuation trick: the learner acts for the whole episode."""

    def __init__(self, cfg_d, module_zip, base_zip=None, base_pkl=None, overrides=None, module_k=None):
        super().__init__(cfg_d, base_zip, base_pkl, overrides)
        self.module = S.StartupModule(module_zip)
        self.module_k = S.K if module_k is None else float(module_k)
        self.observation_space = self.env.observation_space
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        return self._raw, {'v06_start': self._ep['kind']}

    def _learner_obs(self, raw):                                   # (called by the parent's reset / step)
        self._raw = np.asarray(raw)
        return self._raw

    def step(self, action):
        e, ep = self.env, self._ep
        t0 = e.episode.t
        w = S.window(t0)
        a_l = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        if w > 0.0:
            bn = self.base.norm(self._raw)
            delta = self.module.delta(S.learner_obs(bn, t0, a_l))[0]
        else:
            delta = np.zeros(8)
        raw, r, term, trunc, info = e.step(S.compose(a_l, delta, t0, self.module_k))
        cost = 0.0
        if t0 < S.W_END_S:
            cost = self._costs(delta, w)
            ep['d_prev'] = delta
            if e.episode.t >= S.W_END_S - 1e-9 and not ep['done_window']:
                ep['done_window'] = True
                if int(e.tracker.alt_steps) - ep['alt0'] < self.v['min_alt_steps']:
                    cost += self.v['w_stall_end']
                    ep['c']['stall'] += self.v['w_stall_end']
        r = float(r) - self.lam * cost
        self._raw = np.asarray(raw)
        if term or trunc:
            info = dict(info)
            info['v06'] = {'kind': ep['kind'], 'surge_max_mm': ep['surge_max_mm'], 'pitch_max': ep['pitch_max'], 'pitch_min': ep['pitch_min'],
                           'fell_window': float(bool(term) and e.episode.t < S.W_END_S), 'cont_fell': float(bool(term) and e.episode.t >= S.W_END_S),
                           **{f'cost_{k}': c for k, c in ep['c'].items()}}
        return self._raw, r, bool(term), bool(trunc), info
