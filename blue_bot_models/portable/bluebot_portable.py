"""Blue Bot controllers in pure NumPy (no torch / stable-baselines3 needed) - reconstructs every model in this package from portable/<model>/.

    from bluebot_portable import Controller
    ctl = Controller('portable/v06b3a_300k')          # or goal_v2, v04a_500k, v05a_450k, v06a2_400k
    action = ctl.act(obs, t)                           # obs: the policy observation (first 106 entries are used), t: seconds since walking started
Action = residual action in [-1, 1]^8 (physical joint order); the joint target is ref_targets(phase, cmd, t) + 0.25 * filtered residual, exactly
as deploy/.../bluebot_deploy/controller.py does (residual filter 0.6, clip to the training limits).
Composite models (controller.json 'composite'):
    w(t) = 1 for t <= 1.5 s, cosine fade to 0 at 2.5 s, 0 afterwards
    x    = [ normalized base observation (106) | w(t), min(t, 2.5) / 2.5 | base action (8) ]            (116 inputs, all available on the Pi)
    a    = clip( a_base + K_s * w(t) * delta(x) [ + K_c * (1 - w(t)) * rho(x) ], -1, 1 )
Verified against the original SB3 controllers in simulation: tools/verify_package.py (portable/<model>/test_vectors.npz).
"""
import json
import math
from pathlib import Path

import numpy as np


class NumpyActor:
    """same format and arithmetic as deploy/walk_v2_goal2_*/bluebot_deploy/actor.py (ELU MLP, mirror-symmetric mean)."""

    def __init__(self, npz_path):
        z = np.load(npz_path)
        n = int(z['n_layers'])
        self.W = [z[f'W{i}'] for i in range(n)]
        self.b = [z[f'b{i}'] for i in range(n)]
        self.mean, self.var = z['obs_mean'], z['obs_var']
        self.clip, self.eps = float(z['clip_obs']), float(z['epsilon'])
        self.perm, self.sign = z['obs_perm'], z['obs_sign']
        self.aperm, self.asign = z['act_perm'], z['act_sign']
        self.mirror = bool(z['mirror'])
        self.obs_dim = self.W[0].shape[1]

    def normalize(self, obs):
        return np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)

    def _f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return self.W[-1] @ x + self.b[-1]

    def mean_action(self, x_norm):
        m = self._f(x_norm)
        if self.mirror:
            m = 0.5 * (m + self._f(x_norm[self.perm] * self.sign)[self.aperm] * self.asign)
        return m

    def __call__(self, obs):
        obs = np.asarray(obs, float)[:self.obs_dim]
        return np.clip(self.mean_action(self.normalize(obs)), -1.0, 1.0)


def window(t, full=1.5, end=2.5):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


class Controller:
    def __init__(self, folder):
        self.dir = Path(folder)
        self.spec = json.loads((self.dir / 'controller.json').read_text())
        s = self.spec
        if s['type'] == 'single':
            self.actor = NumpyActor(self.dir / s['actor'])
        else:
            self.base = NumpyActor(self.dir / s['base_actor'])
            self.startup = NumpyActor(self.dir / s['startup_actor'])
            self.cruise = NumpyActor(self.dir / s['cruise_actor']) if 'cruise_actor' in s else None
            self.ks, self.kc = float(s['startup_k']), float(s.get('cruise_k', 0.0))
            self.full, self.end = s['window_s']
        self.last = {}

    def act(self, obs, t=0.0):
        obs = np.asarray(obs, float)
        if self.spec['type'] == 'single':
            return self.actor(obs)
        bn = self.base.normalize(obs[:self.base.obs_dim])
        a_b = np.clip(self.base.mean_action(bn), -1.0, 1.0)
        w = window(t, self.full, self.end)
        x = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b])
        d = np.clip(self.startup.mean_action(x), -1.0, 1.0) if w > 0.0 else np.zeros(8)
        if self.cruise is not None and w < 1.0:
            r = np.clip(self.cruise.mean_action(x), -1.0, 1.0)
            a = np.clip(a_b + self.ks * w * d + self.kc * (1.0 - w) * r, -1.0, 1.0)
        else:
            r = np.zeros(8)
            a = np.clip(a_b + (self.ks * w) * d, -1.0, 1.0)
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'delta': d, 'rho': r}
        return a
