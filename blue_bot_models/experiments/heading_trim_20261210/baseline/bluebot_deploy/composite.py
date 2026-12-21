"""V8-stack composite walker (V12 / V13 bundles) for the Pi launcher. NumPy only.

Same arithmetic as the verified V13 package (pi_check/verify_on_pi.py, experiments/walk_v10/physical/v10_collect.NpComposite):
    bn  = clip((obs[:106] - mean_V05A) / sqrt(var_V05A + eps), +-clip)             frozen V05-A observation normaliser
    a_b = clip(base(bn), -1, 1)                                                     frozen V05-A 450K actor
    w   = 1 for t <= 1.5 s, cosine fade to 0 at 2.5 s, 0 afterwards                 t = time since walking started
    x   = [bn, w, min(t, 2.5) / 2.5, a_b]                                            116 inputs
    d   = clip(startup(x), -1, 1) if w > 0 else 0                                   frozen V06-A2 startup module
    e   = clip(residual(x), -1, 1)                                                   the trained V8..V13 residual
    a   = clip(a_b + k_startup * w * d + k8 * e, -1, 1)
`a` replaces the single actor's action in WalkController: the residual filter, reference, scale and the TRAINING-limit
clip that follow are the launcher's unchanged pipeline (the same one the V8 env inherits from V05-A's env).
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

N_BASE = 106


class _Mlp:
    def __init__(self, path):
        z = np.load(path)
        n = int(z['n_layers'])
        self.W, self.b = [z[f'W{i}'] for i in range(n)], [z[f'b{i}'] for i in range(n)]
        self.p, self.s, self.ap, self.as_, self.mirror = z['obs_perm'], z['obs_sign'], z['act_perm'], z['act_sign'], bool(z['mirror'])

    def _f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        return self.W[-1] @ x + self.b[-1]

    def __call__(self, x):
        m = self._f(x)
        if self.mirror:
            m = 0.5 * (m + self._f(x[self.p] * self.s)[self.ap] * self.as_)
        return m


def window(t, full=1.5, end=2.5):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


class CompositeActor:
    needs_time = True

    def __init__(self, folder):
        f = Path(folder)
        self.spec = json.loads((f / 'controller.json').read_text())
        if self.spec.get('type') != 'v8_composite':
            raise ValueError(f'{f}: not a v8_composite bundle')
        z = np.load(f / 'base_norm.npz')
        # V05-A's VecNormalize covers its full observation (137); it is element-wise, so its first 106 entries give exactly
        # the bn[:106] the training stack uses (only obs[:106] reaches any of the three networks)
        self.mean, self.var = z['mean'][:N_BASE], z['var'][:N_BASE]
        self.clip, self.eps = float(z['clip_obs']), float(z['epsilon'])
        self.base, self.su, self.res = _Mlp(f / 'base_actor.npz'), _Mlp(f / 'startup_actor.npz'), _Mlp(f / 'residual_actor.npz')
        self.ks, self.k8 = float(self.spec['k_startup']), float(self.spec['k8'])
        self.full, self.end = self.spec.get('window_s', [1.5, 2.5])
        self.obs_dim = N_BASE
        self.last = {}
        h = hashlib.sha256()
        for name in ('controller.json', 'base_norm.npz', 'base_actor.npz', 'startup_actor.npz', 'residual_actor.npz'):
            h.update(hashlib.sha256((f / name).read_bytes()).digest())
        self.bundle_sha256 = h.hexdigest()

    def __call__(self, obs, t):
        obs = np.asarray(obs, float)
        if obs.shape != (N_BASE,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({N_BASE},)')
        bn = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a_b = np.clip(self.base(bn), -1, 1)
        w = window(t, self.full, self.end)
        x = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b])
        d = np.clip(self.su(x), -1, 1) if w > 0 else np.zeros(8)
        e = np.clip(self.res(x), -1, 1)
        raw = a_b + self.ks * w * d + self.k8 * e
        a = np.clip(raw, -1, 1)
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'd_s': d, 'e': e, 'a': a}
        return a, raw
