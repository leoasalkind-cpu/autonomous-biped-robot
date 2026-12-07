"""Numpy re-implementation of the trained actor (deterministic action). No torch needed on the Pi.

    a = clip( 1/2 * ( f(x) + M_a f(M_s x) ), -1, 1 ),  x = clip((obs - mean) / sqrt(var + eps), -10, 10)
f = ELU MLP 256-128-64 + linear head. Matches SB3 PPO.predict(VecNormalize.normalize_obs(obs), deterministic=True)
(verified against it in tests/test_against_sim.py).
"""
import numpy as np


class NumpyActor:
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
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))     # ELU(alpha=1)
        return self.W[-1] @ x + self.b[-1]

    def __call__(self, obs):
        if obs.shape != (self.obs_dim,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({self.obs_dim},)')
        x = self.normalize(obs)
        mean = self._f(x)
        if self.mirror:
            mean = 0.5 * (mean + self._f(x[self.perm] * self.sign)[self.aperm] * self.asign)
        return np.clip(mean, -1.0, 1.0), mean
