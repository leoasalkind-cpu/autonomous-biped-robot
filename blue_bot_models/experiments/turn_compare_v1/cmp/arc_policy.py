"""Learned arc residual for candidates B and C (identical architecture) - NumPy inference, Pi-portable.

    delta = [ K_LEARN x clip(m[0:8], -1, 1)  (joint residual, action units)  |  K_STEER x clip(m[8], -1, 1)  (heading-target offset, rad) ]
    m = 1/2 [ f(x) + M_a f(M_x x) ]                                           (mirror-symmetric by construction)
    x = [ walker observation normalised with the walker's FROZEN statistics (106) | arc features (12, ArcTurnV1.features) |
          scripted action of this tick (8) ]                                    (126 Pi-available inputs)
ONE POLICY FOR turn_left AND turn_right: M_x mirrors the walker observation (its own obs_perm / obs_sign), flips the signed arc
features and swaps the legs of the scripted action; M_a swaps the legs of the joint residual and flips the steering offset.
The output layer is zero-initialised: an untrained learner equals the scripted arc exactly.
"""
from pathlib import Path

import numpy as np

from arc_controller import K_STEER

K_LEARN = 0.3
N_OBS, N_FEAT, N_JOINT = 106, 12, 8
N_ACT = N_JOINT + 1
N_ACTOR = N_OBS + N_FEAT + N_JOINT
# features: target, radius, s/d, remaining, plan-progress, guard-progress, v, walk, stop, t_sub, amp, steer
FEAT_SIGN = [-1, 1, 1, -1, -1, -1, 1, 1, 1, 1, 1, -1]


def mirror_maps(walker):
    b = walker.base
    perm = list(map(int, b.perm)) + [N_OBS + i for i in range(N_FEAT)] + [N_OBS + N_FEAT + int(i) for i in b.aperm]
    sign = list(map(float, b.sign)) + [float(s) for s in FEAT_SIGN] + list(map(float, b.asign))
    aperm = list(map(int, b.aperm)) + [N_JOINT]
    asign = list(map(float, b.asign)) + [-1.0]
    assert len(perm) == N_ACTOR and sorted(perm) == list(range(N_ACTOR)) and sorted(aperm) == list(range(N_ACT))
    return np.array(perm), np.array(sign), np.array(aperm, int), np.array(asign, float)


def features(walker, obs, feats, a_base):
    xn = walker.base.normalize(np.asarray(obs, float)[:walker.base.obs_dim])
    return np.concatenate([xn, np.asarray(feats, float), np.asarray(a_base, float)]).astype(np.float32)


def scale(m):
    m = np.clip(np.asarray(m, float), -1.0, 1.0)
    return np.concatenate([K_LEARN * m[:N_JOINT], [K_STEER * m[N_JOINT]]])


class NumpyArcPolicy:
    def __init__(self, npz, walker):
        z = np.load(npz)
        n = int(z['n_layers'])
        self.W = [z[f'W{i}'] for i in range(n)]
        self.b = [z[f'b{i}'] for i in range(n)]
        assert self.W[0].shape[1] == N_ACTOR and self.W[-1].shape[0] == N_ACT, 'not an arc policy export'
        self.walker = walker
        self.perm, self.sign, self.aperm, self.asign = mirror_maps(walker)

    def f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = np.tanh(W @ x + b)
        return self.W[-1] @ x + self.b[-1]

    def mean(self, x):
        x = np.asarray(x, float)
        return 0.5 * (self.f(x) + self.f(x[self.perm] * self.sign)[self.aperm] * self.asign)

    def __call__(self, obs, feats, a_base):
        return scale(self.mean(features(self.walker, obs, feats, a_base)))


def export_sb3(zip_path, out_npz):
    import torch as th
    from stable_baselines3 import PPO
    m = PPO.load(str(zip_path), device='cpu')
    lin = [l for l in m.policy.mlp_extractor.policy_net if isinstance(l, th.nn.Linear)] + [m.policy.action_net]
    d = {'n_layers': len(lin), 'activation': 'tanh'}
    for i, l in enumerate(lin):
        d[f'W{i}'], d[f'b{i}'] = l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64)
    np.savez(out_npz, **d)
    return out_npz


def load_arc_policy(path):
    p = Path(path)
    if p.suffix == '.zip':
        npz = p.with_suffix('.actor.npz')
        if not npz.exists():
            export_sb3(p, npz)
        p = npz
    from sas_controller import WALKER_DIR
    from bluebot_portable import Controller
    return NumpyArcPolicy(p, Controller(WALKER_DIR))
