"""Learned stop/stand residual for stop_and_stand_v1 (only used if the PPO pilot is run) - NumPy inference, Pi-portable.

    delta = K_LEARN * clip(mlp(x), -1, 1),  x = [ V05-A-normalised walker observation (106, the FROZEN V05-A statistics) |
                                                  stop features (3) | walker action (8) | scripted stand action (8) ]   (125, Pi inputs only)
It is added to the scripted stand action, so it acts only through the stand blend (beta): while walking (beta = 0) the frozen
V06-B3-A walker is untouched. The output layer is zero-initialised -> an untrained learner equals the baseline exactly.
"""
from pathlib import Path

import numpy as np

K_LEARN = 0.3
N_ACTOR = 106 + 3 + 8 + 8


def features(walker, obs, feats, a_walk, a_pd):
    xn = walker.base.normalize(np.asarray(obs, float)[:walker.base.obs_dim])
    return np.concatenate([xn, feats, a_walk, a_pd]).astype(np.float32)


class NumpyStandPolicy:
    def __init__(self, npz, walker):
        z = np.load(npz)
        n = int(z['n_layers'])
        self.W = [z[f'W{i}'] for i in range(n)]
        self.b = [z[f'b{i}'] for i in range(n)]
        self.act = str(z['activation'])
        self.walker = walker

    def mean(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.tanh(x) if self.act == 'tanh' else np.maximum(x, 0.0)
        return self.W[-1] @ x + self.b[-1]

    def __call__(self, obs, feats, a_walk, a_pd):
        return K_LEARN * np.clip(self.mean(features(self.walker, obs, feats, a_walk, a_pd)), -1.0, 1.0)


def export_sb3(zip_path, out_npz):
    """SB3 PPO zip of the learner -> portable npz (actor only)."""
    import torch as th
    from stable_baselines3 import PPO
    m = PPO.load(str(zip_path), device='cpu')
    lin = [l for l in m.policy.mlp_extractor.policy_net if isinstance(l, th.nn.Linear)] + [m.policy.action_net]
    d = {'n_layers': len(lin), 'activation': 'tanh'}
    for i, l in enumerate(lin):
        d[f'W{i}'], d[f'b{i}'] = l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64)
    np.savez(out_npz, **d)
    return out_npz


def load_stand_policy(path):
    """path: exported .npz or an SB3 .zip (exported next to it on first use). The walker instance is attached by the controller."""
    p = Path(path)
    if p.suffix == '.zip':
        npz = p.with_suffix('.actor.npz')
        if not npz.exists():
            export_sb3(p, npz)
        p = npz
    from sas_controller import WALKER_DIR
    from bluebot_portable import Controller
    return NumpyStandPolicy(p, Controller(WALKER_DIR))
