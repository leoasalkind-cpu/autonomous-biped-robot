"""Learned turn residual for turn_in_place_v1 (only used if the PPO pilot is run) - NumPy inference, Pi-portable.

    delta = K_LEARN * clip( 1/2 [ f(x) + M_a f(M_x x) ], -1, 1 )            (mirror-symmetric by construction)
    x = [ V05-A-normalised walker observation (106, FROZEN statistics) | turn features (14, tip_controller.features) |
          scripted action of this tick (8) ]                                   (128 entries, all available on the Pi)
ONE POLICY FOR BOTH COMMANDS: the turn features carry the SIGNED target / remaining angle; M_x flips their sign and mirrors the
walker observation (the walker's own obs_perm / obs_sign) and the foot offsets / actions (left <-> right legs). So the response to a
right turn is exactly the mirror image of the response to the same left turn. The output layer is zero-initialised -> an untrained
learner equals the scripted baseline exactly. It is added to the scripted action in every turn sub-phase (pivot, reset steps,
quiet, settle); outside a turn it is never called.
"""
from pathlib import Path

import numpy as np

K_LEARN = 0.3
N_OBS, N_FEAT, N_ACT = 106, 14, 8
N_ACTOR = N_OBS + N_FEAT + N_ACT
# feature layout (tip_controller.TurnInPlaceV1.features): target, remaining, lead, stroke, off_L, off_R, sub x4, t_sub, amp, beta, k
FEAT_PERM = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11, 12, 13]
FEAT_SIGN = [-1, -1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def mirror_maps(walker):
    b = walker.base
    perm = list(map(int, b.perm)) + [N_OBS + i for i in FEAT_PERM] + [N_OBS + N_FEAT + int(i) for i in b.aperm]
    sign = list(map(float, b.sign)) + [float(s) for s in FEAT_SIGN] + list(map(float, b.asign))
    assert len(perm) == N_ACTOR and sorted(perm) == list(range(N_ACTOR))
    return np.array(perm), np.array(sign), np.asarray(b.aperm, int), np.asarray(b.asign, float)


def features(walker, obs, feats, a_base):
    xn = walker.base.normalize(np.asarray(obs, float)[:walker.base.obs_dim])
    return np.concatenate([xn, np.asarray(feats, float), np.asarray(a_base, float)]).astype(np.float32)


class NumpyTurnPolicy:
    def __init__(self, npz, walker):
        z = np.load(npz)
        n = int(z['n_layers'])
        self.W = [z[f'W{i}'] for i in range(n)]
        self.b = [z[f'b{i}'] for i in range(n)]
        self.act = str(z['activation'])
        self.walker = walker
        self.perm, self.sign, self.aperm, self.asign = mirror_maps(walker)

    def f(self, x):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            x = W @ x + b
            x = np.tanh(x) if self.act == 'tanh' else np.maximum(x, 0.0)
        return self.W[-1] @ x + self.b[-1]

    def mean(self, x):
        x = np.asarray(x, float)
        return 0.5 * (self.f(x) + self.f(x[self.perm] * self.sign)[self.aperm] * self.asign)

    def __call__(self, obs, feats, a_base):
        return K_LEARN * np.clip(self.mean(features(self.walker, obs, feats, a_base)), -1.0, 1.0)


def export_sb3(zip_path, out_npz):
    """SB3 PPO zip of the learner -> portable npz (actor MLP + output layer; the mirror averaging is re-applied in NumPy)."""
    import torch as th
    from stable_baselines3 import PPO
    m = PPO.load(str(zip_path), device='cpu')
    lin = [l for l in m.policy.mlp_extractor.policy_net if isinstance(l, th.nn.Linear)] + [m.policy.action_net]
    d = {'n_layers': len(lin), 'activation': 'tanh'}
    for i, l in enumerate(lin):
        d[f'W{i}'], d[f'b{i}'] = l.weight.detach().numpy().astype(np.float64), l.bias.detach().numpy().astype(np.float64)
    np.savez(out_npz, **d)
    return out_npz


def load_turn_policy(path):
    """path: exported .npz or an SB3 .zip (exported next to it on first use)."""
    p = Path(path)
    if p.suffix == '.zip':
        npz = p.with_suffix('.actor.npz')
        if not npz.exists():
            export_sb3(p, npz)
        p = npz
    from sas_controller import WALKER_DIR
    from bluebot_portable import Controller
    return NumpyTurnPolicy(p, Controller(WALKER_DIR))
