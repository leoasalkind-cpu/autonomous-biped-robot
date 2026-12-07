"""V06-A learned startup stabilizer: a small correction policy that acts ONLY during the first 2.5 s and adds to the action of
the FROZEN V05-A 450K cruising policy. Shared by training (v06_env), evaluation (v06_eval), video and export.

    a_applied = clip( a_V05A(obs) + K * w(t) * delta(x),  -1, 1 )          K = 0.6 (action units; 1 unit = 0.25 rad residual)
    w(t)      = 1 for t <= 1.5 s, cosine fade to 0 at 2.5 s, 0 afterwards  -> after 2.5 s the robot runs V05-A exactly
    x         = [ V05-A's normalized actor obs (106) | w(t), min(t, 2.5) / 2.5 | a_V05A (8) | V05-A's normalized privileged obs (31) ]
                 actor sees the first 116 entries (all available on the Pi: IMU, servo feedback, command, gait clock, the
                 controller's own time since start and the cruise policy's own action); the 31 privileged entries feed only
                 the critic during training (exactly like every earlier policy).
Mirror symmetry: the same construction as V05-A (mean = 1/2 (f(x) + M f(M x))), with the maps extended to the new inputs.
Zero initialisation of the correction's output layer -> delta = 0 -> the composite is bit-identical to V05-A until trained.
"""
import math
import pickle
from pathlib import Path

import numpy as np

K = 0.6
W_FULL_S = 1.5
W_END_S = 2.5
N_BASE_ACTOR = 106
N_BASE = 137
N_EXTRA = 10                     # w, tau, a_base(8)
ACTOR_DIM = N_BASE_ACTOR + N_EXTRA
OBS_DIM = N_BASE + N_EXTRA


def window(t):
    if t <= W_FULL_S:
        return 1.0
    if t >= W_END_S:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - W_FULL_S) / (W_END_S - W_FULL_S)))


def learner_obs(base_norm, t, a_base):
    """base_norm: (137,) or (n, 137) V05-A-normalized obs; t seconds since start; a_base (8,) or (n, 8)."""
    b = np.atleast_2d(np.asarray(base_norm, np.float32))
    a = np.atleast_2d(np.asarray(a_base, np.float32))
    n = b.shape[0]
    tt = np.atleast_1d(np.asarray(t, float))
    if tt.size == 1:
        tt = np.full(n, float(tt[0]))
    ext = np.stack([np.array([window(x) for x in tt]), np.minimum(tt, W_END_S) / W_END_S], axis=1).astype(np.float32)
    return np.concatenate([b[:, :N_BASE_ACTOR], ext, a, b[:, N_BASE_ACTOR:]], axis=1)


def extended_mirror(base_policy):
    """V05-A's mirror maps (stored in its policy buffers) -> maps for the 147-entry learner observation."""
    op = base_policy.obs_perm.cpu().numpy().astype(int)
    os_ = base_policy.obs_sign.cpu().numpy().astype(float)
    ap = base_policy.act_perm.cpu().numpy().astype(int)
    as_ = base_policy.act_sign.cpu().numpy().astype(float)
    if not (np.all(op[:N_BASE_ACTOR] < N_BASE_ACTOR) and np.all(op[N_BASE_ACTOR:] >= N_BASE_ACTOR)):
        raise ValueError('base mirror permutation mixes actor and privileged inputs')
    perm = np.concatenate([op[:N_BASE_ACTOR], [N_BASE_ACTOR, N_BASE_ACTOR + 1], N_BASE_ACTOR + 2 + ap, op[N_BASE_ACTOR:] + N_EXTRA])
    sign = np.concatenate([os_[:N_BASE_ACTOR], [1.0, 1.0], as_, os_[N_BASE_ACTOR:]])
    assert sorted(perm.tolist()) == list(range(OBS_DIM))
    return perm, sign, ap, as_


def init_critic_from_base(learner_policy, base_policy):
    """Copy V05-A's critic into the learner's critic (same widths): the base inputs keep their weights, the 10 new inputs
    start at zero, so the learner's value function starts as V05-A's (no cold critic -> no need for a larger learning rate)."""
    import torch as th
    lb = list(learner_policy.mlp_extractor.value_net)
    bb = list(base_policy.mlp_extractor.value_net)
    lin_l = [m for m in lb if isinstance(m, th.nn.Linear)]
    lin_b = [m for m in bb if isinstance(m, th.nn.Linear)]
    if [m.weight.shape[0] for m in lin_l] != [m.weight.shape[0] for m in lin_b]:
        raise ValueError('critic widths differ from the base policy')
    cols = list(range(N_BASE_ACTOR)) + list(range(ACTOR_DIM, OBS_DIM))      # learner columns that carry base inputs
    with th.no_grad():
        W0 = th.zeros_like(lin_l[0].weight)
        W0[:, cols] = lin_b[0].weight
        lin_l[0].weight.copy_(W0)
        lin_l[0].bias.copy_(lin_b[0].bias)
        for a, b in zip(lin_l[1:], lin_b[1:]):
            a.weight.copy_(b.weight)
            a.bias.copy_(b.bias)
        learner_policy.value_net.weight.copy_(base_policy.value_net.weight)
        learner_policy.value_net.bias.copy_(base_policy.value_net.bias)


def zero_actor_output(learner_policy):
    import torch as th
    with th.no_grad():
        learner_policy.action_net.weight.zero_()
        learner_policy.action_net.bias.zero_()


class FrozenBase:
    """V05-A 450K: its PPO actor (deterministic mean, as every evaluation uses) + its own frozen VecNormalize statistics."""

    def __init__(self, zip_path, pkl_path):
        import torch as th
        from stable_baselines3 import PPO
        th.set_num_threads(1)
        self.model = PPO.load(str(zip_path), device='cpu')
        with open(pkl_path, 'rb') as f:
            self.vn = pickle.load(f)
        self.vn.training = False
        self.vn.norm_reward = False

    def norm(self, obs):
        return self.vn.normalize_obs(np.asarray(obs, np.float64))

    def act(self, obs_norm):
        a, _ = self.model.predict(np.atleast_2d(obs_norm), deterministic=True)
        return a.reshape(-1, 8)


class StartupModule:
    """The trained correction (SB3 PPO zip of the learner). delta(x) deterministic, clipped to [-1, 1]."""

    def __init__(self, zip_path):
        import torch as th
        from stable_baselines3 import PPO
        th.set_num_threads(1)
        self.model = PPO.load(str(zip_path), device='cpu')

    def delta(self, x):
        d, _ = self.model.predict(np.atleast_2d(x), deterministic=True)
        return np.clip(d.reshape(-1, 8), -1.0, 1.0)


def compose(a_base, delta, t, k=None):
    """k: the correction gain of this module (V06-A: K = 0.6, the default; V06-A2 records its own in the spec)."""
    return np.clip(np.asarray(a_base) + (K if k is None else k) * window(t) * np.asarray(delta), -1.0, 1.0)


class Composite:
    """Evaluation-time policy with SB3's predict() signature, used inside the existing episode loops (ss_eval, compare_view):
    predict(obs_norm) receives V05-A-normalized observations (the loop normalizes with the base VecNormalize) and reads the
    controller time from the live env (`clock` callable -> seconds since the episode start, = the Pi controller's t)."""

    def __init__(self, base, module, clock, k=None):
        self.base, self.module, self.clock, self.k = base, module, clock, (K if k is None else float(k))
        self.last = {}

    def predict(self, obs_norm, deterministic=True, state=None, episode_start=None):
        obs_norm = np.atleast_2d(obs_norm)
        t = float(self.clock())
        a_b = self.base.act(obs_norm)
        if window(t) <= 0.0 or self.module is None:
            d = np.zeros_like(a_b)
        else:
            d = self.module.delta(learner_obs(obs_norm, t, a_b))
        a = compose(a_b, d, t, self.k)
        self.last = {'t': t, 'a_base': a_b[0], 'delta': d[0], 'w': window(t)}
        return a, None


def spec(learner_zip, k=None):
    """Policy spec understood by v06_eval's loader: ('v06', learner zip, base zip, base vecnormalize[, gain k]).
    The 4-element form is V06-A's (k = K = 0.6); V06-A2 appends its own gain."""
    from v06_common import V05A
    sp = ('v06', str(learner_zip), str(V05A) + '.zip', str(V05A) + '_vecnormalize.pkl')
    return sp if k is None or abs(float(k) - K) < 1e-12 else sp + (float(k),)


def is_spec(p):
    return isinstance(p, (tuple, list)) and len(p) in (4, 5) and p[0] == 'v06'


def spec_k(p):
    return float(p[4]) if len(p) == 5 else K


def stem_of(learner_zip):
    return Path(str(learner_zip)[:-4] if str(learner_zip).endswith('.zip') else str(learner_zip))
