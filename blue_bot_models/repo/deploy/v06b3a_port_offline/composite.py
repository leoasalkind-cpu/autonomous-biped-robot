"""OFFLINE PORT (not wired into any launcher): V06-B3-A 300K composite walker in the Pi runtime's own arithmetic.

    from composite import CompositeActor, CompositeWalkController
    ctl = CompositeWalkController(cfg, CompositeActor(walker_dir))     # same start / act / advance as WalkController

a = clip(a_base + K_s w(t) delta(x) + K_c (1 - w(t)) rho(x), -1, 1)
    a_base = the base actor (V05-A 450K, byte-identical to portable/v05a_450k/actor.npz) on the 106-entry observation
    x      = [base-normalized observation (106) | w(t), min(t, 2.5) / 2.5 | a_base (8)]      (116 inputs)
    w(t)   = 1 for t <= 1.5 s, cosine fade to 0 at 2.5 s, 0 afterwards; t = controller time since walking started (ctl.t)
Uses bluebot_deploy.actor.NumpyActor (the Pi's actor class) for all three networks.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'walk_floor_compare_stage'))

from bluebot_deploy.actor import NumpyActor  # noqa: E402
from bluebot_deploy.controller import WalkController  # noqa: E402


def window(t, full=1.5, end=2.5):
    if t <= full:
        return 1.0
    if t >= end:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (t - full) / (end - full)))


def _mean(actor, x_norm):
    m = actor._f(x_norm)
    if actor.mirror:
        m = 0.5 * (m + actor._f(x_norm[actor.perm] * actor.sign)[actor.aperm] * actor.asign)
    return m


class CompositeActor:
    def __init__(self, folder):
        d = Path(folder)
        s = json.loads((d / 'controller.json').read_text())
        assert s['type'] == 'composite'
        self.base = NumpyActor(d / s['base_actor'])
        self.startup = NumpyActor(d / s['startup_actor'])
        self.cruise = NumpyActor(d / s['cruise_actor'])
        self.ks, self.kc = float(s['startup_k']), float(s['cruise_k'])
        self.full, self.end = (float(v) for v in s['window_s'])
        self.last = {}

    def __call__(self, obs, t):
        obs = np.asarray(obs, float)
        if obs.shape != (self.base.obs_dim,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({self.base.obs_dim},)')
        bn = self.base.normalize(obs)
        a_b = np.clip(_mean(self.base, bn), -1.0, 1.0)
        w = window(t, self.full, self.end)
        x = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b])
        d = np.clip(_mean(self.startup, x), -1.0, 1.0) if w > 0.0 else np.zeros(8)
        r = np.clip(_mean(self.cruise, x), -1.0, 1.0) if w < 1.0 else np.zeros(8)
        raw = a_b + self.ks * w * d + self.kc * (1.0 - w) * r
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'delta': d, 'rho': r}
        return np.clip(raw, -1.0, 1.0), raw


class CompositeWalkController(WalkController):
    """WalkController with the composite actor: identical observation, reference, residual filter and clipping; the only
    difference is that the actor also receives the controller time self.t (seconds since start())."""

    def act(self):
        action, raw = self.actor(self.obs, self.t)
        self.last_action = action
        self.res_f = self.res_filter * action + (1 - self.res_filter) * self.res_f
        q_ref = self.ref_targets(self.phase, self.t)
        target = np.clip(q_ref + self.res_scale * self.res_f, self.lo, self.hi)
        return target, {'action': action, 'raw_action': raw, 'q_ref': q_ref, 'phase': self.phase % 1.0, 't': self.t,
                        'composite': dict(self.actor.last)}
