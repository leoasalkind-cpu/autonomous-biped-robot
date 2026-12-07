"""V10 environment (SIMULATION ONLY) = walk_v9 V9Env (V8-C / V9-D controller and observation handling, 10 s Pi profile, Pi
return to crouch, hardware factor, terminal terms, per-episode reward audit) with
  * the V10 reward (reward10.R10) in place of R9, and the extra simulation-truth landmarks it needs (sole centers, each foot's own hip);
  * the arm's friction treatment: 'original' = V9's band rotation (V8Env's own 'bands'), 'expanded' = the 10-slot 60 / 30 / 10 mixture
    keyed only on (worker seed, episode count, rank), so arms B-E draw the identical friction sequence episode by episode.
Policy inputs are unchanged (the 116 Pi-available entries).
"""
import numpy as np

import common10 as C10
from env_v9 import V9Env
from reward10 import R10


class V10Env(V9Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        import mujoco
        self.c9 = cfg_d['robust']['v10']                 # V9Env.step reads hardware / terminal settings from here
        self.c10 = self.c9
        self.r9 = R10(self.c10, self.env.dt, C10.REF_PERIOD)
        m = self.env.model
        # each foot's own hip = its hip-PITCH joint anchor (the carrier bodies' origins sit on the fore-aft hip-roll axes, 51 mm apart
        # fore-aft at rest; the pitch anchors are symmetric). foot 0 = MJCF right chain = physical left.
        self._own_hip = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ('right_hip_pitch', 'left_hip_pitch')]
        fr = self.c10['friction']
        self.fkind = self.c10.get('friction_kind', 'original')
        if self.fkind == 'original':
            self.friction = {'kind': 'bands', 'bands': fr['original']['bands']}
        self._last_state = None

    # ------------------------------------------------------------------ friction
    def _draw_friction(self, rng_seed):
        if self.eval_cfg is not None or self.fkind == 'original':
            return super()._draw_friction(rng_seed)
        return expanded_draw(self.c10['friction'], int(rng_seed), int(self._fcount), int(self.rank))

    # ------------------------------------------------------------------ state
    def _state(self):
        st = super()._state()
        e = self.env
        d = e.data
        st['soles_xy'] = d.geom_xpos[e._sole][:, :2].copy()
        st['hip_each_xy'] = d.xanchor[self._own_hip][:, :2].copy()
        self._last_state = st
        return st

    def step(self, action):
        out = super().step(action)
        if self.trace9 is not None and self.trace9 and self._last_state is not None:
            self.trace9[-1].update({'soles_xy': self._last_state['soles_xy'], 'hip_each_xy': self._last_state['hip_each_xy']})
        return out

    def episode_summary9(self):
        out = super().episode_summary9()
        out['friction_kind'] = self.fkind
        return out


def expanded_draw(fr, seed, count, rank):
    ex = fr['expanded']
    slots = ex['slots']
    k = count + rank
    slot = slots[k % len(slots)]
    g = np.random.default_rng([seed, count, 10])
    if slot == 'orig':
        n_orig = (k // len(slots)) * slots.count('orig') + slots[:k % len(slots)].count('orig')
        b = n_orig % len(fr['original']['bands'])
        lo, hi = fr['original']['bands'][b]
        return float(g.uniform(lo, hi)), f'orig{b}'
    lo, hi = ex[slot]
    return float(g.uniform(lo, hi)), slot


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        import common10 as _C  # noqa: F401
        inner = V10Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
