"""V13 environment (SIMULATION ONLY) = V12Env with the swing lift fixed at 0 (never changed), the V13 scorer R13, the toe-geometry clearance
point in the scorer state, and a per-episode speed command (speed objective: drawn from the unlocked ladder; evaluation: fixed by set_cmd).
Policy inputs are unchanged (the parent's 116 Pi-available entries with the parent's own fixed in-env scaling)."""
import numpy as np

from env_v12 import V12Env
from reward13 import R13

import common11 as C11

BOX = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)


class V13Env(V12Env):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        assert self.ff_m == 0.0
        self.r9 = R13(self.c10, self.env.dt, C11.REF_PERIOD)
        self._toe_sel = None
        self.cmd_fixed = None
        self.ladder, self.p_orig = None, 0.0
        self._cmd_rng = None
        self._n_reset = 0

    # -- command control
    def set_cmd(self, v):
        self.cmd_fixed = None if v is None else float(v)
        return True

    def set_speed_ladder(self, cmds, p_orig):
        self.ladder, self.p_orig = [float(c) for c in cmds], float(p_orig)
        return True

    def _draw_cmd(self):
        if self.cmd_fixed is not None:
            return self.cmd_fixed
        if not self.ladder:
            return float(self.c10['episode']['v'])
        if self._cmd_rng is None:
            self._cmd_rng = np.random.default_rng([int(getattr(self, 'rank', 0)), 1313])
        if self._cmd_rng.uniform() < self.p_orig:
            return 0.025
        return float(self._cmd_rng.choice(self.ladder))

    # -- toe geometry
    def _select_toes(self):
        e = self.env
        d, m = e.data, e.model
        yaw = float(e.yaw())
        fwd = np.array([np.cos(yaw), np.sin(yaw)])
        sel = []
        for leg in (0, 1):
            per = []
            for g in e.foot_geoms[leg]:
                R = d.geom_xmat[g].reshape(3, 3)
                dots = R[:2, :].T @ fwd
                i = int(np.argmax(np.abs(dots)))
                s = 1.0 if dots[i] > 0 else -1.0
                corners = BOX[BOX[:, i] == s]
                per.append((int(g), corners * m.geom_size[g]))
            sel.append(per)
        self._toe_sel = sel

    def toe_points(self):
        e = self.env
        d = e.data
        out = np.empty((2, 3))
        for leg in (0, 1):
            best = None
            for g, c in self._toe_sel[leg]:
                pts = d.geom_xpos[g] + c @ d.geom_xmat[g].reshape(3, 3).T
                p = pts[np.argmin(pts[:, 2])]
                if best is None or p[2] < best[2]:
                    best = p
            out[leg] = best
        return out

    def _state(self):
        st = super()._state()
        if self._toe_sel is None:
            self._select_toes()
        st['toe_z'] = self.toe_points()[:, 2].copy()
        return st

    def reset(self, *a, **k):
        c = self._draw_cmd()
        self.epi['pi']['v'] = c
        self.r9.cmd_v = c
        self._toe_sel = None
        self._n_reset += 1
        return super().reset(*a, **k)

    def episode_summary9(self):
        out = super().episode_summary9()
        out['cmd_v'] = self.r9.cmd_v
        return out


def make_env(cfg_d, rank, seed):
    def _init():
        from stable_baselines3.common.monitor import Monitor
        inner = V13Env(cfg_d)
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
