"""V23 environment (SIMULATION ONLY) = V22Env with an arm's target pattern; the curriculum interpolates timing, reference lift and stride scale
from V21's R0 (c = 0) to the arm's target (c = 1) together with every stop threshold; per-arm reward multipliers and height floor.
Evaluation (no curriculum) is exactly V22Env with the arm's target pattern under every Pi protection."""
import common23 as C3
from env_v22 import V22Env, RW, SHAPING_MAX_PER_TICK, lerp

C22 = C3.C22


class V23Env(V22Env):
    def __init__(self, cfg_d, arm, mode='train'):
        self.arm = C3.ARMS[arm]
        super().__init__(cfg_d, pattern=dict(self.arm['target']), mode=mode, train_cmds=self.arm['train_cmds'])
        self.low_floor_m = self.arm['floor_mm'] / 1000.0

    def _episode_pattern(self):
        T, R0 = self.target_pattern, C22.PATTERNS['R0']
        c = self.c_ep
        if c >= 1.0 - 1e-9:
            return dict(T)
        P = C22.pattern(f"{T['name']}@c{c:.2f}", lerp(R0['period'], T['period'], c), lerp(R0['swing_frac'], T['swing_frac'], c))
        P['lift_m'] = lerp(R0['lift_m'], T['lift_m'], c)
        P['speed_gain'] *= lerp(1.0, T.get('stride_scale', 1.0), c)
        return P

    def reset(self, *a, **k):
        out = super().reset(*a, **k)
        rw = dict(RW)
        if self.mode == 'train' and self.c_ep >= self.arm['rw_mult_from_c'] - 1e-9:
            for kk, m in self.arm['rw_mult'].items():
                rw[kk] = RW[kk] * m
        self.rw = rw
        self.shaping_max = SHAPING_MAX_PER_TICK + sum(rw[kk] - RW[kk] for kk in ('w_lat', 'w_head')) + 2 * (rw['w_tilt'] - RW['w_tilt'])
        return out


def make_env(cfg_d, rank, seed, arm):
    def _init():
        import copy
        from stable_baselines3.common.monitor import Monitor
        inner = V23Env(copy.deepcopy(cfg_d), arm, mode='train')
        inner.rank = rank
        env = Monitor(inner)
        env.reset(seed=seed + rank)
        return env
    return _init
