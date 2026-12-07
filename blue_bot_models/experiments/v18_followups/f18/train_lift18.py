#!/usr/bin/env python3
"""V18 lift pilot (SIMULATION ONLY): V17's own trainer (train17.main: PPO from V14 Lane B checkpoint_13000k, V16 mean-ankle-lift reward,
DEV monitors every --every steps, best-balanced checkpoint selection, 2/3/4/5 cm milestones) with the swing reference raised.

The run's config_used.json (runs/<run>/) carries per arm: lift.arms.<arm>.ref_lift_m (reference swing ankle lift [m]) and optional ref_ramp [t0, t1]
(current lift until t0, smooth ramp to ref_lift_m by t1, episode time). This module patches, at import (so every spawn / forkserver child -
training envs and DEV-monitor workers - applies the same patch): C17.RUNS -> this experiment's runs/, cfg_d_lift -> also copies ref_lift_m /
ref_ramp into the l17 block, env_l17.LiftEnv -> LiftEnv18 (applies them). Nothing in V17 is edited; measured joint ranges, residual clip,
servo / bus model and every protective stop are unchanged.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/v18_followups/f18/train_lift18.py --run lift_pilot_20261205 --exp lift --arm L_ref13 --n-envs 8"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
N17 = PKG / 'experiments' / 'night_v17' / 'n17'
for p in (str(N17), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common17 as C17  # noqa: E402
import env_l17  # noqa: E402

C17.RUNS = HERE.parent / 'runs'
CURRENT_LIFT_M = 0.008568707491773601
_orig_cfg_d_lift = C17.cfg_d_lift


def cfg_d_lift(cfg, arm, training=True, scorer=True):
    d = _orig_cfg_d_lift(cfg, arm, training=training, scorer=scorer)
    A = cfg['lift']['arms'][arm]
    d['robust']['v10']['l17']['ref_lift_m'] = float(A.get('ref_lift_m', CURRENT_LIFT_M))
    d['robust']['v10']['l17']['ref_ramp'] = A.get('ref_ramp')
    return d


C17.cfg_d_lift = cfg_d_lift
_Base = env_l17.LiftEnv


class LiftEnv18(_Base):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d, overrides)
        self.ref_lift_m = float(self.l17.get('ref_lift_m', CURRENT_LIFT_M))
        self.ref_ramp = self.l17.get('ref_ramp')

    def _apply_lift(self):
        p = self.env.reference.p
        if not self.ref_ramp:
            p.lift_m = self.ref_lift_m
            return
        t0, t1 = self.ref_ramp
        t = float(self.env.episode.t) if getattr(self.env, 'episode', None) is not None else 0.0
        x = min(max((t - t0) / max(t1 - t0, 1e-9), 0.0), 1.0)
        x = x * x * (3 - 2 * x)
        p.lift_m = CURRENT_LIFT_M + (self.ref_lift_m - CURRENT_LIFT_M) * x

    def reset(self, *a, **k):
        if self.ref_ramp:
            self.env.reference.p.lift_m = CURRENT_LIFT_M
        else:
            self.env.reference.p.lift_m = self.ref_lift_m
        out = super().reset(*a, **k)
        self._apply_lift()
        return out

    def step(self, action):
        self._apply_lift()
        return super().step(action)


env_l17.LiftEnv = LiftEnv18

if __name__ == '__main__':
    import train17 as T17
    T17.main()
