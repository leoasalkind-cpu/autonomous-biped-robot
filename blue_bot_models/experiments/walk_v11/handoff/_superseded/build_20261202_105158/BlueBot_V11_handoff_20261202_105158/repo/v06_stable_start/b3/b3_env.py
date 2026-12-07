"""V06-B3 training environment (SIMULATION ONLY): V06-B2's composite env (b/b_env.V06BResEnv: frozen V05-A + frozen V06-A2 startup
correction + trainable cruising residual gated by 1 - w(t); V06-A2's start states and startup / hand-over costs; V05Env's full
reward with the V04 touchdown terms; all randomization and stops) with two evidence-based changes, both configured per experiment
in cfg robust.v06b3 (no hidden switching):

1. TARGET-FOCUSED SPEED DISTRIBUTION (all experiments). V06-B2 inherited V05Env's sampling (30 % of goal episodes at 0.05 m/s,
   the rest uniform 0.05 .. cap): with the cap at 0.070 only ~1 in 7 training episodes ran within 2.5 mm/s of the stage target.
   B3 draws each goal episode's cruise speed as
       p_target   exactly the stage target (0.070)              default 0.60
       p_near     uniform (target - 0.005, target)               default 0.25
       rest       uniform (0.050, target - 0.005): rehearsal of the slower, already-safe walking
   with V05's time-scaled 5 s ramps (accel = 0.01 x v / 0.05) and progress normalised by the episode's speed.
2. ACTUATOR-CORNER EXPOSURE (experiment-specific, `corner`): V03's correlated stiff-and-slow corner (servo stiffness x 1.05-1.30,
   bus dead time 55-70 ms - the measured-consistent range, unchanged) is drawn with probability corner_p (V05-A / V06-B2: 0.30).
   'fixed' keeps it constant; 'adaptive' (experiment C) moves corner_p within [p_min, p_max] towards the share of recent
   failures that happened in corner episodes (failure-prioritised domain randomisation, EMA over episodes, per worker).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from b_env import V06BResEnv  # noqa: E402

B3ENV = dict(target=0.070, p_target=0.60, p_near=0.25, near_width=0.005, v_floor=0.050, base_accel=0.01, base_v=0.05,
             corner='fixed', corner_p=0.30, p_min=0.30, p_max=0.60, ema=0.02, transfer_scale=1.0)


class V06B3Env(V06BResEnv):
    def __init__(self, cfg_d, overrides=None):
        super().__init__(cfg_d)
        self.b3 = {**B3ENV, **(cfg_d.get('robust', {}).get('v06b3', {}).get('env', {}) or {}), **(overrides or {})}
        self.env.v03['corner_p'] = float(self.b3['corner_p'])
        if self.b3['transfer_scale'] != 1.0:                     # (option; 1.0 = V04's transfer cost unchanged)
            self.env.v04['w_transfer'] = self.env.v04['w_transfer'] * float(self.b3['transfer_scale'])
        self._fail_ema = {'corner': 0.0, 'other': 0.0, 'n_corner': 1e-6, 'n_other': 1e-6}

    def set_stage_target(self, v):
        self.b3['target'] = float(v)
        return self.b3['target']

    def b3_state(self):
        return {'corner_p': float(self.env.v03['corner_p']), 'target': self.b3['target'], **self._fail_ema}

    def _speed(self, rng):
        b = self.b3
        u = rng.uniform()
        if u < b['p_target']:
            return b['target']
        if u < b['p_target'] + b['p_near']:
            return float(rng.uniform(b['target'] - b['near_width'], b['target']))
        return float(rng.uniform(b['v_floor'], max(b['v_floor'], b['target'] - b['near_width'])))

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        e = self.env
        if e.mode == 'goal' and e.eval_case is None:
            from blue_bot_rl.v2.env_goal import GoalController
            v = self._speed(e.np_random)
            a = self.b3['base_accel'] * v / self.b3['base_v']
            e.v_ep = v
            e.ctrl = GoalController({**e.g, 'v_max': v, 'accel': a, 'decel': a}, e.goal['D'])
            e.g['v_max'] = v
        self._corner_ep = bool(getattr(e, 'v03_phys', {}).get('corner', False))
        return obs, info

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if (term or trunc) and self.b3['corner'] == 'adaptive':
            b, F = self.b3, self._fail_ema
            k = 'corner' if self._corner_ep else 'other'
            F[f'n_{k}'] += 1
            F[k] += b['ema'] * (float(bool(term)) - F[k])
            # move corner_p towards the corner episodes' share of the expected failures (more failures there -> more practice)
            share = F['corner'] / max(F['corner'] + F['other'], 1e-6)
            target = b['p_min'] + (b['p_max'] - b['p_min']) * float(np.clip((share - 0.3) / 0.4, 0.0, 1.0))
            self.env.v03['corner_p'] += b['ema'] * (target - self.env.v03['corner_p'])
        if term or trunc:
            info = dict(info)
            info.setdefault('v06', {})['corner_ep'] = float(self._corner_ep)
            info['v06']['corner_p'] = float(self.env.v03['corner_p'])
        return obs, r, term, trunc, info
