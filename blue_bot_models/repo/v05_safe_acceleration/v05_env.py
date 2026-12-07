"""V05 Safe Acceleration: training environment (SIMULATION ONLY). New class; no existing file is edited.

  V05Env -> v04_impact_robust.V04Env -> V03Env -> SS10MEnv -> GoalSSEnv -> BlueBotJuanEnv -> ... -> Goal V2

Everything of V04-A is kept unchanged (its saved config is the starting point): Goal V2's own SteppingReference with the
12.8 mm crouch, the V04 touchdown-aware objective (hard / transfer / descent per-touchdown costs, v04_pitch, v04_slip),
V03's correlated servo stiffness with 30 % stiff-and-slow episodes, CoM -35..+25 mm, ankle-lean / pitch-kick startup
randomization, torque-speed servo limits, friction, the hardware / IMU model, the 15 deg tilt / 3 BW impact stops,
joint limits, the -19.8 deg ankle floor, 15 % startup-only episodes.

What V05 changes - ONLY the walking target and the terms that make a raised target trackable:
  * SPEED CAP (curriculum level, set by the training schedule): each training goal episode draws its cruise speed
        v_ep = 0.05 m/s with probability p_base (0.30: the original V04 target stays in the training distribution)
        v_ep ~ U(0.05, cap) otherwise
    and the goal controller ramps to it with accel = decel = 0.01 x v_ep / 0.05 (the same 5 s ramps as V04; the profile
    is time-scaled). Why the speed command is the right channel: Goal V2's reference stride is proportional to the
    command (stride = v x (1 - swing_frac) x period) at a FIXED cadence (period 0.5135 s), so a higher target lengthens
    the reference step continuously (12.8 mm at 0.05 -> 16.7 at 0.065 -> 20.5 at 0.08) without changing the gait's
    timing, swing height or double-support schedule; results/diag_speed.json shows the reference's joint-speed demand
    is ~flat (60 -> 61 % of no-load) and V04-A's closed loop uses 76 % of no-load speed / 45 % of stall torque with no
    torque saturation at any probed target.
  * PROGRESS normalised by the episode's cruise speed (Goal V2's term: progress x clip(dd / (v_ep dt), -1, 1.5)): the
    reward for walking AT the command is the same as in V04 at every target, so the reward scale the critic knows is
    unchanged and walking slower than the raised command earns proportionally less. (With V04's fixed 0.05
    normaliser the term would saturate at 0.075 m/s.)
  * PACE (SS10M's existing, already-tested term, through its pace level 0 -> 1): + 0.25 x min(1, vx_avg / cmd) while
    upright (pitch change < 8, roll < 6 deg) AND really stepping (alternating touchdown in the last 0.6 s) - speed
    from steps, not from leaning or sliding; with the same level, ss_inplace (stepping while vx_avg < 30 % of the
    command, cap 0.03) and ss_slip (identical formula to v04_slip, which V04Env switches off when pace > 0 -> no
    double count).
Velocity-command episodes stay off (V3.1 level 0), as in V04.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'),
          str(ROOT / 'v03_balance_juan'), str(ROOT / 'v04_impact_robust'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from v04_env import V04Env  # noqa: E402

BASE_V = 0.05
V05 = dict(base_v=BASE_V, p_base=0.30, cap_max=0.065, base_accel=0.01)


def make_v05(cfg_d, cap_max, overrides=None):
    """V04-A's saved config dict -> V05 config dict (in place). Only robust['v05'] is added."""
    if not BASE_V <= cap_max <= 0.10:
        raise ValueError(f'cap_max {cap_max} outside 0.05 .. 0.10 m/s (the probed, physically plausible range)')
    v04 = cfg_d['robust'].get('v04')
    if not v04 or v04.get('reference') != 'v2':
        raise ValueError('V05 starts from V04-A: its config must have robust.v04.reference == "v2"')
    cfg_d['robust']['v05'] = {**V05, **(overrides or {}), 'cap_max': float(cap_max)}
    return cfg_d


class V05Env(V04Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.v05 = {**V05, **self.rb.get('v05', {})}
        self.speed_cap = self.v05['base_v']
        self.v_ep = self.v05['base_v']

    # ------------------------------------------------------------------ curriculum interface
    def set_speed_cap(self, cap):
        self.speed_cap = float(np.clip(cap, self.v05['base_v'], self.v05['cap_max']))
        return self.speed_cap

    def curriculum_state(self):
        st = super().curriculum_state()
        st['v05_speed_cap'] = self.speed_cap
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'v05_speed_cap' in state:
            self.set_speed_cap(state['v05_speed_cap'])

    # ------------------------------------------------------------------ episode: the walking target
    def _start_episode(self, options):
        out = super()._start_episode(options)
        v0 = self.v05['base_v']
        self.v_ep = v0
        if self.mode == 'goal' and self.eval_case is None:
            from blue_bot_rl.v2.env_goal import GoalController
            rng = self.np_random
            if self.speed_cap > v0 + 1e-9 and rng.uniform() >= self.v05['p_base']:
                self.v_ep = float(rng.uniform(v0, self.speed_cap))
            a = self.v05['base_accel'] * self.v_ep / v0
            self.ctrl = GoalController({**self.g, 'v_max': self.v_ep, 'accel': a, 'decel': a}, self.goal['D'])
        self.g['v_max'] = self.v_ep             # progress normaliser (Goal V2 term) = this episode's cruise speed
        return out

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if (term or trunc) and 'episode_metrics' in info:
            info['episode_metrics'].update({'v05_v_ep': self.v_ep, 'v05_speed_cap': self.speed_cap})
        return obs, r, term, trunc, info
