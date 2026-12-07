"""V04 Impact-Aware Robust Walking: training environment (SIMULATION ONLY). New classes; no existing file is edited.

  V04Env -> v03_balance_juan.V03Env -> ss10m_exp.SS10MEnv -> GoalSSEnv -> BlueBotJuanEnv -> ... -> Goal V2

Kept from V03, unchanged (all arms):
  * the measured mass, Goal V2's hardware / servo / IMU model, the 30-70 ms bus dead time, torque limits, friction;
  * V03's correlated servo stiffness (0.85-1.30x on top of the per-servo spread) with 30 % stiff-and-slow
    episodes (1.05-1.30x, 55-70 ms), the CoM -35..+25 mm / ankle-lean +-2 deg / pitch-kick startup randomization;
  * every Goal V2 reward term, the 15 deg tilt / 3 BW impact stops, joint limits, the -19.8 deg ankle floor;
  * the Goal SU startup terms (ramped by the schedule), the foot-edge startup term. No pace / speed terms.
Dropped from V03: the 3 attitude inputs (their weights stayed at ~1 % of a normal input's after 512k steps). Both
arms use the parents' own 137-input interface (no migration needed).

New (evidence: results/diag_touchdown*.json, results/cost_calibration.txt; 9,302 + 18,111 touchdowns):
  * LONGER WALKING in training: startup-only 4 s episodes 40 % -> 15 % (Juan's impact stops happen at 6-24 s; in V03
    only ~34 % of training steps were after 6 s).
  * per-touchdown costs, measured at PHYSICS rate by touchdown.TouchdownMonitor and subtracted from the step reward
    when the 80 ms touchdown window closes (scaled by the V04 level, ramped by the schedule):
      hard      w_hard x ramp((peak - 2.0) / 1.0)^2   near-miss landings: 20x more frequent than 3 BW stops
      transfer  w_transfer x ramp((40 - DS) / 40)     early release of the trailing foot (all 36 analysed 3 BW stops
                                                      happened 12-38 ms after touchdown while the other foot was unloading)
      descent   w_descent x ramp((|vz| - 350) / 200)  fast sole descent (weak signal: small weight)
    Zero cost for a typical touchdown of either parent; no reward for double support beyond 40 ms.
  * two bounded penalties inside Goal V2's exp(-sum): v04_pitch (after the first 2 s: |pitch| beyond 7 deg and |pitch
    rate| beyond 40 deg/s = above Goal V2's healthy late-walking p99, cap 0.05) and v04_slip (SS10M's stance-slip
    formula, above 15 mm/s, cap 0.03; SS10M tied it to the speed level, here it is on without speed terms).
REFERENCE: cfg robust.v04.reference 'juan' (Arm B: Juan's retargeted gait, 9 mm crouch, as BlueBotJuanEnv) or 'v2'
(Arm A: Goal V2's own SteppingReference with Goal V2's 12.8 mm crouch, restored after BlueBotJuanEnv installs Juan's).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'startup_stability_exp'), str(ROOT / 'ss10m_exp'),
          str(ROOT / 'v03_balance_juan'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from blue_bot_rl.v2.env_goal31 import bounded  # noqa: E402
from touchdown import TouchdownMonitor, costs, foot_vz  # noqa: E402
from v03_env import V03Env, make_v03  # noqa: E402

V04 = dict(reference='juan', v2_crouch_m=None, short_frac=0.15,
           hard_lo_bw=2.0, hard_hi_bw=3.0, w_hard=10.0, ds_min_ms=40.0, w_transfer=4.0,
           vz_free_mm_s=350.0, vz_scale_mm_s=200.0, w_descent=1.0,
           late_s=2.0, pitch_free_deg=7.0, pitch_scale_deg=4.0, rate_free_dps=40.0, rate_scale_dps=40.0, pitch_cap=0.05,
           slip_free_mm_s=15.0, slip_scale_mm_s=30.0, slip_cap=0.03)


def make_v04(cfg2, reference, v2_crouch_m=None, overrides=None):
    """Juan run's V2Config -> V04 config, in place (V03 env with attitude inputs OFF + V04 settings)."""
    if reference not in ('juan', 'v2'):
        raise ValueError(reference)
    if reference == 'v2' and v2_crouch_m is None:
        raise ValueError("reference 'v2' needs Goal V2's crouch_m (from its config_v2.json)")
    make_v03(cfg2, attitude_obs=False)
    v = {**V04, **(overrides or {}), 'reference': reference, 'v2_crouch_m': v2_crouch_m}
    cfg2.robust['startup']['short_frac'] = v['short_frac']
    cfg2.robust['v04'] = v
    return cfg2


class V04Env(V03Env):
    def __init__(self, config=None):
        super().__init__(config)
        self.v04 = {**V04, **self.rb.get('v04', {})}
        if self.v04['reference'] == 'v2':
            from blue_bot_rl.v2.reference import SteppingReference
            self.reference = SteppingReference(self.cfg2.reference, self.home_joint, self.joint_lo, self.joint_hi, self.roll_out_sign)
            self.reference.p.crouch_m = float(self.v04['v2_crouch_m'])
        self.v04_level = 1.0
        self._in_act = False
        self._mon = TouchdownMonitor(self.model.opt.timestep)
        self._vz = np.zeros(2)
        self._v04_closed = []
        self._v04_sum = self._blank()

    @staticmethod
    def _blank():
        return {'td': 0, 'hard25': 0, 'peak_max': 0.0, 'ds': [], 'c_hard': 0.0, 'c_transfer': 0.0, 'c_descent': 0.0,
                'p_pitch': 0.0, 'p_slip': 0.0}

    def set_v04_level(self, lam):
        self.v04_level = float(np.clip(lam, 0.0, 1.0))
        return self.v04_level

    def curriculum_state(self):
        st = super().curriculum_state()
        st['v04_level'] = self.v04_level
        return st

    def set_curriculum_state(self, state):
        super().set_curriculum_state(state)
        if 'v04_level' in state:
            self.v04_level = float(state['v04_level'])

    # ------------------------------------------------------------------ physics-rate monitor (read-only)
    def _actuate(self, action):
        self._in_act = True
        try:
            return super()._actuate(action)
        finally:
            self._in_act = False

    def foot_forces(self):
        f = super().foot_forces()
        if self._in_act:
            F = np.asarray(f, float) / self.weight
            self._v04_closed += self._mon.feed(F, foot_vz(self, F, self._vz))
        return f

    def _start_episode(self, options):
        out = super()._start_episode(options)
        self._mon.reset()
        self._v04_closed = []
        self._v04_sum = self._blank()
        return out

    # ------------------------------------------------------------------ bounded penalties inside exp(-sum)
    def extra_penalty_terms(self, s_, w_):
        out = super().extra_penalty_terms(s_, w_)
        v, lam = self.v04, self.v04_level
        pitch_p = slip_p = 0.0
        if lam > 0 and self.episode is not None and self.episode.t > v['late_s']:
            g = self.gravity_robot()
            pitch = math.degrees(math.atan2(g[0], -g[2]))
            rate = math.degrees(float(self.gyro_robot()[1]))
            x = (max(0.0, abs(pitch) - v['pitch_free_deg']) / v['pitch_scale_deg']) ** 2 + (max(0.0, abs(rate) - v['rate_free_dps']) / v['rate_scale_dps']) ** 2
            pitch_p = lam * bounded(x, v['pitch_cap'])
        if lam > 0 and self.pace_level <= 0:                    # SS10M's own ss_slip is active only with pace > 0
            tr = self.tracker
            loaded = tr.loads > tr.load
            slip = max([1000 * float(tr.slip_speed[i]) for i in (0, 1) if loaded[i]] or [0.0])
            slip_p = lam * bounded((max(slip - v['slip_free_mm_s'], 0.0) / v['slip_scale_mm_s']) ** 2, v['slip_cap'])
        out['v04_pitch'], out['v04_slip'] = pitch_p, slip_p
        self._v04_sum['p_pitch'] += pitch_p
        self._v04_sum['p_slip'] += slip_p
        return out

    # ------------------------------------------------------------------ per-touchdown costs
    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        ev, self._v04_closed = self._v04_closed, []
        if term or trunc:
            ev += self._mon.flush()
        S, cost = self._v04_sum, {'hard': 0.0, 'transfer': 0.0, 'descent': 0.0}
        for e in ev:
            c = costs(e, self.v04)
            for k in cost:
                cost[k] += c[k]
            S['td'] += 1
            S['hard25'] += int(e['peak_bw'] > 2.5)
            S['peak_max'] = max(S['peak_max'], e['peak_bw'])
            if e['ds_ms'] is not None:
                S['ds'].append(e['ds_ms'])
        total = self.v04_level * sum(cost.values())
        for k in cost:
            S['c_' + k] += self.v04_level * cost[k]
        r = float(r) - total
        info['v04/cost'] = total
        if (term or trunc) and 'episode_metrics' in info:
            sec = max(self.episode.t, self.dt)
            info['episode_metrics'].update({'v04_touchdowns': float(S['td']), 'v04_hard25_frac': S['hard25'] / max(S['td'], 1),
                                            'v04_peak_max_bw': S['peak_max'], 'v04_ds_med_ms': float(np.median(S['ds'])) if S['ds'] else float('nan'),
                                            'v04_cost_hard_per_s': S['c_hard'] / sec, 'v04_cost_transfer_per_s': S['c_transfer'] / sec,
                                            'v04_cost_descent_per_s': S['c_descent'] / sec, 'v04_pen_pitch_mean': S['p_pitch'] / max(self.episode.steps, 1),
                                            'v04_pen_slip_mean': S['p_slip'] / max(self.episode.steps, 1), 'v04_level': self.v04_level})
        return obs, r, term, trunc, info
