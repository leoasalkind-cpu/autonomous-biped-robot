#!/usr/bin/env python3
"""V125 / V126 environment (SIMULATION ONLY), 12-17 night. = V124's RunRampEnv (speedsters/v124_20261217/imit124.py, unchanged) plus
optional terms, all OFF by default (so with the defaults this is exactly V124):

User 12-17 ~22:00, from V124c 16000k:
  1) "naturally reach a speed of 60 cm/s (to see if it can actually reach a running motion and not very big step motion)"
     -> k_flight: per tick, + k_flight when the reference expects a flight phase (no foot in stance) and both feet really are off the
        ground, only while the planned speed >= flight_v_min. (At 16000k the robot is airborne 1.5 % of the time, the run teachers
        ~10-20 %: it takes long steps, it does not run.)
  2) "keep everything the same exactly while making 16k fall much less (1/1000 walks)"
     -> k_fall: one-off cost when an episode ends early (fall, Pi tilt stop, breakage, hard step);
     -> k_imp: per tick, k_imp x (impact - imp_free_bw)+^2, impact = the base env's filtered foot impact in body weights. The base env
        ends the episode ('broke') above 3 body weights; 22 of V124c 16000k's 32 failures in 96 starts were 'broke'
        (22:35 probe: 13 loaded joint overspeed, 8 impact > 3 bw, 1 both);
     -> k_ovs: per tick, k_ovs x (loaded joint speed / servo no-load speed - ovs_free)+^2, loaded = peak |torque| this tick > 0.4 stall,
        speed = end of tick (the base env ends the episode above 1.3 x no-load speed with |torque| > 0.5 stall within the tick:
        a joint being driven backwards faster than its servo can move = the leg giving way).
  3) friction arms (V126): fric_mu = fixed sliding friction (mu +- 0.01 each episode instead of V124's random 0.5-1.2); with fric_mu set,
     the soles and the ground get condim 4 and the friction study's torsion for that mu (dual_controller_20261211/friction_study.level:
     mu = 0.45 + 0.205 i, torsion = 0.005 + 0.0055 i -> torsion = 0.005 + 0.0055 (mu - 0.45) / 0.205), like V50.
Episode info adds: impact max / p99, ticks over 2.5 body weights, flight share while flight is expected, friction used."""
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V124 = HERE.parent / 'v124_20261217'
sys.path.insert(0, str(V124))
import imit124 as J  # noqa: E402
I = J.I
FAMILY = J.FAMILY

CFG_EXTRA = dict(k_fall=0.0, k_imp=0.0, imp_free_bw=2.0, k_flight=0.0, flight_v_min=0.42, k_ovs=0.0, ovs_free=1.0,
                 fric_mu=None, fric_condim=None, fric_torsion=None)
CFG = dict(J.CFG, **CFG_EXTRA)


def torsion_for_mu(mu):
    return 0.005 + 0.0055 * (float(mu) - 0.45) / 0.205


def env_class():
    Base = J.env_class()

    class RunRampEnv125(Base):
        def __init__(self, config=None, v_tgt=None, rsi=True, seed=0):
            super().__init__(config, v_tgt=v_tgt, rsi=rsi, seed=seed)
            for k, v in CFG_EXTRA.items():
                self.c.setdefault(k, v)
            self.x5 = None
            self._s5 = None
            orig = self._measure

            def _measure_keep(*a, **k):                                     # keep the base env's per-tick measurement (joint speed ratio)
                s_ = orig(*a, **k)
                self._s5 = s_
                return s_
            self._measure = _measure_keep

        def _ground_soles(self):
            import mujoco
            g = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, 'ground')]
            for leg in range(2):
                g += [int(x) for x in self.foot_geoms[leg]]
            return [x for x in g if x >= 0]

        def _apply_friction(self):
            mu = self.c.get('fric_mu')
            if mu is None:
                return
            mu = float(mu)
            self.cfg.randomization.friction = (mu - 0.01, mu + 0.01)        # the base env draws column 0 from this at reset
            cd = self.c.get('fric_condim') or 4
            tors = self.c.get('fric_torsion')
            tors = torsion_for_mu(mu) if tors is None else float(tors)
            for g in self._ground_soles():
                self.model.geom_condim[g] = int(cd)
                self.nominal['friction'][g, 1] = tors                       # restored from nominal at every reset
                self.model.geom_friction[g, 1] = tors

        def reset(self, *, seed=None, options=None):
            self._apply_friction()
            out = super().reset(seed=seed, options=options)
            self.x5 = {'imp_max': 0.0, 'imp': [], 'imp_hi': 0, 'fl_exp': 0, 'fl_hit': 0, 'mu': float(self.model.geom_friction[:, 0].max()),
                       'fall_cost': 0.0, 'imp_cost': 0.0, 'fl_rew': 0.0, 'psr': [], 'ovs_cost': 0.0}
            return out

        def step(self, action):
            obs, r, term, trunc, info = super().step(action)
            c, X5 = self.c, self.x5
            imp = float(self.v2.impact_bw if self.cfg2.impact_filter_ms > 0 else self.v2.impact_raw_bw)
            X5['imp_max'] = max(X5['imp_max'], imp)
            X5['imp'].append(imp)
            X5['imp_hi'] += int(imp > 2.5)
            if c['k_imp'] > 0:
                ci = c['k_imp'] * max(0.0, imp - c['imp_free_bw']) ** 2
                r -= ci
                X5['imp_cost'] += ci
            s5 = self._s5                                                   # LOADED joints only (|torque| > 0.4 stall), like the break rule
            if s5 is not None:
                ld = np.asarray(s5.peak_tau) > 0.4 * np.asarray(self.servo.stall)
                psr = float((np.abs(np.asarray(s5.qd)) / np.asarray(self.servo.speed))[ld].max()) if ld.any() else 0.0
            else:
                psr = 0.0
            X5['psr'].append(psr)
            if c['k_ovs'] > 0:
                co = c['k_ovs'] * max(0.0, psr - c['ovs_free']) ** 2
                r -= co
                X5['ovs_cost'] += co
            exp_on = I.nearest(self.X['stance'], self.phase()) > 0.5
            if not exp_on.any() and self.v_tgt >= c['flight_v_min']:
                X5['fl_exp'] += 1
                on = self.foot_forces() > 0.05 * self.weight
                if not on.any():
                    X5['fl_hit'] += 1
                    if c['k_flight'] > 0:
                        r += c['k_flight']
                        X5['fl_rew'] += c['k_flight']
            if term and c['k_fall'] > 0:
                r -= c['k_fall']
                X5['fall_cost'] += c['k_fall']
            if 'imit' in info:
                ii = np.asarray(X5['imp']) if X5['imp'] else np.zeros(1)
                pp = np.asarray(X5['psr']) if X5['psr'] else np.zeros(1)
                info['imit'].update({'imp_max_bw': X5['imp_max'], 'imp_p99_bw': float(np.percentile(ii, 99)), 'imp_hi_ticks': X5['imp_hi'],
                                     'flight_exp_ticks': X5['fl_exp'], 'flight_hit_share': X5['fl_hit'] / X5['fl_exp'] if X5['fl_exp'] else None,
                                     'fric_mu': X5['mu'], 'imp_cost': X5['imp_cost'], 'fl_rew': X5['fl_rew'], 'fall_cost': X5['fall_cost'],
                                     'psr_max': float(pp.max()), 'psr_p99': float(np.percentile(pp, 99)), 'psr_hi_ticks': int((pp > 1.15).sum()),
                                     'ovs_cost': X5['ovs_cost']})
            return obs, float(r), term, trunc, info

    return RunRampEnv125


def make_env(rank, seed, v_top=None):
    def _init():
        import speed as V
        import common132  # noqa: F401
        import common13  # noqa: F401
        import dual_env as DE
        from stable_baselines3.common.monitor import Monitor
        Env = env_class()
        e = Env(V.cfg_d('v113'), rsi=True, seed=seed)
        if v_top is not None:
            e.set_vtop(v_top)
        DE.install(e)
        DE.STATE['cfg'] = 'A'
        e.reset(seed=seed)
        return Monitor(e)
    return _init
