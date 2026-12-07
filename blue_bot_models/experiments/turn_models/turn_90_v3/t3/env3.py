"""turn_90_v3 environment (SIMULATION ONLY).

Turn3Env = V18 TurnFinish (V17 TurnEnv walking stack: frozen V05-A base + V06-A2 startup + residual, 1.76 kg with both covers, 50 Hz Pi
profile, robust bus / servo / IMU model, every protective stop; K3 closed-loop PI finish; hybrid or turn-policy stop with the fixed 0.8 s
handoff) with:
  PROFILE    the heading profile's angular speed scaled by rate_scale (turn_rate_dps and min_rate_dps, so T and the finish timeout T_max
             scale together: slower profiles get proportionally more time to finish); minimum-jerk = eases in and slows near the target;
             the forward speed command (0.025 m/s) is unchanged.
  WATCHDOG   the PHYSICAL turn watchdog (Pi launcher, bluebot_deploy/turn.py + heading_watchdog.py): before the command |yaw - starting
             heading| > 20 deg; from the command |yaw - PLAN(t)| > 20 deg, PLAN anchored once at the command (start heading -> command yaw + A,
             minimum jerk over T, advanced by the clock, independent of measured yaw and of the steering target's lead limit / PI shift);
             after T the commanded final heading, also while braking and standing. Replaces the environment's own heading stop (which
             measured against the lead-limited steering target). Protective stop 'heading' like the original.
  MEASURES   peak rotation rate (true |gyro z|) during the turn, max |plan error|, achieved angle at the end, yaw / plan / steering-target
             trace every 0.1 s (clips), sole slide and torso sway (V15 hold), distance from the turn point (V17).
"""
import math

import numpy as np

import common3 as C3
from env_t17 import minjerk, wrap
from turn18 import TurnFinish


class Turn3Env(TurnFinish):
    def __init__(self, cfg_d, fin, stop, rate_scale=1.0, plan_watchdog=True, train_overrides=None):
        t17 = cfg_d['robust']['v10']['t17']
        t17['turn_rate_dps'] = float(t17['turn_rate_dps']) * float(rate_scale)
        t17['min_rate_dps'] = float(t17['min_rate_dps']) * float(rate_scale)
        for k, v in (train_overrides or {}).items():
            if k == 'reward':
                t17['reward'].update(v)
            elif k == 'train':
                t17['train'].update(v)
        self.rate_scale, self.plan_watchdog = float(rate_scale), bool(plan_watchdog)
        super().__init__(cfg_d, fin, stop)
        self._wrapped3 = False

    # ------------------------------------------------------------------ plan (watchdog reference)
    def planned(self, t):
        P = self.plan3
        return P['h0'] + P['sgn'] * abs(P['delta']) * minjerk((t - P['t0']) / P['T'])

    def _latch_turn(self):
        super()._latch_turn()
        tr = self.turn
        self.plan3 = {'t0': tr['t0'], 'h0': tr['h_start'], 'delta': tr['delta'], 'sgn': tr['sgn'], 'T': tr['T']}

    def reset(self, *a, **k):
        self.plan3 = None
        obs, info = super().reset(*a, **k)
        e = self.env
        if self.plan_watchdog:
            e.g['stop_heading_deg'] = 1e9                          # the environment's own (steering-target) heading stop is replaced below
        if not self._wrapped3:
            self._wrap_inner()
        self.x3 = {'plan_err_max_deg': 0.0, 'plan_trip_t': None, 'plan_trip_phase': None, 'peak_rate_dps': 0.0, 'trace': [], 'h0_deg': None}
        return obs, info

    def _phase3(self):
        if self.req_t is not None:
            return 'standing' if self.standing else 'stopping'
        if self.turn is None:
            return 'walk'
        return 'finish' if getattr(self, '_done_t', None) is not None else 'turn'

    def _wrap_inner(self):
        e = self.env
        orig = e.step
        owner = self

        def step(a):
            obs, r, term, trunc, info = orig(a)
            t = float(e.episode.t)
            yaw = float(e.yaw())
            if owner.plan3 is not None:
                ref = owner.planned(t)
                if owner.turn is not None and owner.req_t is None:
                    owner.x3['peak_rate_dps'] = max(owner.x3['peak_rate_dps'], abs(math.degrees(float(e.gyro_robot()[2]))))
            else:
                ref = float(e.command.heading_target)
            err = math.degrees(wrap(yaw - ref))
            if owner.plan3 is not None:
                owner.x3['plan_err_max_deg'] = max(owner.x3['plan_err_max_deg'], abs(err))
            tr_ = owner.x3['trace']
            if not tr_ or t - tr_[-1][0] >= 0.1 - 1e-9:
                tr_.append((round(t, 2), round(math.degrees(yaw), 2), round(math.degrees(ref), 2), round(math.degrees(float(e.command.heading_target)), 2),
                            owner._phase3()))
            if owner.plan_watchdog and not term and abs(err) > C3.PLAN_LIMIT_DEG:
                e.goal['stop'] = 'heading'
                term = True
                r += e.cfg2.rewards.termination
                owner.x3['plan_trip_t'] = t
                owner.x3['plan_trip_phase'] = owner._phase3()
            return obs, r, term, trunc, info
        e.step = step
        self._wrapped3 = True
