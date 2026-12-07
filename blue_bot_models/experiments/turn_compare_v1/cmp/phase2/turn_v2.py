"""turn_compare_v1 Phase 2 controllers - PURE NUMPY, Pi-portable (no simulator import). B2 / C2: ArcTurnV2; A2: make_pivot_v2().

ArcTurnV2(radius, params, sas_params, turn_policy)   ArcTurnV1 plus
    steer_delay_s   the walker's heading target stays at the start heading for this long after the turn command (own clock),
                    then follows the unchanged arc plan min(|A|, (odometry + lead_m) / R). 0 = Phase 1 (target from the first tick).
    steer_ramp_s    after the onset the plan is blended in over this long (smoothstep); 0 = a step, as in Phase 1.
    sas_params      overrides of stop_and_stand_v1's braking / fade / settle / stand parameters (Phase 1: the frozen baseline).
make_pivot_v2(params, sas_params, turn_policy) -> TurnInPlaceV2: TurnInPlaceV1 (its return-step and settle parameters are already
    arguments) with stop_and_stand_v1 overrides passed through, plus
    reset_settle_s  after the return step's fade, hold still on the stand controller this long before the quiet test (0 = Phase 1).
With every Phase 2 setting at its default each class is the Phase 1 controller exactly (checked bit-for-bit in phase2_preflight P3).
SAFETY unchanged: protective rules, joint / training limits, ankle floor, stall-lag stop are enforced downstream and not touched.
INPUTS (Pi only): as ArcTurnV1 / TurnInPlaceV1 (walker actor inputs, IMU yaw, own odometry and clocks).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (str(HERE.parent),):
    if _p not in sys.path:
        sys.path.insert(0, _p)
_TIP = str(HERE.parents[2] / 'turn_in_place_v1' / 'tip')       # read-only TurnInPlaceV1 (Pi module)
if _TIP not in sys.path:
    sys.path.append(_TIP)
from arc_controller import ArcTurnV1, _sbase  # noqa: E402
from sas_controller import I_YAWERR, StopAndStandV1, smooth  # noqa: E402

VERSION = 'turn_compare_v1 phase2'
ARC_V2_DEFAULTS = dict(steer_delay_s=0.0, steer_ramp_s=0.0)
PIVOT_V2_DEFAULTS = dict(reset_settle_s=0.0)


class ArcTurnV2(ArcTurnV1):
    def __init__(self, radius_m, params=None, sas_params=None, turn_policy=None, walker=None):
        params = dict(params or {})
        self.p2 = {**ARC_V2_DEFAULTS, **{k: params.pop(k) for k in list(params) if k in ARC_V2_DEFAULTS}}
        super().__init__(radius_m, params, turn_policy=turn_policy, walker=walker)
        self.sas_over = dict(sas_params or {})
        if self.sas_over:
            self.sas = StopAndStandV1({**_sbase(), **self.sas_over}, walker=self.walker)
            self.walker = self.sas.walker

    def _plan_gain(self, T):
        el = self.t - T['t0']
        d, r = self.p2['steer_delay_s'], self.p2['steer_ramp_s']
        if el < d - 1e-9:
            return 0.0
        if r <= 0.0:
            return 1.0
        return smooth((el - d) / r)

    def tick_prepare(self, obs, yaw, dt):
        """ArcTurnV1.tick_prepare with the steering onset; identical statements otherwise (gain 1 = Phase 1)."""
        P = self.p
        if self.last_tick_t is not None and self.t - self.last_tick_t > P['watchdog_s'] + 1e-9:
            self.emergency_stop('control-loop watchdog')
        self.last_tick_t = self.t
        obs = np.asarray(obs, float)
        if self.estop:
            self.t += dt
            return {'out': {'cmd': 0.0, 'amp': 0.0, 'action': np.zeros(8), 'status': self.ESTOP, 'torque_off': True, 'foot_off': np.zeros(2),
                            'heading_rel': None, 'phase': 0.0}}
        if self.turn is None:
            out = self.sas.tick(obs, yaw, dt)
            self.t += dt
            return {'out': {**out, 'status': self.status(), 'foot_off': np.zeros(2), 'heading_rel': None}}
        T = self.turn
        if T['yaw0'] is None:
            T['yaw0'] = float(yaw)
        T['progress'] = float(yaw) - T['yaw0']
        sign = 1.0 if T['target'] >= 0 else -1.0
        mode0 = self.sas.mode
        T['s'] = self.sas.est
        if T['abort']:
            T['h_plan'] = T['target']
        else:
            want = sign * min(abs(T['target']), max(0.0, T['s'] + P['lead_m']) / self.R)
            g = self._plan_gain(T)
            if g < 1.0:
                want = g * want
            if P['plan_rate_dps'] > 0:
                step = math.radians(P['plan_rate_dps']) * dt
                want = T['h_plan'] + float(np.clip(want - T['h_plan'], -step, step))
            T['h_plan'] = want
        e = (float(yaw) - (T['yaw0'] + T['h_plan'] + T['steer']) + math.pi) % (2 * math.pi) - math.pi
        obs = obs.copy()
        obs[I_YAWERR] = [math.sin(e), math.cos(e)]
        out = self.sas.tick(obs, yaw, dt)
        sub = {'walking': 'walk', 'stopping': 'stop', 'standing': 'done'}.get(self.sas.mode, 'stop')
        T['t_sub'] = T['t_sub'] + dt if sub == T['sub'] else 0.0
        T['sub'] = sub
        hs, ps, ts = sign * T['h_cmd'], sign * T['progress'], sign * T['target']
        h = sign * max(hs, min(sign * T['h_plan'], ps + math.radians(P['lead_max_deg']), ts))
        T['h_cmd'] = h
        return {'obs': obs, 'a': np.asarray(out['action'], float), 'feats': self.features(), 'T': T, 'h': h, 'out0': out, 'dt': dt,
                'sub': sub, 'mode0': mode0}


def _tip():
    from tip_controller import TurnInPlaceV1
    return TurnInPlaceV1


def make_pivot_v2(params=None, sas_params=None, turn_policy=None, walker=None):
    TurnInPlaceV1 = _tip()

    class TurnInPlaceV2(TurnInPlaceV1):
        def __init__(self, params=None, sas_params=None, turn_policy=None, walker=None):
            params = dict(params or {})
            self.p2 = {**PIVOT_V2_DEFAULTS, **{k: params.pop(k) for k in list(params) if k in PIVOT_V2_DEFAULTS}}
            super().__init__(params, sas_params={**_sbase(), **(sas_params or {})} if sas_params else None,
                             turn_policy=turn_policy, walker=walker)

        def tick_prepare(self, obs, yaw, dt):
            T = self.turn
            hold = self.p2['reset_settle_s']
            if hold > 0 and T is not None and T['sub'] == 'quiet' and T['t_sub'] + dt < hold - 1e-9:
                # still on the stand controller after the return step: do not run the quiet test yet
                T['gyro'] = []
            return super().tick_prepare(obs, yaw, dt)

    return TurnInPlaceV2(params, sas_params, turn_policy, walker)
