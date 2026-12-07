"""turn_90_v1 controllers - PURE NUMPY, Pi-portable (no simulator import). Each class is its parent controller EXACTLY when every
turn_90_v1 setting is at its default (checked episode-for-episode in the preflight).

ArcTurn90(radius, params, sas_params, t90, turn_policy)   = turn_compare_v1 Phase 2 ArcTurnV2 (C2's controller) plus
    brake_on_heading  False = C2 (braking starts on odometry: odometry + v x stop_time >= the arc's commanded distance).
                      True  = braking starts when the PREDICTED heading reaches the target: IMU progress + max(0, IMU rotation rate)
                      x brake_tau_s >= |target| - brake_margin_deg (rate = IMU yaw change over the last rate_win_s, one gait cycle),
                      once odometry >= min_frac x the commanded distance; the odometry rule stays as a backstop at the commanded
                      distance + extra_m (so a turn that cannot reach the heading still stops, at most extra_m further along).
    steer_over_deg    0 = C2. > 0: while still walking with the arc plan already at the target heading, the walker's heading target is
                      the target + steer_over_deg (it otherwise eases off as the remaining error shrinks and the turn creeps short);
                      removed the moment braking begins, so the stop, the step in place and the settle hold the exact target. The
                      heading guard (commanded heading, never past the target) and the 20 deg heading stop are unchanged.
make_pivot90(params, sas_params, t90, turn_policy) -> TurnInPlace90 = TurnInPlaceV1 (A1's controller; via the Phase 2 TurnInPlaceV2
    with its defaults) plus
    pace_guard        False = A1. True = the next compact step starts only when the measured turn is no more than pace_margin_deg
                      ahead of the heading guard's commanded heading (which advances at the unchanged plan_rate_dps); until then the
                      robot keeps standing on the stand controller (quiet). The guard itself, its 4 deg/s rate, the 8 deg lead and the
                      20 deg heading stop are unchanged: the turn is paced so it never outruns its own guard. Only steps that continue
                      toward the target wait (never a correction after an overshoot, never once the guard has reached the target).
    k_net             False = A1 (the pivot gain k is measured over the pivot only). True = k is measured over the WHOLE step (pivot +
                      return step + quiet: the net turn the step actually produced), so the stroke sizing accounts for the turn the
                      return step adds or takes back.
Ordinary TurnInPlaceV1 parameters (fade_s, blend_s, settle_hold_s, ...) and stop_and_stand_v1 overrides pass through unchanged.
SAFETY unchanged: protective rules (tilt 15 deg, rotation 3 rad/s, heading 20 deg, fall, impact), joint / training limits, the ankle
floor and the stall-lag stop are enforced downstream and not touched; no setting here names any of them.
INPUTS (Pi only): as the parents (walker actor inputs, IMU yaw, own odometry and clocks).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_CMP = HERE.parents[1] / 'turn_compare_v1' / 'cmp'
for _p in (str(_CMP), str(_CMP / 'phase2')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from turn_v2 import ArcTurnV2, make_pivot_v2  # noqa: E402
from sas_controller import I_YAWERR  # noqa: E402

VERSION = 'turn_90_v1'
ARC90_DEFAULTS = dict(brake_on_heading=False, brake_tau_s=0.4, brake_margin_deg=0.0, rate_win_s=0.5, min_frac=0.5, extra_m=0.15,
                      steer_over_deg=0.0)
PIVOT90_DEFAULTS = dict(pace_guard=False, pace_margin_deg=0.0, k_net=False)
TRACK_M = 0.131


class ArcTurn90(ArcTurnV2):
    def __init__(self, radius_m, params=None, sas_params=None, t90=None, turn_policy=None, walker=None):
        bad = [k for k in (t90 or {}) if k not in ARC90_DEFAULTS]
        assert not bad, f'unknown turn_90_v1 arc settings {bad}'
        self.p9 = {**ARC90_DEFAULTS, **(t90 or {})}
        super().__init__(radius_m, params, sas_params, turn_policy=turn_policy, walker=walker)

    def _turn(self, signed_deg, command_id, kind):
        e = super()._turn(signed_deg, command_id, kind)
        if e['accepted'] and self.p9['brake_on_heading']:
            T = self.turn
            self.sas.goal['distance_m'] = T['d_cmd'] + self.p9['extra_m']       # odometry backstop only
            T['yaw_hist'], T['brake_by'] = [], None
        return e

    def _brake_check(self, T, yaw, dt):
        """turn_90_v1 heading-gated braking (before the walker's input is formed this tick)."""
        P9 = self.p9
        y0 = T['yaw0'] if T['yaw0'] is not None else float(yaw)
        prog = float(yaw) - y0
        h = T['yaw_hist']
        h.append(prog)
        n = max(1, int(round(P9['rate_win_s'] / dt)))
        del h[:-(n + 1)]
        sign = 1.0 if T['target'] >= 0 else -1.0
        rate = sign * (h[-1] - h[0]) / (dt * (len(h) - 1)) if len(h) > n else 0.0
        pred = sign * prog + max(0.0, rate) * P9['brake_tau_s']
        if pred >= abs(T['target']) - math.radians(P9['brake_margin_deg']) and self.sas.est >= P9['min_frac'] * T['d_cmd']:
            T['brake_by'] = 'heading'
            self.sas._begin_stop('goal')
            self.events.append({'t': round(self.t, 4), 'kind': 'brake_on_heading', 'command_id': T['id'],
                                'pred_deg': math.degrees(pred), 'progress_deg': math.degrees(sign * prog), 'odo_m': self.sas.est})

    def tick_prepare(self, obs, yaw, dt):
        """ArcTurnV2.tick_prepare (statement for statement) with the two turn_90_v1 additions marked [t90]; defaults = ArcTurnV2."""
        P, P9 = self.p, self.p9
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
        if P9['brake_on_heading'] and not T['abort'] and self.sas.mode == self.sas.WALKING:      # [t90] heading-gated braking
            self._brake_check(T, yaw, dt)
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
        over = 0.0                                          # [t90] steering overdrive: walking, plan at the target, not yet braking
        if P9['steer_over_deg'] > 0 and not T['abort'] and self.sas.mode == self.sas.WALKING and abs(T['h_plan']) >= abs(T['target']) - 1e-9:
            over = sign * math.radians(P9['steer_over_deg'])
        T['h_over'] = over
        e = (float(yaw) - (T['yaw0'] + T['h_plan'] + over + T['steer']) + math.pi) % (2 * math.pi) - math.pi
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


def make_pivot90(params=None, sas_params=None, t90=None, turn_policy=None, walker=None):
    bad = [k for k in (t90 or {}) if k not in PIVOT90_DEFAULTS]
    assert not bad, f'unknown turn_90_v1 pivot settings {bad}'
    return _pivot90_cls()(params, sas_params, t90, turn_policy, walker)


_CLS = {}


def _pivot90_cls():
    """TurnInPlace90, built once per process on top of the Phase 2 TurnInPlaceV2 class (make_pivot_v2 defines it inside a function)."""
    if 'p90' in _CLS:
        return _CLS['p90']
    base = type(make_pivot_v2(None, None, None))

    class TurnInPlace90(base):
        def __init__(self, params=None, sas_params=None, t90=None, turn_policy=None, walker=None):
            self.p9 = {**PIVOT90_DEFAULTS, **(t90 or {})}
            super().__init__(params, sas_params, turn_policy=turn_policy, walker=walker)

        def _next_pivot_or_settle(self):
            T, P, P9 = self.turn, self.p, self.p9
            if T['n'] >= 1 and T.get('k_net_n') != T['n']:            # a step has just finished: once per step
                T['k_net_n'] = T['n']
                if P9['k_net']:
                    ideal = 2.0 * T['stroke'] / TRACK_M
                    kn = T.get('k_net', P['k_init'])
                    if abs(ideal) > math.radians(1.0):
                        km = float(np.clip((T['progress'] - T['yaw_pivot0']) / ideal, P['k_min'], P['k_max']))
                        kn += P['k_ema'] * (km - kn)
                    T['k_net'] = kn
            if P9['k_net'] and 'k_net' in T:
                T['k'] = T['k_net']
            if P9['pace_guard'] and T['n'] >= 1 and not T['abort'] and T['sub'] == 'quiet':
                sign = 1.0 if T['target'] >= 0 else -1.0
                rem = T['target'] - T['progress']
                ahead = sign * (T['progress'] - T['h_cmd'])
                guard_moving = sign * (T['target'] - T['h_cmd']) > 1e-6          # the guard stops at the target: never wait past it
                if guard_moving and sign * rem > math.radians(P['done_tol_deg']) and T['n'] < P['max_steps'] and \
                        ahead > math.radians(P9['pace_margin_deg']):
                    T['pace_wait_ticks'] = T.get('pace_wait_ticks', 0) + 1
                    return                                             # keep standing (quiet) until the guard has caught up
            return super()._next_pivot_or_settle()

    _CLS['p90'] = TurnInPlace90
    return TurnInPlace90
