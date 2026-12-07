"""turn_compare_v1 candidates B / C - Blue Bot turns along a walking arc, stop to stop. Pure NumPy (Pi-portable).

    from arc_controller import ArcTurnV1
    ctl = ArcTurnV1(radius_m=0.20)                # B: 20 cm, C: 30 cm (torso-centre radius)
    ctl.begin(obs, yaw)                           # once, standing still in HOLD_HOME
    ctl.turn_left(15.0)                           # signed target: turn_right(15.0) is the same controller with -15 deg
    req = ctl.pre_tick(dt)                        # plant resets (gait clock, heading-guard anchor), as turn_in_place_v1
    out = ctl.tick(obs, imu_yaw, dt)              # -> cmd, amp, action, heading_rel, status, ...

ONE CONTROLLER, SIGNED TARGET (turn_left / turn_right -> _turn(+-A)). The intended path is a circular arc of radius R through the
start torso position, tangent to the start heading, curving toward the turn: arc length L = R |A|, endpoint
(R sin A, R (1 - cos A)) in the start frame (mirrored for right), final heading = start + A.
HOW IT STEERS (measured, results/dev_steer_probe.json): the frozen V06-B3-A walker holds the heading it is given through its IMU
heading-error input; rotating that heading target makes it yaw at 11-14 deg/s in the requested direction (differential stride,
the other available input, gives < 1 deg/s). So the arc is walked as
  WALK    stop_and_stand_v1's walking start, unchanged (gait phase 0 - right turns step off with the right foot, the exact mirror -,
          the trained 1 s reference ramp and command ramp 0 -> 0.070 m/s at 0.014 m/s^2) with the walker's heading target
          h_plan = sign x min(|A|, (s + lead_m) / R), where s is the Pi's odometry (integrated command, stop_and_stand_v1);
          the commanded distance is d = dist_gain x L + dist_bias_m (DEV-calibrated travel after the stop request);
  STOP    stop_and_stand_v1's controlled stop (brake, amplitude fade at a double-support crossing, cross-fade to the stand
          controller) when s + v x stop_time_s >= d; the heading target stays at the final heading;
  SETTLE  powered HOLD_HOME (stop_and_stand_v1's settle test) -> status 'hold_home'; waits for a FRESH command.
LEARNED RESIDUAL (optional, arc_policy.py; the same architecture for B and C): 8 joint residuals (K 0.3, as turn_in_place_v1)
and 1 steering offset added to h_plan (K_STEER, applied on the next tick so the policy sees exactly this tick's inputs).
HEADING GUARD anchored to the start (the turn_in_place_v1 rule): heading_rel follows h_plan, monotonic, never more than
lead_max_deg ahead of the measured turn, never past the target; the unchanged 20 deg heading stop compares yaw with start + it.
INPUTS (Pi only): the walker's 106 actor inputs, IMU yaw, odometry (own command integral), own clocks. SAFETY unchanged
(e-stop latch, watchdog, floor rules, joint / training limits, ankle floor, stall-lag - enforced downstream).
"""
import math
import sys
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
SAS_DIR = PKG / 'experiments' / 'stop_and_stand_v1'
for _p in (SAS_DIR / 'sas', HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from sas_controller import I_YAWERR, StopAndStandV1  # noqa: E402

VERSION = 'turn_compare_v1 arc'
K_STEER = math.radians(10.0)          # learned steering offset range (rad) added to the walker's heading target

DEFAULTS = dict(
    dist_gain=1.0, dist_bias_m=-0.03, lead_m=0.08,       # DEV-calibrated (results/dev_arc_calibration.json); the SAME for B and C
    plan_rate_dps=0.0, lead_max_deg=8.0, max_angle_deg=180.0, timeout_pad_s=20.0, timeout_per_deg_s=0.6, watchdog_s=0.1, steer_lp=0.2,
)


def _sbase():
    import json
    return json.loads((SAS_DIR / 'results' / 'baseline_params.json').read_text())['params']


class ArcTurnV1:
    HOLD_HOME, TURNING, SETTLING, WALKING, STOPPING, ESTOP = 'hold_home', 'turning', 'settling', 'walking', 'stopping', 'estop'

    def __init__(self, radius_m, params=None, turn_policy=None, walker=None):
        self.R = float(radius_m)
        assert 0.05 <= self.R <= 1.0
        self.p = {**DEFAULTS, **(params or {})}
        self.sas = StopAndStandV1(_sbase(), walker=walker)
        self.walker = self.sas.walker
        self.turn_policy = turn_policy
        self.turn = None
        self.seen_ids = set()
        self.events = []
        self.t = 0.0
        self.last_tick_t = None
        self._req = {}
        self.last_feats = None
        self.last_learn = np.zeros(9)
        self.estop = False
        self.last_turn = None

    # ------------------------------------------------------------------ status / commands (turn_in_place_v1 semantics)
    def status(self):
        if self.estop:
            return self.ESTOP
        if self.turn is not None:
            return self.TURNING if self.sas.mode == self.sas.WALKING else self.SETTLING
        return {'standing': self.HOLD_HOME, 'walking': self.WALKING, 'stopping': self.STOPPING, 'estop': self.ESTOP}[self.sas.mode]

    def _log(self, kind, cid, accepted, why, **kw):
        e = {'t': round(self.t, 4), 'kind': kind, 'command_id': cid, 'accepted': bool(accepted), 'why': why, 'status': self.status(), **kw}
        self.events.append(e)
        return e

    def _id(self, cid):
        cid = cid if cid is not None else uuid.uuid4().hex[:12]
        dup = cid in self.seen_ids
        self.seen_ids.add(cid)
        return cid, dup

    def turn_left(self, angle_deg=15.0, command_id=None):
        return self._turn(+abs(float(angle_deg)), command_id, 'turn_left')

    def turn_right(self, angle_deg=15.0, command_id=None):
        return self._turn(-abs(float(angle_deg)), command_id, 'turn_right')

    def arc_length(self, signed_deg):
        return self.R * abs(math.radians(signed_deg))

    def _turn(self, signed_deg, command_id, kind):
        cid, dup = self._id(command_id)
        if self.estop:
            return self._log(kind, cid, False, 'emergency stop latched')
        if dup:
            return self._log(kind, cid, False, 'duplicate command_id (already received / cancelled / completed)')
        if not math.isfinite(signed_deg) or not (0.0 < abs(signed_deg) <= self.p['max_angle_deg']):
            return self._log(kind, cid, False, f'angle {signed_deg} outside (0, {self.p["max_angle_deg"]}] deg')
        if self.status() != self.HOLD_HOME:
            return self._log(kind, cid, False, f'turns start only from settled HOLD_HOME (now {self.status()})')
        L = self.arc_length(signed_deg)
        d = max(0.005, self.p['dist_gain'] * L + self.p['dist_bias_m'])
        self.turn = {'id': cid, 'target': math.radians(signed_deg), 'L': L, 'd_cmd': d, 'yaw0': None, 't0': self.t, 'progress': 0.0,
                     'h_plan': 0.0, 'h_cmd': 0.0, 'steer': 0.0, 'abort': False, 'sub': 'walk', 't_sub': 0.0, 's': 0.0}
        self.sas._start_walk({'id': cid, 'distance_m': d})      # stop_and_stand_v1's walking start (clock / heading reset request)
        self._req['turn_anchor'] = True
        self._req['phase0'] = 0.0 if signed_deg > 0 else 0.5    # mirror: a right turn steps off with the right foot
        return self._log(kind, cid, True, 'arc turn started from HOLD_HOME', target_deg=signed_deg, radius_m=self.R, arc_m=L, d_cmd_m=d)

    def move_forward(self, distance_m, command_id=None):
        if self.turn is not None:
            cid, dup = self._id(command_id)
            return self._log('move_forward', cid, False, 'duplicate command_id' if dup else 'turning: forward walking starts only from HOLD_HOME')
        if command_id is not None:
            if command_id in self.seen_ids:
                return self._log('move_forward', command_id, False, 'duplicate command_id')
            self.seen_ids.add(command_id)
        e = self.sas.move_forward(distance_m, command_id)
        self.events.append({**e, 'via': 'stop_and_stand_v1'})
        return e

    def stop_and_stand(self, command_id=None):
        if self.turn is not None:
            cid, dup = self._id(command_id)
            if dup:
                return self._log('stop_and_stand', cid, False, 'duplicate command_id')
            if not self.turn['abort']:
                self._abort('stop_and_stand')
                return self._log('stop_and_stand', cid, True, 'arc cancelled: controlled stop, settling into HOLD_HOME')
            return self._log('stop_and_stand', cid, True, 'already stopping the turn: no change')
        if command_id is not None:
            self.seen_ids.add(command_id)
        e = self.sas.stop_and_stand(command_id)
        self.events.append({**e, 'via': 'stop_and_stand_v1'})
        return e

    def _abort(self, why):
        T = self.turn
        T['abort'] = True
        T['target'] = T['progress']                 # the guard and the steering hold the heading reached so far
        if self.sas.mode == self.sas.WALKING:
            self.sas._begin_stop(why)

    def emergency_stop(self, why='operator'):
        self.estop = True
        self.turn = None
        self.sas.emergency_stop(why)
        return self._log('emergency_stop', None, True, why)

    # ------------------------------------------------------------------ control
    def begin(self, obs, yaw):
        self.sas.begin(obs, yaw)

    def pre_tick(self, dt):
        req = self.sas.pre_tick(dt)
        if self.turn is not None and req.get('reset_clock'):
            req['phase0'] = float(self._req.pop('phase0', 0.0))
        req['turn_anchor'] = bool(self._req.pop('turn_anchor', False))
        return req

    def features(self):
        """Pi-only arc-state features for the learned residual. Signed entries flip under the left/right mirror (arc_policy.FEAT_SIGN)."""
        T, s = self.turn, self.sas
        walk = float(s.mode == s.WALKING)
        return np.array([T['target'] / math.pi, self.R / 0.3, float(np.clip(T['s'] / max(T['d_cmd'], 1e-3), 0.0, 2.0)),
                         float(np.clip((T['target'] - T['progress']) / math.radians(30.0), -2, 2)),
                         float(np.clip((T['h_plan'] - T['progress']) / math.radians(20.0), -2, 2)),
                         float(np.clip((T['h_cmd'] - T['progress']) / math.radians(20.0), -2, 2)),
                         s.v / s.p['v_cruise'], walk, 1.0 - walk, min(T['t_sub'], 2.0) / 2.0, s.amp_walk, T['steer'] / K_STEER], float)

    def tick(self, obs, yaw, dt):
        return self.tick_finish(self.tick_prepare(obs, yaw, dt))

    def tick_prepare(self, obs, yaw, dt):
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
        T['s'] = self.sas.est                             # odometry since the walking start (reset by _start_walk)
        if T['abort']:
            T['h_plan'] = T['target']
        else:
            want = sign * min(abs(T['target']), max(0.0, T['s'] + P['lead_m']) / self.R)
            if P['plan_rate_dps'] > 0:                    # no step in the walker's heading input at the walking start
                step = math.radians(P['plan_rate_dps']) * dt
                want = T['h_plan'] + float(np.clip(want - T['h_plan'], -step, step))
            T['h_plan'] = want
        e = (float(yaw) - (T['yaw0'] + T['h_plan'] + T['steer']) + math.pi) % (2 * math.pi) - math.pi
        obs = obs.copy()                                  # the walker's heading-error input = the arc's heading target
        obs[I_YAWERR] = [math.sin(e), math.cos(e)]
        out = self.sas.tick(obs, yaw, dt)                 # stop_and_stand_v1: walking / braking / fade / settle, unchanged
        sub = {'walking': 'walk', 'stopping': 'stop', 'standing': 'done'}.get(self.sas.mode, 'stop')
        T['t_sub'] = T['t_sub'] + dt if sub == T['sub'] else 0.0
        T['sub'] = sub
        # heading guard: anchored, follows the plan, monotonic, <= lead_max ahead of the measured turn, never past the target
        hs, ps, ts = sign * T['h_cmd'], sign * T['progress'], sign * T['target']
        h = sign * max(hs, min(sign * T['h_plan'], ps + math.radians(P['lead_max_deg']), ts))
        T['h_cmd'] = h
        ctx = {'obs': obs, 'a': np.asarray(out['action'], float), 'feats': self.features(), 'T': T, 'h': h, 'out0': out, 'dt': dt,
               'sub': sub, 'mode0': mode0}
        return ctx

    def tick_finish(self, ctx, delta=None):
        if 'out' in ctx:
            return ctx['out']
        P, T, a, out = self.p, ctx['T'], ctx['a'], ctx['out0']
        if delta is None and self.turn_policy is not None:
            delta = self.turn_policy(ctx['obs'], ctx['feats'], a)
        self.last_feats = ctx['feats']
        self.last_learn = np.zeros(9) if delta is None else np.asarray(delta, float)
        a = a + self.last_learn[:8]
        T['steer'] += P['steer_lp'] * (float(self.last_learn[8]) - T['steer'])    # used from the next tick on
        self.t += ctx['dt']
        if not T['abort'] and self.t - T['t0'] > P['timeout_pad_s'] + P['timeout_per_deg_s'] * abs(math.degrees(T['target'])):
            self._abort('turn_timeout')
            self.events.append({'t': round(self.t, 4), 'kind': 'turn_timeout', 'command_id': T['id']})
        res = {'cmd': out['cmd'], 'amp': out['amp'], 'action': np.clip(a, -1.0, 1.0), 'phase': out.get('phase', 0.0), 'torque_off': False,
               'foot_off': np.zeros(2), 'heading_rel': ctx['h'], 'turn_sub': ctx['sub'], 'progress': T['progress']}
        if self.sas.mode == self.sas.STANDING:
            self._finish()
        res['status'] = self.status()
        return res

    def _finish(self):
        T = self.turn
        self.events.append({'t': round(self.t, 4), 'kind': 'hold_home', 'command_id': T['id'], 'turn_s': round(self.t - T['t0'], 3),
                            'measured_deg': math.degrees(T['progress']), 'target_deg': math.degrees(T['target']), 'odo_m': T['s'],
                            'aborted': bool(T['abort'])})
        self.last_turn = T
        self.turn = None

    def protective(self, obs):
        return self.sas.protective(obs)
