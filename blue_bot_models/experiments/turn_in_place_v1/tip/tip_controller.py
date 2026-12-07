"""turn_in_place_v1 - Blue Bot commands turn_left() / turn_right() (+ move_forward / stop_and_stand), pure NumPy (Pi-portable).

    from tip_controller import TurnInPlaceV1
    ctl = TurnInPlaceV1()                         # walker = frozen V06-B3-A 300K composite; standing = stop_and_stand_v1 baseline
    ctl.begin(obs, yaw)                           # once, standing still in the homed crouch
    ctl.turn_left(15.0)                           # -> {'accepted': True, ...}; turn_right(15.0) is the same policy, angle -15 deg
    req = ctl.pre_tick(dt)                        # resets the plant applies before observing (gait clock, heading-guard anchor)
    out = ctl.tick(obs, imu_yaw, dt)              # -> cmd, amp, action, foot_off, heading_rel, status, ...

ONE CONTROLLER, SIGNED TARGET: turn_left(a) and turn_right(a) both call _turn(+-a). Every turning decision is a function of the
signed relative target angle; the optional learned residual (tip_policy.py) is mirror-symmetric, so a right turn is exactly the
mirror image of a left turn of the same size.

WHY PIVOT STEPS (measured, results/dev_probes.json): Blue Bot has no vertical joint axis, so with a flat foot on the floor the
body cannot yaw relative to it. It can only turn by pivoting its feet on the floor, and that only works with BOTH feet loaded.
Each COMPACT TURNING STEP is therefore
  PIVOT     both feet planted (reference amplitude 0, standing balance active): the left ankle moves +s and the right ankle -s
            fore-aft relative to the hips (left turn; mirrored for right) over pivot_s -> the body pivots ~ k x 2s/W
            (W = 0.131 m track, k ~ 0.5); s = remaining angle / (2k/W), capped at stroke_max_m - so the strokes shrink near the
            target (SLOW DOWN NEAR THE TARGET) and a stroke can be negative (correcting an overshoot);
  RESET     one stepping-in-place cycle from rest on the walking reference with the frozen V06-B3-A residual (gait phase 0, the
            1 s amplitude ramp, its startup window - exactly the trained start), each foot swinging back to its home position during
            its first full-height swing; then the amplitude fades to 0 at a double-support crossing and the residual cross-fades to
            the stand controller (stop_and_stand_v1's controlled stop);
  QUIET     wait until the IMU rate is quiet; measure the turn so far (IMU yaw) and update the pivot gain k (k_est).
Repeat until |remaining| <= done_tol_deg (or max_steps / timeout), then SETTLE into powered HOLD_HOME (both feet home, upright,
stand controller balancing) and report 'hold_home' once quiet (stop_and_stand_v1 settle test). Wait there for a FRESH command:
silence, timers, repeated or re-delivered commands never start motion; forward walking only on an explicit move_forward.

HEADING GUARD anchored to the start: heading_rel (rad) = the commanded heading relative to the heading when the turn was accepted.
It advances gradually (plan_rate_dps) toward the target but never more than lead_max_deg ahead of the measured turn, and stops at
the target. The protective heading rule (20 deg, unchanged) compares the yaw with start heading + heading_rel, so it follows the
turn and trips on an uncontrolled spin, a wrong-direction turn or a large overshoot - not on a slow but controlled turn.

INPUTS (Pi only): the walker's 106-entry actor observation, the IMU yaw (BNO055 heading), the controller's own clock / gait
clock. SAFETY: e-stop latch, control-loop watchdog, the protective floor rules, joint / training limits, the -19.8 deg ankle floor
and the stall-lag rule are all unchanged (enforced downstream; protective() mirrors the IMU rules for logging).
"""
import json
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
from sas_controller import I_CLOCK, I_GYRO, I_QD, I_YAWERR, StopAndStandV1, smooth  # noqa: E402

VERSION = 'turn_in_place_v1'
TRACK_M = 0.131
_REF = json.loads((PKG / 'calibration' / 'deploy_config.json').read_text())['reference_params']
SWING_FRAC, PERIOD = float(_REF['swing_frac']), float(_REF['period'])
SWING_CENTRE = (0.25, 0.75)

DEFAULTS = dict(
    stroke_max_m=0.022, stroke_min_m=0.0015, pivot_s=0.8, pivot_hold_s=0.3,   # DEV-tuned (results/dev_tuning, variant H)
    k_init=0.5, k_min=0.2, k_max=0.9, k_ema=0.5,
    reset_min_amp=0.35,                        # a foot resets during its first swing that starts at >= this amplitude
    fade_s=0.35, blend_s=0.3, ramp_s=0.6,      # reset stepping: short ramp / fade (fewer steps = less drift and yaw noise)
    quiet_gyro=0.15, quiet_avg_s=0.3, quiet_max_s=2.0,
    settle_gyro=0.10, settle_qd=0.30, settle_hold_s=0.5, settle_avg_s=0.5, settle_max_s=6.0,
    done_tol_deg=1.0, max_steps=40, max_angle_deg=180.0, timeout_pad_s=30.0, timeout_per_deg_s=0.6,
    plan_rate_dps=4.0, lead_max_deg=8.0, watchdog_s=0.1,
    reset_residual='walker', walker_t_offset=0.0, walker_mode='composite', reset_cmd=0.0,                   # 'walker' (frozen V06-B3-A) | 'stand' (stand controller only) during reset steps
)


def swing_u(phase, leg):
    u = ((phase - SWING_CENTRE[leg] + 0.5) % 1.0 - 0.5) / SWING_FRAC + 0.5
    return u if 0.0 <= u <= 1.0 else None


def _sbase(baseline_params=None):
    if baseline_params is None:
        baseline_params = json.loads((SAS_DIR / 'results' / 'baseline_params.json').read_text())['params']
    return baseline_params


class TurnInPlaceV1:
    HOLD_HOME, TURNING, SETTLING, WALKING, STOPPING, ESTOP = 'hold_home', 'turning', 'settling', 'walking', 'stopping', 'estop'

    def __init__(self, params=None, sas_params=None, turn_policy=None, walker=None):
        self.p = {**DEFAULTS, **(params or {})}
        self.sas = StopAndStandV1(_sbase(sas_params), walker=walker)
        self.walker = self.sas.walker
        self.turn_policy = turn_policy           # optional learned residual (PPO pilot); None = scripted baseline
        self.turn = None
        self.seen_ids = set()
        self.events = []
        self.t = 0.0
        self.last_tick_t = None
        self._req = {}
        self.last_feats = None
        self.last_learn = np.zeros(8)
        self.estop = False

    # ------------------------------------------------------------------ status / commands
    def status(self):
        if self.estop:
            return self.ESTOP
        if self.turn is not None:
            return self.SETTLING if self.turn['sub'] == 'settle' else self.TURNING
        m = self.sas.status()
        return {'standing': self.HOLD_HOME, 'walking': self.WALKING, 'stopping': self.STOPPING, 'estop': self.ESTOP}[m]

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
        self.turn = {'id': cid, 'target': math.radians(signed_deg), 'yaw0': None, 'sub': 'pivot_wait', 't_sub': 0.0, 't0': self.t,
                     'off': np.zeros(2), 'off_from': np.zeros(2), 'off_to': np.zeros(2), 'stroke': 0.0, 'k': self.p['k_init'],
                     'n': 0, 'h_cmd': 0.0, 'progress': 0.0, 'yaw_pivot0': 0.0, 'gyro': [], 'settle_t': 0.0, 'reset': [None, None],
                     'off_reset0': np.zeros(2), 'abort': False, 't_walk': 0.0, 'beta': 0.0, 'amp': 0.0, 'fade_t0': None,
                     'phase_prev': None, 'pivots': []}
        self._req['turn_anchor'] = True
        return self._log(kind, cid, True, 'turn started from HOLD_HOME', target_deg=signed_deg)

    def move_forward(self, distance_m, command_id=None):
        if self.turn is not None:
            cid, dup = self._id(command_id)
            return self._log('move_forward', cid, False, 'duplicate command_id' if dup else 'turning: forward walking starts only from HOLD_HOME')
        if command_id is not None:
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
                self.turn['abort'] = True
                self.turn['target'] = self.turn['progress']       # no further pivots; finish the current step, feet home, settle
                return self._log('stop_and_stand', cid, True, 'turn cancelled: finishing the current step and settling into HOLD_HOME')
            return self._log('stop_and_stand', cid, True, 'already stopping the turn: no change')
        if command_id is not None:
            self.seen_ids.add(command_id)
        e = self.sas.stop_and_stand(command_id)
        self.events.append({**e, 'via': 'stop_and_stand_v1'})
        return e

    def emergency_stop(self, why='operator'):
        self.estop = True
        self.turn = None
        self.sas.emergency_stop(why)
        return self._log('emergency_stop', None, True, why)

    # ------------------------------------------------------------------ control
    def begin(self, obs, yaw):
        self.sas.begin(obs, yaw)

    def pre_tick(self, dt):
        if self.turn is None:
            req = self.sas.pre_tick(dt)
        else:
            req = {'reset_clock': bool(self._req.pop('reset_clock', False)), 'phase0': float(self._req.pop('phase0', 0.0))}
        req['turn_anchor'] = bool(self._req.pop('turn_anchor', False))
        return req

    def features(self):
        """turn-state features for the learned residual (Pi inputs only). Signed entries flip under the left/right mirror
        (tip_policy.FEAT_SIGN); the foot offsets swap legs."""
        T, P = self.turn, self.p
        subs = ('pivot', 'reset', 'quiet', 'settle')
        sub = 'reset' if T['sub'] in ('reset', 'fade') else ('pivot' if T['sub'] in ('pivot', 'pivot_wait') else T['sub'])
        rem = T['target'] - T['progress']
        return np.array([T['target'] / math.pi, float(np.clip(rem / math.radians(30.0), -2, 2)),
                         float(np.clip((T['h_cmd'] - T['progress']) / math.radians(20.0), -2, 2)), T['stroke'] / P['stroke_max_m'],
                         T['off'][0] / P['stroke_max_m'], T['off'][1] / P['stroke_max_m'],
                         *[float(sub == s) for s in subs], min(T['t_sub'], 2.0) / 2.0, T['amp'], T['beta'], T['k']], float)

    def tick(self, obs, yaw, dt):
        """one control tick = tick_prepare (everything up to the learned residual) + tick_finish (residual, outputs)."""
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
            st = self.status()
            return {'out': {**out, 'status': st, 'foot_off': np.zeros(2), 'heading_rel': None}}
        # ------------------------------------------------------------- turning
        T = self.turn
        self.sas.t += dt                               # keep the stop_and_stand clock / watchdog consistent while it is idle
        self.sas.last_tick_t = self.sas.t
        ph = (math.atan2(obs[I_CLOCK][0], obs[I_CLOCK][1]) / (2 * math.pi)) % 1.0
        if T['yaw0'] is None:
            T['yaw0'] = float(yaw)
        T['progress'] = float(yaw) - T['yaw0']
        sign = 1.0 if T['target'] >= 0 else -1.0
        amp, beta, cmd = 0.0, 1.0, 0.0
        a_walk = None
        sub = T['sub']
        T['t_sub'] += dt
        if sub == 'pivot_wait':                         # first tick: size the first stroke
            self._next_pivot_or_settle()
            sub = T['sub']
        if sub == 'pivot':
            x = smooth(T['t_sub'] / P['pivot_s'])
            T['off'] = T['off_from'] + (T['off_to'] - T['off_from']) * x
            if T['t_sub'] >= P['pivot_s'] + P['pivot_hold_s'] - 1e-9:
                got = T['progress'] - T['yaw_pivot0']
                ideal = 2.0 * T['stroke'] / TRACK_M
                if abs(ideal) > math.radians(1.0):
                    k_meas = float(np.clip(got / ideal, P['k_min'], P['k_max']))
                    T['k'] += P['k_ema'] * (k_meas - T['k'])
                T['pivots'].append({'stroke_mm': 1000 * T['stroke'], 'got_deg': math.degrees(got), 'k': T['k']})
                T['sub'], T['t_sub'], T['t_walk'] = 'reset', 0.0, 0.0
                T['reset'] = [None, None]
                T['off_reset0'] = T['off'].copy()
                T['fade_t0'], T['phase_prev'] = None, None
                self._req['reset_clock'] = True
                self._req['phase0'] = 0.0 if T['target'] >= 0 else 0.5   # mirror: a right turn steps off with the right foot
            a = self.sas.stand_action(obs)
        elif sub in ('reset', 'fade'):
            amp_ramp = smooth(T['t_walk'] / P['ramp_s'])
            if sub == 'reset':
                for leg in (0, 1):
                    u = swing_u(ph, leg)
                    if T['reset'][leg] is None and u is not None and u < 0.25 and amp_ramp >= P['reset_min_amp']:
                        T['reset'][leg] = 'active'
                    if T['reset'][leg] == 'active':
                        if u is None:
                            T['reset'][leg] = 'done'
                            T['off'][leg] = 0.0
                        else:
                            T['off'][leg] = T['off_reset0'][leg] * (1.0 - smooth(u))
                if all(r == 'done' for r in T['reset']):
                    a0 = T['phase_prev']
                    if a0 is not None and ((ph < a0) or (a0 < 0.5 <= ph)):    # next double-support crossing: begin the fade
                        T['sub'], T['fade_t0'] = 'fade', T['t_walk']
                T['phase_prev'] = ph
                amp, beta = amp_ramp, 0.0
            else:
                tf = T['t_walk'] - T['fade_t0']
                amp = amp_ramp * (1.0 - smooth(tf / P['fade_s']))
                beta = smooth(tf / P['blend_s'])
                if tf >= max(P['fade_s'], P['blend_s']) - 1e-9:
                    T['sub'], T['t_sub'], T['gyro'] = 'quiet', 0.0, []
                    amp, beta = 0.0, 1.0
            if T['t_walk'] == 0.0:
                T['yaw_reset0'] = float(yaw)
            obs = obs.copy()                            # the walker holds the heading it started this step with (as trained)
            e = (float(yaw) - T['yaw_reset0'] + math.pi) % (2 * math.pi) - math.pi
            obs[I_YAWERR] = [math.sin(e), math.cos(e)]
            if beta >= 1.0:
                a_walk = np.zeros(8)
            elif P['reset_residual'] != 'walker':
                a_walk = self.sas.stand_action(obs)
            elif P['walker_mode'] == 'base':
                a_walk = self.walker.base(obs)
            else:
                a_walk = self.walker.act(obs, T['t_walk'] + P['walker_t_offset'])
            cmd = P['reset_cmd'] * amp
            a = (1.0 - beta) * a_walk + beta * self.sas.stand_action(obs, a_walk)
            T['t_walk'] += dt
        elif sub == 'quiet':
            a = self.sas.stand_action(obs)
            T['gyro'].append(obs[I_GYRO].copy())
            T['gyro'] = T['gyro'][-max(1, int(round(P['quiet_avg_s'] / dt))):]
            full = len(T['gyro']) * dt >= P['quiet_avg_s'] - 1e-9
            if (full and float(np.linalg.norm(np.mean(T['gyro'], axis=0))) < P['quiet_gyro']) or T['t_sub'] >= P['quiet_max_s']:
                self._next_pivot_or_settle()
        else:                                           # settle: powered HOLD_HOME, waiting to be quiet
            a = self.sas.stand_action(obs)
            T['gyro'].append(obs[I_GYRO].copy())
            T['gyro'] = T['gyro'][-max(1, int(round(P['settle_avg_s'] / dt))):]
            full = len(T['gyro']) * dt >= P['settle_avg_s'] - 1e-9
            quiet = full and float(np.linalg.norm(np.mean(T['gyro'], axis=0))) < P['settle_gyro'] and \
                float(np.abs(10.0 * obs[I_QD]).max()) < P['settle_qd']
            T['settle_t'] = T['settle_t'] + dt if quiet else 0.0
            if T['settle_t'] >= P['settle_hold_s'] or T['t_sub'] >= P['settle_max_s']:
                self._finish(timeout=T['settle_t'] < P['settle_hold_s'])
        # commanded heading for the guard: gradual, anchored to the start, never far ahead of the measured turn
        tgt = T['target']
        step = math.radians(P['plan_rate_dps']) * dt
        lead = math.radians(P['lead_max_deg'])
        if T['sub'] == 'settle' or self.turn is None:
            h = tgt
        else:                                           # in the turn's own direction: monotonic, rate-limited, <= lead ahead
            hs, ps, ts = sign * T['h_cmd'], sign * T['progress'], sign * tgt
            h = sign * max(hs, min(hs + step, ps + lead, ts))
        T['h_cmd'] = h
        T['amp'], T['beta'] = amp, beta
        return {'obs': obs, 'a': a, 'feats': self.features() if self.turn is not None else None, 'T': T, 'tgt': tgt, 'h': h,
                'cmd': cmd, 'amp': amp, 'ph': ph, 'sub': sub, 'dt': dt}

    def tick_finish(self, ctx, delta=None):
        """adds the learned residual (delta given by the trainer, else the deployed turn_policy, else none) and returns the outputs."""
        if 'out' in ctx:
            return ctx['out']
        P, T, a = self.p, ctx['T'], ctx['a']
        if ctx['feats'] is not None:
            if delta is None and self.turn_policy is not None:
                delta = self.turn_policy(ctx['obs'], ctx['feats'], a)
            self.last_feats = ctx['feats']
            self.last_learn = np.zeros(8) if delta is None else np.asarray(delta, float)
            a = a + self.last_learn
        self.t += ctx['dt']
        if self.turn is not None and self.t - T['t0'] > P['timeout_pad_s'] + P['timeout_per_deg_s'] * abs(math.degrees(ctx['tgt'])) \
                and T['sub'] not in ('settle',) and not T['abort']:
            T['abort'] = True
            T['target'] = T['progress']
            self.events.append({'t': round(self.t, 4), 'kind': 'turn_timeout', 'command_id': T['id']})
        off = T['off'].copy() if self.turn is not None else np.zeros(2)
        return {'cmd': ctx['cmd'], 'amp': ctx['amp'], 'action': np.clip(a, -1.0, 1.0), 'status': self.status(), 'phase': ctx['ph'],
                'torque_off': False, 'foot_off': off, 'heading_rel': ctx['h'], 'turn_sub': ctx['sub'], 'progress': T['progress'] if T else None}

    # ------------------------------------------------------------------ turn sequencing
    def _next_pivot_or_settle(self):
        T, P = self.turn, self.p
        rem = T['target'] - T['progress']
        stroke = rem * TRACK_M / (2.0 * T['k'])
        stroke = float(np.clip(stroke, -P['stroke_max_m'], P['stroke_max_m']))
        done = abs(rem) <= math.radians(P['done_tol_deg']) or abs(stroke) < P['stroke_min_m'] or T['n'] >= P['max_steps'] or T['abort']
        if done:
            T['sub'], T['t_sub'], T['gyro'], T['settle_t'] = 'settle', 0.0, [], 0.0
            self.events.append({'t': round(self.t, 4), 'kind': 'turn_settle', 'command_id': T['id'], 'steps': T['n'],
                                'remaining_deg': math.degrees(rem)})
            return
        T['n'] += 1
        T['stroke'] = stroke
        T['off_from'] = T['off'].copy()
        T['off_to'] = np.array([+stroke, -stroke])
        T['yaw_pivot0'] = T['progress']
        T['sub'], T['t_sub'] = 'pivot', 0.0

    def _finish(self, timeout=False):
        T = self.turn
        self.events.append({'t': round(self.t, 4), 'kind': 'hold_home', 'command_id': T['id'], 'turn_s': round(self.t - T['t0'], 3),
                            'measured_deg': math.degrees(T['progress']), 'target_deg': math.degrees(T['target']), 'steps': T['n'],
                            'settle_timeout': bool(timeout), 'aborted': bool(T['abort'])})
        self.last_turn = T
        self.turn = None
        self.sas.mode = self.sas.STANDING               # stop_and_stand_v1 keeps balancing in HOLD_HOME
        self.sas.gyro_win = []

    def protective(self, obs):
        return self.sas.protective(obs)
