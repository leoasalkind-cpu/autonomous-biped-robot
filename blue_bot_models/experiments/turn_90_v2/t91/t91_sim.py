"""turn_90_v2 controllers + traced episode runner (SIMULATION ONLY).

CONTROLLERS (Pi-portable NumPy; subclasses of the unchanged turn_90_v1 classes; every protective rule, guard and limit unchanged):
  pivot  'current'     = P90 step 0 exactly (turn_90_v1 TurnInPlace90, P90 settings, settle_hold_s 1.0)
         'long_settle' = the same, settle_hold_s raised (only that parameter)
         'pi_settle'   = the same + a settle rule that uses ONLY signals the Pi has (PiSettlePivot below). HOLD_HOME is declared when the
                         existing gyro / joint-speed test has held for settle_hold_s AND, over the last win_s: every joint's mean servo
                         position moved <= q_still_deg between the two halves of the window (positions, not the noisy differenced
                         speed), the gravity direction moved <= tilt_still_deg, (no load term: see p90_signals). settle_max_s (6 s) still ends the settle exactly as before.
  arc    'current'     = C90 step 0 exactly (turn_90_v1 ArcTurn90, C90 settings)
         rate-aware braking: brake_tau_s > 0 (predicted heading = sensed progress + rate x tau); rate_source 'heading' (the
                         controller's own difference of the fused IMU heading over rate_win_s, as in turn_90_v1) or 'gyro' (yaw rate =
                         mean over rate_win_s of gyro . up from the IMU gyro / gravity in the walker observation, the signal the Pi already reads).
PLANT: cmp_sim.TurnPlant unchanged. truth_heading=True (SIMULATION-ONLY diagnostic): the controller receives the TRUE yaw instead of
  the BNO055 model (imu=False: no scale error, drift or noise). Never a deployable setting.
TRACE: per tick, both what the Pi sees (sensed heading, gyro, gravity, servo positions, the controller's targets / state) and simulator
  truth (true yaw, foot loads, sole positions, slip, torso position, tilt).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t90_dispatch  # noqa: E402,F401
import t90_controllers as TC  # noqa: E402
import t90_settings as S90  # noqa: E402
from sas_controller import I_GRAV, I_GYRO, I_Q  # noqa: E402

VERSION = 'turn_90_v2'
PI_SETTLE_DEFAULTS = dict(win_s=0.5, q_still_deg=0.25, tilt_still_deg=0.25)
ARC91_DEFAULTS = dict(rate_source='heading')


def base_settings(branch):
    import copy
    return copy.deepcopy(S90.SETTINGS[branch]['controller'])


# ------------------------------------------------------------------------------------------------------------ pivot
_CLS = {}


def _pi_settle_cls():
    if 'pi' in _CLS:
        return _CLS['pi']
    base = TC._pivot90_cls()

    class PiSettlePivot(base):
        """P90 + a Pi-signal settle rule (only blocks the HOLD_HOME declaration; never adds motion)."""
        def __init__(self, params=None, sas_params=None, t90=None, turn_policy=None, walker=None, pi_settle=None):
            self.ps = {**PI_SETTLE_DEFAULTS, **(pi_settle or {})}
            self.ps_buf = []
            super().__init__(params, sas_params, t90, turn_policy, walker)

        def tick_prepare(self, obs, yaw, dt):
            T = self.turn
            if T is not None and T['sub'] == 'settle':
                o = np.asarray(obs, float)
                self.ps_buf.append((o[I_Q].copy(), o[I_GRAV].copy()))
                n = max(2, int(round(self.ps['win_s'] / dt)))
                del self.ps_buf[:-n]
                self._dt = dt
            else:
                self.ps_buf = []
            return super().tick_prepare(obs, yaw, dt)

        def pi_still(self):
            n = max(2, int(round(self.ps['win_s'] / getattr(self, '_dt', 0.02))))
            if len(self.ps_buf) < n:
                return False, {'why': 'window filling'}
            q = np.array([b[0] for b in self.ps_buf])
            g = np.array([b[1] for b in self.ps_buf])
            h = n // 2
            dq = float(np.degrees(np.abs(q[h:].mean(0) - q[:h].mean(0))).max())
            ga, gb = g[:h].mean(0), g[h:].mean(0)
            dg = math.degrees(math.acos(float(np.clip(ga @ gb / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-12), -1, 1))))
            ok = dq <= self.ps['q_still_deg'] and dg <= self.ps['tilt_still_deg']
            return ok, {'dq_deg': dq, 'dtilt_deg': dg}

        def _finish(self, timeout=False):
            T = self.turn
            if T is not None and T['sub'] == 'settle' and not timeout and T['t_sub'] < self.p['settle_max_s']:
                ok, why = self.pi_still()
                if not ok:
                    T['pi_wait_ticks'] = T.get('pi_wait_ticks', 0) + 1
                    return                                   # keep settling (stand controller balancing); re-tested next tick
                self.events.append({'t': round(self.t, 4), 'kind': 'pi_settle_ok', 'command_id': T['id'], **why,
                                    'waited_ticks': T.get('pi_wait_ticks', 0)})
            return super()._finish(timeout)

    _CLS['pi'] = PiSettlePivot
    return PiSettlePivot


# ------------------------------------------------------------------------------------------------------------ arc
def _arc91_cls():
    if 'arc' in _CLS:
        return _CLS['arc']

    class ArcTurn91(TC.ArcTurn90):
        def __init__(self, radius_m, params=None, sas_params=None, t90=None, turn_policy=None, walker=None, t91=None):
            self.p91 = {**ARC91_DEFAULTS, **(t91 or {})}
            self._obs_now = None
            super().__init__(radius_m, params, sas_params, t90, turn_policy=turn_policy, walker=walker)

        def tick_prepare(self, obs, yaw, dt):
            self._obs_now = np.asarray(obs, float)
            return super().tick_prepare(obs, yaw, dt)

        def _brake_check(self, T, yaw, dt):
            if self.p91['rate_source'] == 'heading':
                return super()._brake_check(T, yaw, dt)
            P9 = self.p9                                       # gyro-rate variant: same rule, the rate from gyro . up
            y0 = T['yaw0'] if T['yaw0'] is not None else float(yaw)
            prog = float(yaw) - y0
            sign = 1.0 if T['target'] >= 0 else -1.0
            o = self._obs_now
            up = -o[I_GRAV] / max(np.linalg.norm(o[I_GRAV]), 1e-9)
            gh = T.setdefault('gyro_hist', [])
            gh.append(float(o[I_GYRO] @ up))
            n = max(1, int(round(P9['rate_win_s'] / dt)))
            del gh[:-n]
            rate = sign * float(np.mean(gh)) if len(gh) >= n else 0.0          # mean over one gait cycle, like the heading rate
            pred = sign * prog + max(0.0, rate) * P9['brake_tau_s']
            if pred >= abs(T['target']) - math.radians(P9['brake_margin_deg']) and self.sas.est >= P9['min_frac'] * T['d_cmd']:
                T['brake_by'] = 'heading'
                self.sas._begin_stop('goal')
                self.events.append({'t': round(self.t, 4), 'kind': 'brake_on_heading', 'command_id': T['id'],
                                    'pred_deg': math.degrees(pred), 'progress_deg': math.degrees(sign * prog), 'odo_m': self.sas.est,
                                    'rate_dps': math.degrees(rate)})

    _CLS['arc'] = ArcTurn91
    return ArcTurn91


def build(spec, walker=None, hook=None):
    """spec: {'kind', 'policy' (npz), 'settings' ({'arc','sas','pivot','t90'}), 'pi_settle' (pivot, optional), 't91' (arc, optional),
    'radius'}"""
    s = spec['settings']
    if spec['kind'] == 'pivot':
        import tip_policy as TP
        tp = hook if hook is not None else (TP.load_turn_policy(spec['policy']) if spec.get('policy') else None)
        if spec.get('pi_settle') is not None:
            return _pi_settle_cls()(s.get('pivot'), s.get('sas'), s.get('t90'), tp, walker, pi_settle=spec['pi_settle'])
        return TC.make_pivot90(s.get('pivot'), s.get('sas'), s.get('t90'), turn_policy=tp, walker=walker)
    import arc_policy as AP
    tp = hook if hook is not None else (AP.load_arc_policy(spec['policy']) if spec.get('policy') else None)
    return _arc91_cls()(spec['radius'], s.get('arc'), s.get('sas'), s.get('t90'), turn_policy=tp, walker=walker, t91=spec.get('t91'))


# ------------------------------------------------------------------------------------------------------------ traced runner
def run_traced(spec, cell, seed, angle_deg, post_hold_s=C.HOLD_S, truth_heading=False):
    """cmp_scenarios.run_episode UNCHANGED (official scoring) with a plant that records Pi signals + simulator truth every tick."""
    import cmp_scenarios as SC
    import cmp_sim as CS
    C.assert_not_final(seed)
    rows, box = [], {}
    base = CS.TurnPlant

    class P(base):
        def __init__(self, cell, seed):
            super().__init__(cell, seed, imu=not truth_heading)
            self._yaw_last = None
            S0 = self.sim_state()
            box['ref'] = (S0['pitch'], S0['roll'])
            box['home'] = np.asarray(self.env.home_joint, float).copy()

        def yaw(self):
            v = super().yaw()
            self._yaw_last = v
            return v

        def step(self, out):
            r = super().step(out)
            S = self.sim_state()
            ctl = box.get('ctl')
            T = getattr(ctl, 'turn', None)
            o = np.asarray(self.obs if hasattr(self, 'obs') else np.zeros(97), float)
            rows.append({'t': float(self.env.episode.t), 'status': ctl.status(), 'sub': (T or {}).get('sub', '') if T else '',
                         'sas_mode': ctl.sas.mode, 'yaw_true': float(self.yaw_true), 'yaw_sensed': self._yaw_last,
                         'gyro': o[I_GYRO].copy(), 'grav': o[I_GRAV].copy(), 'q': o[I_Q].copy(),
                         'target': np.asarray(self.env.episode.target, float).copy(),
                         'track_err': np.asarray(self.env.episode.target, float) - (o[I_Q] + box['home']),
                         'feet': S['feet_xy'].copy(), 'xy': S['xy'].copy(), 'load_l': S['load_l'], 'load_r': S['load_r'],
                         'loaded_thr': S['loaded_thr'], 'slip_m': S['slip_m'].copy(), 'pitch': S['pitch'], 'roll': S['roll'],
                         'new_step': bool(S['new_step']), 'slip_speed': np.asarray(self.env.tracker.slip_speed, float).copy(),
                         'body_w': float(np.linalg.norm(self.env.data.qvel[3:6])), 'done': bool(self.done)})
            return r

    def mk(cand, walker=None):
        c = build(spec, walker)
        box['ctl'] = c
        return c
    old_p, old_m = CS.TurnPlant, SC.make_controller
    CS.TurnPlant, SC.make_controller = P, mk
    try:
        cand = {'name': spec.get('name', 'x'), 'kind': spec['kind'], 'radius': spec.get('radius'), 'policy': spec.get('policy'),
                't90': spec['settings']}
        row = SC.run_episode(dict(cand=cand, cell=cell, seed=seed, angle_deg=angle_deg, post_hold_s=post_hold_s,
                                  sweep=abs(angle_deg) == 90.0))
    finally:
        CS.TurnPlant, SC.make_controller = old_p, old_m
    row.pop('trace', None)
    row['outcome'], row['hold_failed'] = C.outcome(row)
    row['controller'] = VERSION
    row['truth_heading'] = bool(truth_heading)
    row['tilt_ref'] = box.get('ref')
    return row, rows


def spec_for(branch, variant=None, truth=False):
    """named variants (variant: dict of overrides)."""
    import copy
    pol = str(C.STEP0[branch]) + '.actor.npz'
    s = base_settings(branch)
    v = copy.deepcopy(variant or {})
    if branch == 'P90':
        if 'settle_hold_s' in v:
            s['pivot'] = {**s['pivot'], 'settle_hold_s': v['settle_hold_s']}
        return {'name': v.get('name', 'P90'), 'kind': 'pivot', 'policy': pol, 'settings': s, 'pi_settle': v.get('pi_settle')}
    for k in ('brake_tau_s', 'brake_margin_deg', 'rate_win_s', 'steer_over_deg'):
        if k in v:
            s['t90'] = {**s['t90'], k: v[k]}
    return {'name': v.get('name', 'C90'), 'kind': 'arc', 'policy': pol, 'settings': s, 'radius': S90.SETTINGS['C90']['radius_m'],
            't91': {'rate_source': v.get('rate_source', 'heading')}}


def run_plain(spec, cell, seed, angle_deg, post_hold_s=C.HOLD_S, truth_heading=False):
    """cmp_scenarios.run_episode with the turn_90_v2 controller, no trace (gates / selection / confirmation)."""
    import cmp_scenarios as SC
    import cmp_sim as CS
    C.assert_not_final(seed)
    base = CS.TurnPlant

    class P(base):
        def __init__(self, cell, seed):
            super().__init__(cell, seed, imu=not truth_heading)
    old_p, old_m = CS.TurnPlant, SC.make_controller
    CS.TurnPlant, SC.make_controller = P, (lambda cand, walker=None: build(spec, walker))
    try:
        cand = {'name': spec.get('name', 'x'), 'kind': spec['kind'], 'radius': spec.get('radius'), 'policy': spec.get('policy'),
                't90': spec['settings']}
        row = SC.run_episode(dict(cand=cand, cell=cell, seed=seed, angle_deg=angle_deg, post_hold_s=post_hold_s,
                                  sweep=abs(angle_deg) == 90.0))
    finally:
        CS.TurnPlant, SC.make_controller = old_p, old_m
    row.pop('trace', None)
    row.pop('events', None)
    row['outcome'], row['hold_failed'] = C.outcome(row)
    row['controller'] = VERSION
    return row
