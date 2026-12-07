"""Turn_Left(90) / Turn_Right(90) with the V18 'K3' finish for the Pi launcher. NumPy only. Port of night_v17/n17/env_t17.TurnEnv +
v18_followups/f18/turn18.TurnFinish (fin 'closed' with PI, stop 'hybrid' with the fixed 0.8 s delay), tick for tick.

Bundle type 'v17_turn' (controller.json): frozen V05-A base + V06-A2 startup (as every walker) and TWO residuals:
  residual_actor.npz       T_signed checkpoint_2500k, 125 inputs = walker 116 + 5 stop inputs (zero until the brake) + 4 turn inputs
                           [turn active, A / 90 deg, sin(yaw - final heading), profile progress]
  stop_residual_actor.npz  S_hybrid_res checkpoint_3500k, 121 inputs = walker 116 + 5 stop inputs (from the brake on)
Sequence (t = walking time; yaw = the launcher's IMU yaw, + = left / CCW):
  COMMAND  latched in the observation of the first tick with t >= turn_at: h_cmd = yaw, h_final = h_cmd + A (A = +-90 deg),
           T = |delta| / turn_rate, T_max = |delta| / min_rate + extra_s.
  TURN     the heading TARGET (the walker's heading-error input AND the floor heading watchdog's reference) follows a minimum-jerk
           profile from the start target to h_final over T, never more than lead_deg ahead of the measured progress, never backwards.
           The walker keeps its 0.025 m/s command (an arc). The T_signed residual acts.
  FINISH   after the profile: the walker keeps steering to h_final; a PI loop shifts the target by <= clamp_deg; the brake waits until
           the 0.5 s mean heading error is within tol_deg and the 0.5 s mean IMU yaw rate <= rate_dps for hold_s (or T_max).
  STOP     exactly bluebot_deploy/stop.StopWalkController (brake, reference fade, cross-fade to the v1 stand controller, 0.8 s delay
           handoff of the learner to k_post) with the S_hybrid_res residual; the heading target stays at the final heading.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .composite import N_BASE, _Mlp, window
from .stop import I_GYRO, N_FEAT, STOP_KEYS, StopWalkController

N_TURN = 4
N_TURN_RES = N_BASE + 10 + N_FEAT + N_TURN          # 125
N_STOP_RES = N_BASE + 10 + N_FEAT                   # 121
MAX_ANGLE_DEG = 90.0
TURN_KEYS = ('turn_rate_dps', 'lead_deg', 'min_rate_dps', 'extra_s')
FIN_KEYS = ('win_s', 'tol_deg', 'rate_dps', 'bias_deg', 'hold_s', 'kp', 'ki', 'clamp_deg')


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def minjerk(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def profile_frac(prof, x, angle_deg=90.0):
    """fraction of the turn planned at normalised time x. prof None / {'kind': 'minjerk'}: minimum jerk (every v17 bundle, unchanged).
    {'kind': 'late', 'T1', 'T2', 'slow_deg'}: (A - slow_deg) in T1 (ease-in, end slope matched), then the last slow_deg over T2 decelerating
    to 0 (turn_90_v4 common4.profile_g, the V19 'LATE' slow-finish profile)."""
    if not prof or prof.get('kind', 'minjerk') == 'minjerk':
        return minjerk(x)
    x = min(max(x, 0.0), 1.0)
    T1, T2, sd = float(prof['T1']), float(prof['T2']), float(prof['slow_deg'])
    A = abs(angle_deg)
    a1 = A - sd
    t = x * (T1 + T2)
    s1 = (2.0 * sd / T2) * T1 / a1
    if t <= T1:
        u = t / T1
        return a1 * ((s1 - 2.0) * u ** 3 + (3.0 - s1) * u ** 2) / A
    u = (t - T1) / T2
    return (a1 + sd * (1.0 - (1.0 - u) ** 2)) / A


def is_turn_bundle(folder):
    p = Path(folder) / 'controller.json'
    return p.exists() and json.loads(p.read_text()).get('type') == 'v17_turn'


class TurnComposite:
    """mode 'turn' (walk + turn, T_signed residual) or 'stop' (S_hybrid_res residual); feats / turn_feats / lam set by the controller."""
    needs_time = True

    def __init__(self, folder):
        f = Path(folder)
        self.spec = json.loads((f / 'controller.json').read_text())
        if self.spec.get('type') != 'v17_turn':
            raise ValueError(f'{f}: not a v17_turn bundle')
        for blk, keys in (('stop', STOP_KEYS), ('turn', TURN_KEYS), ('finish', FIN_KEYS)):
            miss = [k for k in keys if k not in self.spec.get(blk, {})]
            if miss:
                raise ValueError(f'{f}: controller.json {blk} block lacks {miss}')
        z = np.load(f / 'base_norm.npz')
        self.mean, self.var = z['mean'][:N_BASE], z['var'][:N_BASE]
        self.clip, self.eps = float(z['clip_obs']), float(z['epsilon'])
        self.base, self.su = _Mlp(f / 'base_actor.npz'), _Mlp(f / 'startup_actor.npz')
        self.res_turn, self.res_stop = _Mlp(f / 'residual_actor.npz'), _Mlp(f / 'stop_residual_actor.npz')
        if self.res_turn.W[0].shape[1] != N_TURN_RES or self.res_stop.W[0].shape[1] != N_STOP_RES:
            raise ValueError(f'{f}: residual inputs {self.res_turn.W[0].shape[1]} / {self.res_stop.W[0].shape[1]}, expected 125 / 121')
        self.ks, self.k8 = float(self.spec['k_startup']), float(self.spec['k8'])
        self.full, self.end = self.spec.get('window_s', [1.5, 2.5])
        self.obs_dim = N_BASE
        self.mode, self.feats, self.turn_feats, self.lam = 'turn', np.zeros(N_FEAT), np.zeros(N_TURN), 1.0
        self.last = {}
        h = hashlib.sha256()
        for name in ('controller.json', 'base_norm.npz', 'base_actor.npz', 'startup_actor.npz', 'residual_actor.npz', 'stop_residual_actor.npz'):
            h.update(hashlib.sha256((f / name).read_bytes()).digest())
        self.bundle_sha256 = h.hexdigest()

    def __call__(self, obs, t):
        obs = np.asarray(obs, float)
        if obs.shape != (N_BASE,):
            raise ValueError(f'observation has shape {obs.shape}, expected ({N_BASE},)')
        bn = np.clip((obs - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a_b = np.clip(self.base(bn), -1, 1)
        w = window(t, self.full, self.end)
        x0 = np.concatenate([bn, [w, min(t, self.end) / self.end], a_b])
        d = np.clip(self.su(x0), -1, 1) if w > 0 else np.zeros(8)
        if self.mode == 'stop' and self.spec.get('turn_stop_policy', 'stop') != 'turn':
            e = np.clip(self.res_stop(np.concatenate([x0, self.feats])), -1, 1)
        else:
            e = np.clip(self.res_turn(np.concatenate([x0, self.feats, self.turn_feats])), -1, 1)
        el = np.clip(self.lam * e, -1, 1)
        raw = a_b + self.ks * w * d + self.k8 * el
        a = np.clip(raw, -1, 1)
        self.last = {'t': t, 'w': w, 'a_base': a_b, 'd_s': d, 'e': e, 'e_l': el, 'a': a, 'feats': self.feats.copy(),
                     'turn_feats': self.turn_feats.copy(), 'lam': self.lam, 'mode': self.mode}
        return a, raw


class TurnWalkController(StopWalkController):
    """WalkController + Turn(A) at turn_at s + the K3 finish + the hybrid Stop_and_Stand()."""

    def __init__(self, cfg, actor, turn_deg, turn_at_s):
        if not (hasattr(actor, 'turn_feats') and 'turn' in getattr(actor, 'spec', {})):
            raise TypeError('TurnWalkController needs a turn-capable actor (TurnComposite / SessionComposite)')
        self.PROF = actor.spec['turn'].get('profile')
        if abs(float(turn_deg)) > MAX_ANGLE_DEG + 1e-9 or float(turn_deg) == 0.0:
            raise ValueError(f'turn {turn_deg:g} deg refused: |angle| must be in (0, {MAX_ANGLE_DEG:g}] deg')
        self.turn_deg = float(turn_deg)
        self.T17, self.FIN = dict(actor.spec['turn']), dict(actor.spec['finish'])
        super().__init__(cfg, actor, stop_at_s=float(turn_at_s))      # stop_at doubles as the >= 3 s check; never used as a stop time
        self.turn_at = float(turn_at_s)
        self.stop_at = float('inf')

    def _g(self, x):
        return profile_frac(getattr(self, 'PROF', None), x, math.degrees(abs(self.plan['delta'] if self.plan else self.tr['delta'])))

    def _reset_stop(self):
        super()._reset_stop()
        self.tr = None
        self.plan = None                                             # watchdog reference: anchored once at the command, never corrected
        self._done_t, self._ewin, self._rwin, self._int, self._fin_acc = None, [], [], 0.0, 0.0
        self.turn_log = {'turn_deg': getattr(self, 'turn_deg', None), 'turn_at_s': getattr(self, 'turn_at', None), 'command_t': None,
                         'h_cmd_deg': None, 'h_final_deg': None, 'profile_T_s': None, 'T_max_s': None, 'profile_done_t': None,
                         'brake_t': None, 'brake_timeout': False, 'err_at_brake_deg': None, 'pi_offset_deg': 0.0}

    # ------------------------------------------------------------------ helpers
    def err_deg(self):
        """signed heading error to the final heading (+ = turned too far), IMU yaw"""
        tr = self.tr
        return (1.0 if tr['A'] >= 0 else -1.0) * math.degrees(wrap(self.yaw - tr['h_final']))

    def turn_features(self):
        tr = self.tr
        if tr is None:
            return np.zeros(N_TURN)
        return np.array([1.0, tr['A'] / (math.pi / 2), math.sin(wrap(self.yaw - tr['h_final'])), tr['s']])

    def watchdog_heading(self):
        """The floor heading watchdog's reference at the current (observation) time - INDEPENDENT of measured yaw:
        before the command the starting yaw; from the command a minimum-jerk plan from the start heading to command-yaw + A advanced by
        the command clock only (no lead limit, no PI correction); after the plan's duration the commanded final heading (also while
        braking and standing)."""
        P = self.plan
        if P is None:
            return float(self.heading_target)                        # = the starting yaw (never moved before the command)
        return P['h0'] + P['sgn'] * abs(P['delta']) * self._g((self.t - P['t0']) / P['T'])

    def heading_reference(self):
        P = self.plan
        if P is None:
            kind = 'starting yaw'
        elif self.t - P['t0'] < P['T']:
            kind = 'planned turn trajectory'
        else:
            kind = 'commanded final heading'
        return {'kind': kind, 'target_rad': self.watchdog_heading()}

    def tracking_error_deg(self):
        """signed shortest angular difference measured IMU yaw - watchdog reference (deg, + = left of the reference)"""
        return math.degrees(wrap(self.yaw - self.watchdog_heading()))

    @property
    def phase_name(self):
        if self.req_t is not None:
            return 'standing' if self.standing else 'stopping'
        if self.tr is None:
            return 'walk'
        return 'finish' if self._done_t is not None else 'turn'

    # ------------------------------------------------------------------ one tick
    def act(self):
        if self.req_t is not None:                                  # brake / stand: the verified stop pipeline (S_hybrid_res residual, or the
            self.actor.mode = 'stop'                                # turn residual itself for turn_stop_policy 'turn' = V19 K1)
            self.actor.turn_feats = self.turn_features()
            return super().act()
        self.actor.mode, self.actor.turn_feats = 'turn', self.turn_features()
        target, info = super().act()                                # walking pipeline (feats 0, lambda 1), T_signed residual
        tr = self.tr
        if tr is not None:                                          # the heading target for the NEXT observation (sim: _turn_step)
            tau = self.t - tr['t0']
            D = abs(tr['delta'])
            p_yaw = tr['sgn'] * wrap(self.yaw - tr['h_start'])
            cand = min(D * self._g(tau / tr['T']), p_yaw + math.radians(self.T17['lead_deg']))
            tr['p_ref'] = min(D, max(tr['p_ref'], cand))
            tr['s'] = tr['p_ref'] / max(D, 1e-9)
            self.heading_target = tr['h_start'] + tr['sgn'] * tr['p_ref']
        info['stop'] = self.tick_info()
        return target, info

    def advance(self, grav, gyro, q, qd, yaw):
        obs = super().advance(grav, gyro, q, qd, yaw)              # stop branch: standing test; stop_at = inf -> never latches here
        if self.req_t is not None:
            return obs
        if self.tr is None:
            if self.t >= self.turn_at - 1e-9:                       # COMMAND: visible in this observation
                A = math.radians(self.turn_deg)
                h0 = float(self.heading_target)
                h_final = self.yaw + A
                delta = wrap(h_final - h0)
                rate, wmin = math.radians(self.T17['turn_rate_dps']), math.radians(self.T17['min_rate_dps'])
                self.tr = {'t0': self.t, 'A': A, 'h_cmd': self.yaw, 'h_start': h0, 'delta': delta, 'sgn': 1.0 if delta >= 0 else -1.0,
                           'p_ref': 0.0, 'h_final': h_final, 'T': max(abs(delta) / rate, 0.5), 'T_max': abs(delta) / wmin + self.T17['extra_s'],
                           's': 0.0}
                self.plan = {'t0': self.t, 'h0': h0, 'delta': delta, 'sgn': self.tr['sgn'], 'T': self.tr['T']}
                self.turn_log.update(command_t=round(self.t, 4), h_cmd_deg=round(math.degrees(self.yaw), 3),
                                     h_final_deg=round(math.degrees(h_final), 3), profile_T_s=round(self.tr['T'], 3), T_max_s=round(self.tr['T_max'], 3))
            return obs
        tr, F = self.tr, self.FIN
        done = tr['p_ref'] >= abs(tr['delta']) - 1e-6
        timeout = self.t - tr['t0'] >= tr['T_max'] - 1e-9            # sim: tau + dt >= T_max with tau = the pre-step time
        if not (done or timeout):
            return obs
        if self._done_t is None:                                      # K3 closed-loop finish starts
            self._done_t = self.t
            self._h_start0 = tr['h_start']
            self.turn_log['profile_done_t'] = round(self.t, 4)
        self._ewin.append(self.err_deg())
        self._rwin.append(math.degrees(float(obs[I_GYRO][2])))
        n = max(1, int(round(F['win_s'] / self.dt)))
        self._ewin, self._rwin = self._ewin[-n:], self._rwin[-n:]
        err = float(np.mean(self._ewin))
        rate = abs(float(np.mean(self._rwin)))
        if F['kp'] or F['ki']:
            if F['ki']:
                lim = F['clamp_deg'] / max(F['ki'], 1e-9)
                self._int = float(np.clip(self._int + err * self.dt, -lim, lim))
            off = float(np.clip(-(F['kp'] * err + F['ki'] * self._int), -F['clamp_deg'], F['clamp_deg']))
            tr['h_start'] = self._h_start0 + tr['sgn'] * math.radians(off)
            self.turn_log['pi_offset_deg'] = round(off, 3)
        ok = len(self._ewin) >= n and abs(err - F['bias_deg']) <= F['tol_deg'] and rate <= F['rate_dps']
        self._fin_acc = self._fin_acc + self.dt if ok else 0.0
        if self._fin_acc >= F['hold_s'] - 1e-9 or timeout:            # BRAKE: Stop_and_Stand() visible in this observation
            self.req_t = self.t
            self.brake_v = self.cmd
            self.stop_log.update(request_t=round(self.t, 4), request_cmd_mps=round(self.cmd, 5), request_phase=round(self.phase % 1.0, 4))
            self.turn_log.update(brake_t=round(self.t, 4), brake_timeout=bool(timeout and self._fin_acc < F['hold_s'] - 1e-9),
                                 err_at_brake_deg=round(self.err_deg(), 3))
        return obs

    def tick_info(self):
        d = super().tick_info()
        d.update({'turn_phase': self.phase_name, 'watchdog_ref': self.heading_reference()['kind'],
                  'planned_deg': round(math.degrees(wrap(self.watchdog_heading())), 3), 'measured_deg': round(math.degrees(wrap(self.yaw)), 3),
                  'track_err_deg': round(self.tracking_error_deg(), 3),
                  'heading_ref_deg': round(math.degrees(self.heading_target), 3), 'turn_feats_in': np.round(self.actor.turn_feats, 5).tolist(),
                  'p_ref_deg': round(math.degrees(self.tr['p_ref']), 3) if self.tr else None,
                  'err_final_deg': round(self.err_deg(), 3) if self.tr else None})
        return d


def load_turn_actor(folder):
    return TurnComposite(folder)
