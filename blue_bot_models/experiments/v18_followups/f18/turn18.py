"""V18 follow-up 2 (SIMULATION ONLY): the end of the 90 deg turn, from T_signed checkpoint_2500k.

TurnFinish = V17 TurnEnv (same walking stack, same heading watchdog = deviation from the intended turn trajectory, simulation only) with:
  LOGS      signed heading error (+ = turned too far) at: brake onset (stop request), feet settled (both feet >= 0.25 BW for 0.1 s, >= 0.3 s
            after the brake: the simulator foot-load condition, logged only), 'standing' (v1 test), end of the hold.
  FINISH    'existing'  V17: brake as soon as the heading profile is complete and |error| <= 5 deg.
            'closed'    closed-loop heading correction before the brake: after the profile is complete the walker keeps steering toward the
                        final heading (its heading target = final heading) and the brake waits until |error - bias| <= tol_deg AND the IMU yaw
                        rate <= rate_dps (Pi IMU) for hold_s; bias = the expected signed rotation during the stop (DEV-measured); timeout =
                        V17's T_max, after which it brakes anyway.
  STOP      'turn'      V17: T_signed's own stop (v1 transition + its learned stand residual).
            'hybrid'    the improved stop: at the brake the actions come from S_hybrid_res checkpoint_3500k (its 152 inputs = the turn
                        policy's inputs without the 4 turn features), then the hybrid handoff (trigger dict as stop18) fades the learner
                        to k_post 0.15 -> the v1 stand controller.
            'turn_handoff' (ablation) T_signed keeps acting through the stop, with the same hybrid handoff.
SUCCESS (scored per direction): final heading within +-5 deg for the whole hold (V17 'heading_within_tol') AND the strict quiet hold
(V15 rules: sole slide <= 5 mm, 0.5 s torso speed <= 10 mm/s, IMU rate <= 0.10 rad/s, both feet loaded, no lift-off, drift, tilt) = V17's
strict_hold_success."""
import copy
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
N17 = PKG / 'experiments' / 'night_v17' / 'n17'
for p in (str(N17), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import common17 as C17  # noqa: E402
import eval17 as E17  # noqa: E402
import eval15 as E15  # noqa: E402
from env_s15 import I_GYRO, I_QD, N_ACT, smooth  # noqa: E402
from env_t17 import TurnEnv, wrap  # noqa: E402

RUN17 = PKG / 'experiments' / 'night_v17' / 'runs' / 'v17_20261205'
CFG17 = str(RUN17 / 'config_used.json')
T_ZIP = str(RUN17 / 'T_signed' / 'checkpoints' / 'checkpoint_2500k.zip')
S_ZIP = str(RUN17 / 'S_hybrid_res' / 'checkpoints' / 'checkpoint_3500k.zip')
TURN_FEATS = list(range(N_ACT + 5, N_ACT + 9))


class TurnFinish(TurnEnv):
    def __init__(self, cfg_d, fin, stop):
        self.fin, self.stopv = dict(fin), dict(stop)
        super().__init__(cfg_d, mode='learner')

    def reset(self, *a, **k):
        obs, info = super().reset(*a, **k)
        self.m18 = {'err_brake': None, 'err_feet': None, 'err_stand': None, 'err_end': None, 'feet_t_after_brake': None, 'handoff_after_brake': None,
                    'loads_at_handoff': None, 'brake_waited_s': None, 'brake_timeout': False}
        self._acc, self._qacc, self._fin_acc = 0.0, 0.0, 0.0
        self.lam, self._ho_t = 1.0, None
        self._done_t = None
        return obs, info

    def err_deg(self):
        tr = self.turn
        return (1.0 if tr['A'] >= 0 else -1.0) * math.degrees(wrap(float(self.env.yaw()) - tr['h_final']))

    # ------------------------------------------------------------------ closed-loop finish
    def _turn_step(self, action):
        F = self.fin
        if F['kind'] == 'existing':
            out = super()._turn_step(action)
        else:
            tr, e = self.turn, self.env
            s0 = self.t17['settle_deg']
            self.t17['settle_deg'] = 1e9                       # V17 latches when the profile is done; the closed-loop rule may undo it
            try:
                out = super()._turn_step(action)
            finally:
                self.t17['settle_deg'] = s0
            if self.req_t is not None and not out[2]:
                t = float(e.episode.t)
                if self._done_t is None:
                    self._done_t = t
                    self._h_start0 = tr['h_start']
                    self._ewin, self._rwin, self._int = [], [], 0.0
                # stride-averaged error (the yaw sways with every step) and mean IMU yaw rate over win_s (Pi IMU + heading)
                self._ewin.append(self.err_deg())
                self._rwin.append(math.degrees(float(np.asarray(self._raw, float)[I_GYRO][2])))
                n = max(1, int(round(F.get('win_s', 0.02) / e.dt)))
                self._ewin, self._rwin = self._ewin[-n:], self._rwin[-n:]
                err = float(np.mean(self._ewin))
                rate = abs(float(np.mean(self._rwin)))
                # PI outer loop on the walker's heading target (shifts the reference; clamped to +-clamp_deg, far inside the 20 deg watchdog)
                if F.get('kp', 0.0) or F.get('ki', 0.0):
                    self._int = float(np.clip(self._int + err * e.dt, -F['clamp_deg'] / max(F['ki'], 1e-9), F['clamp_deg'] / max(F['ki'], 1e-9))) if F.get('ki') else 0.0
                    off = float(np.clip(-(F.get('kp', 0.0) * err + F.get('ki', 0.0) * self._int), -F['clamp_deg'], F['clamp_deg']))
                    tr['h_start'] = self._h_start0 + tr['sgn'] * math.radians(off)
                    self.m18['corr_off_deg'] = off
                ok = len(self._ewin) >= n and abs(err - F['bias_deg']) <= F['tol_deg'] and rate <= F['rate_dps']
                self._fin_acc = self._fin_acc + e.dt if ok else 0.0
                timeout = (t - tr['t0']) >= tr['T_max'] - 1e-9
                if self._fin_acc >= F['hold_s'] - 1e-9 or timeout:
                    self.m18['brake_waited_s'] = t - self._done_t
                    self.m18['brake_timeout'] = bool(timeout and self._fin_acc < F['hold_s'] - 1e-9)
                else:                                           # undo the latch: keep walking toward the final heading
                    self.req_t = None
                    self.m15['req_t'] = None
                    self.m17['stop_req_t'] = None
                    self.m17['turn_s'] = None
                    obs = np.array(out[0], copy=True)
                    obs[N_ACT:N_ACT + 5] = self.features()       # the stop inputs were filled by the undone latch: zeros again
                    out = (obs,) + tuple(out[1:])
        if self.req_t is not None and self.m18['err_brake'] is None:
            self.m18['err_brake'] = self.err_deg()
        return out

    # ------------------------------------------------------------------ stop with optional hybrid handoff
    def _stop_step(self, action):
        e = self.env
        t = float(e.episode.t)
        ts = t - self.req_t
        loads = np.asarray(e.tracker.loads, float) / e.weight
        self._acc = self._acc + e.dt if min(loads) >= 0.25 else 0.0
        if self.m18['feet_t_after_brake'] is None and self._acc >= 0.1 - 1e-9 and ts >= 0.3 - 1e-9:
            self.m18['feet_t_after_brake'] = ts
            self.m18['err_feet'] = self.err_deg()
        S = self.stopv
        if S['kind'] in ('hybrid', 'turn_handoff'):
            T = S['trigger']
            if self._ho_t is None:
                fire = False
                if T['kind'] == 'load':
                    fire = self._acc >= 0.1 - 1e-9 and ts >= 0.3 - 1e-9
                elif T['kind'] == 'delay':
                    fire = ts >= T['delay_s'] - 1e-9
                elif T['kind'] == 'sensor':
                    raw = np.asarray(self._raw, float)
                    q = float(np.linalg.norm(raw[I_GYRO])) < T['gyro_th'] and float(np.abs(10.0 * raw[I_QD]).max()) < T['qd_th']
                    self._qacc = self._qacc + e.dt if q else 0.0
                    fire = ts >= T['min_after_req_s'] - 1e-9 and (self._qacc >= T['quiet_s'] - 1e-9 or ts >= T['t_max_s'] - 1e-9)
                if fire:
                    self._ho_t = t
                    self.m18['handoff_after_brake'] = ts
                    self.m18['loads_at_handoff'] = [float(loads[0]), float(loads[1])]
            if self._ho_t is not None:
                self.lam = 1.0 - (1.0 - S['k_post']) * smooth((t - self._ho_t) / S['handoff_s'])
            action = self.lam * np.asarray(action, np.float64)
        out = super()._stop_step(action)
        if self.standing and self.m18['err_stand'] is None:
            self.m18['err_stand'] = self.err_deg()
        if out[2] or out[3]:
            self.m18['err_end'] = self.err_deg()
        return out


_ENV, _POL = {}, {}


def _pol(z):
    if z not in _POL:
        from stable_baselines3 import PPO
        _POL[z] = PPO.load(z, device='cpu')
    return _POL[z]


def run(task):
    """task: turn_tasks()-style episode + 'fin', 'stop' (dicts). Returns the V17 row + 'm18' + the variant name."""
    import torch as th
    th.set_num_threads(1)
    import json
    key = json.dumps([task['fin'], task['stop']], sort_keys=True)
    if key not in _ENV:
        cfg = C17.load_config(CFG17)
        env = TurnFinish(C17.cfg_d_turn(cfg), task['fin'], task['stop'])
        C17.push_state(env)
        _ENV[key] = env
    env = _ENV[key]
    c15 = C17.cfg15()
    env.set_eval(task['placement'], c15['robot']['mass_kg'], 'pi', task['mu'], trace=False)
    env.set_cmd(0.025)
    env.set_push(None)
    env.set_turn(task['turn'])
    pt, ps = _pol(T_ZIP), _pol(S_ZIP)
    use_s = task['stop']['kind'] == 'hybrid'
    obs, _ = env.reset(seed=int(task['seed']))
    while True:
        if use_s and env.req_t is not None:
            a = ps.predict(np.delete(obs, TURN_FEATS)[None], deterministic=True)[0][0]
        else:
            a = pt.predict(obs[None], deterministic=True)[0][0]
        obs, _, term, trunc, info = env.step(a)
        if term or trunc:
            break
    v = info['v9']
    T = v.get('t17') or {}
    s = v.get('s15') or {}
    res = T.get('result') or {'success': False, 'checks': {}, 'strict_hold_success': False}
    H = s.get('hold') or {}
    ck = res.get('checks') or {}
    row = {k: task.get(k) for k in ('name', 'placement', 'seed', 'mu', 'grip', 'set')}
    row.update({'turn_spec': task['turn'], 'protective_stop': v.get('stop') or '', 'angle_deg': task['turn']['angle_deg'],
                'dir': 'left' if task['turn']['angle_deg'] > 0 else 'right',
                'v17_success': float(bool(res.get('success'))), 'strict_hold': float(bool(res.get('strict_hold_success'))),
                'heading_ok': float(bool(ck.get('heading_within_tol'))), 'checks': ck, 'strict_checks': res.get('strict_checks'),
                'swing_at_cmd': T.get('swing_at_cmd'), 'final_err_deg': T.get('final_err_deg'), 'turn_s': T.get('turn_s'), 'settle_s': T.get('settle_s'),
                'displacement_m': T.get('displacement_m'), 'stop_req_t': T.get('stop_req_t'), 'cmd_t': T.get('cmd_t'),
                'hold_slide_mm': 1000 * H['slide_m'] if 'slide_m' in H else None, 'hold_speed_mmps': 1000 * H['speed_avg_max'] if 'speed_avg_max' in H else None,
                'extra_steps': s.get('steps_after'), 'protective': float(bool(v.get('stop'))), 'm18': dict(env.m18)})
    # the follow-up score: heading within +-5 deg for the whole hold AND the strict quiet hold (strict_hold_success includes all V17 checks)
    row['success'] = float(row['strict_hold'] > 0 and row['heading_ok'] > 0)
    row['cmd_to_brake_s'] = (row['stop_req_t'] - row['cmd_t']) if row['stop_req_t'] is not None and row['cmd_t'] is not None else None
    return row


def tasks(variants, block_seed, n_seeds):
    cfg = copy.deepcopy(C17.load_config(CFG17))
    cfg['eval']['seeds']['B18'] = block_seed
    pol = {n: {'fin': v['fin'], 'stop': v['stop']} for n, v in variants.items()}
    return E17.turn_tasks(pol, cfg, 'B18', n_seeds, cfg_path=CFG17)
