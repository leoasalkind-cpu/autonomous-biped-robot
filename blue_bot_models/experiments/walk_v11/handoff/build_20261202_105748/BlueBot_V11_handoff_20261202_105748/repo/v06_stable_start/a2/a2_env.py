"""V06-A2 startup controller: training environment (SIMULATION ONLY; nothing existing is edited).

Same structure as V06-A (v06_env.V06StartupEnv): frozen V05-A 450K inside the env, a learned correction during 0-2.5 s
(w = 1 to 1.5 s, cosine fade to 0 at 2.5 s), V05-A alone afterwards (3.5 s continuation paid into the last step), the
same start states (robot 0.8: settled, unstandable resampled, phase 0 p 0.5, torso kicks; legacy 0.2) and every V05Env
randomization / stop. What changes is the OBJECTIVE and the gain (results/diag_a2.md):

  diagnosis                                                    A2 change
  V06-A's surge term (CoM 10..30 mm ahead of the commanded     EARLY-MOTION terms on 0-1.0 s only, unsaturated over the
  distance, cap at 30 mm) was saturated 64-67 % of the window   observed range: CoM forward VELOCITY above the command
  and 41 of its 46 cost units came AFTER 0.6 s, from normal     (+0.02 m/s free, scale 0.03, cap 9) and CoM DISPLACEMENT
  walking outrunning the slow command ramp -> ~no gradient      ahead of the commanded distance (5 mm free, scale 20 mm,
  for the lunge itself (peak acceleration 0.20 s, velocity      cap 9). Saturation on V05-A's traces: 10 % / 0 % of ticks.
  0.26 s).                                                     No position cost after 1.0 s.
  attitude cost was 4x the surge cost in 0-0.6 s, reducible    weights calibrated on V05-A's recorded startups so the
  through the hips alone (hip-only correction: -0.6 deg        early-motion terms carry ~4x the attitude term: velocity
  pitch, +0.5 mm surge) -> the correction learned hips.         ~40, displacement ~20, attitude ~15 cost units / startup.
  V05-A lifts its first foot at 0.22 s while the CoM moves     WEIGHT TRANSFER at the first lift-off (once): cost on CoM
  forward at 0.10 m/s (it falls into the first step); the      forward speed above 0.03 m/s and on the CoM being ahead of
  reference lifts with the CoM still (0.00 m/s).               the stance foot; flight (both feet unloaded) costs.
  cancelling V05-A's sagittal residual removes the surge       stall guards kept: first lift by 1.0 s (V05-A 0.22 s,
  but delays the lift and adds roll -> the first step has      reference 1.68 s), >= 2 alternating steps by 2.5 s; backward
  to be initiated differently, not just suppressed.            drift and attitude costs over the whole window.
  the correction used 5-10 % of its authority (0.02-0.06 of    gain K 0.6 -> 1.0 (applied std unchanged 0.09): the same
  0.6 units) after 500k steps at approx-KL 0.002 << 0.01.       PPO step moves the applied correction 1.67x further.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
from v06_env import V06StartupEnv, _b  # noqa: E402

A2 = dict(K=1.0, early_s=1.0,
          w_vel=0.38, vel_free=0.02, vel_scale=0.03, vel_cap=9.0,
          w_disp=0.26, disp_free=0.005, disp_scale=0.020, disp_cap=9.0,
          w_back=0.3, back_free=0.015, back_scale=0.020,
          w_att=0.33,
          w_lift=4.0, lift_vel_free=0.03, lift_vel_scale=0.03, lift_ahead_free=0.0, lift_ahead_scale=0.010, lift_cap=9.0, lift_min_t=0.06,
          w_flight=0.5, w_stall=0.5, lift_deadline_s=1.0, lift_bw=0.05, w_stall_end=5.0, min_alt_steps=2,
          w_effort=0.05, w_smooth=0.05)


class V06A2Env(V06StartupEnv):
    def __init__(self, cfg_d, base_zip=None, base_pkl=None, overrides=None):
        super().__init__(cfg_d, base_zip, base_pkl)
        self.a2 = {**A2, **(cfg_d.get('robust', {}).get('v06a2', {}) or {}), **(overrides or {})}
        self.k = float(self.a2['K'])
        m = self.env.model
        self._soles = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in self.env.foot_geoms]

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        ep = self._ep
        ep.update({'x_prev': 0.0, 'vx': 0.0, 'lifted': False, 'lift': {}, 'done_window': False,
                   'c': {'vel': 0.0, 'disp': 0.0, 'back': 0.0, 'att': 0.0, 'lift': 0.0, 'flight': 0.0, 'stall': 0.0, 'effort': 0.0},
                   'vx_peak': 0.0, 'surge06_mm': 0.0})
        return obs, info

    def _costs(self, delta, w):
        e, a, ep = self.env, self.a2, self._ep
        t = e.episode.t
        x = self._x_com()
        xc = float(getattr(e.ctrl, 'est', 0.0))
        vc = float(getattr(e.ctrl, 'v', 0.0))
        vx_raw = (x - ep['x_prev']) / e.dt
        ep['x_prev'] = x
        ep['vx'] = 0.5 * ep['vx'] + 0.5 * vx_raw
        vx = ep['vx']
        c = {k: 0.0 for k in ep['c']}
        if t <= a['early_s'] + 1e-9:
            c['vel'] = a['w_vel'] * min(a['vel_cap'], (max(0.0, vx - vc - a['vel_free']) / a['vel_scale']) ** 2)
            c['disp'] = a['w_disp'] * min(a['disp_cap'], (max(0.0, x - xc - a['disp_free']) / a['disp_scale']) ** 2)
        c['back'] = a['w_back'] * _b((max(0.0, xc - x - a['back_free']) / a['back_scale']) ** 2)
        p, r = C.pitch_roll(e)
        dp, dr = p - ep['p0'], r - ep['r0']
        gy = np.degrees(e.gyro_robot())
        v = self.v
        c['att'] = a['w_att'] * _b((max(0.0, abs(dp) - v['pitch_free']) / v['pitch_scale']) ** 2
                                   + (max(0.0, abs(gy[1]) - v['rate_free']) / v['rate_scale']) ** 2
                                   + 0.5 * ((max(0.0, abs(dr) - v['roll_free']) / v['roll_scale']) ** 2
                                            + (max(0.0, abs(gy[0]) - v['rrate_free']) / v['rrate_scale']) ** 2))
        loads = np.asarray(e.tracker.loads, float) / e.weight
        if max(loads) < a['lift_bw']:
            c['flight'] = a['w_flight']
        if not ep['lifted'] and t > a['lift_min_t'] and min(loads) < a['lift_bw']:
            ep['lifted'] = True
            st = int(np.argmax(loads))
            d = e.data
            ahead = float((d.subtree_com[e.root][:2] - d.geom_xpos[self._soles[st]][:2]) @ ep['fwd0'])
            c['lift'] = a['w_lift'] * min(a['lift_cap'], (max(0.0, vx - a['lift_vel_free']) / a['lift_vel_scale']) ** 2
                                          + (max(0.0, ahead - a['lift_ahead_free']) / a['lift_ahead_scale']) ** 2)
            ep['lift'] = {'t': t, 'vx': vx, 'ahead_mm': 1000 * ahead}
        if t > a['lift_deadline_s'] and not ep['lifted']:
            c['stall'] = a['w_stall']
        c['effort'] = a['w_effort'] * w * float(np.mean(delta ** 2)) + a['w_smooth'] * float(np.mean((delta - ep['d_prev']) ** 2))
        ep['vx_peak'] = max(ep['vx_peak'], vx) if t <= 0.6 + 1e-9 else ep['vx_peak']
        if t <= 0.6 + 1e-9:
            ep['surge06_mm'] = max(ep['surge06_mm'], 1000 * x)
        ep['surge_max_mm'] = max(ep['surge_max_mm'], 1000 * (x - xc))
        ep['pitch_max'], ep['pitch_min'] = max(ep['pitch_max'], dp), min(ep['pitch_min'], dp)
        for k_, val in c.items():
            ep['c'][k_] += val
        return sum(c.values())

    def step(self, action):
        e, v, ep = self.env, self.v, self._ep
        t0 = e.episode.t
        w = S.window(t0)
        delta = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        a = S.compose(self._a_base, delta, t0, self.k)
        raw, r, term, trunc, info = e.step(a)
        cost = self._costs(delta, w)
        ep['d_prev'] = delta
        t = e.episode.t
        end_window = (not (term or trunc)) and t >= S.W_END_S - 1e-9
        if end_window and int(e.tracker.alt_steps) - ep['alt0'] < self.a2['min_alt_steps']:
            cost += self.a2['w_stall_end']
            ep['c']['stall'] += self.a2['w_stall_end']
        r = float(r) - self.lam * cost
        cont = {'cont_fell': 0.0, 'cont_reward': 0.0}
        if end_window:
            g, total = v['gamma'], 0.0
            for k in range(self.n_cont):
                bn = self.base.norm(raw)
                raw, rk, tk, trk, info = e.step(self.base.act(bn)[0])
                total += (g ** (k + 1)) * float(rk)
                if tk or trk:
                    cont['cont_fell'] = float(bool(tk))
                    break
            r += total
            cont['cont_reward'] = total
            term = True
        obs = self._learner_obs(raw)
        if term or trunc:
            info = dict(info)
            lf = ep['lift']
            info['v06'] = {'kind': ep['kind'], 'fell_window': float(bool(term) and not end_window), **cont,
                           'surge_max_mm': ep['surge_max_mm'], 'surge06_mm': ep['surge06_mm'], 'vx_peak06': ep['vx_peak'],
                           'pitch_max': ep['pitch_max'], 'pitch_min': ep['pitch_min'], 'alt_steps': int(e.tracker.alt_steps) - ep['alt0'],
                           'lift': float(ep['lifted']), 'lift_t': lf.get('t', float('nan')), 'lift_vx': lf.get('vx', float('nan')),
                           'lift_ahead_mm': lf.get('ahead_mm', float('nan')),
                           **{f'cost_{k}': c for k, c in ep['c'].items()},
                           'cost_surge': ep['c']['vel'] + ep['c']['disp']}
        return obs, r, bool(term), bool(trunc), info
