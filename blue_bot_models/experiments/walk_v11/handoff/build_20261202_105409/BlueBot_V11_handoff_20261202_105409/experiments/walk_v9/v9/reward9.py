"""V9 walking objective R9: a pure scorer fed one state per 20 ms tick (simulation truth from the env, or synthetic states in the
preflight scenarios). No policy input comes from here.

Per episode (T = walking ticks, 500 on the Pi profile) the maximum is T, split by the config shares:
  progress  share_p * q_prog(t)   per tick        (q in [0, 1])
  grip      share_g * q_grip(t)   per tick
  straight  share_s * q_str(t)    per tick
  steps     share_k * T / N_exp * credit   per scored touchdown, summed credit capped at N_exp = 2 / period * walking time
  startup   share_u * T * (one-time credits, sum <= 1)
Every term is >= 0, so ending the walk early can only forfeit reward; the env adds the stop penalty (negative) on a walking stop and
the small separate return-to-crouch score after a completed walk.
"""
import math
from collections import deque

import numpy as np


def clip01(x):
    return float(min(1.0, max(0.0, x)))


def sq_cost(v, free, scale):
    return min(1.0, (max(0.0, abs(v) - free) / scale) ** 2)


def swing_path(rel_xy, yaw0, hyst):
    """rel_xy: (n, 2) foot position relative to the (filtered) hips, world axes; yaw0: torso heading at lift-off.
    -> (max lateral deviation from the lift-off -> touchdown chord [m], fore-aft reversals beyond hyst)."""
    p = np.asarray(rel_xy, float)
    if len(p) < 3:
        return 0.0, 0
    c, s = math.cos(yaw0), math.sin(yaw0)
    u = p @ np.array([c, s])                     # forward (heading-aligned)
    w = p @ np.array([-s, c])                    # lateral
    d = np.array([u[-1] - u[0], w[-1] - w[0]])
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        lat = float(np.max(np.hypot(u - u[0], w - w[0])))
    else:
        n = np.array([-d[1], d[0]]) / L
        lat = float(np.max(np.abs((u - u[0]) * n[0] + (w - w[0]) * n[1])))
    return lat, reversals(u, hyst)


def reversals(u, hyst):
    """direction changes of a 1-D path, each confirmed only after moving back by more than hyst (hysteresis)."""
    rev, direction, lo, hi, ext = 0, 0, u[0], u[0], u[0]
    for x in u[1:]:
        if direction == 0:
            lo, hi = min(lo, x), max(hi, x)
            if x - lo > hyst:
                direction, ext = 1, x
            elif hi - x > hyst:
                direction, ext = -1, x
        elif direction == 1:
            if x > ext:
                ext = x
            elif ext - x > hyst:
                rev, direction, ext = rev + 1, -1, x
        else:
            if x < ext:
                ext = x
            elif x - ext > hyst:
                rev, direction, ext = rev + 1, 1, x
    return rev


class R9:
    def __init__(self, c9, dt=0.02, period=0.5135092091068567):
        self.c, self.dt, self.period = c9, dt, period
        ep = c9['episode']
        self.T = int(ep['walk_ticks'])
        self.v_final = float(ep['v'])
        self.n_exp = 2.0 / period * self.T * dt
        self.sh = c9['shares']
        self.k_step = self.sh['steps'] * self.T / self.n_exp
        self.k_start = self.sh['startup'] * self.T
        self.W = max(1, int(round(c9['progress']['window_cycles'] * period / dt)))
        self.Wh = max(1, int(round(c9['steps']['path']['hip_filter_cycles'] * period / dt)))

    # ------------------------------------------------------------------ episode
    def reset(self, st):
        self.fwd = np.array([math.cos(st['yaw']), math.sin(st['yaw'])])
        self.lat = np.array([-self.fwd[1], self.fwd[0]])
        self.xy0 = np.asarray(st['torso_xy'], float).copy()
        self.lead0 = self._lead(st)
        self.hist = deque([(0.0, 0.0)], maxlen=self.W + 1)
        self.hips = deque([np.asarray(st['hips_xy'], float).copy()], maxlen=self.Wh)
        self.yaw_prev, self.yaw_rate_f = float(st['yaw']), 0.0
        self.air = [None, None]
        self.since_td = [10 ** 6, 10 ** 6]
        self.pending, self.tds = [], []
        self.last_td_foot, self.prev_td_x, self.prev_td_xc = -1, 0.0, 0.0
        self.cum_credit = 0.0
        self.start = {'n': 0, 'transfer': 0.0, 'second': 0.0, 'pitch': 0.0, 'first_foot': -1, 'done': False}
        self.sum = {k: 0.0 for k in ('progress', 'grip', 'straight', 'steps', 'startup')}
        self.q_sum = {k: 0.0 for k in ('progress', 'grip', 'straight')}
        self.n, self.slide_mm, self.slide_feet, self.drag_ticks = 0, 0.0, [0.0, 0.0], 0
        self.lat_max, self.head_max, self.x, self.y, self.xc = 0.0, 0.0, 0.0, 0.0, 0.0
        self.yaw_rate_max = 0.0

    def _lead(self, st):
        """torso position minus the mean of both feet, along the start heading (lunge measure)."""
        f = np.asarray(st['feet_xy'], float).mean(axis=0)
        return float((np.asarray(st['torso_xy'], float) - f) @ self.fwd)

    # ------------------------------------------------------------------ tick
    def tick(self, st):
        c, dt = self.c, self.dt
        t = float(st['t'])
        txy = np.asarray(st['torso_xy'], float) - self.xy0
        x, y = float(txy @ self.fwd), float(txy @ self.lat)
        xc = float(st['x_cmd'])
        self.x, self.y, self.xc = x, y, xc
        # progress over one gait cycle
        P = c['progress']
        x_w, xc_w = self.hist[0]
        dxc = xc - xc_w
        if dxc < P['min_m']:
            q_prog = 1.0                                   # nothing commanded yet
        else:
            q_prog = clip01((x - x_w) / max(dxc, P['min_m']))
        if P.get('ahead_free_m') is not None:
            q_prog *= 1.0 - sq_cost(max(0.0, x - xc), P['ahead_free_m'], P['ahead_scale_m'])
        self.hist.append((x, xc))
        # grip
        G = c['grip']
        loads = np.asarray(st['loads'], float)
        vel = np.asarray(st['sole_v'], float)
        z = np.asarray(st['sole_z'], float)
        slip, scrape = 0.0, 0
        for f in range(2):
            sp = float(np.linalg.norm(vel[f, :2]))
            self.since_td[f] += 1
            if loads[f] >= G['planted_bw']:
                self.slide_mm += 1000 * sp * dt
                self.slide_feet[f] += 1000 * sp * dt
                if self.since_td[f] * dt > G['grace_s'] + 1e-9:
                    slip += min(1.0, (sp / G['slip_scale_mps']) ** 2)
            elif z[f] < G['scrape_mm'] / 1000 and sp > G['scrape_v_mps']:
                scrape += 1
                self.drag_ticks += 1
        q_grip = 1.0 - min(1.0, slip + G['w_scrape'] * scrape)
        # straightness
        S = c['straight']
        yaw = float(st['yaw'])
        dyaw = math.atan2(math.sin(yaw - self.yaw_prev), math.cos(yaw - self.yaw_prev))
        self.yaw_prev = yaw
        self.yaw_rate_f += dt / S['yaw_tau_s'] * (math.degrees(dyaw) / dt - self.yaw_rate_f)
        head = abs(float(st['head_deg']))
        q_str = 1.0 - min(1.0, sq_cost(self.yaw_rate_f, S['yaw_free_dps'], S['yaw_scale_dps']) + sq_cost(head, S['head_free_deg'], S['head_scale_deg'])
                          + sq_cost(y, S['lat_free_m'] + S.get('lat_per_m', 0.0) * max(0.0, x), S['lat_scale_m']))
        self.lat_max, self.head_max = max(self.lat_max, abs(y)), max(self.head_max, head)
        self.yaw_rate_max = max(self.yaw_rate_max, abs(self.yaw_rate_f))
        # swings / touchdowns
        self.hips.append(np.asarray(st['hips_xy'], float).copy())
        hip_f = np.mean(self.hips, axis=0)
        r_steps, r_start = self._feet(st, t, x, xc, loads, vel, z, hip_f)
        tick_parts = {'progress': self.sh['progress'] * q_prog, 'grip': self.sh['grip'] * q_grip, 'straight': self.sh['straight'] * q_str}
        for k, v in tick_parts.items():
            self.sum[k] += v
        self.q_sum['progress'] += q_prog
        self.q_sum['grip'] += q_grip
        self.q_sum['straight'] += q_str
        self.sum['steps'] += r_steps
        self.sum['startup'] += r_start
        self.n += 1
        return {'tick': sum(tick_parts.values()), 'event': r_steps + r_start, **tick_parts, 'steps': r_steps, 'startup': r_start,
                'q_prog': q_prog, 'q_grip': q_grip, 'q_str': q_str}

    def _feet(self, st, t, x, xc, loads, vel, z, hip_f):
        K, dt = self.c['steps'], self.dt
        fxy = np.asarray(st['feet_xy'], float)
        r_steps, r_start = 0.0, 0.0
        for f in range(2):
            a = self.air[f]
            o = 1 - f
            if a is None:
                if loads[f] < K['swing_bw']:
                    self.air[f] = {'t0': t, 'xy0': fxy[f].copy(), 'peak': float(z[f]), 'path': [fxy[f] - hip_f], 'yaw0': float(st['yaw']),
                                   'opp_slide': 0.0, 'pitch_max': abs(float(st['pitch'])), 'x0': x}
            else:
                a['peak'] = max(a['peak'], float(z[f]))
                a['path'].append(fxy[f] - hip_f)
                a['pitch_max'] = max(a['pitch_max'], abs(float(st['pitch'])))
                if loads[o] >= self.c['grip']['planted_bw']:
                    a['opp_slide'] += float(np.linalg.norm(vel[o, :2])) * dt
                if loads[f] >= K['land_bw']:
                    self.air[f] = None
                    air = t - a['t0']
                    if air >= K['min_air_s'] - 1e-9:
                        self.since_td[f] = 0
                        lat, rev = swing_path(a['path'], a['yaw0'], K['path']['rev_hyst_m'])
                        td = {'foot': f, 't_lift': a['t0'], 't_td': t, 'air': air, 'peak': a['peak'], 'fwd': float((fxy[f] - a['xy0']) @ self.fwd),
                              'lat_dev': lat, 'rev': rev, 'opp_slide': a['opp_slide'], 'pitch_max': a['pitch_max'],
                              'alt': f != self.last_td_foot, 'x_td': x, 'xc_td': xc, 'dx': x - self.prev_td_x, 'dxc': xc - self.prev_td_xc,
                              'v_cmd': float(st['v_cmd']), 'max_load': float(loads[f]), 'lead': self._lead(st) - self.lead0, 'idx': len(self.tds)}
                        self.last_td_foot, self.prev_td_x, self.prev_td_xc = f, x, xc
                        self.tds.append(td)
                        self.pending.append(td)
        keep = []
        for td in self.pending:
            f = td['foot']
            td['max_load'] = max(td['max_load'], float(loads[f]))
            if t - td['t_td'] >= K['accept_s'] - 1e-9 or self.air[f] is not None:
                rs, ru = self._score(td)
                r_steps += rs
                r_start += ru
            else:
                keep.append(td)
        self.pending = keep
        return r_steps, r_start

    def factors(self, td):
        K = self.c['steps']
        P = K['path']
        ramp = max(K['ramp_floor'], min(1.0, td['v_cmd'] / self.v_final))
        g = {'clear': clip01(td['peak'] / K['clear_target_m']), 'air': clip01(td['air'] / K['air_target_s']),
             'fwd': clip01(td['fwd'] / (K['fwd_target_m'] * ramp)), 'load': clip01(td['max_load'] / K['accept_bw']),
             'prog': clip01(td['dx'] / max(K['prog_frac'] * td['dxc'], K['prog_min_m'])),
             'slip': 1.0 - clip01((td['opp_slide'] - K['opp_slip_free_m']) / K['opp_slip_span_m']),
             'path': (1.0 - min(1.0, P['w_lat'] * max(0.0, td['lat_dev'] - P['lat_allow_m']) / P['lat_scale_m'] + P['w_rev'] * td['rev'])) if P['on'] else 1.0}
        credit = (g['fwd'] * (K['w_clear'] * g['clear'] + K['w_air'] * g['air'] + K['w_load'] * g['load']) * g['prog'] * g['slip'] * g['path']
                  if td['alt'] else 0.0)
        return g, credit

    def _score(self, td):
        g, credit = self.factors(td)
        td['g'], td['credit'] = g, credit
        new = min(self.n_exp, self.cum_credit + credit)
        r_steps = self.k_step * (new - self.cum_credit)
        self.cum_credit = new
        U = self.c['startup']
        s = self.start
        r_start = 0.0
        if not s['done']:
            ok_time = td['t_td'] <= U['window_s'] + 1e-9
            no_lunge = td['lead'] <= U['lunge_m']
            if s['n'] == 0:
                s['transfer'] = U['w_transfer'] * g['load'] * g['fwd'] * float(ok_time and no_lunge)
                s['first_foot'] = td['foot']
                r_start += self.k_start * s['transfer']
                s['n'] = 1
            else:
                if td['foot'] != s['first_foot']:
                    s['second'] = U['w_second'] * credit * float(ok_time and no_lunge)
                    # pitch control counts only while actually stepping forward (no credit for a controlled march in place)
                    s['pitch'] = (U['w_pitch'] * (1.0 - clip01((td['pitch_max'] - U['pitch_free_deg']) / U['pitch_span_deg'])) * g['fwd'] * g['prog']
                                  * float(ok_time and no_lunge))
                    r_start += self.k_start * (s['second'] + s['pitch'])
                s['done'] = True
                s['n'] = 2
        td['r_steps'], td['r_start'] = r_steps, r_start
        return r_steps, r_start

    def finish(self):
        """score touchdowns whose acceptance window was cut by the episode end."""
        r = 0.0
        for td in self.pending:
            rs, ru = self._score(td)
            r += rs + ru
            self.sum['steps'] += rs
            self.sum['startup'] += ru
        self.pending = []
        return r

    def summary(self):
        n = max(self.n, 1)
        return {'r9_' + k: v for k, v in self.sum.items()} | {'q_' + k: v / n for k, v in self.q_sum.items()} | {
            'credit': self.cum_credit, 'n_exp': self.n_exp, 'touchdowns': len(self.tds),
            'startup_transfer': self.start['transfer'], 'startup_second': self.start['second'], 'startup_pitch': self.start['pitch']}
