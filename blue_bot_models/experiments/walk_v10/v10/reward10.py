"""V10 walking objective R10: a pure scorer fed one state per 20 ms tick (simulation truth or synthetic states). Never a policy input.

Per episode (T = 500 walking ticks) the maximum walking reward is T, split by the config shares (identical in every arm):
  progress  s_p * q_prog   per tick   q_prog = clip(torso advance along the commanded line over the last stride / commanded advance, 0, 1)
  grip      s_g * q_grip   per tick   (V9: loaded-sole slip, scraping toes)
  straight  s_s * q_str    per tick   q_str = 1 - min(1, c(stride-mean cross-track) + c(stride-mean lateral velocity) + 0.5 c(heading))
  steps     s_k * T / N_exp * min(credit_i, credit_{i-1})  at each alternating touchdown i (the weaker side of the left-right pair),
            summed paid credit capped at N_exp
  startup   s_u * T * one-time credits (V9-D's: first transfer, second opposite-foot step, pitch control; lunge guard)
Touchdown = first tick of SUSTAINED contact (load >= land_bw for sustain_ticks ticks) after an unloaded swing >= min_air_s; measured
there: gap = (landing sole center - other sole center) . commanded start direction (+ = landing foot leads); hip_rel = (landing sole
center - its own hip) . body forward direction at that tick; stance width = |same difference . body lateral|; V9 swing travel (foot body,
lift-off -> touchdown) is kept and logged.
"""
import math
from collections import deque

import numpy as np

from reward9 import clip01, sq_cost, swing_path


def smooth_credit(x, target):
    """smooth capped partial credit: 0 at x <= 0, 1 at x >= target, concave in between (early progress already pays)."""
    if target <= 0:
        return 0.0
    u = clip01(x / target)
    return 1.0 - (1.0 - u) ** 2


class R10:
    def __init__(self, c10, dt=0.02, period=0.5135092091068567):
        self.c, self.dt, self.period = c10, dt, period
        ep = c10['episode']
        self.T = int(ep['walk_ticks'])
        self.v_final = float(ep['v'])
        self.n_exp = 2.0 / period * self.T * dt
        self.sh = c10['shares']
        self.k_step = self.sh['steps'] * self.T / self.n_exp
        self.k_start = self.sh['startup'] * self.T
        self.W = max(1, int(round(c10['progress']['window_cycles'] * period / dt)))
        self.Ws = max(1, int(round(c10['straight']['window_cycles'] * period / dt)))
        self.Wh = max(1, int(round(c10['steps']['path']['hip_filter_cycles'] * period / dt)))
        K = c10['steps']
        self.gap_t = float(K['gap_target_m'])
        self.hip_t = max(K['hip_min_m'], K['hip_frac'] * self.gap_t)

    def reset(self, st):
        self.fwd = np.array([math.cos(st['yaw']), math.sin(st['yaw'])])
        self.lat = np.array([-self.fwd[1], self.fwd[0]])
        self.xy0 = np.asarray(st['torso_xy'], float).copy()
        self.lead0 = self._lead(st)
        self.hist = deque([(0.0, 0.0)], maxlen=self.W + 1)
        self.yhist = deque([0.0], maxlen=self.Ws + 1)
        self.hips = deque([np.asarray(st['hips_xy'], float).copy()], maxlen=self.Wh)
        self.yaw_prev, self.yaw_rate_f, self.yaw_rate_max = float(st['yaw']), 0.0, 0.0
        self.air = [None, None]
        self.since_td = [10 ** 6, 10 ** 6]
        self.pending, self.tds = [], []
        self.last_td_foot, self.prev_td_x, self.prev_td_xc = -1, 0.0, 0.0
        self.prev_scored = None
        self.cum_paid = 0.0
        self.start = {'n': 0, 'transfer': 0.0, 'second': 0.0, 'pitch': 0.0, 'first_foot': -1, 'done': False}
        self.sum = {k: 0.0 for k in ('progress', 'grip', 'straight', 'steps', 'startup')}
        self.q_sum = {k: 0.0 for k in ('progress', 'grip', 'straight')}
        self.n, self.slide_mm, self.drag_ticks = 0, 0.0, 0
        self.x = self.y = self.xc = 0.0
        self.xt_peak = self.xt_avg_peak = self.head_max = 0.0
        self.c_parts = {'xt': 0.0, 'lv': 0.0, 'head': 0.0}

    @property
    def cum_credit(self):                      # V9Env compatibility (trace / summary)
        return self.cum_paid

    @property
    def lat_max(self):
        return self.xt_peak

    def _lead(self, st):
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
        P = c['progress']
        x_w, xc_w = self.hist[0]
        dxc = xc - xc_w
        q_prog = 1.0 if dxc < P['min_m'] else clip01((x - x_w) / max(dxc, P['min_m']))
        self.hist.append((x, xc))
        # grip (V9)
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
                if self.since_td[f] * dt > G['grace_s'] + 1e-9:
                    slip += min(1.0, (sp / G['slip_scale_mps']) ** 2)
            elif z[f] < G['scrape_mm'] / 1000 and sp > G['scrape_v_mps']:
                scrape += 1
                self.drag_ticks += 1
        q_grip = 1.0 - min(1.0, slip + G['w_scrape'] * scrape)
        # straightness: stride-averaged cross-track and lateral velocity relative to the commanded line; heading small; yaw logged
        S = c['straight']
        self.yhist.append(y)
        y_avg = float(np.mean(self.yhist))
        v_lat = (y - self.yhist[0]) / (max(len(self.yhist) - 1, 1) * dt)
        head = abs(float(st['head_deg']))
        cxt = sq_cost(y_avg, S['xt_free_m'], S['xt_scale_m'])
        clv = sq_cost(v_lat, S['lv_free_mps'], S['lv_scale_mps']) if len(self.yhist) > self.Ws else 0.0
        chd = S['w_head'] * sq_cost(head, S['head_free_deg'], S['head_scale_deg'])
        q_str = 1.0 - min(1.0, cxt + clv + chd)
        self.c_parts['xt'] += cxt
        self.c_parts['lv'] += clv
        self.c_parts['head'] += chd
        yaw = float(st['yaw'])
        dyaw = math.atan2(math.sin(yaw - self.yaw_prev), math.cos(yaw - self.yaw_prev))
        self.yaw_prev = yaw
        self.yaw_rate_f += dt / S['yaw_tau_s'] * (math.degrees(dyaw) / dt - self.yaw_rate_f)
        self.yaw_rate_max = max(self.yaw_rate_max, abs(self.yaw_rate_f))
        self.xt_peak, self.xt_avg_peak, self.head_max = max(self.xt_peak, abs(y)), max(self.xt_avg_peak, abs(y_avg)), max(self.head_max, head)
        self.hips.append(np.asarray(st['hips_xy'], float).copy())
        hip_f = np.mean(self.hips, axis=0)
        r_steps, r_start = self._feet(st, t, x, xc, loads, vel, z, hip_f)
        tp = {'progress': self.sh['progress'] * q_prog, 'grip': self.sh['grip'] * q_grip, 'straight': self.sh['straight'] * q_str}
        for k, v in tp.items():
            self.sum[k] += v
        self.q_sum['progress'] += q_prog
        self.q_sum['grip'] += q_grip
        self.q_sum['straight'] += q_str
        self.sum['steps'] += r_steps
        self.sum['startup'] += r_start
        self.n += 1
        return {'tick': sum(tp.values()), 'event': r_steps + r_start, **tp, 'steps': r_steps, 'startup': r_start,
                'q_prog': q_prog, 'q_grip': q_grip, 'q_str': q_str}

    # ------------------------------------------------------------------ feet
    def _snapshot(self, st, f, t, x, xc, a):
        o = 1 - f
        soles = np.asarray(st['soles_xy'], float)
        hips = np.asarray(st['hip_each_xy'], float)
        yaw = float(st['yaw'])
        bf = np.array([math.cos(yaw), math.sin(yaw)])
        bl = np.array([-bf[1], bf[0]])
        d = soles[f] - soles[o]
        return {'t_td': t, 'gap': float(d @ self.fwd), 'hip_rel': float((soles[f] - hips[f]) @ bf), 'hip_rel_other': float((soles[o] - hips[o]) @ bf),
                'width': float(abs(d @ bl)), 'back_other': max(0.0, -float((soles[o] - a['sole_o0']) @ self.fwd)),
                'fwd': float((np.asarray(st['feet_xy'], float)[f] - a['xy0']) @ self.fwd), 'x_td': x, 'xc_td': xc, 'v_cmd': float(st['v_cmd']),
                'head': abs(float(st['head_deg'])), 'lead': self._lead(st) - self.lead0, 'y_td': self.y}

    def _feet(self, st, t, x, xc, loads, vel, z, hip_f):
        K, dt = self.c['steps'], self.dt
        fxy = np.asarray(st['feet_xy'], float)
        soles = np.asarray(st['soles_xy'], float)
        r_steps, r_start = 0.0, 0.0
        for f in range(2):
            a = self.air[f]
            o = 1 - f
            if a is None:
                if loads[f] < K['swing_bw']:
                    self.air[f] = {'t0': t, 'xy0': fxy[f].copy(), 'sole_o0': soles[o].copy(), 'peak': float(z[f]), 'path': [fxy[f] - hip_f],
                                   'yaw0': float(st['yaw']), 'opp_slide': 0.0, 'pitch_max': abs(float(st['pitch'])), 'cand': None, 'cnt': 0}
                continue
            if loads[f] >= K['land_bw']:
                if a['cand'] is None:
                    a['cand'] = self._snapshot(st, f, t, x, xc, a)
                    a['cand_peak'], a['cand_path'] = a['peak'], list(a['path'])
                a['cnt'] += 1
            else:
                a['cand'], a['cnt'] = None, 0                 # a bounce is not a touchdown
                a['peak'] = max(a['peak'], float(z[f]))
                a['path'].append(fxy[f] - hip_f)
            a['pitch_max'] = max(a['pitch_max'], abs(float(st['pitch'])))
            if loads[o] >= self.c['grip']['planted_bw']:
                a['opp_slide'] += float(np.linalg.norm(vel[o, :2])) * dt
            if a['cand'] is not None and a['cnt'] >= K['sustain_ticks']:
                self.air[f] = None
                td = a['cand']
                air = td['t_td'] - a['t0']
                if air < K['min_air_s'] - 1e-9:
                    continue
                self.since_td[f] = 0
                lat_dev, rev = swing_path(a['cand_path'], a['yaw0'], K['path']['rev_hyst_m'])
                td.update({'foot': f, 't_lift': a['t0'], 'air': air, 'peak': a['cand_peak'], 'lat_dev': lat_dev, 'rev': rev, 'opp_slide': a['opp_slide'],
                           'pitch_max': a['pitch_max'], 'alt': f != self.last_td_foot, 'dx': td['x_td'] - self.prev_td_x, 'dxc': td['xc_td'] - self.prev_td_xc,
                           'max_load': float(loads[f]), 'idx': len(self.tds)})
                self.last_td_foot, self.prev_td_x, self.prev_td_xc = f, td['x_td'], td['xc_td']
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
        gap_adj = min(td['gap'] - 2.0 * td['back_other'], td['fwd'])
        g = {'gap': smooth_credit(gap_adj, self.gap_t * ramp), 'hip': smooth_credit(td['hip_rel'], self.hip_t * ramp),
             'clear': clip01(td['peak'] / K['clear_target_m']), 'air': clip01(td['air'] / K['air_target_s']), 'load': clip01(td['max_load'] / K['accept_bw']),
             'prog': clip01(td['dx'] / max(K['prog_frac'] * td['dxc'], K['prog_min_m'])),
             'slip': 1.0 - clip01((td['opp_slide'] - K['opp_slip_free_m']) / K['opp_slip_span_m']),
             'path': (1.0 - min(1.0, P['w_lat'] * max(0.0, td['lat_dev'] - P['lat_allow_m']) / P['lat_scale_m'] + P['w_rev'] * td['rev'])) if P['on'] else 1.0,
             'head': 1.0 - clip01((td['head'] - K['head_free_deg']) / K['head_span_deg']),
             'fwd_v9': clip01(td['fwd'] / (K['fwd_target_m'] * ramp))}
        g['place'] = K['w_gap'] * g['gap'] + K['w_hip'] * g['hip']
        td['gap_adj'] = gap_adj
        credit = (g['place'] * (K['w_clear'] * g['clear'] + K['w_air'] * g['air'] + K['w_load'] * g['load']) * g['prog'] * g['slip'] * g['path'] * g['head']
                  if td['alt'] else 0.0)
        return g, credit

    def _score(self, td):
        g, credit = self.factors(td)
        td['g'], td['credit'] = g, credit
        prev = self.prev_scored
        paid = min(credit, prev['credit']) if (prev is not None and td['alt'] and prev['foot'] != td['foot']) else 0.0
        self.prev_scored = td
        new = min(self.n_exp, self.cum_paid + paid)
        r_steps = self.k_step * (new - self.cum_paid)
        self.cum_paid = new
        td['paid'] = paid
        U = self.c['startup']
        s = self.start
        r_start = 0.0
        if not s['done']:
            ok = td['t_td'] <= U['window_s'] + 1e-9 and td['lead'] <= U['lunge_m']
            if s['n'] == 0:
                s['transfer'] = U['w_transfer'] * g['load'] * g['place'] * float(ok)
                s['first_foot'] = td['foot']
                r_start += self.k_start * s['transfer']
                s['n'] = 1
            else:
                if td['foot'] != s['first_foot']:
                    s['second'] = U['w_second'] * credit * float(ok)
                    s['pitch'] = U['w_pitch'] * (1.0 - clip01((td['pitch_max'] - U['pitch_free_deg']) / U['pitch_span_deg'])) * g['place'] * g['prog'] * float(ok)
                    r_start += self.k_start * (s['second'] + s['pitch'])
                s['done'], s['n'] = True, 2
        td['r_steps'], td['r_start'] = r_steps, r_start
        return r_steps, r_start

    def finish(self):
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
        return ({'r10_' + k: v for k, v in self.sum.items()} | {'q_' + k: v / n for k, v in self.q_sum.items()}
                | {'c_str_' + k: v / n for k, v in self.c_parts.items()}
                | {'paid_credit': self.cum_paid, 'n_exp': self.n_exp, 'touchdowns': len(self.tds), 'startup_transfer': self.start['transfer'],
                   'startup_second': self.start['second'], 'startup_pitch': self.start['pitch'], 'xt_peak_m': self.xt_peak, 'xt_avg_peak_m': self.xt_avg_peak,
                   'xt_final_m': self.y, 'head_max10_deg': self.head_max, 'yaw_rate_max_dps': self.yaw_rate_max})
