"""V11 objective R11 = V10's R10 walking objective (unchanged; max +T = +500 per 10 s episode) + the branch's bounded PENALTIES.
A pure scorer fed one state per 20 ms tick (simulation truth or synthetic states); never a policy input.

  clearance (every V11 branch) per EXPECTED swing k (gait clock: leg f's scheduled swing, progress u in [u_lo, u_hi]):
        h_k = max over the window of (lowest sole point of foot f - local floor)       (toe or heel; a missed lift-off gives h ~ 0)
        q_k = min(1, h_k / (H * ramp(t_k)))                                             (graded; no bonus above H)
        g_k = LANDING GATE, settled when foot f's next touchdown is scored by R10:
              1             alternating, load-bearing, ahead of the other foot AND of its own hip, torso progress since the previous
                            touchdown >= progress_frac x commanded progress (or the command moved < progress_min_m)
              landed_partial any other scored touchdown
              0             no touchdown before foot f's next expected swing opens (or the walk stopped first)
        P_clear,k = -w_c * T / N_exp * (1 - q_k * g_k)                                 once per expected swing
  stance foot on the floor (every branch) per tick, for each foot f while the OTHER foot is inside its scheduled mid-swing:
        P_stance = -w_s * min(1, ((z_f - free) / (full - free))^2)  for z_f > free     (stance lift / hop)
  straight (B1, C) per tick:
        P_str = -[w_lat * min(1, c(|mean_stride y|; xt_free, xt_scale) + c(|stride lateral velocity|; lv_free, lv_scale))
                  + w_head * c(|mean_stride heading error|; head_free, head_scale)]       (starting line / starting heading)
  leg alignment (B2, C) per alternating load-bearing touchdown:
        width  w = |(landing sole - other sole) . body lateral| ; W0 = the same on the settled crouch at reset (calibrated neutral)
               P_width = -w_w * T / N_exp * c_w(w / W0)     (free band [lo, hi] x W0; quadratic to full cost at lo_full / hi_full)
        lean   d = frontal-plane leg angle at touchdown - the same leg's angle on the settled crouch (inward and outward)
               P_lean = -w_l * T / N_exp * min(1, (max(0, |d| - free) / (full - free))^2)
  walking stop: -50 (R10's terminal) PLUS every remaining expected penalty at its maximum, so ending early never pays.
Maximum total penalty per 10 s: clearance 200 + stance ~28, straightness 150, alignment 100 + 50.
Logged (never rewarded): toe contact during each expected swing (ticks below toe_contact_mm, first contact after the peak), stance lift
per foot, frontal-plane leg angles and hip-roll joints at touchdown, pitch / roll / pitch rate before and after every touchdown, yaw error.
"""
import math
from collections import deque

import numpy as np

from reward10 import R10
from reward9 import sq_cost


def width_cost(w, W0, c):
    lo, hi = c['lo_frac'] * W0, c['hi_frac'] * W0
    lf, hf = c['lo_full_frac'] * W0, c['hi_full_frac'] * W0
    if w < lo:
        return min(1.0, ((lo - w) / (lo - lf)) ** 2)
    if w > hi:
        return min(1.0, ((w - hi) / (hf - hi)) ** 2)
    return 0.0


def lean_cost(dev_deg, c):
    return sq_cost(abs(dev_deg), c['free_deg'], c['full_deg'] - c['free_deg'])


def frontal_angle(hip3, sole3, yaw, f):
    """hip-to-sole line vs vertical in the body frontal plane (deg); positive = foot outward. foot 0 = physical left = body +lateral."""
    bl = np.array([-math.sin(yaw), math.cos(yaw)])
    v = np.asarray(sole3, float)[f] - np.asarray(hip3, float)[f]
    out_sign = 1.0 if f == 0 else -1.0
    return math.degrees(math.atan2(out_sign * float(v[:2] @ bl), -float(v[2])))


class R11(R10):
    def __init__(self, c10, dt=0.02, period=0.5135092091068567):
        super().__init__(c10, dt, period)
        v = c10['v11']
        self.v = v
        self.terms = set(v['terms'])
        self.H = float(v['clear_target_m'])
        self.Cc, self.Cs, self.Cw = v['clearance'], v['straight_b'], v['width']
        self.G = self.Cc.get('gate', {'landed_partial': 0.5, 'progress_frac': 0.5, 'progress_min_m': 0.002, 'min_load_bw': 0.5})
        self.St = self.Cc.get('stance', {'w': 0.0, 'free_mm': 3.0, 'full_mm': 10.0})
        self.Ln = self.Cw.get('lean', {'w': 0.0, 'free_deg': 5.0, 'full_deg': 15.0})
        self.k_clear = self.Cc['w'] * self.T / self.n_exp
        self.k_width = self.Cw['w'] * self.T / self.n_exp
        self.k_lean = self.Ln['w'] * self.T / self.n_exp
        self.str_rate = self.Cs['w_lat'] + self.Cs['w_head']

    def reset(self, st):
        super().reset(st)
        z = np.asarray(st['sole_z'], float)
        self.floor = float(np.mean(z))                                  # local floor: both soles planted on the settled crouch
        soles = np.asarray(st['soles_xy'], float)
        self.W0 = float(abs((soles[0] - soles[1]) @ self.lat))
        self.lean0 = ([frontal_angle(st['hip3'], st['sole3'], float(st['yaw']), f) for f in (0, 1)] if 'hip3' in st else [0.0, 0.0])
        self.win = [None, None]
        self.pend = [None, None]
        self.swings = []
        self.n_resolved = 0
        self.fin_resolved = []
        self.pen = {'clear': 0.0, 'stance': 0.0, 'straight': 0.0, 'width': 0.0, 'lean': 0.0, 'stop_charge': 0.0}
        self.n_width = 0
        self.st_checked = [0, 0]
        self.st_lift = [0, 0]
        self.st_ticks = 0
        self.Wsh = deque([0.0], maxlen=self.Ws + 1)
        self.pitch_prev = float(st.get('pitch', 0.0))
        self.pr_hist = deque(maxlen=5)
        self.post = []
        self.n_ticks = 0
        self.fin_pen = 0.0
        self._gate_ev = 0.0
        self.at2p5 = None

    # ------------------------------------------------------------------ tick
    def tick(self, st):
        n_td0 = len(self.tds)
        out = super().tick(st)                                          # R10 (scores touchdowns -> _score -> landing gates)
        dt = self.dt
        t = float(st['t'])
        self.n_ticks += 1
        if self.at2p5 is None and t >= 2.5 - 1e-9:
            self.at2p5 = (self.x, abs(self.y))
        pitch = float(st.get('pitch', 0.0))
        pr = (pitch - self.pitch_prev) / dt
        self.pitch_prev = pitch
        z = np.asarray(st['sole_z'], float) - self.floor
        ev = 0.0
        U = [float(st['swing_u'][f]) for f in range(2)]
        inside = [self.Cc['u_lo'] <= U[f] <= self.Cc['u_hi'] for f in range(2)]
        # clearance windows (expected swings from the gait clock)
        for f in range(2):
            w = self.win[f]
            if inside[f]:
                if w is None:
                    if self.pend[f] is not None:                        # the previous expected swing never landed
                        ev += self._resolve(f, 0.0, 'no landing')
                    w = self.win[f] = {'foot': f, 't0': t, 'peak': -1.0, 't_peak': t, 'n': 0, 'toe': 0, 'toe_after_peak_t': None, 'ramp': float(st['ramp']),
                                       'u_last': U[f], 'gate': None}
                w['n'] += 1
                w['u_last'] = U[f]
                if z[f] > w['peak']:
                    w['peak'], w['t_peak'], w['toe_after_peak_t'] = float(z[f]), t, None
                if z[f] < self.Cc['toe_contact_mm'] / 1000:
                    w['toe'] += 1
                    if w['peak'] > 0.004 and w['toe_after_peak_t'] is None and t > w['t_peak']:
                        w['toe_after_peak_t'] = t
            elif w is not None:
                ev += self._close(w)
                self.win[f] = None
        # stance foot on the floor while the other foot is mid-swing
        any_check = False
        for f in range(2):
            if inside[1 - f] and not inside[f]:
                any_check = True
                self.st_checked[f] += 1
                lift = float(z[f]) - self.St['free_mm'] / 1000
                if lift > 0:
                    self.st_lift[f] += 1
                    c = min(1.0, (lift / ((self.St['full_mm'] - self.St['free_mm']) / 1000)) ** 2)
                    p = self.St['w'] * c if 'clearance' in self.terms else 0.0
                    self.pen['stance'] -= p
                    ev -= p
        self.st_ticks += int(any_check)
        # straightness (B1 / C): stride-averaged cross-track, lateral velocity, heading from the start
        head = float(st['head_deg'])
        self.Wsh.append(head)
        if 'straight' in self.terms:
            S = self.Cs
            y_avg = float(np.mean(self.yhist))
            v_lat = (self.y - self.yhist[0]) / (max(len(self.yhist) - 1, 1) * dt)
            c_lat = min(1.0, sq_cost(y_avg, S['xt_free_m'], S['xt_scale_m']) + (sq_cost(v_lat, S['lv_free_mps'], S['lv_scale_mps']) if len(self.yhist) > self.Ws else 0.0))
            c_head = sq_cost(abs(float(np.mean(self.Wsh))), S['head_free_deg'], S['head_scale_deg'])
            p = S['w_lat'] * c_lat + S['w_head'] * c_head
            self.pen['straight'] -= p
            ev -= p
        # new touchdowns: pitch-rate context (before = last 5 ticks, after = the touchdown tick and the next 4)
        for td in self.tds[n_td0:]:
            td['pr_before'] = float(np.mean(self.pr_hist)) if self.pr_hist else float('nan')
            td['pitch_td'] = pitch
            td['roll_td'] = float(st.get('roll', 0.0))
            td['_after'] = []
            self.post.append(td)
            self._frontal(td, st)
        for td in list(self.post):
            td['_after'].append(pr)
            if len(td['_after']) >= 5:
                td['pr_after'] = float(np.mean(td['_after']))
                td['pitch_after'] = pitch
                del td['_after']
                self.post.remove(td)
        self.pr_hist.append(pr)
        out['event'] += ev + self._gate_ev
        self._gate_ev = 0.0
        out['pen'] = ev
        return out

    _gate_ev = 0.0

    def _frontal(self, td, st):
        f = td['foot']
        if 'hip3' not in st:
            return
        td['frontal_deg'] = frontal_angle(st['hip3'], st['sole3'], float(st['yaw']), f)
        td['lean_dev_deg'] = td['frontal_deg'] - self.lean0[f]
        td['hip_roll_deg'] = float(st['hip_roll_deg'][f]) if 'hip_roll_deg' in st else float('nan')

    def _close(self, w):
        target = self.H * max(w['ramp'], 1e-6)
        h = max(0.0, w['peak'])
        q = min(1.0, h / target)
        rec = {'foot': w['foot'], 't0': w['t0'], 't_peak': w['t_peak'], 'h': h, 'target': target, 'ramp': w['ramp'], 'q': q, 'short': 1.0 - q,
               'n': w['n'], 'toe': w['toe'], 'toe_after_peak_t': w['toe_after_peak_t'], 'h25': h >= 0.025, 'h50': h >= 0.050, 'g': None, 'gate': None}
        self.swings.append(rec)
        f = w['foot']
        ev = 0.0
        if self.pend[f] is not None:
            ev += self._resolve(f, 0.0, 'no landing')
        self.pend[f] = rec
        if w.get('gate') is not None:                                   # it already landed inside the window (early touchdown)
            ev += self._resolve(f, *w['gate'])
        return ev

    def _resolve(self, f, g, kind):
        rec = self.pend[f]
        self.pend[f] = None
        rec['g'], rec['gate'] = float(g), kind
        rec['credit'] = rec['q'] * rec['g']
        self.n_resolved += 1
        pen = self.k_clear * (1.0 - rec['credit']) if 'clearance' in self.terms else 0.0
        self.pen['clear'] -= pen
        return -pen

    def _gate(self, td):
        G = self.G
        load = td['max_load'] >= G['min_load_bw']
        fwd = bool(td['alt']) and load and td['gap'] > 0 and td['hip_rel'] > 0
        prog = td['dxc'] < G['progress_min_m'] or td['dx'] >= G['progress_frac'] * td['dxc']
        td['clean_step'] = bool(fwd and prog)
        if fwd and prog:
            return 1.0, 'forward step'
        return G['landed_partial'], ('landed, not forward' if not fwd else 'landed, no torso progress')

    # R10 scores each touchdown once: landing gate + leg alignment
    def _score(self, td):
        rs, ru = super()._score(td)
        f = int(td['foot'])
        gate = self._gate(td)
        if self.pend[f] is not None:
            self._gate_ev += self._resolve(f, *gate)
        elif self.win[f] is not None:
            self.win[f]['gate'] = gate
        if td['alt'] and td['max_load'] >= 0.5:
            c = width_cost(td['width'], self.W0, self.Cw)
            td['width_cost'] = c
            td['width_ratio'] = td['width'] / max(self.W0, 1e-6)
            cl = lean_cost(td.get('lean_dev_deg', 0.0), self.Ln)
            td['lean_cost'] = cl
            self.n_width += 1
            if 'width' in self.terms:
                p, pl = self.k_width * c, self.k_lean * cl
                self.pen['width'] -= p
                self.pen['lean'] -= pl
                rs -= p + pl
        return rs, ru

    def finish(self):
        r = super().finish()
        fin = self._gate_ev
        self._gate_ev = 0.0
        for f in range(2):
            w = self.win[f]
            if w is not None and w['u_last'] >= 0.5:                      # a window cut by the end of the walk counts once past mid-swing
                fin += self._close(w)
            self.win[f] = None
        self.fin_resolved = []
        for f in range(2):                                                # the last swing of a COMPLETED walk lands in the return to crouch
            if self.pend[f] is not None:
                self.fin_resolved.append(self.pend[f])
                fin += self._resolve(f, 1.0, 'end of walk')
        self.fin_pen = fin
        return r + fin

    def stop_charge(self):
        """after a walking stop: the unpaid finish() penalties + every remaining expected penalty at its maximum (negative)."""
        rem_sw = max(0.0, self.n_exp - self.n_resolved)
        rem_ticks = max(0, self.T - self.n_ticks)
        rem_td = max(0.0, self.n_exp - self.n_width)
        ch = self.fin_pen
        if 'clearance' in self.terms:
            for rec in self.fin_resolved:                                 # a walk that stopped did not land those swings: gate 0
                ch -= self.k_clear * rec['credit']
                rec['g'], rec['gate'], rec['credit'] = 0.0, 'stopped', 0.0
            ch -= self.k_clear * rem_sw
            frac = self.st_ticks / self.n_ticks if self.n_ticks > 20 else 0.556
            ch -= self.St['w'] * frac * rem_ticks
        if 'straight' in self.terms:
            ch -= self.str_rate * rem_ticks
        if 'width' in self.terms:
            ch -= (self.k_width + self.k_lean) * rem_td
        self.pen['stop_charge'] += ch - self.fin_pen
        return ch

    def summary(self):
        out = super().summary()
        out.update({f'r11_pen_{k}': v for k, v in self.pen.items()})
        out['W0_m'] = self.W0
        out['lean0_deg'] = list(self.lean0)
        out['n_swings_expected'] = self.n_resolved
        out['swings'] = self.swings
        out['stance_checked'] = list(self.st_checked)
        out['stance_lift'] = list(self.st_lift)
        out['travel_2p5_m'], out['xt_2p5_m'] = self.at2p5 if self.at2p5 else (self.x, abs(self.y))
        return out
