"""V13 objective R13 = V12's R12 (shared base for all ten runs: the V12-AL objective) + the run's objective terms (config13 objectives.<name>).
A pure scorer fed one state per 20 ms tick (simulation truth); never a policy input. Every V13 measurement is logged for every run (and
for evaluation, objective None); only the run's own objective is charged / paid.

Extra state used: st['toe_z'] = lowest point of each foot's TOE geometry (the front-end corners of the sole and shoe boxes; front = the box
axis most aligned with the robot's forward direction at reset); the floor reference is R11's local floor (both soles planted on the settled
crouch). Foot 0 = physical left.

  clearance   per expected swing (R11's gait-clock window): h_toe = peak toe clearance; the R11 height credit uses h_toe against the fixed
              40 mm target (no curriculum); bonus when h_toe >= 40 mm AND the landing gate is a clean forward step AND the walk reaches the next
              touchdown; toe drag after the peak and stance-foot slip cost.
  width       R12 alignment with the objective's bands (reference band from AL 14000k strides) + splay guard + weight-transfer floor.
  straight    R11 straightness (tighter) + absolute cross-track + standing-still cost.
  speed       per tick min(1, stride torso speed / v*(c)) for the episode's command c + slip cost.
  step_length delayed per-touchdown gap credit (paid only if the torso keeps progressing) + symmetry, impact, drag, slip costs.
"""
import math

import numpy as np

from reward12 import R12


def c2(x, free, full):
    return min(1.0, (max(0.0, x - free) / max(full - free, 1e-9)) ** 2)


class R13(R12):
    def __init__(self, c10, dt=0.02, period=0.5135092091068567):
        super().__init__(c10, dt, period)
        self.v13 = c10.get('v13', {})
        self.obj = self.v13.get('objective')
        self.cal = self.v13.get('calib')
        self.kT = self.T / self.n_exp                     # per-swing / per-touchdown normaliser (as R11)
        self.cmd_v = float(c10['episode']['v'])

    # ------------------------------------------------------------------ reset
    def reset(self, st):
        super().reset(st)
        self.toe_w = [None, None]
        self.toe_floor = self.floor
        self.pen13 = {'slip': 0.0, 'drag': 0.0, 'splay': 0.0, 'transfer': 0.0, 'abs_xt': 0.0, 'still': 0.0, 'sym': 0.0, 'impact': 0.0}
        self.pay13 = {'speed': 0.0, 'clear_bonus': 0.0, 'step': 0.0}
        self.bonus_pending = []
        self.step_pending = None
        self.gaps = [[], []]
        self.xh = [0.0]
        self.abs_xt_sum, self.head_sum, self.n13 = 0.0, 0.0, 0
        self.slip_sp = []

    # ------------------------------------------------------------------ helpers
    def _slip_cost(self, st):
        S = self.v13.get({'speed': 'speed13', 'clearance': 'clear13', 'step_length': 'step13'}.get(self.obj, '_'), {}).get('slip')
        loads = np.asarray(st['loads'], float)
        vel = np.asarray(st['sole_v'], float)
        sp = [float(np.linalg.norm(vel[f, :2])) for f in range(2) if loads[f] >= 0.5]
        if not sp:
            return 0.0
        s = 1000 * max(sp)
        self.slip_sp.append(s)
        if not S:
            return 0.0
        p = S['w'] * c2(s, S['free_mmps'], S['full_mmps'])
        self.pen13['slip'] -= p
        return -p

    # ------------------------------------------------------------------ tick
    def tick(self, st):
        U = [float(st['swing_u'][f]) for f in range(2)]
        tz = np.asarray(st.get('toe_z', st['sole_z']), float) - self.toe_floor
        for f in range(2):                                  # toe peak per expected swing (same window as R11)
            if self.Cc['u_lo'] <= U[f] <= self.Cc['u_hi']:
                self.toe_w[f] = float(tz[f]) if self.toe_w[f] is None else max(self.toe_w[f], float(tz[f]))
        n_td0 = len(self.tds)
        out = super().tick(st)
        ev = 0.0
        t = float(st['t'])
        self.n13 += 1
        self.abs_xt_sum += abs(self.y)
        self.head_sum += abs(float(st['head_deg']))
        self.xh.append(self.x)
        if len(self.xh) > self.Ws + 1:
            self.xh.pop(0)
        v_stride = (self.xh[-1] - self.xh[0]) / (max(len(self.xh) - 1, 1) * self.dt)
        ramp = float(st.get('ramp', 1.0))
        ev += self._slip_cost(st)
        if len(self.tds) > n_td0 and self.bonus_pending:    # clearance bonus: the walk reached the next touchdown
            b = self.v13['clear13']['bonus_w'] * self.kT
            ev += b * len(self.bonus_pending)
            self.pay13['clear_bonus'] += b * len(self.bonus_pending)
            self.bonus_pending = []
        if self.obj == 'straight':
            S = self.v13['straight13']
            p = S['w_abs'] * c2(abs(self.y), S['abs_free_m'], S['abs_free_m'] + S['abs_scale_m'])
            self.pen13['abs_xt'] -= p
            ev -= p
            if len(self.xh) > self.Ws and t > 1.0:
                exp = S['still_frac'] * self.cal['v_ss_0p025'] * ramp
                q = 1.0 if exp <= 1e-6 else min(1.0, max(0.0, v_stride) / exp)
                p = S['w_still'] * (1.0 - q)
                self.pen13['still'] -= p
                ev -= p
        if self.obj == 'speed':
            S = self.v13['speed13']
            vt = self.v_target(self.cmd_v) * min(1.0, float(st.get('v_cmd', self.cmd_v)) / max(self.cmd_v, 1e-6))
            if len(self.xh) > self.Ws and vt > 1e-6:
                r = S['w'] * min(1.0, max(0.0, v_stride) / vt)
                self.pay13['speed'] += r
                ev += r
        out['event'] += ev
        return out

    def v_target(self, c):
        S = self.v13.get('speed13', {'gain_at_cap': 0.5})
        v0 = self.cal['v_ss_0p025'] if self.cal else 0.08
        return v0 * (1.0 + S.get('gain_at_cap', 0.5) * (c - 0.025) / (0.065 - 0.025))

    # ------------------------------------------------------------------ swings
    def _close(self, w):
        f = w['foot']
        h_toe = max(0.0, self.toe_w[f]) if self.toe_w[f] is not None else 0.0
        self.toe_w[f] = None
        h_foot = max(0.0, w['peak'])
        if self.obj == 'clearance':
            w = dict(w, peak=h_toe)                         # the R11 height credit uses the TOE peak against the fixed 40 mm target
        ev = super()._close(w)
        rec = self.swings[-1]
        rec['h_toe'], rec['h_foot'] = h_toe, h_foot
        if w['toe_after_peak_t'] is not None and self.obj in ('clearance', 'step_length'):
            k = 'clear13' if self.obj == 'clearance' else 'step13'
            p = self.v13[k]['drag_w'] * self.kT
            self.pen13['drag'] -= p
            ev -= p
        return ev

    def _resolve(self, f, g, kind):
        rec = self.pend[f]
        ev = super()._resolve(f, g, kind)
        if self.obj == 'clearance' and kind == 'forward step' and rec.get('h_toe', 0.0) >= self.v13['clear13']['target_m'] - 1e-9:
            self.bonus_pending.append(rec)
        return ev

    # ------------------------------------------------------------------ touchdowns
    def _score(self, td):
        rs, ru = super()._score(td)
        f = int(td['foot'])
        ok = bool(td['alt']) and td['max_load'] >= 0.5
        if ok and self.obj == 'width':
            W = self.Cw
            Sp = W['splay']
            if td.get('width_ratio', 0.0) > W['hi_frac'] and td.get('lean_dev_deg', 0.0) > W['lean']['free_deg']:
                p = Sp['w'] * self.kT
                self.pen13['splay'] -= p
                rs -= p
        if self.obj == 'step_length':
            S = self.v13['step13']
            if self.step_pending is not None and ok:         # pay the previous landing if the torso kept progressing
                prev = self.step_pending
                if td['x_td'] - prev['x_td'] >= S['progress_frac'] * max(prev['gap'], 0.0):
                    r = S['w'] * self.kT * prev['credit']
                    self.pay13['step'] += r
                    rs += r
                self.step_pending = None
            if ok:
                g0 = self.cal['gap_median_m']
                cr = float(np.clip((td['gap'] - g0) / max((S['target_gain'] - 1.0) * g0, 1e-4), 0.0, 1.0)) if td.get('clean_step') else 0.0
                td['step_credit'] = cr
                self.step_pending = {'x_td': td['x_td'], 'gap': td['gap'], 'credit': cr}
                if td.get('clean_step'):
                    self.gaps[f].append(td['gap'])
                if len(self.gaps[0]) >= 2 and len(self.gaps[1]) >= 2:
                    mL, mR = float(np.mean(self.gaps[0][-6:])), float(np.mean(self.gaps[1][-6:]))
                    m = max(0.5 * (mL + mR), 1e-4)
                    p = S['sym_w'] * self.kT * min(1.0, abs(mL - mR) / (S['sym_full_frac'] * m))
                    self.pen13['sym'] -= p
                    rs -= p
                I = S['impact']
                p = I['w'] * self.kT * min(1.0, max(0.0, (td['max_load'] - I['free_bw']) / (I['full_bw'] - I['free_bw'])))
                self.pen13['impact'] -= p
                rs -= p
        return rs, ru

    # ------------------------------------------------------------------ end of walk
    def finish(self):
        r = super().finish()
        if self.obj == 'width' and self.dm_vals:
            S = self.Cw['transfer']
            ref = self.v13['reference']['dm_absmean_deg']
            dm = float(np.mean(np.abs(self.dm_vals)))
            short = max(0.0, S['min_frac_of_reference'] * ref - dm) / max(S['min_frac_of_reference'] * ref, 1e-6)
            p = S['w'] * self.T * min(1.0, short)
            self.pen13['transfer'] -= p
            r -= p
        return r

    def stop_charge(self):
        ch = super().stop_charge()
        rem = max(0, self.T - self.n_ticks)
        if self.obj == 'straight':
            S = self.v13['straight13']
            x = (S['w_abs'] + S['w_still']) * rem
            ch -= x
            self.pen['stop_charge'] -= x
        return ch

    def summary(self):
        out = super().summary()
        out.update({f'r13_pen_{k}': v for k, v in self.pen13.items()})
        out.update({f'r13_pay_{k}': v for k, v in self.pay13.items()})
        out['abs_xt_mean_m'] = self.abs_xt_sum / max(self.n13, 1)
        out['head_absmean_deg'] = self.head_sum / max(self.n13, 1)
        out['slip_p90_mmps'] = float(np.percentile(self.slip_sp, 90)) if self.slip_sp else float('nan')
        out['cmd_v'] = self.cmd_v
        out['objective'] = self.obj
        return out
