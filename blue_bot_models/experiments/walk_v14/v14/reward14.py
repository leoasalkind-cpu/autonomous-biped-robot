"""V14 objective R14 = R13 (the lane's V13 objective, unchanged) + V14 terms (config14 balance / lanes.<lane>.v14). A pure scorer fed one state per
20 ms tick (simulation truth); never a policy input. Every V14 measurement is logged for every lane and for evaluation (lane None); only the
lane's own terms are charged / paid.

  balance (both lanes)  forward pitch above the parent's natural lean; sustained lean; continued forward rotation near the tilt limit
  A_straight            clean forward-step landings paid for approaching the reference (unchanged CL clearance walker) toe clearance of that foot,
                        weaker foot x (1 + weak.w)
  B_clearance           the V13 40 mm clearance objective + weaker-foot graded payment + landing impact cost + keep-moving cost
Foot 0 = physical left."""
import numpy as np

from reward13 import R13, c2


class R14(R13):
    def __init__(self, c10, dt=0.02, period=0.5135092091068567):
        super().__init__(c10, dt, period)
        self.v14 = c10.get('v14', {})
        self.lane = self.v14.get('lane')
        self.B = self.v14['balance']
        self.L = self.v14.get('lane_cfg', {})

    def reset(self, st):
        super().reset(st)
        self.pen14 = {'pitch': 0.0, 'sustain': 0.0, 'rate': 0.0, 'impact': 0.0, 'still': 0.0}
        self.pay14 = {'clear_ref': 0.0, 'weak_clear': 0.0}
        self.toe_hist = [[], []]
        self.above_s = 0.0
        self.pitch_max = -1e9
        self.pitch_sum, self.pitch_n, self.above_free_s = 0.0, 0, 0.0
        self.xh14 = [0.0]

    # ------------------------------------------------------------------ helpers
    def weaker(self):
        a, b = self.toe_hist
        if len(a) < 2 or len(b) < 2:
            return None
        ma, mb = float(np.mean(a[-6:])), float(np.mean(b[-6:]))
        return 0 if ma < mb else 1

    # ------------------------------------------------------------------ tick
    def tick(self, st):
        out = super().tick(st)
        ev = 0.0
        B = self.B
        p = float(st.get('pitch_abs', 0.0))
        rate = float(st.get('pitch_rate_dps', 0.0))
        t = float(st['t'])
        self.pitch_max = max(self.pitch_max, p)
        self.pitch_sum += p
        self.pitch_n += 1
        free = B['pitch_free_deg']
        if p > free:
            self.above_s += self.dt
            self.above_free_s += self.dt
        else:
            self.above_s = 0.0
        if self.lane is not None:
            c = B['w_pitch'] * c2(p, free, B['pitch_full_deg'])
            self.pen14['pitch'] -= c
            ev -= c
            if self.above_s > B['sustain_s']:
                self.pen14['sustain'] -= B['w_sustain']
                ev -= B['w_sustain']
            if p > B['rate_gate_deg'] and rate > 0:
                c = B['w_rate'] * c2(rate, B['rate_free_dps'], B['rate_full_dps'])
                self.pen14['rate'] -= c
                ev -= c
        if self.lane == 'B_clearance':
            S = self.L['still']
            self.xh14.append(self.x)
            if len(self.xh14) > self.Ws + 1:
                self.xh14.pop(0)
            if len(self.xh14) > self.Ws and t > 1.0:
                v = (self.xh14[-1] - self.xh14[0]) / (max(len(self.xh14) - 1, 1) * self.dt)
                exp = S['frac'] * self.v14['v_ss_parent'] * float(st.get('ramp', 1.0))
                q = 1.0 if exp <= 1e-6 else min(1.0, max(0.0, v) / exp)
                c = S['w'] * (1.0 - q)
                self.pen14['still'] -= c
                ev -= c
        out['event'] += ev
        return out

    # ------------------------------------------------------------------ swings / landings
    def _close(self, w):
        ev = super()._close(w)
        rec = self.swings[-1]
        self.toe_hist[int(w['foot'])].append(rec['h_toe'])
        return ev

    def _resolve(self, f, g, kind):
        rec = self.pend[f]
        h = (rec or {}).get('h_toe', 0.0) if rec else 0.0
        ev = super()._resolve(f, g, kind)
        if kind != 'forward step' or rec is None:
            return ev
        wk = self.weaker()
        if self.lane == 'A_straight':
            ref = self.v14['clear_ref_m'][f]
            mult = 1.0 + (self.v14.get('weak_w', 0.5) if wk == f else 0.0)
            r = self.L['clear_ref']['w'] * self.kT * min(1.0, h / max(ref, 1e-4)) * mult
            self.pay14['clear_ref'] += r
            ev += r
        if self.lane == 'B_clearance' and wk == f:
            r = self.L['weak_clear']['w'] * self.kT * min(1.0, h / max(self.H, 1e-4))
            self.pay14['weak_clear'] += r
            ev += r
        return ev

    def _score(self, td):
        rs, ru = super()._score(td)
        if self.lane == 'B_clearance' and bool(td['alt']) and td['max_load'] >= 0.5:
            I = self.L['impact']
            p = I['w'] * self.kT * min(1.0, max(0.0, (td['max_load'] - I['free_bw']) / (I['full_bw'] - I['free_bw'])))
            self.pen14['impact'] -= p
            rs -= p
        return rs, ru

    def summary(self):
        out = super().summary()
        out.update({f'r14_pen_{k}': v for k, v in self.pen14.items()})
        out.update({f'r14_pay_{k}': v for k, v in self.pay14.items()})
        out['pitch_max_deg'] = self.pitch_max if self.pitch_n else float('nan')
        out['pitch_mean_deg'] = self.pitch_sum / max(self.pitch_n, 1)
        out['pitch_above_free_s'] = self.above_free_s
        out['pitch_free_deg'] = self.B['pitch_free_deg']
        out['lane'] = self.lane
        return out
