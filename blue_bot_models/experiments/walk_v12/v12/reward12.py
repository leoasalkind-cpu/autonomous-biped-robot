"""V12 objective R12 = V11's R11 (walking objective, clearance with landing gate, stance-foot term, straightness, touchdown width + lean) with
the V12 alignment bands from the block, PLUS the through-stance COMMON-MODE leg lean on double-support ticks:
    d_f  = frontal-plane hip-to-sole angle of leg f - the same leg's angle on the settled crouch (outward +; foot 0 = physical left)
    cm   = (d_L + d_R) / 2   (both inward = V-legs / collapse; both outward = splay)      dm = (d_L - d_R) / 2  (torso over one foot: FREE)
    P_cm = -cm.w * min(1, ((|cm| - free) / (full - free))^2)  per double-support tick (both feet >= ds_min_load_bw, both soles < ds_max_z_mm)
A pure scorer (simulation truth or synthetic states). Also logs per-leg stance lean (loaded single support) and the common / differential
statistics for the report. Walking stop: the remaining common-mode penalty at its maximum (double-support share so far) joins R11's charge.
"""
import numpy as np

from reward11 import R11, frontal_angle


class R12(R11):
    def __init__(self, c10, dt=0.02, period=0.5135092091068567):
        super().__init__(c10, dt, period)
        self.CM = self.Cw.get('cm', {'w': 0.0, 'free_deg': 3.0, 'full_deg': 10.0, 'ds_min_load_bw': 0.2, 'ds_max_z_mm': 3.0})

    def reset(self, st):
        super().reset(st)
        self.pen['cm'] = 0.0
        self.cm_vals, self.dm_vals = [], []
        self.stance_lean = [[], []]
        self.ds_ticks = 0

    def tick(self, st):
        out = super().tick(st)
        if 'hip3' not in st:
            return out
        loads = np.asarray(st['loads'], float)
        z = np.asarray(st['sole_z'], float) - self.floor
        yaw = float(st['yaw'])
        d = [frontal_angle(st['hip3'], st['sole3'], yaw, f) - self.lean0[f] for f in (0, 1)]
        for f in (0, 1):                                                  # loaded single support: per-leg stance lean (logged)
            if loads[f] >= 0.5 and loads[1 - f] < self.CM['ds_min_load_bw'] and z[f] < self.CM['ds_max_z_mm'] / 1000:
                self.stance_lean[f].append(d[f])
        if min(loads) >= self.CM['ds_min_load_bw'] and max(z) < self.CM['ds_max_z_mm'] / 1000:
            self.ds_ticks += 1
            cm, dm = 0.5 * (d[0] + d[1]), 0.5 * (d[0] - d[1])
            self.cm_vals.append(cm)
            self.dm_vals.append(dm)
            if 'width' in self.terms and self.CM['w'] > 0:
                c = min(1.0, (max(0.0, abs(cm) - self.CM['free_deg']) / (self.CM['full_deg'] - self.CM['free_deg'])) ** 2)
                p = self.CM['w'] * c
                self.pen['cm'] -= p
                out['event'] += -p
                out['pen'] = out.get('pen', 0.0) - p
        return out

    def stop_charge(self):
        ch = super().stop_charge()
        if 'width' in self.terms and self.CM['w'] > 0:
            rem = max(0, self.T - self.n_ticks)
            frac = self.ds_ticks / self.n_ticks if self.n_ticks > 20 else 0.2
            x = self.CM['w'] * frac * rem
            ch -= x
            self.pen['stop_charge'] -= x
        return ch

    def summary(self):
        out = super().summary()
        cm = np.array(self.cm_vals) if self.cm_vals else np.array([np.nan])
        dm = np.array(self.dm_vals) if self.dm_vals else np.array([np.nan])
        out['r12_pen_cm'] = self.pen['cm']
        out['cm_lean_mean_deg'] = float(np.nanmean(cm))
        out['cm_lean_absmean_deg'] = float(np.nanmean(np.abs(cm)))
        out['cm_lean_p90_deg'] = float(np.nanpercentile(np.abs(cm), 90)) if self.cm_vals else float('nan')
        out['dm_lean_absmean_deg'] = float(np.nanmean(np.abs(dm)))
        out['ds_ticks'] = self.ds_ticks
        for f in (0, 1):
            s = self.stance_lean[f]
            out[f'stance_lean_mean_deg_{f}'] = float(np.mean(s)) if s else float('nan')
            out[f'stance_lean_absmean_deg_{f}'] = float(np.mean(np.abs(s))) if s else float('nan')
        return out
