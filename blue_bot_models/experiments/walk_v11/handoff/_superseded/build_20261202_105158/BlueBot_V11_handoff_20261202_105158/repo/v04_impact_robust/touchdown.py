"""Physics-rate touchdown monitor (shared by the V04 training env and the V04 evaluator, so both measure the same thing).

Fed once per physics sub-step with the two feet's vertical ground force (in body weights) and, optionally, the feet's
vertical speed [m/s]. Read-only: it never touches the simulation.

TOUCHDOWN of leg L: L unloaded (< 0.02 BW) for >= 30 ms, then its force exceeds 0.05 BW. The event stays open for 80 ms:
  peak_bw    max 5 ms moving-average force of L (the same filter as env_v2's 3 BW 'broke' stop)
  ds_ms      double support = time until the OTHER foot unloads (< 0.02 BW); None if it is still loaded after 80 ms
  vz_mm_s    L's mean vertical speed over the 10 ms before contact (negative = downward)
Thresholds are the GaitTracker's (unload 0.02 BW, load 0.05 / 0.10 BW) and env_v2's impact filter (5 ms).
Diagnosis behind it: v04_impact_robust/results/diag_touchdown*.json, cost_calibration.txt.
"""
from collections import deque

import numpy as np

UNLOAD, CONTACT = 0.02, 0.05
MIN_AIR_S, WINDOW_S, FILTER_S, PRE_S = 0.030, 0.080, 0.005, 0.010


def foot_vz(env, F, out):
    """vertical speed [m/s] of each AIRBORNE foot's sole centre (the only time the descent signal uses it); 0 otherwise.
    One mj_objectVelocity per airborne foot (cheaper than env.soles()'s corner search at every physics sub-step)."""
    import mujoco
    m, d = env.model, env.data
    if not hasattr(env, '_td_sole'):
        env._td_sole = [next(g for g in gs if 'sole' in m.geom(g).name) for gs in env.foot_geoms]
        env._td_v6 = np.zeros(6)
    for leg in (0, 1):
        if F[leg] < CONTACT:
            b = env.foot_bodies[leg]
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, b, env._td_v6, 0)
            out[leg] = env._td_v6[5] + np.cross(env._td_v6[:3], d.geom_xpos[env._td_sole[leg]] - d.xpos[b])[2]
        else:
            out[leg] = 0.0
    return out


class TouchdownMonitor:
    def __init__(self, h):
        self.h = float(h)
        self.n_air, self.n_win = int(round(MIN_AIR_S / h)), int(round(WINDOW_S / h))
        self.n_f, self.n_pre = max(1, int(round(FILTER_S / h))), max(1, int(round(PRE_S / h)))
        self.reset()

    def reset(self):
        self.air = [0, 0]
        self.fbuf = [deque(maxlen=self.n_f), deque(maxlen=self.n_f)]
        self.vbuf = [deque(maxlen=self.n_pre), deque(maxlen=self.n_pre)]
        self.open, self.k = [], 0

    def feed(self, F, vz=None):
        """F: (2,) force [BW]; vz: (2,) vertical foot speed [m/s] or None. Returns the events CLOSED at this sub-step."""
        closed = []
        self.k += 1
        for leg in (0, 1):
            self.fbuf[leg].append(float(F[leg]))
            if vz is not None:
                self.vbuf[leg].append(float(vz[leg]))
        for e in self.open:
            L, O = e['leg'], 1 - e['leg']
            e['age'] += 1
            e['peak_bw'] = max(e['peak_bw'], float(np.mean(self.fbuf[L])))
            if e['ds_ms'] is None and F[O] < UNLOAD:
                e['ds_ms'] = 1000.0 * e['age'] * self.h
            if e['age'] >= self.n_win:
                closed.append(e)
        if closed:
            self.open = [e for e in self.open if e['age'] < self.n_win]
        for leg in (0, 1):
            if F[leg] < UNLOAD:
                self.air[leg] += 1
            elif F[leg] >= CONTACT:
                if self.air[leg] >= self.n_air:
                    vz_pre = 1000.0 * float(np.mean(self.vbuf[leg])) if self.vbuf[leg] else float('nan')
                    self.open.append({'leg': leg, 'k': self.k, 'age': 0, 'peak_bw': float(np.mean(self.fbuf[leg])), 'ds_ms': None,
                                      'vz_mm_s': vz_pre, 'air_ms': 1000.0 * self.air[leg] * self.h})
                self.air[leg] = 0
        return closed

    def flush(self):
        """events still open (episode ended inside their window), returned as they are."""
        out, self.open = self.open, []
        return out


def costs(e, p):
    """V04 per-touchdown costs (>= 0) for one closed event e, parameters p (V04 dict). Calibrated on 9,302 touchdowns:
    hard    quadratic ramp of the filtered peak from hard_lo_bw (2.0) to hard_hi_bw (3.0 = the stop). Fires on 18 % of
            good (< 2.5 BW) touchdowns, mostly small; the existing > 1.5 BW penalty fires on 68 % of them (a tax, not a
            discriminator) and is left unchanged.
    transfer  linear ramp for double support below ds_min_ms (40): within Juan 500K, touchdowns with DS < 30 ms are hard
            13.2 % of the time vs 2.2 % with DS >= 40 ms (AUC 0.70). No reward for DS beyond 40 ms (no shuffling incentive).
    descent  sole descent speed above vz_free (350 mm/s): weak signal (AUC 0.58, relative risk ~2.5), so a small weight."""
    hard = float(np.clip((e['peak_bw'] - p['hard_lo_bw']) / (p['hard_hi_bw'] - p['hard_lo_bw']), 0.0, 1.0)) ** 2
    ds = e['ds_ms']
    transfer = 0.0 if ds is None else float(np.clip((p['ds_min_ms'] - ds) / p['ds_min_ms'], 0.0, 1.0))
    vz = e.get('vz_mm_s', float('nan'))
    descent = float(np.clip((-vz - p['vz_free_mm_s']) / p['vz_scale_mm_s'], 0.0, 1.0)) if np.isfinite(vz) else 0.0
    return {'hard': p['w_hard'] * hard, 'transfer': p['w_transfer'] * transfer, 'descent': p['w_descent'] * descent}
