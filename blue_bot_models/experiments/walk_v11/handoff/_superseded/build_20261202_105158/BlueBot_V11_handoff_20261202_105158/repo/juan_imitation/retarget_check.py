#!/usr/bin/env python3
"""Preliminary retargeting feasibility: Juan demonstrations (out/demos) -> Blue Bot joint angles, kinematics only (no
physics). Read-only; writes out/retarget_check.json.   .venv/bin/python juan_imitation/retarget_check.py

Both robots: hip pitch + = leg swings back, knee + = bends, ankle + = toes down; legs straight = 0, so in the leg's
sagittal plane foot (x forward, z up) relative to the hip-pitch axis = (-L1 sin h - L2 sin(h+k), -(L1 cos h + L2 cos(h+k)))
and the sole pitch = h + k + a. Lengths from kinematics.json (Juan 100 / 100 mm, Blue Bot 83.3 / 101.5 mm).
Methods:
  copy        Blue Bot angles = Juan angles
  ik_scaled   foot position x leg-length ratio, sole pitch preserved, two-link IK
  ik_home     like ik_scaled but excursions are taken around EACH robot's own home crouch (Blue Bot keeps its verified
              -12 / 24 / -12 crouch), then joints are CLAMPED to Blue Bot's walking windows; the ankle clamp shows up as
              sole-pitch error, the others as foot-position error
  ik_home_slow  ik_home with the forward excursions scaled to Blue Bot's walking speed (0.05 m/s vs Juan's demo speed)
Blue Bot limits: the deploy walking windows (motor.MotionWindows: training limits - 2 deg, ankles >= -19.8 deg).
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
K = json.loads((HERE / 'out' / 'kinematics.json').read_text())
J1, J2 = [K['juan']['legs']['left'][k] / 1000 for k in ('thigh_mm', 'shin_mm')]
B1, B2 = [K['blue_bot']['legs']['left'][k] / 1000 for k in ('thigh_mm', 'shin_mm')]
S = (B1 + B2) / (J1 + J2)
# Blue Bot walking windows (deg), physical joint order L roll, L pitch, L knee, L ankle, R ... (deploy MotionWindows)
WIN = {'hip_pitch': (-61.0, 76.8), 'knee': (2.2, 65.5), 'ankle': (-19.7, 19.0)}
ROLL_WIN = {'left': (-64.1, 11.3), 'right': (-11.3, 64.1)}   # sign convention differs per side: checked as |roll| <= 11 deg inward
BB_HOME = np.radians([-12.0, 24.0, -12.0])
JU_HOME = np.radians([-22.92, 45.84, -22.92])
DEMOS = ['juan_v200_s0_nom', 'juan_v300_s0_nom', 'juan_v200_s1_rand', 'juan_v200_s2_rand']


def fk(h, k, L1, L2):
    return np.stack([-L1 * np.sin(h) - L2 * np.sin(h + k), -(L1 * np.cos(h) + L2 * np.cos(h + k))], -1)


def ik(x, z, L1, L2):
    """two-link IK, knee bent forward (k >= 0). Returns h, k, reach_ok."""
    r = np.hypot(x, z)
    c = np.clip((r ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2), -1, 1)
    k = np.arccos(c)
    ok = r <= (L1 + L2) * 0.999
    # foot = -L1 (sin h, cos h) - L2 (sin(h+k), cos(h+k)) -> angle of the foot vector from straight down
    alpha = np.arctan2(-x, -z)                                  # = h + beta
    beta = np.arctan2(L2 * np.sin(k), L1 + L2 * np.cos(k))
    return alpha - beta, k, ok


def check(name, h, k, a, fpos_err=None, pitch_err=None, n_frames=None):
    hd, kd, ad = np.degrees(h), np.degrees(k), np.degrees(a)
    viol = {'hip_pitch': float(np.mean((hd < WIN['hip_pitch'][0]) | (hd > WIN['hip_pitch'][1]))),
            'knee': float(np.mean((kd < WIN['knee'][0]) | (kd > WIN['knee'][1]))),
            'ankle': float(np.mean((ad < WIN['ankle'][0]) | (ad > WIN['ankle'][1])))}
    out = {'method': name, 'violation_share': viol,
           'range_deg': {'hip_pitch': [float(hd.min()), float(hd.max())], 'knee': [float(kd.min()), float(kd.max())],
                         'ankle': [float(ad.min()), float(ad.max())]}}
    if fpos_err is not None:
        out['foot_pos_err_mm'] = {'p95': float(np.percentile(fpos_err, 95)), 'max': float(fpos_err.max())}
    if pitch_err is not None:
        out['sole_pitch_err_deg'] = {'p95': float(np.percentile(pitch_err, 95)), 'max': float(pitch_err.max()),
                                     'share_gt_5deg': float(np.mean(pitch_err > 5))}
    return out


def main():
    J = {d: np.load(HERE / 'out' / 'demos' / f'{d}.npz') for d in DEMOS}
    summ = json.loads((HERE / 'out' / 'demos_summary.json').read_text())
    res = {'scale_leg_length': S, 'per_demo': {}}
    for d, A in J.items():
        sp = next(x['speed_mps'] for x in summ if x['name'] == d)
        q = A['q']                                               # (T, 8) Juan order L roll, pitch, knee, ankle, R ...
        legs = [(q[:, 1], q[:, 2], q[:, 3]), (q[:, 5], q[:, 6], q[:, 7])]
        h = np.concatenate([l[0] for l in legs]); k = np.concatenate([l[1] for l in legs]); a = np.concatenate([l[2] for l in legs])
        roll = np.degrees(np.concatenate([q[:, 0], -q[:, 4]]))   # + = outward for both legs (Juan convention)
        rows = [check('copy', h, k, a)]
        P = fk(h, k, J1, J2)
        phi = h + k + a                                          # sole pitch, + = toes down
        # ik_scaled
        hs, ks, ok = ik(S * P[:, 0], S * P[:, 1], B1, B2)
        rows.append(check('ik_scaled', hs, ks, phi - hs - ks))
        rows[-1]['unreachable_share'] = float(np.mean(~ok))
        # ik_home (+ slow variant)
        Pj0, Pb0 = fk(*JU_HOME[:2], J1, J2), fk(*BB_HOME[:2], B1, B2)
        for nm, fx in (('ik_home', 1.0), ('ik_home_slow', min(1.0, 0.05 / max(sp, 1e-3)))):
            tgt = Pb0 + S * (P - Pj0) * np.array([fx, 1.0])
            hh, kk, ok = ik(tgt[:, 0], tgt[:, 1], B1, B2)
            aa = phi - hh - kk
            hc = np.radians(np.clip(np.degrees(hh), *WIN['hip_pitch']))
            kc = np.radians(np.clip(np.degrees(kk), *WIN['knee']))
            ac = np.radians(np.clip(np.degrees(aa), *WIN['ankle']))
            perr = 1000 * np.linalg.norm(fk(hc, kc, B1, B2) - tgt, axis=1)
            pitch_err = np.abs(np.degrees((hc + kc + ac) - phi))
            r = check(nm + ' (before clamp)', hh, kk, aa)
            r['unreachable_share'] = float(np.mean(~ok))
            rows.append(r)
            rows.append(check(nm + ' (clamped)', hc, kc, ac, perr, pitch_err))
            rows[-1]['forward_scale'] = fx
        res['per_demo'][d] = {'speed_mps': sp, 'roll_outward_deg': [float(roll.min()), float(roll.max())],
                              'juan_sole_pitch_deg': [float(np.degrees(phi).min()), float(np.degrees(phi).max())],
                              'juan_foot_excursion_mm': {'x': [float(1000 * P[:, 0].min()), float(1000 * P[:, 0].max())],
                                                         'z': [float(1000 * P[:, 1].min()), float(1000 * P[:, 1].max())]},
                              'methods': rows}
        print(f'== {d} ({sp:.2f} m/s): Juan sole pitch {np.degrees(phi).min():+.0f}..{np.degrees(phi).max():+.0f} deg, '
              f'hip roll outward {roll.min():+.0f}..{roll.max():+.0f} deg')
        for r in rows:
            v = r['violation_share']
            extra = ''
            if 'sole_pitch_err_deg' in r:
                extra = (f"  sole-pitch err p95 {r['sole_pitch_err_deg']['p95']:.1f} deg (>5 deg {100 * r['sole_pitch_err_deg']['share_gt_5deg']:.0f} %), "
                         f"foot pos err p95 {r['foot_pos_err_mm']['p95']:.1f} mm")
            print(f"   {r['method']:28s} outside window: hip {100 * v['hip_pitch']:4.0f} %  knee {100 * v['knee']:4.0f} %  ankle {100 * v['ankle']:4.0f} %"
                  f"   ankle {r['range_deg']['ankle'][0]:+.0f}..{r['range_deg']['ankle'][1]:+.0f}  knee {r['range_deg']['knee'][0]:+.0f}..{r['range_deg']['knee'][1]:+.0f}{extra}")
    (HERE / 'out' / 'retarget_check.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
