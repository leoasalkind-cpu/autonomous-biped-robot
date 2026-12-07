#!/usr/bin/env python3
"""Juan's steady walking cycle in TASK SPACE, from the recorded demonstrations (out/demos; the 0.1 m/s slide excluded).
Writes out/juan_cycle.json.   .venv/bin/python juan_imitation/juan_cycle.py

Per gait phase phi in [0, 1) (phi = 0 at LEFT touchdown; right leg = left shifted by 0.5, averaged = mirror symmetric):
  X(phi)  fore-aft foot position relative to the hip-pitch axis, normalised: +0.5 at touchdown -> -0.5 at lift-off
  Z(phi)  sole height above the floor (world), relative to stance, normalised to 1 at the swing peak (lift shape)
  bob(phi) stance-leg hip height variation relative to the cycle mean, divided by Juan's leg length (200 mm)
  contact(phi) share of cycles in stance (force >= 10 % BW) -> duty factor / swing fraction
  com_lat(phi) CoM lateral position between the feet: -1 = over the left foot, +1 = over the right foot
  roll(phi), pitch(phi) torso (deg)
Foot positions use Juan's sagittal joint FK (thigh 100 / shin 100 mm): the foot path relative to the body, not angles.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS = ['juan_v200_s0_nom', 'juan_v300_s0_nom', 'juan_v200_s1_rand', 'juan_v200_s2_rand']
L1 = L2 = 0.100
N = 100


def fk(h, k):
    return -L1 * np.sin(h) - L2 * np.sin(h + k), -(L1 * np.cos(h) + L2 * np.cos(h + k))


def cycles(A, dt=0.02):
    W = float(A['weight_N'])
    F = A['force'] >= 0.1 * W
    t = A['t']
    q = A['q']
    xs, zs = zip(*[fk(q[:, 1 + 4 * leg], q[:, 2 + 4 * leg]) for leg in (0, 1)])
    x, z = np.stack(xs, 1), np.stack(zs, 1)                     # (T, 2) foot rel. hip, + forward / z negative down
    yaw = A['rpy'][:, 2]
    lat = lambda p: -np.sin(yaw) * p[..., 0] + np.cos(yaw) * p[..., 1]
    fl, fr = lat(A['foot'][:, 0, :2]), lat(A['foot'][:, 1, :2])
    cl = lat(A['com'][:, :2])
    com_lat = np.clip((cl - 0.5 * (fl + fr)) / np.maximum(0.5 * np.abs(fr - fl), 1e-3) * np.sign(fr - fl), -2, 2)
    h = A['sole'][:, :, 2] - np.min(A['sole'][:20, :, 2])    # sole height above the floor (ground-relative lift)
    td = [k for k in range(1, len(t)) if F[k, 0] and not F[k - 1, 0] and t[k] > 1.5]
    out = []
    for a, b in zip(td, td[1:]):
        if not 0.3 <= (b - a) * dt <= 1.2:
            continue
        idx = np.linspace(a, b, N, endpoint=False)
        ip = lambda v: np.interp(idx, np.arange(len(v)), v)
        out.append({'period': (b - a) * dt, 'x': np.stack([ip(x[:, 0]), ip(x[:, 1])], 1), 'z': np.stack([ip(z[:, 0]), ip(z[:, 1])], 1), 'h': np.stack([ip(h[:, 0]), ip(h[:, 1])], 1),
                    'c': np.stack([ip(F[:, 0].astype(float)), ip(F[:, 1].astype(float))], 1), 'com_lat': ip(com_lat),
                    'roll': ip(np.degrees(A['rpy'][:, 0])), 'pitch': ip(np.degrees(A['rpy'][:, 1]))})
    return out


def main():
    C = []
    for d in DEMOS:
        c = cycles(np.load(HERE / 'out' / 'demos' / f'{d}.npz'))
        C += c
        print(f'{d}: {len(c)} steady cycles, period {np.mean([x["period"] for x in c]):.3f} s')
    sh = lambda v: np.roll(v, -N // 2)                        # right leg shifted by half a cycle = left-leg timing
    x = np.mean([0.5 * (c['x'][:, 0] + sh(c['x'][:, 1])) for c in C], 0)
    z = np.mean([0.5 * (c['z'][:, 0] + sh(c['z'][:, 1])) for c in C], 0)
    hh = np.mean([0.5 * (c['h'][:, 0] + sh(c['h'][:, 1])) for c in C], 0)
    con = np.mean([0.5 * (c['c'][:, 0] + sh(c['c'][:, 1])) for c in C], 0)
    stance = con >= 0.5
    lo = int(np.argmax(~stance))                              # first swing sample = lift-off (phi = 0 is touchdown)
    x_td, x_lo = x[0], x[lo - 1]
    X = (x - 0.5 * (x_td + x_lo)) / (x_td - x_lo)
    zst = np.mean(z[stance])
    hst = np.mean(hh[stance])
    Z = np.clip((hh - hst) / (hh[~stance].max() - hst), 0, None) * (~stance)
    # stance-leg hip height (= -z of the stance foot) variation: bob of the body over the stance foot
    bob = -(z - zst) * stance / (L1 + L2)
    swing_frac = float(np.mean(~stance))
    com = np.mean([0.5 * (c['com_lat'] - sh(c['com_lat'])) for c in C], 0)   # mirror average: + = over the RIGHT foot
    roll = np.mean([0.5 * (c['roll'] - sh(c['roll'])) for c in C], 0)
    pitch = np.mean([0.5 * (c['pitch'] + sh(c['pitch'])) for c in C], 0)
    mid_swing = (lo + 0.5 * (N - lo)) / N                     # left mid-swing phase in Juan's cycle
    com_peak = float(np.argmax(com) / N)                      # CoM furthest over the RIGHT (stance) foot
    out = {'n_cycles': len(C), 'period_s': float(np.mean([c['period'] for c in C])), 'swing_frac': swing_frac,
           'liftoff_phase': lo / N, 'left_mid_swing_phase': mid_swing,
           'com_over_stance_peak_lag': float((com_peak - mid_swing + 0.5) % 1.0 - 0.5),
           'com_lat_amp': float(0.5 * np.ptp(com)), 'stance_travel_mm': float(1000 * (x_td - x_lo)),
           'swing_peak_mm': float(1000 * (hh[~stance].max() - hst)), 'lift_peak_u': float((np.argmax(Z) - lo) / max(N - lo, 1)),
           'roll_amp_deg': float(0.5 * np.ptp(roll)), 'pitch_mean_deg': float(np.mean(pitch)),
           'curves': {'X': X.tolist(), 'Z': Z.tolist(), 'bob': bob.tolist(), 'contact': con.tolist(), 'com_lat': com.tolist(),
                      'roll': roll.tolist(), 'pitch': pitch.tolist()}}
    (HERE / 'out' / 'juan_cycle.json').write_text(json.dumps(out, indent=1))
    print(f"{len(C)} cycles: period {out['period_s']:.3f} s, swing fraction {swing_frac:.3f}, stance travel {out['stance_travel_mm']:.0f} mm, "
          f"swing peak {out['swing_peak_mm']:.0f} mm (at {100 * out['lift_peak_u']:.0f} % of swing), CoM-over-stance-foot peak "
          f"{out['com_over_stance_peak_lag']:+.2f} cycle after mid-swing (amplitude {out['com_lat_amp']:.2f} of half-width), "
          f"torso roll amplitude {out['roll_amp_deg']:.1f} deg, pitch mean {out['pitch_mean_deg']:+.1f} deg, "
          f"bob p-p {1000 * 0.2 * np.ptp(bob):.1f} mm")


if __name__ == '__main__':
    main()
