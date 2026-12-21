"""V23 planning sweep (SIMULATION ONLY, kinematic): max per-tick reference step (all 8 joints, steady state) for lift x period x swing
fraction x command, V21 geometry otherwise (crouch, amplitude; stride held at V21's by speed_gain). Pi limit 0.12 rad = 6.88 deg / tick."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'walk_v22' / 'v22'))
import common22 as C  # noqa: E402
sys.path.insert(0, str(C.PKG / 'experiments' / 'walk_v21' / 'v21'))
import train21  # noqa: E402
from env_v22 import V22Env  # noqa: E402
E = V22Env(train21.cfg_d(), pattern='R0', mode='eval', cmd=0.025)
E.reset(seed=1)
e = E.env
p = e.reference.p
rows = []
for lift_mm in (38.4, 34, 31, 28, 25):
    for period in np.round(np.arange(0.52, 1.16, 0.04), 3):
        for sf in (0.40, 0.45):
            for v in (0.025, 0.02):
                P = C.pattern('x', float(period), sf)
                p.period, p.swing_frac, p.lift_m, p.crouch_m, p.speed_gain = P['period'], sf, lift_mm / 1000, P['crouch_m'], P['speed_gain']
                n = int(round(period / 0.02)) * 2
                q = np.array([e.reference.targets((k * 0.02 / period) % 1.0, speed=v, t=10.0, amplitude=P['ref_amp']) for k in range(n + 1)])
                st = np.degrees(np.abs(np.diff(q, axis=0))).max(axis=0)
                rows.append({'lift_mm': lift_mm, 'period_s': float(period), 'swing_frac': sf, 'cmd': v, 'swing_s': round(period * sf, 3),
                             'cadence': round(2 / period, 2), 'max_step_deg': round(float(st.max()), 2), 'worst_joint': int(st.argmax())})
Path(C.PKG / 'experiments/walk_v23/results/feasible_sweep23.json').write_text(json.dumps(rows, indent=1))
# fastest feasible period (<= 6.0 deg / tick, 0.9 deg margin) per lift / swing fraction / command
for lift_mm in (38.4, 34, 31, 28, 25):
    for sf in (0.40, 0.45):
        for v in (0.025, 0.02):
            ok = [r for r in rows if r['lift_mm'] == lift_mm and r['swing_frac'] == sf and r['cmd'] == v and r['max_step_deg'] <= 6.0]
            r0 = [r for r in rows if r['lift_mm'] == lift_mm and r['swing_frac'] == sf and r['cmd'] == v and abs(r['period_s'] - 0.52) < 1e-6][0]
            b = min(ok, key=lambda r: r['period_s']) if ok else None
            print(f"lift {lift_mm:4.1f} mm sf {sf} v {v}: at 0.52 s {r0['max_step_deg']:5.1f} deg | fastest <=6 deg: " +
                  (f"period {b['period_s']:.2f} s swing {b['swing_s']:.2f} s cadence {b['cadence']:.2f} ({b['max_step_deg']} deg)" if b else 'none <= 1.16 s'))
