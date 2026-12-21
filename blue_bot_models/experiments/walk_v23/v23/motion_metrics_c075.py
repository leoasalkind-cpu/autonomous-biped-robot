"""Per-tick motion metrics of the rendered V23 arm-C level-0.75 trial (seed 24500001, mat-like, v7_cad, 0.02 m/s) -> CSV + JSON (re-run, same
seed / settings as render_level075.py; reproduces the rendered walk)."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common23 as C3  # noqa: E402
sys.path.insert(0, str(C3.C22.PKG / 'experiments' / 'walk_v13_2' / 'pi_rule'))
from tilt_rule import TiltRule  # noqa: E402

out, z, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
import torch as th  # noqa: E402
th.set_num_threads(1)
import train21  # noqa: E402
import env_v22  # noqa: E402
import eval22  # noqa: E402
from env_v23 import V23Env  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
env_v22.CUR['p_replay'] = 0.0
E = V23Env(train21.cfg_d(), 'C', mode='eval')
E.rank = 0
E.set_eval_cmd(0.02)
E.set_cur(0.75)
E.set_eval('v7_cad', 1.76, 'pi', eval22.grip_mu('mat', seed), trace=False)
P = PPO.load(z, device='cpu')
o, _ = E.reset(seed=seed)
e = E.env
rule = TiltRule(15.0, 15.5)
yaw0 = float(e.yaw())
xy0 = e.data.qpos[0:2].copy()
fwd = np.array([math.cos(yaw0), math.sin(yaw0)])
lat = np.array([-fwd[1], fwd[0]])
toe0 = E.toe_points()[:, 2].copy()
rows, tds, air = [], [], [None, None]
stop = None
for k in range(500):
    o, r, term, trunc, info = E.step(P.predict(o[None], deterministic=True)[0][0])
    t = (k + 1) * 0.02
    ev = rule.evaluate(e.gravity_robot())
    d = e.data.qpos[0:2] - xy0
    toe = E.toe_points()[:, 2] - toe0
    loads = e.foot_forces() / max(float(e.weight), 1e-6)
    fxy = [e.data.xpos[b][:2] for b in e.foot_bodies]
    for leg in (0, 1):
        on = loads[leg] > 0.05
        if not on and air[leg] is None:
            air[leg] = {'t_off': t, 'peak': float(toe[leg])}
        elif not on:
            air[leg]['peak'] = max(air[leg]['peak'], float(toe[leg]))
        elif on and air[leg] is not None:
            if t - air[leg]['t_off'] >= 0.06:                   # ignore sub-3-tick flickers
                tds.append({'foot': 'phys_left' if leg == 0 else 'phys_right', 't_off': air[leg]['t_off'], 't_td': t, 'swing_s': t - air[leg]['t_off'],
                            'toe_peak_mm': 1000 * air[leg]['peak'], 'step_mm': 1000 * float((fxy[leg] - fxy[1 - leg]) @ fwd)})
            air[leg] = None
    rows.append({'t': t, 'x_m': float(d @ fwd), 'y_m': float(d @ lat), 'v_cmd': float(e.command.vec[0]),
                 'toe_L_mm': 1000 * float(toe[0]), 'toe_R_mm': 1000 * float(toe[1]), 'load_L': float(loads[0]), 'load_R': float(loads[1]),
                 'pitch_deg': ev['pitch_deg'], 'roll_deg': ev['roll_deg'], 'tilt_deg': ev['tilt_deg'], 'pi_boundary_deg': ev['boundary_deg'],
                 'heading_deg': math.degrees((float(e.yaw()) - yaw0 + math.pi) % (2 * math.pi) - math.pi)})
    if term or trunc:
        stop = (E.m.get('stop'), t)
        break
with open(out.with_suffix('.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for i, s in enumerate(tds):
    s['n'] = i + 1
out.with_suffix('.json').write_text(json.dumps({'seed': seed, 'zip': z, 'level': 0.75, 'cmd': 0.02, 'stop': stop, 'dist_m': rows[-1]['x_m'], 'lat_m': rows[-1]['y_m'],
                                                'touchdowns': tds}, indent=1, default=float))
print('stop', stop, 'dist', round(rows[-1]['x_m'], 4), 'lat', round(rows[-1]['y_m'], 4), 'touchdowns', len(tds))
for s in tds[:10]:
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
