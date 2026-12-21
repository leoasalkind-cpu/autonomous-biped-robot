"""V23 preflight (SIMULATION ONLY): per arm, the curriculum pattern / thresholds / reward weights at c = 0, 0.5, 1, and frozen V21 best at
c = 0, 0.1, 1 (train-mode env, deterministic, 8 episodes each). Writes results/preflight23.json."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common23 as C3  # noqa: E402
import train21  # noqa: E402
import env_v22  # noqa: E402
from env_v23 import V23Env  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
env_v22.CUR['p_replay'] = 0.0
m = PPO.load(str(C3.C22.PARENT), device='cpu')
out = {}
for arm in sys.argv[1].split(',') if len(sys.argv) > 1 else 'ABC':
    e = V23Env(train21.cfg_d(), arm, mode='train')
    e.set_fixed_level(0.95)
    O = {'levels': {}, 'frozen_v21': {}}
    for c in (0.0, 0.5, 1.0):
        e.set_cur(c)
        e.reset(seed=1)
        p = e.env.reference.p
        O['levels'][c] = {'period': p.period, 'swing_frac': p.swing_frac, 'lift_mm': 1000 * p.lift_m, 'speed_gain': p.speed_gain, 'gait_period': e.env.cfg.command.gait_period,
                          'r13_period': e.r9.period, 'tilt': e.lim('tilt_deg'), 'gyro': e.lim('gyro'), 'heading': e.lim('heading_deg'), 'jump_rad': e.lim('jump_rad'),
                          'cmd': e.cur_cmd, 'w_lat': e.rw['w_lat'], 'w_tilt': e.rw['w_tilt'], 'shaping_max': e.shaping_max, 'floor_mm': 1000 * e.low_floor_m}
    for c in (0.0, 0.1, 1.0):
        e.set_cur(c)
        V = []
        for i in range(8):
            obs, _ = e.reset(seed=24100900 + i)
            for k in range(750):
                obs, r, term, trunc, info = e.step(m.predict(obs, deterministic=True)[0])
                if term or trunc:
                    break
            V.append(info['v22'])
        ap = [min(v for v in x['toe_apex_mm'].values() if v is not None) for x in V if all(v is not None for v in x['toe_apex_mm'].values())]
        O['frozen_v21'][c] = {'completed': sum(x['completed'] for x in V), 'n': len(V), 'stops': [x['stop'] for x in V if x['stop']],
                              'apex_worse_med_mm': float(np.median(ap)) if ap else None}
    out[arm] = O
    print(arm, json.dumps(O['levels'][0.0], default=float)[:400])
    print(arm, json.dumps(O['levels'][1.0], default=float)[:400])
    for c, v in O['frozen_v21'].items():
        print(arm, 'frozen V21 c', c, v['completed'], '/', v['n'], 'apex', v['apex_worse_med_mm'] and round(v['apex_worse_med_mm'], 1), sorted(set(v['stops'])))
C3.RESULTS.mkdir(parents=True, exist_ok=True)
(C3.RESULTS / 'preflight23.json').write_text(json.dumps(out, indent=1, default=float))
