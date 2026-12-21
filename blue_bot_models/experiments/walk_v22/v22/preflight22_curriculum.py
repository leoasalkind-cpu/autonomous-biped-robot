"""V22 rerun preflight (SIMULATION ONLY): frozen V21 parent at curriculum levels 0 / 0.5 / 1 (train-mode env, deterministic, 12 episodes each)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common22 as C  # noqa: E402
sys.path.insert(0, str(C.PKG / 'experiments' / 'walk_v21' / 'v21'))
import train21  # noqa: E402
from env_v22 import V22Env  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
m = PPO.load(str(C.PARENT), device='cpu')
e = V22Env(train21.cfg_d(), pattern='R1', mode='train', cmd=0.025)
e.set_fixed_level(0.95)
out = {}
for c in [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ("0", "0.5", "1"))]:
    e.set_cur(c); e.cur = c
    import env_v22; env_v22.CUR['p_replay'] = 0.0
    V = []
    for i in range(12):
        obs, _ = e.reset(seed=23100900 + i)
        for k in range(750):
            a, _ = m.predict(obs, deterministic=True)
            obs, r, term, trunc, info = e.step(a)
            if term or trunc:
                break
        V.append(info['v22'])
    ap = [min(v for v in x['toe_apex_mm'].values() if v is not None) for x in V if all(v is not None for v in x['toe_apex_mm'].values())]
    out[c] = {'pattern': V[0]['pattern'], 'completed': sum(x['completed'] for x in V), 'n': len(V), 'stops': [x['stop'] for x in V if x['stop']],
              'apex_worse_foot_med_mm': float(np.median(ap)) if ap else None, 'step_mm_med': float(np.median([x['step_mm']['phys_left'] or 0 for x in V])),
              'jump_max_deg': max(x['jump_max_deg'] for x in V)}
print(json.dumps(out, indent=1))
