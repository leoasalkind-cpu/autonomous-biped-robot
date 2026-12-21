"""smoke: one parent episode per mode on parquet; prints line terms (no training)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import line as L
from stable_baselines3 import PPO
cd = L.cfg_d()
P = PPO.load(str(L.PARENT) + '.zip', device='cpu')
W = L.weights()
for mode in ('pow2', 'accum'):
    env = L.make_env(cd, mode, W[mode], 0, 12345)()
    o, _ = env.reset(seed=12345)
    while True:
        o, r, te, tr, info = env.step(P.predict(o[None], deterministic=True)[0][0])
        if te or tr:
            l = info['line']
            print(mode, l['surface'], 'stop', l['stop'], 't', round(l['t'], 2), 'dist', round(l['dist_m'], 3), 'lat cm', round(100 * l['lat_m'], 1),
                  'cyc cm', round(l['cyc_cm_mean'], 2), 'n_cyc', l['n_cyc'], 'cost', {k: round(v, 2) for k, v in l['cost'].items()})
            break
