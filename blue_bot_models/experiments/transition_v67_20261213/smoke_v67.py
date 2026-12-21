"""smoke test (SIMULATION ONLY): build a V67 env, run the parent policy N ticks, report reward split, phases, pushes, pitch"""
import json, sys, time
import numpy as np
sys.path.insert(0, '.')
import v67 as V
from stable_baselines3 import PPO
kind, n = sys.argv[1], int(sys.argv[2])
conf = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
base = {'kind': kind, 'profile': 'LATE_SLOW4', 'v_turn': 0.025, 'p_rug': 1.0, 'p_level': 0.0, 'p_push': 1.0, 'push_nm': [0.15, 0.6], 'k_post': 0.15}
if kind == 'turn':
    c8 = json.load(open('../loco_v65_20261213/cycles/cycle8.json'))['tracks']['J']['config']
    base.update({k: c8[k] for k in ('train_overrides', 'rew4', 'stop_reward')}, parent_zip=V.L1490, turn_spec={'p_second_turn': 0.3})
else:
    base.update(parent_zip=V.S17, stop_spec={'p_turn': 0.4, 'p_restart': 0.4})
base.update(conf)
env = V.make_env(base, 0, 123)()
pol = PPO.load(base['parent_zip'], device='cpu')
o, _ = env.reset(seed=5)
t0 = time.time(); R = []; eps = 0; infos = []
for i in range(n):
    a, _ = pol.predict(o, deterministic=True)
    o, r, te, tr, inf = env.step(a)
    R.append(r)
    if te or tr:
        eps += 1; infos.append(inf.get('v67')); q = inf.get('seq4') or {}
        print('episode', eps, 'ticks', len(R), 'ret', round(sum(R), 1), 'segs', [(s.get('kind'), s.get('stop'), round(s.get('final_err_deg') or 0, 1)) for s in q.get('segs', [])])
        print('   v67', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in (inf.get('v67') or {}).items()})
        R = []; o, _ = env.reset()
print('s', round(time.time() - t0, 1), 'ticks/s', round(n / (time.time() - t0)))
