"""Reward-scale and incentive probe (SIMULATION ONLY): the parent in V132Env (training settings, shaping on), 4 episodes; per-tick base
reward vs the new terms; plus the same with a forced backward lean / standing still is NOT simulated (policy-free) - instead the probe
reports the maximum the pitch cost can take from an episode next to what the parent earns from walking."""
import json
import sys

import numpy as np

import common132 as C
import common13 as C13
from env_v132 import V132Env, cfg_d, pitch_cost
from stable_baselines3 import PPO

cd, _ = cfg_d()
E = V132Env(cd)
E.rank = 0
C13.push_state(E)
m = PPO.load(str(C.PARENT) + '.zip', device='cpu')
rows = []
for s in range(4):
    E.shaping = False
    o, _ = E.reset(seed=C.SEEDS['TRAIN'] - 100 + s)
    R0, n, info = 0.0, 0, {}
    while True:
        a = m.predict(o[None], deterministic=True)[0][0]
        o, r, te, tr, info = E.step(a)
        R0 += r
        n += 1
        if te or tr:
            break
    v = info['v132']
    rows.append({'ticks': n, 'base_return': R0, 'base_per_tick': R0 / n, 'stop': (info.get('v9') or {}).get('stop'), 'pitch_cost': v['pitch_cost'],
                 'stride_credit': v['stride_credit'], 'strides': v['strides'], 'pitch_max': v['pitch_max'], 'above_s': v['above_s'], 'dist_m': v['dist_m']})
print(json.dumps(rows, indent=1, default=float))
print('pitch cost per tick at 13.5 / 14.0 / 14.5 / 15.0 / 15.5 deg:', [round(pitch_cost(p), 4) for p in (12.9, 13.5, 14.0, 14.5, 15.0, 15.5)])
