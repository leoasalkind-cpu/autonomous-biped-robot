"""V22 rerun preflight (SIMULATION ONLY): a V22 Pi stop (target jump) must cost at least as much as the stack's own stops at the same tick,
and stopping must never be cheaper than continuing at the worst per-tick reward. Forces a target jump at several ticks by flipping the action."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common22 as C  # noqa: E402
sys.path.insert(0, str(C.PKG / 'experiments' / 'walk_v21' / 'v21'))
import train21  # noqa: E402
from env_v22 import V22Env, SHAPING_MAX_PER_TICK  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

m = PPO.load(str(C.PARENT), device='cpu')
out = {'charge_remaining_on_stop': None, 'rows': []}
for k_force in (25, 100, 300, 600):
    e = V22Env(train21.cfg_d(), pattern='R1', mode='train', cmd=0.025)
    out['charge_remaining_on_stop'] = e.c10['v11']['terminal'].get('charge_remaining_on_stop', True)
    obs, _ = e.reset(seed=23100777)
    rs, a_prev = [], None
    for k in range(1, 751):
        a, _ = m.predict(obs, deterministic=True)
        if k >= k_force and a_prev is not None:
            a = -np.sign(a_prev) * 1.0                          # full-range flip: forces a target jump
        a_prev = np.asarray(a, float).copy()
        obs, r, term, trunc, info = e.step(a)
        rs.append(float(r))
        if term or trunc:
            break
    v = info['v22']
    rem = 750 - len(rs)
    out['rows'].append({'forced_from_tick': k_force, 'stop': v['stop'], 'stop_tick': len(rs), 'stop_reward': rs[-1],
                        'worst_continuation_bound': -SHAPING_MAX_PER_TICK * rem - 50 * 0, 'min_tick_reward_before': min(rs[:-1]) if len(rs) > 1 else None,
                        'ok_stop_at_least_shaping_bound': rs[-1] <= -50 - SHAPING_MAX_PER_TICK * rem + 1e-6})
out['all_ok'] = all(r['ok_stop_at_least_shaping_bound'] for r in out['rows'])
print(json.dumps(out, indent=1))
