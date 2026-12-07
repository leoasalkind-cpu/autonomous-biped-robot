"""Physical-screen simulation runner (20 s Pi profile; any V8-stack zip). Uses V10's environment and scorecard unchanged and adds per-foot
swing clearance of the LOWEST sole point (toe or heel) above the floor, measured by V10's touchdown detector, plus stop timing."""
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v10'))
import common10 as C10  # noqa: E402

_W = {}
FOOT = C10.FOOT_NAMES


def _env(seconds):
    key = ('env', seconds)
    if key not in _W:
        import torch as th
        th.set_num_threads(1)
        from env_v10 import V10Env
        cfg_d = C10.v10_cfg_d('A')
        ticks = int(round(seconds / 0.02))
        cfg_d['robust']['v8']['episodes']['pi']['walk_ticks'] = ticks
        cfg_d['robust']['v10']['episode']['walk_ticks'] = ticks
        env = V10Env(cfg_d)
        C10.push_state(env)
        _W[key] = env
    return _W[key]


def _pol(z):
    _W.setdefault('pol', {})
    if z not in _W['pol']:
        from stable_baselines3 import PPO
        _W['pol'][z] = PPO.load(z, device='cpu')
    return _W['pol'][z]


def run(task):
    import v10_eval as VE
    env = _env(float(task['seconds']))
    env.set_eval(task['placement'], task['kg'], 'pi', task['mu'])
    pol = _pol(task['zip'])
    obs, _ = env.reset(seed=int(task['seed']))
    floor = float(env.env.home_sole_z.min())
    pitch = []
    while True:
        obs, _, term, trunc, info = env.step(pol.predict(obs[None], deterministic=True)[0][0])
        g = env.env.gravity_robot()
        pitch.append(math.degrees(math.atan2(g[0], -g[2])) - env._m['p0'])
        if term or trunc:
            break
    v = dict(info['v9'])
    row = {k: task[k] for k in ('policy', 'placement', 'seed', 'mu', 'grip')}
    row.update({k: val for k, val in VE.metrics(v).items() if not isinstance(val, (list, dict))})
    row['walking_ticks'] = int(v['n_ticks9'])
    row['stop'] = v['stop'] or ''
    row['stop_t'] = float(v['stop_t']) if v['stop'] else float('nan')
    for f in range(2):
        T = [t for t in v['tds'] if int(t['foot']) == f]
        pk = [1000 * (t['peak'] - floor) for t in T]
        row[f'clear_med_mm_{FOOT[f]}'] = float(np.median(pk)) if pk else float('nan')
        row[f'clear_p10_mm_{FOOT[f]}'] = float(np.percentile(pk, 10)) if pk else float('nan')
        row[f'swings_{FOOT[f]}'] = len(T)
    p = np.array(pitch)
    row['pitch_max_fwd_deg'] = float(p.max()) if len(p) else float('nan')
    row['pitch_max_back_deg'] = float(-p.min()) if len(p) else float('nan')
    return row


KEYS = ['score10', 'stopped', 'walking_ticks', 'travel_m', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'slip_rate', 'drag_share', 'bilateral',
        'first_two', 'ret_success', 'pitch_max_fwd_deg', 'pitch_max_back_deg'] + [f'{k}_{f}' for f in FOOT for k in (
            'clear_med_mm', 'clear_p10_mm', 'gap_med_mm', 'hip_med_mm', 'width_med_mm', 'through_rate')]


def summarize(R):
    out = {'n': len(R)}
    for k in KEYS:
        vals = np.array([r.get(k, float('nan')) for r in R], float)
        vals = vals[np.isfinite(vals)]
        out[k] = float(vals.mean()) if len(vals) else float('nan')
    out['stops'] = {s: sum(1 for r in R if r['stop'] == s) for s in sorted({r['stop'] for r in R if r['stop']})}
    return out


def pool(n):
    return mp.get_context('spawn').Pool(n)
