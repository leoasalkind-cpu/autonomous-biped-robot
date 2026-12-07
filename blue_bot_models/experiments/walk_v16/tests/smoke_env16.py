#!/usr/bin/env python3
"""V16 env smoke test (SIMULATION ONLY): one nominal episode per parent with the evaluation scorer + one training-scorer episode; prints the ankle-lift
summary and every V16 payment / cost. Uses a provisional calibration if results/calibration.json does not exist yet."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'v16'))
import common16 as C16  # noqa: E402


def provisional_cal(cfg):
    c14 = json.loads((C16.PKG / cfg['v14_calibration']).read_text())
    P = {}
    for k, v14l in (('A', 'A_straight'), ('B', 'B_clearance')):
        P[k] = {kk: vv for kk, vv in c14['lanes'][v14l].items() if kk != 'counts'}
        P[k].update({'swing_dur_med_s': 0.2, 'pitch_free_deg': C16.C14.pitch_free(C16.C14.load_config(C16.PKG / cfg['v14_run'] / 'config_used.json'), c14, v14l)})
    return {'parents': P, 'push': c14['push'], 'reference_clearance': c14['reference_clearance'], 'reference_3cm': {'train_B_3cm': True}}


def episode(cfg, cal, who, scorer, seed, kick=None):
    from stable_baselines3 import PPO
    from env_v16 import V16Env
    env = V16Env(C16.cfg_d_for(cfg, who, cal, training=scorer is not None, scorer_lane=scorer))
    C16.push_state(env)
    env.set_eval('v7_cad', C16.eval_kg(cfg), 'pi', 0.9)
    env.set_cmd(0.025)
    env.set_push(kick)
    pol = PPO.load(str(C16.parent_stem(cfg, who)) + '.zip', device='cpu')
    obs, _ = env.reset(seed=seed)
    R = 0.0
    while True:
        a = pol.predict(obs[None], deterministic=True)[0][0]
        obs, r, term, trunc, info = env.step(a)
        R += r
        if term or trunc:
            break
    v = info['v9']
    s = v['v16']
    C = [x for x in s['swings'] if x['completed']]
    out = {'who': who, 'scorer': scorer, 'return': round(R, 2), 'stop': v.get('stop'), 'travel_m': round(v['travel_m'], 3), 'n_swings': len(s['swings']),
           'n_completed': len(C), 'flickers': s['flickers'], 'cut': s['cut_by_end'], 'why_not': {}}
    for x in s['swings']:
        if not x['completed']:
            out['why_not'][x['why']] = out['why_not'].get(x['why'], 0) + 1
    for f, nm in enumerate('LR'):
        D = [x for x in C if x['foot'] == f]
        out[f'mean_lift_cm_{nm}'] = round(100 * float(np.mean([x['mean'] for x in D])), 2) if D else None
        out[f'peak_lift_cm_{nm}'] = round(100 * float(np.mean([x['peak'] for x in D])), 2) if D else None
        out[f'toe_peak_mm_{nm}'] = round(1000 * float(np.mean([x['toe_peak'] for x in D])), 1) if D else None
        out[f'dur_s_{nm}'] = round(float(np.median([x['dur'] for x in D])), 3) if D else None
    out['pairs'] = len(s['pairs'])
    out['pay'] = {k: round(x, 2) for k, x in s['pay'].items()}
    out['pen'] = {k: round(x, 2) for k, x in s['pen'].items()}
    out['kT'] = round(float(env.r9.kT), 3)
    return out


def main():
    cfg = C16.load_config()
    cal = C16.calib() or provisional_cal(cfg)
    s0 = cfg['eval']['seeds']['CHECK']
    for who, sc in (('B', None), ('A', None), ('B_5cm', 'B_5cm'), ('A_4cm', 'A_4cm')):
        print(json.dumps(episode(cfg, cal, who, sc, s0)), flush=True)
    print(json.dumps(episode(cfg, cal, 'B_4cm', 'B_4cm', s0 + 1, kick=[{'phase': 0.25, 'mag': 0.55, 't_min': 6.0}])), flush=True)


if __name__ == '__main__':
    main()
