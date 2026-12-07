#!/usr/bin/env python3
"""V06: how often does the V05-A TRAINING distribution start the robot in a state where it cannot even stand still in
its home pose? (EVALUATION ONLY: resets + 1.5 s of servo hold, no policy, no training.)

    .venv/bin/python v06_stable_start/diag_standability.py --n 600
For every reset of V05Env (V05-A 450K's saved config + curriculum, exactly what PPO saw) the servos hold the home targets
for 1.5 s. 'unstandable' = falls (the env's own fall test) or tilts > 8 deg while merely holding still; the real robot
demonstrably stands in its home pose after homing (every floor trial starts from that stand), so such starts cannot occur on
it. Writes results/diag_standability.json.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v06_common as C  # noqa: E402


def probe(n, seed0=5_090_000):
    from v05_env import V05Env
    ck = C.V05A
    cfg_d = json.loads(Path(str(ck) + '_config.json').read_text())
    cur = json.loads(Path(str(ck) + '_curriculum.json').read_text())
    env = V05Env(cfg_d)
    env.set_curriculum_state(cur)
    env.set_speed_cap(0.065)
    env.set_ss_state({'stage': 1, 'su': 1.0, 'v31': 0.0, 'pace': 1.0})
    env.set_v04_level(1.0)
    rows = []
    for i in range(n):
        env.reset(seed=seed0 + i)
        if env.mode != 'goal':
            continue
        p0, _ = C.pitch_roll(env)
        dt = env.model.opt.timestep
        worst, fell, t_fall = 0.0, False, float('nan')
        for k in range(int(round(C.SETTLE_S / dt))):
            C._servo_hold(env, env.episode.target)
            if k % 10 == 0:
                p, r = C.pitch_roll(env)
                tilt = math.hypot(p - p0, r)
                worst = max(worst, tilt)
                g = env.gravity_robot()
                if g[2] > -0.6 or env.com_height() < 0.5 * env.home_height or tilt > 8.0:
                    fell, t_fall = True, k * dt
                    break
        ph = env.phys
        rows.append({'seed': seed0 + i, 'unstandable': fell, 't_fall': t_fall, 'worst_tilt_deg': worst, 'case': ph.get('case'),
                     'com_mm': float(ph.get('com_mm', 0.0)), 'ankle_deg': float(ph.get('ankle_deg', 0.0)),
                     'kick_dps': float(env.v03_phys.get('kick_dps', 0.0)), 'corner': bool(env.v03_phys.get('corner', False)),
                     'short': bool(getattr(env, 'short_episode', False))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=600)
    a = ap.parse_args()
    rows = probe(a.n)
    U = [r for r in rows if r['unstandable']]
    com = np.array([r['com_mm'] for r in rows])
    out = {'n_goal_resets': len(rows), 'unstandable_frac': len(U) / max(len(rows), 1),
           'unstandable_backfall_case': sum(r['case'] == 'backfall' for r in U), 'backfall_case_total': sum(r['case'] == 'backfall' for r in rows),
           'unstandable_by_com_bin': {}, 'median_t_fall_s': float(np.median([r['t_fall'] for r in U])) if U else None}
    for lo, hi in ((-40, -30), (-30, -20), (-20, -10), (-10, 0), (0, 10), (10, 30)):
        sel = [r for r in rows if lo <= r['com_mm'] < hi]
        out['unstandable_by_com_bin'][f'{lo}..{hi} mm'] = (sum(r['unstandable'] for r in sel), len(sel))
    out['rows'] = rows
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'diag_standability.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'rows'}, indent=1))


if __name__ == '__main__':
    main()
