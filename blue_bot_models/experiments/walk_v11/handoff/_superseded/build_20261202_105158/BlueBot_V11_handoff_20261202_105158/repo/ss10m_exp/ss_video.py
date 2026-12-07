#!/usr/bin/env python3
"""Goal SS10M video: Goal V2 vs Juan 500K vs the best new checkpoint, 1 m goal task, identical start / physics / mass /
command (reuses juan_imitation/compare_view.py read-only). Outputs <run>/review/video/{walk_1m.mp4, startup_0.25x.mp4,
frames/, meta.json}; replay interactively with
    .venv/bin/python juan_imitation/compare_view.py --play <run>/review/video

    .venv/bin/python ss10m_exp/ss_video.py runs_v2/ss10m_juan500k checkpoint_XXXXk [--seconds 30]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'juan_imitation'))
import compare_view as CV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('best')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--case', default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from blue_bot_rl.v2 import gait_lab as G
    run = Path(a.run).resolve()
    out = Path(a.out) if a.out else run / 'review' / 'video'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(seconds=a.seconds, case=a.case, seed=a.seed, mode='goal', target=1.0, speed=0.05)
    bstem = run / 'checkpoints' / a.best
    j500 = CV.CK_DIR / 'checkpoint_500k'
    common = f'Blue Bot 1.711 kg ({CV.MASS[0]}), {a.case}, seed {a.seed}; 1 m goal, command ramps 0.01 m/s^2 to 0.05 m/s'
    specs = [('GOAL V2', {'kind': 'v2', 'zip': CV.V2_DIR / 'final_model.zip', 'pkl': CV.V2_DIR / 'vecnormalize.pkl', 'cfg_d': G.variant_config({})},
              (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy, Goal V2 reference'),
             ('JUAN 500K', {'kind': 'juan', 'zip': Path(str(j500) + '.zip'), 'pkl': Path(str(j500) + '_vecnormalize.pkl'),
                            'cfg_d': json.loads(Path(str(j500) + '_config.json').read_text())}, (255, 190, 90),
              'juan_50m_measured checkpoint_500k, BlueBotJuanEnv, Juan reference'),
             (f'NEW: SS10M {a.best}', {'kind': 'juan', 'zip': Path(str(bstem) + '.zip'), 'pkl': Path(str(bstem) + '_vecnormalize.pkl'),
                                       'cfg_d': json.loads(Path(str(bstem) + '_config.json').read_text())}, (240, 120, 220),
              f'{run.name}/{a.best}, BlueBotJuanEnv, Juan reference')]
    panels = []
    for title, spec, color, sub in specs:
        env, rec, stop, h0, dt = CV.sim_bluebot(spec, args)
        p = {'title': title, 'color': color, 'sub': sub, 'sub2': common, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        panels.append(p)
        print(f"{title}: {len(rec['t'])} steps; distance {100 * p['fwd'][-1]:+.1f} cm; stop {stop}", flush=True)
    dmax = max(0.05, max(float(p['fwd'].max()) for p in panels))
    tan_h = math.tan(math.radians(22.5)) * CV.PANEL_W / CV.RENDER_H
    dist = max(1.15, (dmax + 0.45) / (2 * tan_h) * 1.15)
    for p in panels:
        c, s_ = math.cos(p['h0']), math.sin(p['h0'])
        x0 = p['rec']['com'][0]
        p['follow'], p['cam_dist'], p['marks_m'] = False, dist, dmax + 0.3
        p['fixed_lookat'] = [x0[0] + c * dmax / 2, x0[1] + s_ * dmax / 2, 0.24]
    n = CV.render_all(panels, out, a.seconds)
    meta = {'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a),
            'panels': [{'title': p['title'], 'distance_m': float(p['fwd'][-1]), 'stop': p['stop'],
                        'pitch_max_first2s_deg': float(max(np.array(p['rec']['pitch'])[np.array(p['rec']['t']) <= 2.0]) - p['pitch0'])}
                       for p in panels]}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    CV.encode_mp4(out / 'frames', out / 'startup_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(2.5 / CV.FRAME_DT)))
    print('video ->', out)


if __name__ == '__main__':
    main()
