#!/usr/bin/env python3
"""V04 comparison video (EVALUATION ONLY): Goal V2 vs Juan 500K vs the strongest V04 candidate, 1 m goal task, identical
start / physics / mass / command (juan_imitation/compare_view.py, used read-only, as ss10m_exp/ss_video.py).

    .venv/bin/python v04_impact_robust/v04_video.py                       # the latest review (results/LATEST_REVIEW.txt)
    .venv/bin/python v04_impact_robust/v04_video.py <review dir> [--case stiff_slow] [--seconds 30]
    .venv/bin/python v04_impact_robust/v04_video.py --run runs_v2/v04_B_j500 --checkpoint checkpoint_300k
Outputs <review>/video[_<case>]/{walk_1m.mp4, startup_0.25x.mp4, frames/, meta.json}; replay interactively with
    .venv/bin/python juan_imitation/compare_view.py --play <that folder>
--case: nominal (default) or stiff_slow (servo stiffness x1.15 and 80 ms bus dead time applied after the reset, as in the
evaluation's stiff_slow cell).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import compare_view as CV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--run', default=None)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--case', choices=('nominal', 'stiff_slow'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from blue_bot_rl.v2 import gait_lab as G
    if a.run:
        run, ck = Path(a.run).resolve(), a.checkpoint
        info = json.loads(sorted(run.glob('run_info_*.json'))[-1].read_text())
        arm, out_base = info['arm'], run / 'review'
    else:
        rev = Path(a.review) if a.review else Path((HERE / 'results' / 'LATEST_REVIEW.txt').read_text().strip())
        R = json.loads((rev / 'review.json').read_text())
        arm = R['lock']['strongest']
        run, ck = Path(R['arms'][arm]['run']), R['lock']['best'][arm]['checkpoint']
        info = json.loads(sorted(run.glob('run_info_*.json'))[-1].read_text())
        out_base = rev
    out = Path(a.out) if a.out else out_base / ('video' if a.case == 'nominal' else f'video_{a.case}')
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(seconds=a.seconds, case='randomized' if a.case == 'stiff_slow' else 'nominal', seed=a.seed, mode='goal', target=1.0, speed=0.05)
    stem = run / 'checkpoints' / ck
    j500 = CV.CK_DIR / 'checkpoint_500k'
    kind = 'v2' if info['eval_ref'] == 'v2' else 'juan'
    v04_cfg = G.variant_config({}) if kind == 'v2' else json.loads(Path(str(stem) + '_config.json').read_text())
    common = f"Blue Bot 1.711 kg ({CV.MASS[0]}), {a.case}, seed {a.seed}; 1 m goal, command ramps 0.01 m/s^2 to 0.05 m/s"
    specs = [('GOAL V2', {'kind': 'v2', 'zip': CV.V2_DIR / 'final_model.zip', 'pkl': CV.V2_DIR / 'vecnormalize.pkl', 'cfg_d': G.variant_config({})},
              (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy, Goal V2 reference'),
             ('JUAN 500K', {'kind': 'juan', 'zip': Path(str(j500) + '.zip'), 'pkl': Path(str(j500) + '_vecnormalize.pkl'),
                            'cfg_d': json.loads(Path(str(j500) + '_config.json').read_text())}, (255, 190, 90),
              'juan_50m_measured checkpoint_500k, Juan reference'),
             (f'V04-{arm} {ck}', {'kind': kind, 'zip': Path(str(stem) + '.zip'), 'pkl': Path(str(stem) + '_vecnormalize.pkl'), 'cfg_d': v04_cfg},
              (240, 120, 220), f"{run.name}/{ck}, {'Goal V2' if kind == 'v2' else 'Juan'} reference")]
    stress = {'kp': 1.15, 'dead_ms': 80.0} if a.case == 'stiff_slow' else None
    if stress:
        import ss_eval as E
        orig = CV._bluebot_command

        def cmd_with_stress(env, mode, speed):                 # runs right after the reset, as ss_eval applies stress
            E._apply_stress(env, stress)
            return orig(env, mode, speed)
        CV._bluebot_command = cmd_with_stress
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
    meta = {'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a), 'v04': {'arm': arm, 'checkpoint': ck, 'run': str(run)},
            'panels': [{'title': p['title'], 'distance_m': float(p['fwd'][-1]), 'stop': p['stop'],
                        'pitch_max_first2s_deg': float(max(np.array(p['rec']['pitch'])[np.array(p['rec']['t']) <= 2.0]) - p['pitch0'])}
                       for p in panels]}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    CV.encode_mp4(out / 'frames', out / 'startup_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(2.5 / CV.FRAME_DT)))
    print('video ->', out)


if __name__ == '__main__':
    main()
