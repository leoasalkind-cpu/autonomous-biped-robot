#!/usr/bin/env python3
"""V05 comparison video (EVALUATION ONLY): Goal V2 vs Juan 500K vs V04-A 500K vs the strongest V05, 1 m goal task, identical
start / physics / mass (juan_imitation/compare_view.py, used read-only, as v04_video.py).

    .venv/bin/python v05_safe_acceleration/v05_video.py                                  # latest review, operating targets
    .venv/bin/python v05_safe_acceleration/v05_video.py <review dir> --targets same      # all four at the V05 target
    .venv/bin/python v05_safe_acceleration/v05_video.py --run runs_v2/v05_B_fast --checkpoint checkpoint_300k [--case stiff_slow]
--targets operating (default): Goal V2, Juan 500K and V04-A at 0.05 m/s (their walking target), the V05 model at its own
          target - what each robot would actually do;
          same: all four at the V05 model's target (same command: shows whether the older policies can simply be commanded faster).
Outputs <review>/video_<targets>[_<case>]/{walk_1m.mp4, startup_0.25x.mp4, frames/, meta.json}; replay interactively with
    .venv/bin/python juan_imitation/compare_view.py --play <that folder>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v04_impact_robust'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import compare_view as CV  # noqa: E402

PARENT = ROOT / 'runs_v2' / 'v04_A_v2' / 'checkpoints' / 'checkpoint_500k'
_CUR = {'v': 0.05, 'stress': None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--run', default=None)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--targets', choices=('operating', 'same'), default='operating')
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--case', choices=('nominal', 'stiff_slow'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    from blue_bot_rl.v2 import gait_lab as G
    import ss_eval as E
    import v05_eval as V
    if a.run:
        run, ck = Path(a.run).resolve(), a.checkpoint
        info = json.loads(sorted(run.glob('run_info_*.json'))[-1].read_text())
        arm, out_base = info['arm'], run / 'review'
    else:
        rev = Path(a.review) if a.review else Path((HERE / 'results' / 'LATEST_REVIEW.txt').read_text().strip())
        R = json.loads((rev / 'review.json').read_text())
        arm = R.get('recommended') or R['lock']['strongest']
        run, ck = Path(R['arms'][arm]['run']), R['lock']['best'][arm]['checkpoint']
        info = json.loads(sorted(run.glob('run_info_*.json'))[-1].read_text())
        out_base = rev
    tgt = float(info['target_mps'])
    out = Path(a.out) if a.out else out_base / (f'video_{a.targets}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    args = argparse.Namespace(seconds=a.seconds, case='randomized' if a.case == 'stiff_slow' else 'nominal', seed=a.seed, mode='goal', target=1.0, speed=0.05)
    stem = run / 'checkpoints' / ck
    j500 = CV.CK_DIR / 'checkpoint_500k'
    vb = 0.05 if a.targets == 'operating' else tgt
    specs = [('GOAL V2', {'kind': 'v2', 'zip': CV.V2_DIR / 'final_model.zip', 'pkl': CV.V2_DIR / 'vecnormalize.pkl', 'cfg_d': G.variant_config({})},
              (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy', vb),
             ('JUAN 500K', {'kind': 'juan', 'zip': Path(str(j500) + '.zip'), 'pkl': Path(str(j500) + '_vecnormalize.pkl'),
                            'cfg_d': json.loads(Path(str(j500) + '_config.json').read_text())}, (255, 190, 90), 'juan_50m_measured checkpoint_500k', vb),
             ('V04-A 500K', {'kind': 'v2', 'zip': Path(str(PARENT) + '.zip'), 'pkl': Path(str(PARENT) + '_vecnormalize.pkl'), 'cfg_d': G.variant_config({})},
              (110, 170, 255), 'v04_A_v2/checkpoint_500k (V05 parent)', vb),
             (f'V05-{arm} {ck}', {'kind': 'v2', 'zip': Path(str(stem) + '.zip'), 'pkl': Path(str(stem) + '_vecnormalize.pkl'), 'cfg_d': G.variant_config({})},
              (240, 120, 220), f'{run.name}/{ck}', tgt)]
    stress = {'kp': 1.15, 'dead_ms': 80.0} if a.case == 'stiff_slow' else None
    orig = CV._bluebot_command

    def cmd_with_target(env, mode, speed):                    # runs right after the reset, before the first step
        if stress:
            E._apply_stress(env, stress)
        if mode == 'goal' and abs(_CUR['v'] - 0.05) > 1e-12:
            V.set_target(env, _CUR['v'])
        return orig(env, mode, speed)
    CV._bluebot_command = cmd_with_target
    panels = []
    for title, spec, color, sub, v in specs:
        _CUR['v'] = v
        env, rec, stop, h0, dt = CV.sim_bluebot(spec, args)
        common = f"{a.case}, seed {a.seed}; 1 m goal, target {v:.3f} m/s (5 s ramps), ideal {V.ideal_1m_s(v):.1f} s"
        p = {'title': title, 'color': color, 'sub': sub, 'sub2': common, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        p['target_mps'] = v
        panels.append(p)
        print(f"{title} @ {v:.3f} m/s: {len(rec['t'])} steps; distance {100 * p['fwd'][-1]:+.1f} cm; stop {stop}", flush=True)
    dmax = max(0.05, max(float(p['fwd'].max()) for p in panels))
    tan_h = math.tan(math.radians(22.5)) * CV.PANEL_W / CV.RENDER_H
    dist = max(1.15, (dmax + 0.45) / (2 * tan_h) * 1.15)
    for p in panels:
        c, s_ = math.cos(p['h0']), math.sin(p['h0'])
        x0 = p['rec']['com'][0]
        p['follow'], p['cam_dist'], p['marks_m'] = False, dist, dmax + 0.3
        p['fixed_lookat'] = [x0[0] + c * dmax / 2, x0[1] + s_ * dmax / 2, 0.24]
    n = CV.render_all(panels, out, a.seconds)
    meta = {'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a), 'v05': {'arm': arm, 'checkpoint': ck, 'run': str(run), 'target_mps': tgt},
            'panels': [{'title': p['title'], 'target_mps': p['target_mps'], 'distance_m': float(p['fwd'][-1]), 'stop': p['stop'],
                        'pitch_max_first2s_deg': float(max(np.array(p['rec']['pitch'])[np.array(p['rec']['t']) <= 2.0]) - p['pitch0'])}
                       for p in panels]}
    (out / 'meta.json').write_text(json.dumps(meta, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    CV.encode_mp4(out / 'frames', out / 'startup_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(2.5 / CV.FRAME_DT)))
    print('video ->', out)


if __name__ == '__main__':
    main()
