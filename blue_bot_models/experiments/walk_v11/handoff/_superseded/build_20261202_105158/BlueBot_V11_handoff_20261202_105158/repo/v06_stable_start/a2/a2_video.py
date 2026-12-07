#!/usr/bin/env python3
"""V06-A2 comparison video (EVALUATION ONLY): Goal V2 (0.05) | V05-A 450K | V06-A 350K | V06-A2 (0.065), identical physics,
mass and seed; renderer / encoder from juan_imitation/compare_view.py (read-only), panel simulation from v06_video.sim.

    .venv/bin/python v06_stable_start/a2/a2_video.py [<A2 review dir>] [--start robot|legacy] [--case nominal|stiff_slow|m_shell]
    .venv/bin/python v06_stable_start/a2/a2_video.py --learner runs_v2/v06_A2_startup/checkpoints/checkpoint_200k.zip --out /tmp/v
Outputs <review>/video_<start>[_<case>]/{startup_3s_0.25x.mp4, walk_1m.mp4, startup_metrics.json, meta.json, frames/}.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import v06_video as VID  # noqa: E402
import compare_view as CV  # noqa: E402
import a2_eval as AE  # noqa: E402
from a2_train import K_A2  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--learner', default=None)
    ap.add_argument('--start', choices=('robot', 'legacy'), default='robot')
    ap.add_argument('--case', choices=('nominal', 'stiff_slow', 'm_shell'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-frames', action='store_true')
    a = ap.parse_args()
    if a.selftest_frames:
        a.seconds = 8.0
    if a.learner:
        spec, label, base_out = S.spec(a.learner, K_A2), f'V06-A2 {Path(a.learner).stem}', Path(a.learner).parent.parent / 'review'
    else:
        rev = Path(a.review) if a.review else Path((V6 / 'results' / 'LATEST_REVIEW_A2.txt').read_text().strip())
        R = json.loads((rev / 'review.json').read_text())
        spec, label, base_out = tuple(R['specs']['v06a2']), f"V06-A2 {R['lock']['best']}", rev
    out = Path(a.out) if a.out else base_out / (f'video_{a.start}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    panels_spec = [('GOAL V2', str(C.V2_BEST), 0.05, (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy'),
                   ('V05-A 450K', (str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 0.065, (255, 190, 90), 'v05_A_cons/checkpoint_450k'),
                   ('V06-A 350K', S.spec(str(AE.V06A_350K)), 0.065, (110, 170, 255), 'V05-A + V06-A correction (K 0.6)'),
                   (label, spec, 0.065, (240, 120, 220), f'V05-A + V06-A2 startup controller (K {S.spec_k(spec):.1f})')]
    panels, metrics = [], {}
    for title, sp, v, color, sub in panels_spec:
        env, rec, stop, h0, dt, st = VID.sim(sp, 'v2', v, a.start, a.case, a.seed, a.seconds)
        p = {'title': title, 'color': color, 'sub': sub, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt,
             'sub2': f"{a.case}, seed {a.seed}, {a.start} start; 1 m goal at {v:.3f} m/s; surge {st.get('st_surge_mm_06', float('nan')):.0f} mm, "
                     f"pitch +{st.get('st_pitch_max', float('nan')):.1f} deg, peak vx {st.get('st_vx_peak_06', float('nan')):.2f} m/s"}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        panels.append(p)
        metrics[title] = {k: (float(x) if isinstance(x, (int, float, np.floating)) else x) for k, x in st.items()}
        print(f"{title}: distance {100 * p['fwd'][-1]:+.1f} cm; stop {stop}; surge {st.get('st_surge_mm_06', float('nan')):.1f} mm; pitch +{st.get('st_pitch_max', float('nan')):.1f}", flush=True)
    dmax = max(0.05, max(float(p['fwd'].max()) for p in panels))
    tan_h = math.tan(math.radians(22.5)) * CV.PANEL_W / CV.RENDER_H
    dist = max(1.15, (dmax + 0.45) / (2 * tan_h) * 1.15)
    for p in panels:
        c, s_ = math.cos(p['h0']), math.sin(p['h0'])
        x0 = p['rec']['com'][0]
        p['follow'], p['cam_dist'], p['marks_m'] = False, dist, dmax + 0.3
        p['fixed_lookat'] = [x0[0] + c * dmax / 2, x0[1] + s_ * dmax / 2, 0.24]
    n = CV.render_all(panels, out, a.seconds)
    (out / 'startup_metrics.json').write_text(json.dumps(metrics, indent=1, default=float))
    (out / 'meta.json').write_text(json.dumps({'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a),
                                               'panels': [{'title': p['title'], 'distance_m': float(p['fwd'][-1]), 'stop': p['stop']} for p in panels]}, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'startup_3s_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(3.0 / CV.FRAME_DT)))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    print('video ->', out)


if __name__ == '__main__':
    main()
