#!/usr/bin/env python3
"""V06-B3 comparison video (EVALUATION ONLY): V06-A2 400K and the B3 experiments' locked selections, all at the SAME 0.070 m/s command
(4 panels max: V06-A2 + up to three experiments), identical physics / mass / seed.
    .venv/bin/python v06_stable_start/b3/b3_video.py [<B3 review dir>] [--start robot|legacy] [--case nominal|stiff_slow|m_shell] [--v 0.070]
Outputs <review>/video_<start>[_<case>]/{startup_3s_0.25x.mp4, walk_1m.mp4, startup_metrics.json, meta.json, frames/}.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_video as VID  # noqa: E402
import compare_view as CV  # noqa: E402
import b_common as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--start', choices=('robot', 'legacy'), default='robot')
    ap.add_argument('--case', choices=('nominal', 'stiff_slow', 'm_shell'), default='nominal')
    ap.add_argument('--v', type=float, default=0.070)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-frames', action='store_true')
    a = ap.parse_args()
    if a.selftest_frames:
        a.seconds = 8.0
    rev = Path(a.review) if a.review else Path((V6 / 'results' / 'LATEST_REVIEW_B3.txt').read_text().strip())
    R = json.loads((rev / 'review.json').read_text())
    out = Path(a.out) if a.out else rev / (f'video_{a.start}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    cols = [(110, 170, 255), (240, 120, 220), (255, 190, 90), (120, 230, 140)]
    specs = [('V06-A2 400K', B.b_spec(None), 'promoted startup model')] + \
            [(f"B3-{e} {R['lock']['selected'][e]}", tuple(sp), f"{Path(R['experiments'][e]['run']).name}") for e, sp in sorted(R['lock']['specs'].items())][:3]
    panels, metrics = [], {}
    for (title, sp, sub), color in zip(specs, cols):
        env, rec, stop, h0, dt, st = VID.sim(sp, 'v2', a.v, a.start, a.case, a.seed, a.seconds)
        p = {'title': title, 'color': color, 'sub': sub, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt,
             'sub2': f"{a.case}, seed {a.seed}, {a.start} start; command {a.v:.3f} m/s; surge {st.get('st_surge_mm_06', float('nan')):.0f} mm, pitch +{st.get('st_pitch_max', float('nan')):.1f} deg"}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        panels.append(p)
        t, fwd = np.array(rec['t']), np.array(p['fwd'])
        k = (t >= 6.0) & (t <= 12.0)
        metrics[title] = {**{kk: (float(x) if isinstance(x, (int, float, np.floating)) else x) for kk, x in st.items()},
                          'speed_6_12s': float((fwd[k][-1] - fwd[k][0]) / (t[k][-1] - t[k][0])) if k.sum() > 10 else float('nan'), 'distance_m': float(fwd[-1]), 'stop': stop}
        print(f"{title}: distance {100 * fwd[-1]:+.1f} cm; stop {stop}", flush=True)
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
    (out / 'meta.json').write_text(json.dumps({'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a)}, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'startup_3s_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(3.0 / CV.FRAME_DT)))
    CV.encode_mp4(out / 'frames', out / 'walk_1m.mp4', 1.0 / CV.FRAME_DT)
    print('video ->', out)


if __name__ == '__main__':
    main()
