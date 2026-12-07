#!/usr/bin/env python3
"""V06-C comparison videos (EVALUATION ONLY): V06-A2 400K | V06-B3-A 300K (0.070) | previous stage | the night's best stage, identical physics.
    .venv/bin/python v06_stable_start/c/c_video.py [<C review dir>] --mode steady_robot|steady_legacy|accel [--case nominal|stiff_slow|m_shell]
steady_*: all four at the SAME command v* (the best confirmed stage; the top mastered stage if none is confirmed), robot / legacy start;
accel:    robot start, schedule 0.070 m/s for 6 s then ramp at 0.01 m/s^2 to v* (all four), i.e. the acceleration the night trained.
Outputs <review>/video_<mode>[_<case>]/{startup_3s_0.25x.mp4, walk_1m.mp4 (accel: walk_accel.mp4), startup_metrics.json, meta.json, frames/}.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(V6 / 'b3'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_video as VID  # noqa: E402
import compare_view as CV  # noqa: E402
import b_common as B  # noqa: E402
import c_eval as CE  # noqa: E402
import c_train as CT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--mode', choices=('steady_robot', 'steady_legacy', 'accel'), default='steady_robot')
    ap.add_argument('--case', choices=('nominal', 'stiff_slow', 'm_shell'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-frames', action='store_true')
    a = ap.parse_args()
    if a.selftest_frames:
        a.seconds = 8.0
    rev = Path(a.review) if a.review else Path((V6 / 'results' / 'LATEST_REVIEW_C.txt').read_text().strip())
    R = json.loads((rev / 'review.json').read_text())
    sel = R['selection']
    keys = sorted(sel, key=float)
    top = f"{R['best']['v']:.3f}" if R['best']['v'] > 0.0705 else keys[-1]
    vs = float(top)
    i = keys.index(top)
    prev_spec, prev_lab = (tuple(sel[keys[i - 1]]['spec']), f'stage {keys[i - 1]}') if i > 0 else (CT.spec_of(CT.PARENT.with_suffix('.zip')), 'B3-A 300K (0.070)')
    specs = [('V06-A2 400K', B.b_spec(None), (110, 170, 255)), ('V06-B3-A 300K', CT.spec_of(str(CT.PARENT) + '.zip'), (255, 190, 90)),
             (f'prev: {prev_lab}', prev_spec, (120, 230, 140)),
             (f"V06-C {top} m/s{'' if top in [f'{v:.3f}' for v in R['confirmed']] else ' (not confirmed)'}", tuple(sel[top]['spec']), (240, 120, 220))]
    if i == 0:
        specs = [specs[0], specs[1], specs[3]]
    start = 'legacy' if a.mode == 'steady_legacy' else 'robot'
    out = Path(a.out) if a.out else rev / (f'video_{a.mode}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    orig = CE.V5.set_target
    if a.mode == 'accel':
        CE.V5.set_target = CE._install_schedule((0.070, 6.0, 0.01, vs))
    panels, metrics = [], {}
    try:
        for title, sp, color in specs:
            env, rec, stop, h0, dt, st = VID.sim(sp, 'v2', vs, start, a.case, a.seed, a.seconds)
            p = {'title': title, 'color': color, 'sub': f"command {'0.070 -> ' if a.mode == 'accel' else ''}{vs:.3f} m/s, {start} start", 'warn': False, 'env': env,
                 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt,
                 'sub2': f"{a.case}, seed {a.seed}; surge {st.get('st_surge_mm_06', float('nan')):.0f} mm, pitch +{st.get('st_pitch_max', float('nan')):.1f} deg"}
            CV.derive(p)
            p['look_z'] = float(rec['com'][0][2])
            panels.append(p)
            t, fwd = np.array(rec['t']), np.array(p['fwd'])
            k = (t >= 10.0) & (t <= 16.0)
            metrics[title] = {**{kk: (float(x) if isinstance(x, (int, float, np.floating)) else x) for kk, x in st.items()}, 'distance_m': float(fwd[-1]), 'stop': stop,
                              'speed_10_16s': float((fwd[k][-1] - fwd[k][0]) / (t[k][-1] - t[k][0])) if k.sum() > 10 else float('nan')}
            print(f"{title}: distance {100 * fwd[-1]:+.1f} cm; stop {stop}", flush=True)
    finally:
        CE.V5.set_target = orig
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
    (out / 'meta.json').write_text(json.dumps({'frame_dt': CV.FRAME_DT, 'frames': n, 'args': vars(a), 'v_star': vs}, indent=1, default=float))
    CV.encode_mp4(out / 'frames', out / 'startup_3s_0.25x.mp4', 0.25 / CV.FRAME_DT, limit=int(round(3.0 / CV.FRAME_DT)))
    CV.encode_mp4(out / 'frames', out / ('walk_accel.mp4' if a.mode == 'accel' else 'walk_1m.mp4'), 1.0 / CV.FRAME_DT)
    print('video ->', out)


if __name__ == '__main__':
    main()
