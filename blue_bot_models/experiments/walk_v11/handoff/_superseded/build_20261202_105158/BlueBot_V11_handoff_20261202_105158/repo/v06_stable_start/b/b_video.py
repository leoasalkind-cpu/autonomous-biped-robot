#!/usr/bin/env python3
"""V06-B comparison video (EVALUATION ONLY): Goal V2 | V05-A 450K | V06-A2 400K | V06-B, identical physics / mass / seed
(renderer and encoder: juan_imitation/compare_view.py, read-only; panel simulation: v06_video.sim).

    .venv/bin/python v06_stable_start/b/b_video.py [<B review dir>] [--start robot|legacy] [--mode matched|operating] [--case nominal|stiff_slow|m_shell]
    .venv/bin/python v06_stable_start/b/b_video.py --cruise runs_v2/v06_B2_speed/checkpoints/checkpoint_300k.zip --v 0.070 --out /tmp/v
--mode matched (default): all four at the SAME command (V06-B's selected stage target);
       operating: each at its own walking target (Goal V2 0.05, V05-A 0.065, V06-A2 0.065, V06-B its stage target).
Outputs <review>/video_<mode>_<start>[_<case>]/{startup_3s_0.25x.mp4, walk_1m.mp4, startup_metrics.json, meta.json, frames/}.
"""
import argparse, json, math, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_video as VID  # noqa: E402
import compare_view as CV  # noqa: E402
import b_common as B  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('review', nargs='?', default=None)
    ap.add_argument('--cruise', default=None)
    ap.add_argument('--v', type=float, default=None)
    ap.add_argument('--start', choices=('robot', 'legacy'), default='robot')
    ap.add_argument('--mode', choices=('matched', 'operating'), default='matched')
    ap.add_argument('--case', choices=('nominal', 'stiff_slow', 'm_shell'), default='nominal')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--out', default=None)
    ap.add_argument('--selftest-frames', action='store_true')
    a = ap.parse_args()
    if a.selftest_frames:
        a.seconds = 8.0
    if a.cruise:
        spec, vs, label, base_out = B.b_spec(a.cruise), float(a.v or 0.070), f'V06-B {Path(a.cruise).stem}', Path(a.cruise).parent.parent / 'review'
    else:
        rev = Path(a.review) if a.review else Path((V6 / 'results' / 'LATEST_REVIEW_B2.txt').read_text().strip())
        R = json.loads((rev / 'review.json').read_text())
        spec, vs, label, base_out = tuple(R['lock']['spec']), float(R['selected_stage']), f"V06-B {R['lock']['checkpoint']}", rev
    out = Path(a.out) if a.out else base_out / (f'video_{a.mode}_{a.start}' + ('' if a.case == 'nominal' else f'_{a.case}'))
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    m = a.mode == 'matched'
    panels_spec = [('GOAL V2', str(C.V2_BEST), vs if m else 0.05, (120, 230, 140), 'walk_v2_goal2_5m/best_goal_policy'),
                   ('V05-A 450K', (str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), vs if m else 0.065, (255, 190, 90), 'v05_A_cons/checkpoint_450k'),
                   ('V06-A2 400K', B.b_spec(None), vs if m else 0.065, (110, 170, 255), 'V05-A + V06-A2 startup correction'),
                   (label, spec, vs, (240, 120, 220), 'V06-A2 + cruising residual')]
    panels, metrics = [], {}
    for title, sp, v, color, sub in panels_spec:
        env, rec, stop, h0, dt, st = VID.sim(sp, 'v2', v, a.start, a.case, a.seed, a.seconds)
        p = {'title': title, 'color': color, 'sub': sub, 'warn': False, 'env': env, 'rec': rec, 'stop': stop, 'h0': h0, 'dt': dt,
             'sub2': f"{a.case}, seed {a.seed}, {a.start} start; command {v:.3f} m/s; surge {st.get('st_surge_mm_06', float('nan')):.0f} mm, "
                     f"pitch +{st.get('st_pitch_max', float('nan')):.1f} deg"}
        CV.derive(p)
        p['look_z'] = float(rec['com'][0][2])
        panels.append(p)
        t = np.array(rec['t']); fwd = np.array(p['fwd'])
        k = (t >= 6.0) & (t <= 12.0)
        cruise = float((fwd[k][-1] - fwd[k][0]) / (t[k][-1] - t[k][0])) if k.sum() > 10 else float('nan')
        metrics[title] = {**{kk: (float(x) if isinstance(x, (int, float, np.floating)) else x) for kk, x in st.items()}, 'command': v, 'speed_6_12s': cruise,
                          'distance_m': float(fwd[-1]), 'stop': stop}
        print(f"{title} @ {v:.3f}: distance {100 * fwd[-1]:+.1f} cm; speed 6-12 s {cruise:.3f} m/s; stop {stop}; surge {st.get('st_surge_mm_06', float('nan')):.1f} mm", flush=True)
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
