#!/usr/bin/env python3
"""DEV probe (SIMULATION ONLY, evaluation only, CMP_DEV seeds only; CMP_VALID / CMP_FINAL untouched):
does a shorter or radius-scaled heading lookahead make the scripted B (R 20 cm) and C (R 30 cm) walk two DISTINCT arcs
without more protective stops?

    .venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/lookahead_probe.py                       # 15 deg, CMP_DEV offset 1100 (done)
    .venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/lookahead_probe.py --angle 45 --offset 1300   # the +-45 deg diagnostic
The lookahead is the existing arc_controller parameter lead_m (heading target = min(|A|, (odometry + lead_m) / R)), passed per
candidate - no code change to the frozen training modules. Variants (all else identical, dist_bias -0.03 m as prepared):
  current  lead 80 mm (as prepared)          none   lead 0
  fixed30  lead 30 mm                        rs3 / rs6   radius-scaled: lead = R x 3 deg / R x 6 deg (same lead ANGLE for B and C:
                                                                          B 10.5 / 20.9 mm, C 15.7 / 31.4 mm)
DECISION RULE (fixed before running): a variant gives two distinct arcs if
  1) heading at d* = half of B's arc length (snapped to the 2.5 mm grid; 25 mm at 15 deg, 77.5 mm at 45 deg): median B - median C
     >= max(1.5 deg, 0.6 x the ideal gap at d*) (1.5 deg at 15 deg, 4.4 deg at 45 deg);
  2) >= 75 % of each branch's completed turns end closer to their OWN intended endpoint than to the other branch's;
  3) protective stops (B + C) <= the current variant's on the same matched seeds.
OUTPUT results/dev_lookahead_probe[_<A>deg].json and results/plots/dev_lookahead_probe[_<A>deg].png (heading vs distance, B vs C,
per variant); the 15 deg run keeps the original names. --out-json / --out-png override.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402

VARIANTS = {'current': lambda R: 0.08, 'none': lambda R: 0.0, 'fixed30': lambda R: 0.03,
            'rs3': lambda R: R * math.radians(3.0), 'rs6': lambda R: R * math.radians(6.0)}
ANGLE = 15.0
DGRID = np.arange(0.0, 0.0805, 0.0025)        # distance-from-start grid for the heading profile [m] (rescaled by set_angle)


def set_angle(A):
    global ANGLE, DGRID
    ANGLE = float(A)
    DGRID = np.arange(0.0, max(0.0805, 1.15 * CS.RADII['C'] * math.radians(ANGLE)) + 1e-9, 0.0025)


def test_point():
    d_star = round(0.5 * CS.RADII['B'] * math.radians(ANGLE) / 0.0025) * 0.0025
    ideal = math.degrees(min(math.radians(ANGLE), d_star / CS.RADII['B'])) - math.degrees(min(math.radians(ANGLE), d_star / CS.RADII['C']))
    return d_star, max(1.5, 0.6 * ideal)


def worker(task):
    try:
        r = SC.run_episode(task, trace=True)
    except Exception as ex:
        return {'error': repr(ex), 'cand': task['cand']['name']}
    tr = r.pop('trace')
    r.pop('plant')
    r.pop('sweep_mask', None)
    xy0, yaw0 = r.pop('start')
    st = tr['status']
    keep = {k: r.get(k) for k in ('cand', 'cell', 'seed', 'angle_deg', 'standable', 'unsafe', 'unsafe_reason', 'completed', 'heading_err_deg',
                                  'end_err_mm', 'arc_dev_max_mm', 'final_xy_mm', 'turn_s')}
    keep['variant'], keep['branch'] = task['variant'], task['branch']
    set_angle(abs(task['angle_deg']))
    if xy0 is None:
        return keep
    i0 = next(i for i, s in enumerate(st) if s != 'hold_home')
    i1 = next((i for i in range(i0, len(st)) if st[i] == 'hold_home'), len(st) - 1)
    P = CS.to_start_frame(np.array([tr['x'][i0:i1 + 1], tr['y'][i0:i1 + 1]]).T, xy0, yaw0)
    sg = 1.0 if task['angle_deg'] > 0 else -1.0
    P[:, 1] *= sg                                                      # mirror right turns onto left
    h = sg * np.degrees(np.array(tr['yaw'][i0:i1 + 1]) - yaw0)
    dist = np.maximum.accumulate(np.linalg.norm(P, axis=1))           # monotone distance-from-start
    keep['h_at_d'] = [float(h[np.argmax(dist >= dg)]) if (dist >= dg).any() else float('nan') for dg in DGRID]
    keep['path_mm'] = (1000 * P[::5]).round(1).tolist()
    keep['final_m'] = P[-1].tolist()
    return keep


def font(sz, b=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if b else '/System/Library/Fonts/Supplemental/Arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def figure(res, rows, out):
    from PIL import Image, ImageDraw
    S = 2
    names = list(VARIANTS)
    W, H = 1600 * S, 760 * S
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    COL = {'B': (37, 125, 224), 'C': (244, 114, 48)}
    d_star, thr = test_point()
    xmax = 1000 * DGRID[-1]
    ymax = ANGLE + 5.0
    d.text((30 * S, 16 * S), f'Heading vs distance travelled, scripted B (R 20 cm) vs C (R 30 cm), {ANGLE:.0f}° turns, CMP_DEV, left + mirrored right',
           fill=(25, 25, 25), font=font(20 * S, True))
    d.text((30 * S, 48 * S), 'Solid: median actual heading; band: 25-75 %; dashed: the intended arc (heading = distance / R). Separation of B and C '
                             f'(dotted line at {1000 * d_star:.1f} mm, needs >= {thr:.1f}°) is decision test 1.', fill=(102, 102, 102), font=font(13 * S))
    pw, gap = 290 * S, 22 * S
    for k, v in enumerate(names):
        x0, y0 = 40 * S + k * (pw + gap), 110 * S
        x1, y1 = x0 + pw, y0 + 380 * S
        X = lambda dm: x0 + (x1 - x0) * dm / xmax
        Y = lambda hd: y1 - (y1 - y0) * (hd + 2) / (ymax + 2)
        d.rectangle([x0, y0, x1, y1], outline=(194, 194, 194), width=S)
        for hd in range(0, int(ymax) + 1, 3 if ANGLE <= 20 else (10 if ANGLE <= 60 else 15)):
            d.line([(x0, Y(hd)), (x1, Y(hd))], fill=(235, 235, 235), width=S)
            d.text((x0 - 26 * S, Y(hd) - 7 * S), f'{hd}', fill=(102, 102, 102), font=font(11 * S))
        for dm in range(0, int(xmax) + 1, 20 if xmax <= 100 else (50 if xmax <= 300 else 100)):
            d.text((X(dm) - 8 * S, y1 + 4 * S), f'{dm}', fill=(102, 102, 102), font=font(11 * S))
        for yy in range(int(y0), int(y1), 8 * S):
            d.line([(X(1000 * d_star), yy), (X(1000 * d_star), yy + 3 * S)], fill=(120, 120, 120), width=S)
        for br in ('C', 'B'):
            R = CS.RADII[br]
            ideal = [(X(1000 * dg), Y(min(ANGLE, math.degrees(dg / R)))) for dg in DGRID]
            for i in range(0, len(ideal) - 1, 2):
                d.line([ideal[i], ideal[i + 1]], fill=COL[br], width=2 * S)
            hs = np.array([r['h_at_d'] for r in rows if r.get('variant') == v and r.get('branch') == br and r.get('completed') and 'h_at_d' in r])
            if len(hs):
                med, q1, q3 = (np.nanpercentile(hs, p, axis=0) for p in (50, 25, 75))
                band = [(X(1000 * dg), Y(a)) for dg, a in zip(DGRID, q3) if np.isfinite(a)] + \
                       [(X(1000 * dg), Y(a)) for dg, a in reversed(list(zip(DGRID, q1))) if np.isfinite(a)]
                if len(band) > 2:
                    ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
                    ImageDraw.Draw(ov).polygon(band, fill=COL[br] + (50,))
                    im.paste(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'))
                    d = ImageDraw.Draw(im)
                pts = [(X(1000 * dg), Y(a)) for dg, a in zip(DGRID, med) if np.isfinite(a)]
                if len(pts) > 1:
                    d.line(pts, fill=COL[br], width=4 * S)
        s = res['variants'][v]
        d.text((x0, y0 - 46 * S), f"{v}: lead B {1000 * VARIANTS[v](0.2):.0f} mm / C {1000 * VARIANTS[v](0.3):.0f} mm", fill=(25, 25, 25), font=font(14 * S, True))
        verdict = 'DISTINCT' if s['distinct'] else 'not distinct'
        d.text((x0, y0 - 24 * S), verdict, fill=(10, 140, 35) if s['distinct'] else (220, 60, 61), font=font(13 * S, True))
        lines = [f"h@{1000 * d_star:.0f}mm B {s['B']['h25_med']:.1f}° / C {s['C']['h25_med']:.1f}°  (gap {s['h25_gap']:+.1f})",
                 f"own endpoint B {100 * s['B']['own_end']:.0f} % / C {100 * s['C']['own_end']:.0f} %",
                 f"stops B {s['B']['stops']} + C {s['C']['stops']} = {s['stops']} (current {res['variants']['current']['stops']})",
                 f"heading err median B {s['B']['err_med']:+.1f}° / C {s['C']['err_med']:+.1f}°",
                 f"endpoint err median B {s['B']['end_med']:.0f} / C {s['C']['end_med']:.0f} mm"]
        for i, ln in enumerate(lines):
            d.text((x0, y1 + 26 * S + 19 * S * i), ln, fill=(60, 60, 60), font=font(12 * S))
    d.text((40 * S, H - 26 * S), 'x: distance from the start (mm);  y: heading change (deg).  Blue = B (R 20 cm), orange = C (R 30 cm).', fill=(102, 102, 102), font=font(12 * S))
    im.resize((W // S, H // S), Image.LANCZOS).save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--offset', type=int, default=1100, help='inside CMP_DEV (1100 = the 15 deg run; use 1300 for 45 deg)')
    ap.add_argument('--out-json', default=None)
    ap.add_argument('--out-png', default=None)
    a = ap.parse_args()
    set_angle(a.angle)
    sfx = '' if a.angle == 15.0 else f'_{a.angle:.0f}deg'
    out_json = Path(a.out_json) if a.out_json else CS.EXP / 'results' / f'dev_lookahead_probe{sfx}.json'
    out_png = Path(a.out_png) if a.out_png else CS.EXP / 'results' / 'plots' / f'dev_lookahead_probe{sfx}.png'
    tasks = []
    for v, fn in VARIANTS.items():
        for br, R in CS.RADII.items():
            cand = {'name': f'{v}/{br}', 'kind': 'arc', 'radius': R, 'params': {'lead_m': fn(R)}}
            for t in SC.matched_tasks(cand, 'CMP_DEV', a.n, a.angle, offset=a.offset, post_hold_s=1.0, sweep=False):
                tasks.append({**t, 'variant': v, 'branch': br})
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as pool:
        rows = pool.map(worker, tasks, chunksize=2)
    errs = [r for r in rows if 'error' in r]
    rows = [r for r in rows if 'error' not in r and r.get('standable')]
    ends = {br: CS.arc_point(R, math.radians(a.angle)) for br, R in CS.RADII.items()}
    d_star, thr = test_point()
    ig = int(np.argmin(np.abs(DGRID - d_star)))
    res = {'variants': {}, 'rule': __doc__, 'errors': len(errs), 'angle_deg': a.angle, 'test_point_mm': 1000 * d_star, 'gap_threshold_deg': thr,
           'seeds': f'CMP_DEV offset {a.offset}, n={a.n} per cell, 6 cells, left/right, {a.angle:.0f} deg'}
    for v in VARIANTS:
        out = {}
        for br in ('B', 'C'):
            rr = [r for r in rows if r['variant'] == v and r['branch'] == br]
            done = [r for r in rr if r['completed'] and not r['unsafe']]
            other = 'C' if br == 'B' else 'B'
            own = [np.linalg.norm(np.array(r['final_m']) - ends[br]) < np.linalg.norm(np.array(r['final_m']) - ends[other]) for r in done]
            h25 = [r['h_at_d'][ig] for r in done if np.isfinite(r['h_at_d'][ig])]
            reasons = {}
            for r in rr:
                if r['unsafe']:
                    reasons[r['unsafe_reason']] = reasons.get(r['unsafe_reason'], 0) + 1
            out[br] = {'n': len(rr), 'completed': len(done), 'stops': sum(r['unsafe'] for r in rr), 'stop_reasons': reasons,
                       'h25_med': float(np.median(h25)) if h25 else float('nan'), 'own_end': float(np.mean(own)) if own else float('nan'),
                       'err_med': float(np.median([r['heading_err_deg'] * (1 if r['angle_deg'] > 0 else -1) for r in done])) if done else float('nan'),
                       'err_p95': float(np.percentile([abs(r['heading_err_deg']) for r in done], 95)) if done else float('nan'),
                       'end_med': float(np.median([r['end_err_mm'] for r in done])) if done else float('nan'),
                       'end_p95': float(np.percentile([r['end_err_mm'] for r in done], 95)) if done else float('nan'),
                       'dev_p95': float(np.percentile([r['arc_dev_max_mm'] for r in done], 95)) if done else float('nan'),
                       'final_med_mm': (1000 * np.median([r['final_m'] for r in done], axis=0)).round(1).tolist() if done else None,
                       'lead_mm': 1000 * VARIANTS[v](CS.RADII[br]),
                       'steer_target_t0_deg': min(a.angle, math.degrees(VARIANTS[v](CS.RADII[br]) / CS.RADII[br]))}
        out['h25_gap'] = out['B']['h25_med'] - out['C']['h25_med']
        out['stops'] = out['B']['stops'] + out['C']['stops']
        res['variants'][v] = out
    cur = res['variants']['current']['stops']
    for v, out in res['variants'].items():
        out['tests'] = {'1_heading_gap': bool(out['h25_gap'] >= thr), '2_own_endpoint': bool(out['B']['own_end'] >= 0.75 and out['C']['own_end'] >= 0.75),
                        '3_stops_not_more': bool(out['stops'] <= cur)}
        out['distinct'] = all(out['tests'].values())
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=1, default=float))
    figure(res, rows, out_png)
    for v, o in res['variants'].items():
        print(f"{v:8s} [{a.angle:.0f} deg, test at {1000 * d_star:.1f} mm >= {thr:.1f} deg] t0 target B {o['B']['steer_target_t0_deg']:4.1f} C {o['C']['steer_target_t0_deg']:4.1f} | h@d* B {o['B']['h25_med']:5.1f} C {o['C']['h25_med']:5.1f} "
              f"gap {o['h25_gap']:+.1f} | own-end B {o['B']['own_end']:.2f} C {o['C']['own_end']:.2f} | stops {o['stops']} {o['B']['stop_reasons']} {o['C']['stop_reasons']} "
              f"| err med B {o['B']['err_med']:+.1f} C {o['C']['err_med']:+.1f} p95 {o['B']['err_p95']:.1f}/{o['C']['err_p95']:.1f} | end med {o['B']['end_med']:.0f}/{o['C']['end_med']:.0f} "
              f"p95 {o['B']['end_p95']:.0f}/{o['C']['end_p95']:.0f} | n {o['B']['n']}/{o['C']['n']} -> {'DISTINCT' if o['distinct'] else 'no'} {o['tests']}")
    print('errors', len(errs))


if __name__ == '__main__':
    main()
