#!/usr/bin/env python3
"""Heading vs distance travelled, B vs C at +-45 deg, scripted arcs and the Phase 1 checkpoints B1 / C1 (SIMULATION ONLY, CMP_DEV only).

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/heading_distance.py --offset 650 --n 6

Same measurement as dev_probes/lookahead_probe.py (heading when the torso first reaches each distance from the start, 2.5 mm grid),
Phase 1 controller (80 mm lead), left and right turns kept separate (not mirrored). Median and 25-75 % band of completed turns.
OUTPUT results/phase2/heading_distance_45deg.{json,png}
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / 'dev_probes'))
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import p2_common as P2  # noqa: E402
import lookahead_probe as LP  # noqa: E402

COL = {'B': (37, 125, 224), 'C': (244, 114, 48)}


def worker(task):
    LP.set_angle(abs(task['angle_deg']))
    return LP.worker(task)


def figure(rows, A, out):
    from PIL import Image, ImageDraw
    S = 2
    W, H = 1500 * S, 820 * S
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    LP.set_angle(A)
    dgrid = LP.DGRID
    d_star, thr = LP.test_point()
    f = LP.font
    d.text((30 * S, 16 * S), f'Heading vs distance travelled, B (R 20 cm) vs C (R 30 cm), {A:.0f}° turns, CMP_DEV (simulation)', fill=(25, 25, 25), font=f(20 * S, True))
    d.text((30 * S, 46 * S), 'Solid: median heading of completed turns when the torso first reaches each distance; band: 25-75 %; dashed: the intended arc '
                             f'(heading = distance / R). Dotted: {1000 * d_star:.1f} mm (half of B\'s arc).', fill=(102, 102, 102), font=f(13 * S))
    panels = [('scripted', 'left'), ('scripted', 'right'), ('phase1', 'left'), ('phase1', 'right')]
    names = {'scripted': 'Scripted arc (Phase 1 controller)', 'phase1': 'B1 / C1 checkpoints (Phase 1 controller)'}
    pw, gap = 330 * S, 34 * S
    xmax, ymax = 1000 * dgrid[-1], A + 8.0
    res = {}
    for k, (grp, side) in enumerate(panels):
        x0, y0 = 50 * S + k * (pw + gap), 120 * S
        x1, y1 = x0 + pw, y0 + 470 * S
        X = lambda dm: x0 + (x1 - x0) * dm / xmax
        Y = lambda hd: y1 - (y1 - y0) * (hd + 3) / (ymax + 3)
        d.rectangle([x0, y0, x1, y1], outline=(200, 200, 200), width=S)
        for hd in range(0, int(ymax) + 1, 10):
            d.line([(x0, Y(hd)), (x1, Y(hd))], fill=(236, 236, 236), width=S)
            d.text((x0 - 26 * S, Y(hd) - 7 * S), f'{hd}', fill=(102, 102, 102), font=f(11 * S))
        for dm in range(0, int(xmax) + 1, 50):
            d.text((X(dm) - 8 * S, y1 + 4 * S), f'{dm}', fill=(102, 102, 102), font=f(11 * S))
        for yy in range(int(y0), int(y1), 8 * S):
            d.line([(X(1000 * d_star), yy), (X(1000 * d_star), yy + 3 * S)], fill=(130, 130, 130), width=S)
        d.text((x0, y0 - 44 * S), names[grp], fill=(25, 25, 25), font=f(13 * S, True))
        d.text((x0, y0 - 24 * S), f'{side.upper()} turns ({"+" if side == "left" else "−"}{A:.0f}°)', fill=(60, 60, 60), font=f(13 * S, True))
        lines = []
        for br in ('C', 'B'):
            R = CS.RADII[br]
            ideal = [(X(1000 * dg), Y(min(A, math.degrees(dg / R)))) for dg in dgrid]
            for i in range(0, len(ideal) - 1, 2):
                d.line([ideal[i], ideal[i + 1]], fill=COL[br], width=2 * S)
            rr = [r for r in rows if r.get('grp') == grp and r.get('branch') == br and r.get('side') == side and r.get('standable') and r.get('completed') and not r.get('unsafe') and 'h_at_d' in r]
            hs = np.array([r['h_at_d'] for r in rr]) if rr else None
            allr = [r for r in rows if r.get('grp') == grp and r.get('branch') == br and r.get('side') == side and r.get('standable')]
            stops = sum(bool(r.get('unsafe')) for r in allr)
            if hs is None or not len(hs):
                continue
            med, q1, q3 = (np.nanpercentile(hs, p, axis=0) for p in (50, 25, 75))
            band = [(X(1000 * g), Y(v)) for g, v in zip(dgrid, q3) if np.isfinite(v)] + [(X(1000 * g), Y(v)) for g, v in reversed(list(zip(dgrid, q1))) if np.isfinite(v)]
            if len(band) > 2:
                ov = Image.new('RGBA', im.size, (0, 0, 0, 0))
                ImageDraw.Draw(ov).polygon(band, fill=COL[br] + (50,))
                im.paste(Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB'))
                d = ImageDraw.Draw(im)
            pts = [(X(1000 * g), Y(v)) for g, v in zip(dgrid, med) if np.isfinite(v)]
            if len(pts) > 1:
                d.line(pts, fill=COL[br], width=4 * S)
            ig = int(np.argmin(np.abs(dgrid - d_star)))
            h_star = float(np.nanmedian(hs[:, ig]))
            fin = float(np.median([abs(r['heading_err_deg'] + A * (1 if r['angle_deg'] > 0 else -1)) for r in rr]))
            res[f'{grp}/{side}/{br}'] = {'n': len(allr), 'completed': len(rr), 'stops': stops, 'heading_at_dstar_med': h_star, 'final_heading_med': fin,
                                        'median_curve': [None if not np.isfinite(v) else round(float(v), 2) for v in med]}
            lines.append(f"{br}: {h_star:4.1f}° at {1000 * d_star:.1f} mm, final {fin:4.1f}°, {len(rr)}/{len(allr)} done, {stops} stops")
        for i, ln in enumerate(lines):
            d.text((x0, y1 + 26 * S + 18 * S * i), ln, fill=(60, 60, 60), font=f(12 * S))
        if f'{grp}/{side}/B' in res and f'{grp}/{side}/C' in res:
            gap_s = res[f'{grp}/{side}/B']['heading_at_dstar_med'] - res[f'{grp}/{side}/C']['heading_at_dstar_med']
            res[f'{grp}/{side}/gap_at_dstar'] = gap_s
            d.text((x0, y1 + 26 * S + 18 * S * 2), f'B − C at {1000 * d_star:.1f} mm: {gap_s:+.1f}° (needs ≥ {thr:.1f}°)', fill=(25, 25, 25), font=f(12 * S, True))
    lx, ly = 50 * S, H - 50 * S
    for i, (br, txt) in enumerate((('B', 'B  R 20 cm'), ('C', 'C  R 30 cm'))):
        d.line([lx + i * 200 * S, ly + 8 * S, lx + i * 200 * S + 34 * S, ly + 8 * S], fill=COL[br], width=4 * S)
        d.text((lx + i * 200 * S + 42 * S, ly), txt, fill=(25, 25, 25), font=f(13 * S))
    d.text((lx + 420 * S, ly), 'x: distance from the start (mm);  y: heading change toward the turn (deg). Left and right are not mirrored together.',
           fill=(102, 102, 102), font=f(12 * S))
    im.resize((W // S, H // S), Image.LANCZOS).save(out)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--angle', type=float, default=45.0)
    ap.add_argument('--offset', type=int, default=650)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    P2.log_dev_use('heading_distance (scripted B/C and B1/C1, Phase 1 controller)', a.offset, a.n, ['B-scripted', 'C-scripted', 'B1', 'C1'], a.angle)
    import cmp_scenarios as SC
    tasks = []
    for grp, names in (('scripted', {'B': 'B-scripted', 'C': 'C-scripted'}), ('phase1', {'B': 'B1', 'C': 'C1'})):
        for br, nm in names.items():
            cand = P2.cand(nm)
            for t in SC.matched_tasks(cand, 'CMP_DEV', a.n, a.angle, offset=a.offset, post_hold_s=1.0, sweep=False):
                tasks.append({**t, 'variant': grp, 'branch': br, 'grp': grp})
    rows = P2.pool_map(worker, tasks, a.workers)
    for t, r in zip(tasks, rows):
        r['grp'], r['side'] = t['grp'], 'left' if t['angle_deg'] > 0 else 'right'
    out = P2.OUT / f'heading_distance_{a.angle:.0f}deg'
    res = figure([r for r in rows if 'error' not in r], a.angle, str(out) + '.png')
    out.with_suffix('.json').write_text(json.dumps({'summary': res, 'errors': [r for r in rows if 'error' in r], 'doc': __doc__,
                                                    'seeds': f'CMP_DEV offset {a.offset}, n={a.n} per cell, 6 cells, left/right'}, indent=1, default=float))
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'median_curve'}) for k, v in res.items()}, indent=1))


if __name__ == '__main__':
    main()
