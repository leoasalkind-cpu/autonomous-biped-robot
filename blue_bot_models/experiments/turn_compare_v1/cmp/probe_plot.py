#!/usr/bin/env python3
"""Scripted steering probe, top-down (SIMULATION ONLY; simulator ground truth). Evaluation only - no learning.

    .venv/bin/python experiments/turn_compare_v1/cmp/probe_plot.py [--policy-B x.actor.npz] [--policy-C y.actor.npz] [--out ...png]
Grid: rows = B (R 20 cm) / C (R 30 cm), columns = 15 / 45 / 90 deg. In every panel: the intended left and right arcs (dashed) and
their endpoints (rings), and the actual torso path of turn_left (blue) and turn_right (orange) on the SAME (cell, seed) pairs -
one standable CMP_DEV seed per cell, all six cells - ending in a dot (where it came to rest in HOLD_HOME) with a short final-heading
tick. Start frame: start heading up, start torso position at the origin. Also writes <out>.json with the per-episode numbers.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import cmp_scenarios as SC  # noqa: E402

SURFACE, TEXT, TEXT2, GRID, AXIS, GREY = '#ffffff', '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#9c9c9c'
SERIES = {'left': '#257de0', 'right': '#f47230'}
ANGLES = (15.0, 45.0, 90.0)
KEEP = ('cand', 'cell', 'seed', 'angle_deg', 'direction', 'unsafe', 'unsafe_reason', 'completed', 'heading_err_deg', 'end_err_mm',
        'end_along_mm', 'end_across_mm', 'arc_dev_max_mm', 'turn_s', 'max_dist_mm', 'swept_area_cm2', 'clearance_radius_mm')


def path_worker(task):
    """one episode -> start-frame torso path (picklable; the plant stays in the worker)."""
    try:
        r = SC.run_episode(task, trace=True)
    except Exception as ex:                                     # reported, never dropped
        return {'error': repr(ex), **{k: task[k] for k in ('cell', 'seed', 'angle_deg')}, 'cand': task['cand']['name']}
    tr = r.pop('trace')
    r.pop('plant')
    r.pop('sweep_mask', None)
    xy0, yaw0 = r.pop('start')
    st = tr['status']
    i0 = next((i for i, s in enumerate(st) if s != 'hold_home'), 0)
    i1 = next((i for i in range(i0, len(st)) if st[i] == 'hold_home'), len(st) - 1)
    P = CS.to_start_frame(np.array([tr['x'][i0:i1 + 1], tr['y'][i0:i1 + 1]]).T, xy0, yaw0) if xy0 is not None else np.zeros((1, 2))
    out = {k: r.get(k) for k in KEEP}
    out.update(path=P.tolist(), yaw_end=float(tr['yaw'][i1] - yaw0) if yaw0 is not None else 0.0)
    return out


def font(sz, bold=False):
    from PIL import ImageFont
    for p in ('/System/Library/Fonts/Helvetica.ttc', '/System/Library/Fonts/Supplemental/Arial.ttf'):
        try:
            return ImageFont.truetype(p, sz, index=1 if bold and p.endswith('.ttc') else 0)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(eps, out_png, title, S=2):
    from PIL import Image, ImageDraw
    pw, gap, top, left = 430, 40, 150, 120
    W, H = (left + 3 * pw + 2 * gap + 40) * S, (top + 2 * pw + gap + 110) * S
    im = Image.new('RGB', (W, H), SURFACE)
    d = ImageDraw.Draw(im)
    fT, fL, fS = font(26 * S, True), font(17 * S, True), font(13 * S)
    d.text((40 * S, 22 * S), title, fill=TEXT, font=fT)
    d.text((40 * S, 60 * S), 'Top-down, simulator ground truth. Start heading up, start torso at the origin (+). Dashed: intended arc, ring: intended '
                             'endpoint. Lines: actual torso path; dot: where it came to rest', fill=TEXT2, font=fS)
    d.text((40 * S, 80 * S), 'in HOLD_HOME, tick: final heading. One standable CMP_DEV seed per cell (6 cells), the same pairs for left and right '
                             'and for both radii. Grid 50 mm.', fill=TEXT2, font=fS)
    lx = 40 * S
    for side in ('left', 'right'):
        d.line([(lx, 112 * S), (lx + 28 * S, 112 * S)], fill=SERIES[side], width=3 * S)
        d.text((lx + 36 * S, 104 * S), f'turn_{side}', fill=TEXT, font=fS)
        lx += 150 * S
    span = {15.0: 0.24, 45.0: 0.40, 90.0: 0.72}                      # metres shown per column (square)
    for ri, br in enumerate(('B', 'C')):
        R = CS.RADII[br]
        d.text((30 * S, (top + ri * (pw + gap) + pw / 2 - 20) * S), f'{br}1', fill=TEXT, font=fL)
        d.text((30 * S, (top + ri * (pw + gap) + pw / 2 + 2) * S), f'R {100 * R:.0f} cm', fill=TEXT2, font=fS)
        for ci, A in enumerate(ANGLES):
            ox, oy = (left + ci * (pw + gap)) * S, (top + ri * (pw + gap)) * S
            if ri == 0:
                d.text((ox, oy - 26 * S), f'±{A:.0f}°', fill=TEXT, font=fL)
            pim = Image.new('RGB', (pw * S, pw * S), SURFACE)        # each panel drawn on its own canvas = clipped to it
            dm, d = d, ImageDraw.Draw(pim)
            px0 = py0 = 0
            sp = span[A]
            sc = pw * S / sp
            cx, cy = px0 + pw * S / 2, py0 + pw * S * (0.80 if A < 60 else 0.62)

            def Pp(v):
                return (cx - v[1] * sc, cy - v[0] * sc)
            for g in np.arange(-1.0, 1.0001, 0.05):
                a = Pp((g, 0))[1]
                b = Pp((0, g))[0]
                if py0 < a < py0 + pw * S:
                    d.line([(px0, a), (px0 + pw * S, a)], fill=GRID, width=S)
                if px0 < b < px0 + pw * S:
                    d.line([(b, py0), (b, py0 + pw * S)], fill=GRID, width=S)
            for sg, side in ((1, 'left'), (-1, 'right')):
                poly = CS.arc_polyline(R, sg * math.radians(A), 80)
                for i in range(0, len(poly) - 1, 2):
                    d.line([Pp(poly[i]), Pp(poly[i + 1])], fill=GREY, width=2 * S)
                e = Pp(CS.arc_point(R, sg * math.radians(A)))
                d.ellipse([e[0] - 7 * S, e[1] - 7 * S, e[0] + 7 * S, e[1] + 7 * S], outline=TEXT2, width=2 * S)
            E = [x for x in eps if x.get('cand') == br and abs(x['angle_deg']) == A and 'path' in x]
            for x in E:
                c = SERIES[x['direction']]
                pts = [Pp(p) for p in x['path']]
                if len(pts) > 1:
                    d.line(pts, fill=c, width=2 * S, joint='curve')
                if x['completed']:
                    q = pts[-1]
                    yw = x['yaw_end']
                    t = Pp((x['path'][-1][0] + 0.06 * sp * math.cos(yw), x["path"][-1][1] + 0.06 * sp * math.sin(yw)))
                    d.line([q, t], fill=c, width=2 * S)
                    d.ellipse([q[0] - 4 * S, q[1] - 4 * S, q[0] + 4 * S, q[1] + 4 * S], fill=c, outline=SURFACE, width=S)
                else:
                    q = pts[-1]
                    d.line([(q[0] - 6 * S, q[1] - 6 * S), (q[0] + 6 * S, q[1] + 6 * S)], fill='#dc3c3d', width=3 * S)
                    d.line([(q[0] - 6 * S, q[1] + 6 * S), (q[0] + 6 * S, q[1] - 6 * S)], fill='#dc3c3d', width=3 * S)
            o = Pp((0, 0))
            d.line([(o[0] - 7 * S, o[1]), (o[0] + 7 * S, o[1])], fill=TEXT, width=2 * S)
            d.line([(o[0], o[1] - 7 * S), (o[0], o[1] + 7 * S)], fill=TEXT, width=2 * S)
            for side in ('left', 'right'):
                rr = [x for x in E if x['direction'] == side]
                ok = [x for x in rr if x['completed']]
                if ok:
                    he = np.median([abs(x['heading_err_deg']) for x in ok])
                    ee = np.median([x['end_err_mm'] for x in ok])
                    txt = f"{side[0].upper()}: heading error {he:.1f}°, endpoint error {ee:.0f} mm (medians), stops {sum(x['unsafe'] for x in rr)}/{len(rr)}"
                else:
                    txt = f"{side[0].upper()}: no completed turns ({len(rr)})"
                d.text((px0 + 8 * S, py0 + (8 if side == 'left' else 26) * S), txt, fill=TEXT2, font=fS)
            d.rectangle([0, 0, pw * S - 1, pw * S - 1], outline=AXIS, width=S)
            im.paste(pim, (ox, oy))
            d = dm
    d.text((40 * S, H - 40 * S), 'Red ×: the episode ended in a protective stop (no HOLD_HOME). Simulation only.', fill=TEXT2, font=fS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.resize((W // S, H // S), Image.LANCZOS).save(out_png)
    print('wrote', out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy-B', default=None)
    ap.add_argument('--policy-C', default=None)
    ap.add_argument('--out', default=str(EXP / 'results' / 'plots' / 'scripted_steering_probe.png'))
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    pairs = []
    for c in CS.CELL_NAMES:
        s = next(s for s in CS.seed_list('CMP_DEV', c, 20, offset=500) if CS.TurnPlant(c, s).standable)
        pairs.append((c, s))
    tasks = []
    for br, pol in (('B', a.policy_B), ('C', a.policy_C)):
        cand = {'name': br, 'kind': 'arc', 'radius': CS.RADII[br], 'policy': pol}
        for A in ANGLES:
            for c, s in pairs:
                for sg in (1, -1):
                    tasks.append(dict(cand=cand, cell=c, seed=s, angle_deg=sg * A, post_hold_s=1.0, sweep=False))
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(a.workers) as pool:
        eps = pool.map(path_worker, tasks, chunksize=1)
    errs = [e for e in eps if 'error' in e]
    if errs:
        print('ERRORS', errs)
    learned = a.policy_B or a.policy_C
    draw(eps, Path(a.out), f"turn_compare_v1 {'learned' if learned else 'scripted'} steering probe: intended vs actual arcs (B1 20 cm, C1 30 cm)")
    Path(a.out).with_suffix('.json').write_text(json.dumps({'pairs': pairs, 'episodes': [{k: v for k, v in e.items() if k != 'path'} for e in eps]},
                                                           indent=0, default=float))


if __name__ == '__main__':
    main()
