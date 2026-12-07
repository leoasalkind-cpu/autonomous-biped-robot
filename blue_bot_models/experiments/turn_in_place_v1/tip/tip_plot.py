#!/usr/bin/env python3
"""Top-down plot of left and right turns on matched conditions (SIMULATION ONLY; simulator ground truth).

    .venv/bin/python experiments/turn_in_place_v1/tip/tip_plot.py --angle 15 --out results/plots/baseline_15.png [--policy ckpt.actor.npz]
Two panels (turn_left | turn_right), the SAME (cell, seed) pairs in both. Per episode: torso path from the command to HOLD_HOME
(thin line; the first episode drawn thick), sole outlines at the start (grey) and at HOLD_HOME (filled, series colour).
Arrows from the start point: start heading (grey), target heading (dashed), finish heading (series colour; first episode).
Frame: start heading points up, start position at the origin. Grid 10 mm.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import tip_scenarios as SC  # noqa: E402
import tip_sim as SIM  # noqa: E402

SURFACE, TEXT, TEXT2, GRID, GREY = '#ffffff', '#191919', '#666666', '#e6e6e6', '#9c9c9c'
SERIES = {'left': '#257de0', 'right': '#f47230'}       # categorical slots 1 and 2 (validated default palette)


def font(sz, bold=False):
    for p in ('/System/Library/Fonts/Helvetica.ttc', '/Library/Fonts/Arial.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf'):
        try:
            return ImageFont.truetype(p, sz, index=1 if bold and p.endswith('.ttc') else 0)
        except OSError:
            continue
    return ImageFont.load_default()


def episodes(angle, pairs, policy):
    out = []
    for cell, seed in pairs:
        for sg in (+1, -1):
            r = SC.run_episode(dict(cell=cell, seed=seed, angle_deg=sg * angle, turn_policy=policy, post_hold_s=1.0), trace=True)
            p = r.pop('plant')
            half = p.env.model.geom_size[p.sole_geoms][:, :2].copy()
            tr = r['trace']
            i0 = next(i for i, s in enumerate(tr['status']) if s in ('turning', 'settling'))
            i1 = next((i for i in range(i0, len(tr['status'])) if tr['status'][i] == 'hold_home'), len(tr['status']) - 1)
            out.append(dict(row=r, half=half, x=np.array(tr['x'][i0 - 1:i1 + 1]), y=np.array(tr['y'][i0 - 1:i1 + 1]),
                            yaw=np.array(tr['yaw'][i0 - 1:i1 + 1]), soles0=tr['soles'][i0 - 1], soles1=tr['soles'][i1]))
    return out


def draw(eps, angle, title, out_png, S=2):
    W, H = 1500 * S, 900 * S
    im = Image.new('RGB', (W, H), SURFACE)
    d = ImageDraw.Draw(im)
    fT, fL, fS = font(26 * S, True), font(17 * S), font(14 * S)
    head = [(40 * S, 24 * S, title, TEXT, fT), (40 * S, 62 * S, f'Top-down, simulator ground truth. Start heading up; origin = torso at the command; grid 10 mm; '
                             f'the same {len(eps) // 2} (cell, seed) pairs in both panels.', TEXT2, fS)]
    span = 0.44                                                 # metres shown per panel (square)
    for k, side in enumerate(('left', 'right')):
        E = [e for e in eps if e['row']['direction'] == side]
        px0, py0, pw = (40 + k * 730) * S, 120 * S, 680 * S
        sc = pw / span
        cx, cy = px0 + pw / 2, py0 + pw / 2

        def P(v):                                               # robot start frame (fwd up, left = left) -> pixels
            return (cx - v[1] * sc, cy - v[0] * sc)
        for g in np.arange(-span / 2, span / 2 + 1e-9, 0.01):
            col = '#cfcfcf' if abs(g) < 1e-9 else GRID
            d.line([P((g, -span / 2)), P((g, span / 2))], fill=col, width=S)
            d.line([P((-span / 2, g)), P((span / 2, g))], fill=col, width=S)
        c = SERIES[side]
        for j, e in enumerate(reversed(E)):
            j = len(E) - 1 - j
            y0, x0, yy0 = e['yaw'][0], e['x'][0], e['y'][0]
            R = np.array([[math.cos(y0), math.sin(y0)], [-math.sin(y0), math.cos(y0)]])   # world -> start frame
            pts = [P(R @ np.array([x - x0, y - yy0])) for x, y in zip(e['x'], e['y'])]
            if j == 0:
                for poly_w, fill in ((e['soles0'], None), (e['soles1'], c)):
                    for leg in (0, 1):
                        poly = [P(R @ (q - [x0, yy0])) for q in poly_w[leg]]
                        if fill is None:
                            d.polygon(poly, outline=GREY, width=2 * S)
                        else:
                            d.polygon(poly, fill=fill, outline=SURFACE, width=2 * S)
            d.line(pts, fill=c, width=(4 if j == 0 else 2) * S, joint='curve')
            d.ellipse([pts[-1][0] - 5 * S, pts[-1][1] - 5 * S, pts[-1][0] + 5 * S, pts[-1][1] + 5 * S], fill=c, outline=SURFACE, width=2 * S)
        e = E[0]
        L = 0.12
        sg = 1 if side == 'left' else -1
        fin = e['yaw'][-1] - e['yaw'][0]
        for a, col, dash, lab in ((0.0, GREY, False, 'start'), (sg * math.radians(angle), TEXT2, True, f'target {sg * angle:+.0f}°'),
                                  (fin, c, False, f'finish {math.degrees(fin):+.1f}°')):
            tip = (L * math.cos(a), L * math.sin(a))
            p0, p1 = P((0, 0)), P(tip)
            if dash:
                n = 12
                for i in range(0, n, 2):
                    d.line([(p0[0] + (p1[0] - p0[0]) * i / n, p0[1] + (p1[1] - p0[1]) * i / n),
                            (p0[0] + (p1[0] - p0[0]) * (i + 1) / n, p0[1] + (p1[1] - p0[1]) * (i + 1) / n)], fill=col, width=2 * S)
            else:
                d.line([p0, p1], fill=col, width=3 * S)
            ang = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            for s_ in (-1, 1):
                d.line([p1, (p1[0] - 14 * S * math.cos(ang + s_ * 0.45), p1[1] - 14 * S * math.sin(ang + s_ * 0.45))], fill=col, width=3 * S)
            off = {'start': (8, -26), 'target': (8 if sg < 0 else -150, -10), 'finish': (8 if sg > 0 else -150, 10)}[lab.split()[0]]
            d.text((p1[0] + off[0] * S, p1[1] + off[1] * S), lab, fill=TEXT, font=fS)
        # clip: blank everything drawn outside this panel's square
        if k == 0:
            d.rectangle([0, 0, W, py0 - 1], fill=SURFACE)
            d.rectangle([px0 + pw + 1, py0, px0 + pw + 49 * S, H], fill=SURFACE)
            d.rectangle([0, py0, px0 - 1, H], fill=SURFACE)
        else:
            d.rectangle([px0 - 49 * S, 0, W, py0 - 1], fill=SURFACE)
            d.rectangle([px0 + pw + 1, 0, W, H], fill=SURFACE)
        d.rectangle([px0 - 40 * S, py0 + pw + 1, px0 + pw + 40 * S, H], fill=SURFACE)
        rows = [x['row'] for x in E]
        md = np.median([r['max_dist_mm'] for r in rows if r['reached_hold']]) if any(r['reached_hold'] for r in rows) else float('nan')
        me = np.median([abs(r['heading_err_deg']) for r in rows if r['reached_hold']]) if any(r['reached_hold'] for r in rows) else float('nan')
        nu = sum(r['unsafe'] for r in rows)
        d.text((px0, py0 + pw + 12 * S), f"turn_{side}({angle:.0f}°)", fill=TEXT, font=fL)
        d.text((px0, py0 + pw + 40 * S), f"median |heading error| {me:.1f}°, median max distance {md:.0f} mm, protective stops {nu}/{len(rows)}",
               fill=TEXT2, font=fS)
        d.line([(px0 + pw - 100 * S, py0 + pw - 20 * S), (px0 + pw - 100 * S + 0.05 * sc, py0 + pw - 20 * S)], fill=TEXT, width=3 * S)
        d.text((px0 + pw - 100 * S, py0 + pw - 46 * S), '50 mm', fill=TEXT, font=fS)
    for x_, y_, t_, c_, f_ in head:
        d.text((x_, y_), t_, fill=c_, font=f_)
    d.text((40 * S, H - 30 * S), 'Grey outlines: soles at the command. Filled: soles at HOLD_HOME (first pair). Lines: torso path, command -> HOLD_HOME; '
                                 'thick = first pair, dot = HOLD_HOME.', fill=TEXT2, font=fS)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    im.resize((W // S, H // S), Image.LANCZOS).save(out_png)
    print('wrote', out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--policy', default=None)
    ap.add_argument('--out', default=str(EXP / 'results' / 'plots' / 'baseline_15.png'))
    ap.add_argument('--title', default=None)
    ap.add_argument('--n', type=int, default=6)
    a = ap.parse_args()
    cells = ['nominal', 'rand', 'grip_low', 'grip_high', 'stiff_slow', 'soft']
    pairs = []
    for c in cells:
        for s in SIM.seed_list('TIP_DEV', c, 10, offset=900):
            if SIM.TurnPlant(c, s).standable:
                pairs.append((c, s))
                break
    pairs = pairs[:a.n]
    eps = episodes(a.angle, pairs, a.policy)
    title = a.title or f"turn_in_place_v1 {'learned' if a.policy else 'scripted baseline'}: left vs right {a.angle:.0f}° turns"
    draw(eps, a.angle, title, Path(a.out))
    Path(a.out).with_suffix('.json').write_text(json.dumps([{k: v for k, v in e['row'].items() if k not in ('trace', 'events')} for e in eps],
                                                           indent=0, default=float))


if __name__ == '__main__':
    main()
