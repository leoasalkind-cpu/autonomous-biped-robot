#!/usr/bin/env python3
"""Overlay of the scripted B and C nominal 15 deg traces (existing motion-video CSVs; no new episodes). SIMULATION ONLY.

    .venv/bin/python experiments/turn_compare_v1/cmp/dev_probes/bc_overlay.py [--b CSV --c CSV --out PNG --title ...]
Panels (command -> HOLD_HOME, one clock): steering target + guard (commanded) heading, measured heading, forward-speed command with
braking start, and the top-down torso path with both intended arcs. Marks the first tick where ANY recorded signal of B and C
differs (|difference| > 1e-6 in a numeric column), and names the signals that differ there. -> <out>.png + <out>.json
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import cmp_sim as CS  # noqa: E402

MV = CS.EXP / 'results' / 'motion_videos'
COL = {'B': (37, 125, 224), 'C': (244, 114, 48)}


def load(p):
    rows = list(csv.DictReader(open(p)))
    i0 = next(i for i, r in enumerate(rows) if r['status'] != 'hold_home')
    i1 = next((i for i in range(i0, len(rows)) if rows[i]['status'] == 'hold_home'), len(rows) - 1)
    return rows[i0:i1 + 1], rows


def num(rows, k):
    return np.array([float(r[k]) if r[k] not in ('', None) else np.nan for r in rows])


def font(sz, b=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if b else '/System/Library/Fonts/Supplemental/Arial.ttf', sz)
    except OSError:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--b', default=str(MV / 'B-scripted_nominal' / 'B-scripted_nominal_trace.csv'))
    ap.add_argument('--c', default=str(MV / 'C-scripted_nominal' / 'C-scripted_nominal_trace.csv'))
    ap.add_argument('--out', default=str(CS.EXP / 'results' / 'plots' / 'bc_overlay_nominal_15.png'))
    ap.add_argument('--title', default='Scripted B (R 20 cm) vs C (R 30 cm), nominal dev case, turn_left 15°, command -> HOLD_HOME')
    a = ap.parse_args()
    (B, Ball), (C, Call) = load(a.b), load(a.c)
    # first difference over every numeric column, on the common clock (rows are the same 20 ms ticks from the same start)
    keys = [k for k in Ball[0] if k not in ('status', 'sub_phase', 'sas_mode', 'events', 't_s')]
    n = min(len(B), len(C))
    first = None
    for i in range(n):
        diff = []
        for k in keys:
            vb, vc = B[i][k], C[i][k]
            try:
                if abs(float(vb or 'nan') - float(vc or 'nan')) > 1e-6:
                    diff.append(k)
            except ValueError:
                pass
            if (vb == '') != (vc == ''):
                diff.append(k)
        if B[i]['sas_mode'] != C[i]['sas_mode']:
            diff.append('sas_mode')
        if diff:
            first = {'t': float(B[i]['t_from_command_s']), 'signals': sorted(set(diff)),
                     'B': {k: B[i][k] for k in ('speed_cmd_mps', 'sas_mode', 'steer_target_deg_from_start', 'heading_cmd_deg_from_start')},
                     'C': {k: C[i][k] for k in ('speed_cmd_mps', 'sas_mode', 'steer_target_deg_from_start', 'heading_cmd_deg_from_start')}}
            break
    brake = {}
    for nm, R in (('B', B), ('C', C)):
        brake[nm] = next((float(r['t_from_command_s']) for r in R if r['sas_mode'] == 'stopping'), None)
    steer0 = {nm: float(R[0]['steer_target_deg_from_start'] or 'nan') for nm, R in (('B', B), ('C', C))}
    hold = {nm: float(R[-1]['t_from_command_s']) for nm, R in (('B', B), ('C', C))}
    # ------------------------------------------------------------------ figure
    from PIL import Image, ImageDraw
    S = 2
    W, H = 1500 * S, 1000 * S
    im = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(im)
    d.text((30 * S, 18 * S), a.title, fill=(25, 25, 25), font=font(22 * S, True))
    tmax = max(hold.values()) + 0.1
    panels = [('steering target (thin) and commanded heading (guard, thick), deg', ('steer_target_deg_from_start', 'heading_cmd_deg_from_start')),
              ('measured heading (true yaw), deg', ('heading_true_deg_from_start',)), ('forward-speed command, mm/s', ('speed_cmd_mps',))]
    px0, px1 = 90 * S, 880 * S
    ph = 255 * S
    for pi, (title, ks) in enumerate(panels):
        y0 = (70 + pi * 300) * S
        y1 = y0 + ph
        vals = np.concatenate([num(R, k) * (1000 if k == 'speed_cmd_mps' else 1) for R in (B, C) for k in ks])
        vals = vals[np.isfinite(vals)]
        lo, hi = min(0.0, vals.min()), vals.max() * 1.12 + 1e-6
        X = lambda t: px0 + (px1 - px0) * t / tmax
        Y = lambda v: y1 - (y1 - y0 - 24 * S) * (v - lo) / (hi - lo)
        d.text((px0, y0), title, fill=(25, 25, 25), font=font(15 * S, True))
        for gv in np.linspace(lo, hi, 5):
            d.line([(px0, Y(gv)), (px1, Y(gv))], fill=(231, 231, 231), width=S)
            d.text((px0 - 60 * S, Y(gv) - 8 * S), f'{gv:.0f}', fill=(102, 102, 102), font=font(12 * S))
        for t in np.arange(0, tmax, 0.5):
            d.line([(X(t), y1), (X(t), y1 + 5 * S)], fill=(150, 150, 150), width=S)
            d.text((X(t) - 8 * S, y1 + 6 * S), f'{t:g}', fill=(102, 102, 102), font=font(12 * S))
        for nm, R in (('B', B), ('C', C)):
            t = num(R, 't_from_command_s')
            for k in ks:
                v = num(R, k) * (1000 if k == 'speed_cmd_mps' else 1)
                pts = [(X(ti), Y(vi)) for ti, vi in zip(t, v) if np.isfinite(vi)]
                wdt = (2 if k == 'steer_target_deg_from_start' else 4) * S
                off = (0, -2 * S) if nm == 'B' else (0, 2 * S)          # B and C coincide: offset 2 px so both stay visible
                if len(pts) > 1:
                    d.line([(x + off[0], y + off[1]) for x, y in pts], fill=COL[nm], width=wdt)
            if brake[nm] is not None:
                x = X(brake[nm])
                for yy in range(int(y0 + 24 * S), int(y1), 10 * S):
                    d.line([(x, yy), (x, yy + 5 * S)], fill=COL[nm], width=2 * S)
                if pi == 2:
                    d.text((x + 4 * S, y0 + 26 * S + (0 if nm == 'B' else 18 * S)), f'{nm} braking {brake[nm]:.2f} s', fill=COL[nm], font=font(13 * S, True))
            x = X(hold[nm])
            d.line([(x, y0 + 24 * S), (x, y1)], fill=(10, 172, 35), width=S)
            if pi == 0:
                d.text((x + 3 * S, y0 + 26 * S + (0 if nm == 'B' else 16 * S)), f'{nm} HOLD_HOME', fill=(10, 140, 35), font=font(12 * S))
        if first:
            x = X(first['t'])
            d.line([(x, y0 + 20 * S), (x, y1)], fill=(220, 60, 61), width=3 * S)
            if pi == 0:
                d.text((x + 6 * S, y0 + 60 * S), f"first B/C difference: t = {first['t']:.2f} s", fill=(220, 60, 61), font=font(13 * S, True))
    d.text((px0, 970 * S), 's after the turn command', fill=(102, 102, 102), font=font(13 * S))
    # top-down
    tx0, ty0, tsz = 930 * S, 110 * S, 540 * S
    d.text((tx0, 70 * S), 'top-down torso path (start frame, start heading up, grid 10 mm)', fill=(25, 25, 25), font=font(15 * S, True))
    span = 0.14
    sc = tsz / span
    cx, cy = tx0 + tsz / 2, ty0 + tsz * 0.82
    P = lambda v: (cx - v[1] * sc, cy - v[0] * sc)
    for g in np.arange(-0.2, 0.2, 0.01):
        a_, b_ = P((g, 0)), P((0, g))
        if ty0 <= a_[1] <= ty0 + tsz:
            d.line([(tx0, a_[1]), (tx0 + tsz, a_[1])], fill=(235, 235, 235), width=S)
        if tx0 <= b_[0] <= tx0 + tsz:
            d.line([(b_[0], ty0), (b_[0], ty0 + tsz)], fill=(235, 235, 235), width=S)
    for nm, R in (('C', C), ('B', B)):
        poly = CS.arc_polyline(CS.RADII[nm], math.radians(15.0), 60)
        for k in range(0, len(poly) - 1, 2):
            d.line([P(poly[k]), P(poly[k + 1])], fill=COL[nm], width=2 * S)
        e = P(CS.arc_point(CS.RADII[nm], math.radians(15.0)))
        d.ellipse([e[0] - 7 * S, e[1] - 7 * S, e[0] + 7 * S, e[1] + 7 * S], outline=COL[nm], width=2 * S)
        pts = [P((x / 1000, y / 1000)) for x, y in zip(num(R, 'torso_x_mm_start_frame'), num(R, 'torso_y_mm_start_frame'))]
        d.line(pts, fill=COL[nm], width=3 * S)
        d.ellipse([pts[-1][0] - 6 * S, pts[-1][1] - 6 * S, pts[-1][0] + 6 * S, pts[-1][1] + 6 * S], fill=COL[nm])
        if first:
            i = next(j for j, r in enumerate(R) if float(r['t_from_command_s']) >= first['t'])
            q = pts[i]
            d.ellipse([q[0] - 8 * S, q[1] - 8 * S, q[0] + 8 * S, q[1] + 8 * S], outline=(220, 60, 61), width=3 * S)
    o = P((0, 0))
    d.line([(o[0] - 8 * S, o[1]), (o[0] + 8 * S, o[1])], fill=(25, 25, 25), width=2 * S)
    d.line([(o[0], o[1] - 8 * S), (o[0], o[1] + 8 * S)], fill=(25, 25, 25), width=2 * S)
    ly = ty0 + tsz + 20 * S
    for nm in ('B', 'C'):
        d.line([(tx0, ly + 9 * S), (tx0 + 30 * S, ly + 9 * S)], fill=COL[nm], width=4 * S)
        d.text((tx0 + 38 * S, ly), f'{nm}: actual path (solid), intended arc (dashed), endpoint (ring), rest (dot)', fill=(25, 25, 25), font=font(13 * S))
        ly += 24 * S
    d.ellipse([tx0, ly + 2 * S, tx0 + 16 * S, ly + 18 * S], outline=(220, 60, 61), width=3 * S)
    d.text((tx0 + 24 * S, ly), 'position at the first B/C difference', fill=(25, 25, 25), font=font(13 * S))
    ly += 34 * S
    for line in (f"steering target at t = 0: B {steer0['B']:.1f}°, C {steer0['C']:.1f}° (both capped at the 15° target)",
                 f"braking: B {brake['B']:.2f} s, C {brake['C']:.2f} s;  HOLD_HOME: B {hold['B']:.2f} s, C {hold['C']:.2f} s",
                 f"first difference: t = {first['t']:.2f} s in {', '.join(first['signals'][:4])}" if first else 'no difference'):
        d.text((tx0, ly), line, fill=(60, 60, 60), font=font(13 * S))
        ly += 20 * S
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    im.resize((W // S, H // S), Image.LANCZOS).save(a.out)
    rec = {'first_difference': first, 'braking_s': brake, 'hold_home_s': hold, 'steer_target_at_t0_deg': steer0,
           'final_xy_mm': {nm: [float(R[-1]['torso_x_mm_start_frame']), float(R[-1]['torso_y_mm_start_frame'])] for nm, R in (('B', B), ('C', C))},
           'final_heading_deg': {nm: float(R[-1]['heading_true_deg_from_start']) for nm, R in (('B', B), ('C', C))}}
    Path(a.out).with_suffix('.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


if __name__ == '__main__':
    main()
