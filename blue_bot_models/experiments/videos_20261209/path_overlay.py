#!/usr/bin/env python3
"""All-walks comparison video (SIMULATION ONLY), 12-10 23:50 (user: "show me a video that compares them properly").
Runs the SAME 32 DEV starts per robot as the fair checks (f1_eval harness: 1.839 kg, Pi rules, 30 s, Pi command 0.025 m/s, ramp 0.01) for
each model, and animates every walk's torso path at 2x speed in a top-down panel per model x robot (forward to the right, green = start
line, sideways stretched and labelled). A walk that is stopped by a Pi protection ends in a red X. Live per panel: walks still going /
stopped, median |sideways| of the walks still going, cumulative mean time above 13 deg (est). Last frame (held): the fair-check numbers.
    path_overlay.py NAME LABEL=ZIP LABEL=ZIP ...      -> out/NAME.mp4"""
import json
import math
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'out'
F1 = HERE.parent / 'f1_speed_20261210'
W, H, FPS = 1920, 1080, 25
N = 32
ROBOTS = ['nominal', 'weakR']
RNAME = {'nominal': 'normal robot', 'weakR': 'weak-right robot (like the real one)'}
OFFSET = 3.2


def walk(task):
    sys.path.insert(0, str(F1))
    import f1_eval as F
    row = F.walk(task)
    import evalc as E
    M = E.Meter.last
    T = {k: np.asarray(M.T[k], float) for k in ('t', 'x', 'y', 'pitch')}
    sel = slice(None, None, 5)                                  # every 0.1 s
    return {'label': task['label'], 'robot': task['robot'], 'seed': task['seed'], 'completed': row['completed'], 'stop': row['stop'],
            'stop_t': row.get('stop_t'), 'dist_m': row['dist_m'], 'lat_end_cm': row['lat_end_cm'], 'above13_s': row['above13_s'],
            't': T['t'][sel].tolist(), 'x': T['x'][sel].tolist(), 'y': T['y'][sel].tolist(), 'p': (T['pitch'][sel] + OFFSET).tolist()}


def font(sz, bold=False):
    from PIL import ImageFont
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if bold else ('/System/Library/Fonts/Supplemental/Arial.ttf',)) + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def render(name, models, rows):
    from PIL import Image, ImageDraw
    INK, INK2, GREEN, RED = (25, 25, 25), (100, 100, 100), (25, 160, 70), (210, 40, 40)
    COL = {'nominal': (38, 100, 235), 'weakR': (232, 90, 13)}
    F15, F17, FB20, FB24 = font(15), font(17), font(20, True), font(24, True)
    nm = len(models)
    top, gap = 56, 12
    pw = (W - gap * (nm + 1)) // nm
    ph = (H - top - 40 - gap * 3) // 2
    ymax = max(0.25, max(abs(v) for r in rows for v in r['y']) + 0.03)
    fwd = 3.3
    walk_s = 30.0
    ticks = np.arange(0, walk_s + 0.001, 0.08)                   # 2x speed at 25 fps
    path = OUT / f'{name}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)], stdin=subprocess.PIPE)
    by = {(m, rb): [r for r in rows if r['label'] == m and r['robot'] == rb] for m in models for rb in ROBOTS}
    for fi, tnow in enumerate(list(ticks) + [walk_s] * (FPS * 4)):
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 14), f'{" vs ".join(models)} - all {N} test walks per robot (the fair-check starts), top view, 2x speed', font=FB24, fill=INK)
        g.text((W - 20, 20), f't {tnow:4.1f} s', font=FB24, fill=INK, anchor='ra')
        for ci, m in enumerate(models):
            for ri, rb in enumerate(ROBOTS):
                x0, y0 = gap + ci * (pw + gap), top + gap + ri * (ph + gap)
                g.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(255, 255, 255), outline=(215, 215, 215))
                g.text((x0 + 10, y0 + 6), f'{m}  -  {RNAME[rb]}', font=FB20, fill=INK)
                mx0, mx1 = x0 + 60, x0 + pw - 20
                my0, my1 = y0 + 60, y0 + ph - 70
                cy = (my0 + my1) / 2
                sx = (mx1 - mx0) / fwd
                sy = (my1 - my0) / 2 / ymax
                for c in range(-100, 101, 10):                     # sideways grid, cm (+ = left = up)
                    py = cy - c / 100 * sy
                    if my0 - 2 <= py <= my1 + 2:
                        g.line([mx0, py, mx1, py], fill=GREEN if c == 0 else (236, 236, 236), width=3 if c == 0 else 1)
                        if c % 20 == 0:
                            g.text((mx0 - 6, py), f'{c:+d}' if c else '0 cm', font=F15, fill=INK2, anchor='rm')
                for xm in range(0, 4):
                    px = mx0 + xm * sx
                    g.line([px, my1, px, my1 + 6], fill=INK2)
                    g.text((px, my1 + 8), f'{xm} m', font=F15, fill=INK2, anchor='ma')
                R = by[(m, rb)]
                going, stopped, lat_now, a13 = 0, 0, [], []
                for r in R:
                    t = np.asarray(r['t'])
                    k = int(np.searchsorted(t, tnow, side='right'))
                    if k < 2:
                        continue
                    xs, ys = np.asarray(r['x'][:k]), np.asarray(r['y'][:k])
                    pts = [(mx0 + a * sx, cy - b * sy) for a, b in zip(xs[::2], ys[::2])]
                    ended = not r['completed'] and t[-1] <= tnow
                    col = (225, 150, 150) if ended else COL[rb]
                    if len(pts) > 1:
                        g.line(pts, fill=col, width=1)
                    ex, ey = mx0 + xs[-1] * sx, cy - ys[-1] * sy
                    if ended:
                        stopped += 1
                        g.line([ex - 6, ey - 6, ex + 6, ey + 6], fill=RED, width=3)
                        g.line([ex - 6, ey + 6, ex + 6, ey - 6], fill=RED, width=3)
                    else:
                        going += 1
                        lat_now.append(abs(ys[-1]) * 100)
                        g.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=COL[rb])
                    a13.append(0.1 * float(np.sum(np.asarray(r['p'][:k]) > 13.0)))
                med = f'{np.median(lat_now):.1f} cm' if lat_now else '-'
                if tnow < walk_s:
                    g.text((x0 + 10, y0 + ph - 46), f'walking {going}   stopped {stopped}   median |sideways| of walkers {med}', font=F17, fill=INK)
                    if a13:
                        g.text((x0 + 10, y0 + ph - 24), f'mean time above 13 deg so far {np.mean(a13):.2f} s per walk', font=F17, fill=INK)
                else:
                    comp = [r for r in R if r['completed']]
                    drift = np.median([abs(r['lat_end_cm']) / max(r['dist_m'], 0.1) for r in comp]) if comp else float('nan')
                    g.text((x0 + 10, y0 + ph - 48), f'END: completed {len(comp)}/{len(R)}   drift {drift:.1f} cm per m   '
                           f'sideways at 30 s {np.median([abs(r["lat_end_cm"]) for r in comp]):.1f} cm (medians)', font=FB20, fill=INK)
                    g.text((x0 + 10, y0 + ph - 24), f'above 13 deg {np.mean([r["above13_s"] for r in R]):.2f} s per walk   stopped {stopped}', font=FB20, fill=INK)
        g.text((20, H - 26), f'Lines = torso paths of all {N} walks (blue normal robot, orange weak-right), red X = stopped by a Pi protection (tilt / heading / fall). '
               f'Sideways (up = left) drawn {sy / sx:.1f}x the forward scale.', font=F15, fill=INK2)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    return path


def main():
    name = sys.argv[1]
    if len(sys.argv) > 2 and sys.argv[2] == '--render-only':
        rows = json.loads((OUT / f'{name}.json').read_text())
        print('wrote', render(name, list(dict.fromkeys(r['label'] for r in rows)), rows), flush=True)
        return
    models = []
    for a in sys.argv[2:]:
        lab, z = a.split('=', 1)
        models.append((lab, z))
    sys.path.insert(0, str(F1))
    import f1_eval as F
    seed0 = F.L.SEEDS['DEV']
    T = [{'label': lab, 'zip': z, 'family': 'v13', 'seed': seed0 + i, 'surface': 'parquet', 'placement': 'v7_cad', 'cond': 'nominal', 'set': 'X',
          'mass': '1.839', 'robot': rb, 'v': 0.025, 'accel': 0.01} for lab, z in models for rb in ROBOTS for i in range(N)]
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        rows = list(p.imap_unordered(walk, T, chunksize=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{name}.json').write_text(json.dumps(rows, default=float))   # with the paths: re-render with --render-only
    print('walks done', len(rows), flush=True)
    print('wrote', render(name, [lab for lab, _ in models], rows), flush=True)


if __name__ == '__main__':
    main()
