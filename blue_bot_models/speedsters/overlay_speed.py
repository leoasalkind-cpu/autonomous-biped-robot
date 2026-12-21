#!/usr/bin/env python3
"""SPEEDSTERS all-walks top view (SIMULATION ONLY), the format of experiments/videos_20261209/path_overlay.py: every FINAL held-out walk
(results/final.jsonl, seeds 80500000+: rug x 24 and parquet x 12, 30 s) re-run in the same harness (eval_v66: Pi servo bus A, nominal robot,
1.839 kg, Pi protections and floor tilt rule, command 0.025 m/s) with the torso path recorded, animated at 2x speed in one top-down panel
per model x surface (forward to the right on ONE shared scale, so the speed difference is visible; green = start line; sideways stretched
and labelled). Red X = stopped by a Pi protection. Live per panel: walking / stopped, median speed of the walkers, share of steady walking
(after 3 s) inside 9-11 deg (robot-equivalent pitch = sim + 3.2 + cal_eval). Last frame (held): the final-evaluation numbers.
Every re-run walk is checked against final.jsonl (same outcome and distance).
    overlay_speed.py [--render-only]      -> experiments/videos_20261209/out/speedsters_all_walks.mp4 (+ .json with the paths)"""
import json
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent / 'experiments'
OUT = EXP / 'videos_20261209' / 'out'
NAME = 'speedsters_all_walks'
W, H, FPS = 1920, 1080, 25
MODELS = ['V60.2 (parent)', 'V80 final g4_42905k', 'V100 final g6_40972k']
COL = {MODELS[0]: (90, 90, 90), MODELS[1]: (38, 100, 235), MODELS[2]: (232, 90, 13)}
SURFS = [('rug', 'simulated rug (ESTIMATE)'), ('parquet', 'parquet mu 0.40-0.50 (ESTIMATE)')]
BAND = (9.0, 11.0)
SNAME = {'ended': 'sim end (no Pi stop named)', 'stale servo (Pi 120 ms)': 'stale servo', 'tilt (Pi rule)': 'tilt (Pi rule)'}


def walk(row):
    p = str(EXP / 'pitch_v66_20261213')
    if p not in sys.path:
        sys.path.insert(0, p)
    import eval_v66 as EV6
    EV6._patch_meter()
    import evalc as E
    if not getattr(E.Meter, '_cap', False):
        base = E.Meter.__init__

        def init(self, e):
            base(self, e)
            E._last_meter = self
        E.Meter.__init__ = init
        E.Meter._cap = True
    task = EV6.task(row['model'], row['zip'], row['surface'], row['seed'], walk_s=row['walk_s'])
    r = EV6.walk(task)
    M = E._last_meter
    sel = slice(None, None, 5)                                  # every 0.1 s
    off = 3.2 + float(r.get('cal_eval') or row['cal_eval'])
    T = {k: np.asarray(M.T[k], float)[sel] for k in ('t', 'x', 'y', 'pitch')}
    return {'label': row['model'], 'surface': row['surface'], 'seed': row['seed'], 'completed': r['completed'], 'stop': r['stop'],
            'stop_t': r.get('stop_t'), 'dist_m': r['dist_m'], 'lat_end_cm': r['lat_end_cm'], 'v_ss': r.get('v_ss'), 'p_in1': r.get('p_in1'),
            'ref': {'completed': row['completed'], 'stop': row['stop'], 'dist_m': row['dist_m']},
            't': T['t'].tolist(), 'x': T['x'].tolist(), 'y': T['y'].tolist(), 'p': (T['pitch'] + off).tolist()}


def font(sz, bold=False):
    from PIL import ImageFont
    for p in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf',) if bold else ('/System/Library/Fonts/Supplemental/Arial.ttf',)) + ('/System/Library/Fonts/Helvetica.ttc',):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            continue
    return ImageFont.load_default()


def render(rows):
    from PIL import Image, ImageDraw
    INK, INK2, GREEN, RED = (25, 25, 25), (100, 100, 100), (25, 160, 70), (210, 40, 40)
    F15, F17, FB18, FB20, FB24 = font(15), font(17), font(18, True), font(20, True), font(24, True)
    nm = len(MODELS)
    top, gap = 56, 12
    pw = (W - gap * (nm + 1)) // nm
    ph = (H - top - 40 - gap * 3) // 2
    fwd = float(np.ceil(max(max(r['x']) for r in rows) + 0.2))          # ONE forward scale for every panel
    ymax = max(0.25, max(abs(v) for r in rows for v in r['y']) + 0.05)
    walk_s = 30.0
    ticks = np.arange(0, walk_s + 0.001, 0.08)                          # 2x speed at 25 fps
    path = OUT / f'{NAME}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                           '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)], stdin=subprocess.PIPE)
    by = {(m, s): [r for r in rows if r['label'] == m and r['surface'] == s] for m in MODELS for s, _ in SURFS}
    for tnow in list(ticks) + [walk_s] * (FPS * 5):
        img = Image.new('RGB', (W, H), (246, 246, 246))
        g = ImageDraw.Draw(img)
        g.text((20, 14), 'SPEEDSTERS - every final held-out walk (rug 24, parquet 12 per model), top view, 2x speed', font=FB24, fill=INK)
        g.text((W - 20, 20), f't {tnow:4.1f} s', font=FB24, fill=INK, anchor='ra')
        for ci, m in enumerate(MODELS):
            for ri, (s, sname) in enumerate(SURFS):
                x0, y0 = gap + ci * (pw + gap), top + gap + ri * (ph + gap)
                g.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(255, 255, 255), outline=(215, 215, 215))
                g.text((x0 + 10, y0 + 6), f'{m}  -  {sname}', font=FB18, fill=INK)
                mx0, mx1 = x0 + 60, x0 + pw - 16
                my0, my1 = y0 + 40, y0 + ph - 74
                cy = (my0 + my1) / 2
                sx = (mx1 - mx0) / fwd
                sy = (my1 - my0) / 2 / ymax
                for c in range(-150, 151, 10):                     # sideways grid, cm (+ = left = up)
                    py = cy - c / 100 * sy
                    if my0 - 2 <= py <= my1 + 2 and (c % 20 == 0 or ymax < 0.5):
                        g.line([mx0, py, mx1, py], fill=GREEN if c == 0 else (236, 236, 236), width=3 if c == 0 else 1)
                        if c % 20 == 0 or (ymax < 0.5 and c % 10 == 0):
                            g.text((mx0 - 6, py), f'{c:+d}' if c else '0 cm', font=F15, fill=INK2, anchor='rm')
                for xm in range(0, int(fwd) + 1):
                    px = mx0 + xm * sx
                    g.line([px, my1, px, my1 + 6], fill=INK2)
                    g.text((px, my1 + 8), f'{xm} m', font=F15, fill=INK2, anchor='ma')
                R = by[(m, s)]
                going, stopped, spd, inb = 0, 0, [], []
                for r in R:
                    t = np.asarray(r['t'])
                    k = int(np.searchsorted(t, tnow, side='right'))
                    if k < 2:
                        continue
                    xs, ys = np.asarray(r['x'][:k]), np.asarray(r['y'][:k])
                    pts = [(mx0 + a * sx, cy - b * sy) for a, b in zip(xs, ys)]
                    ended = not r['completed'] and t[-1] <= tnow
                    col = (225, 150, 150) if ended else COL[m]
                    g.line(pts, fill=col, width=1)
                    ex, ey = pts[-1]
                    if ended:
                        stopped += 1
                        g.line([ex - 6, ey - 6, ex + 6, ey + 6], fill=RED, width=3)
                        g.line([ex - 6, ey + 6, ex + 6, ey - 6], fill=RED, width=3)
                    else:
                        going += 1
                        g.ellipse([ex - 3, ey - 3, ex + 3, ey + 3], fill=COL[m])
                        if t[k - 1] > 3.0:
                            j0 = max(0, k - 11)
                            spd.append(100 * (xs[-1] - xs[j0]) / max(t[k - 1] - t[j0], 1e-6))
                    pp = np.asarray(r['p'][:k])[t[:k] >= 3.0]
                    if len(pp):
                        inb.append(float(np.mean((pp >= BAND[0]) & (pp <= BAND[1]))))
                if tnow < walk_s:
                    sp = f'{np.median(spd):.1f} cm/s' if spd else '-'
                    g.text((x0 + 10, y0 + ph - 48), f'walking {going}   stopped {stopped}   median speed of walkers (last 1 s) {sp}', font=F17, fill=INK)
                    if inb:
                        g.text((x0 + 10, y0 + ph - 25), f'time in 9-11 deg so far (after 3 s) {100 * np.mean(inb):.0f} %', font=F17, fill=INK)
                else:
                    comp = [r for r in R if r['completed']]
                    vs = np.median([100 * (r['v_ss'] or 0) for r in comp]) if comp else float('nan')
                    st = {}
                    for r in R:
                        if not r['completed']:
                            st[r['stop']] = st.get(r['stop'], 0) + 1
                    g.text((x0 + 10, y0 + ph - 50), f'END: completed {len(comp)}/{len(R)}   steady speed {vs:.1f} cm/s (median)', font=FB18, fill=INK)
                    g.text((x0 + 10, y0 + ph - 26), f'in 9-11 deg {100 * np.mean([r["p_in1"] or 0 for r in R]):.0f} %   '
                           + ('stops: ' + ', '.join(f'{SNAME.get(k, k)} {v}' for k, v in st.items()) if st else 'no stops'), font=F17, fill=INK)
        g.text((20, H - 26), 'Lines = torso paths of every held-out walk (grey V60.2, blue V80, orange V100), red X = stopped by a Pi protection. '
               f'Forward to the right, one scale for all panels; sideways (up = left) drawn {sy / sx:.1f}x the forward scale.', font=F15, fill=INK2)
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    return path


def main():
    js = OUT / f'{NAME}.json'
    if '--render-only' in sys.argv:
        print('wrote', render(json.loads(js.read_text())), flush=True)
        return
    R = [json.loads(l) for l in (HERE / 'results' / 'final.jsonl').read_text().splitlines() if l.strip()]
    T = [r for r in R if r['model'] in MODELS and r['surface'] in dict(SURFS) and float(r.get('walk_s', 30)) == 30.0]
    with mp.get_context('spawn').Pool(10, maxtasksperchild=20) as p:
        rows = list(p.imap_unordered(walk, T, chunksize=1))
    bad = [(r['label'], r['surface'], r['seed'], r['stop'], r['ref']['stop'], round(r['dist_m'], 2), round(r['ref']['dist_m'], 2)) for r in rows
           if r['completed'] != r['ref']['completed'] or abs(r['dist_m'] - r['ref']['dist_m']) > 0.02]
    print(f'walks {len(rows)}, differing from final.jsonl: {len(bad)}', bad[:10], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(rows, default=float))
    print('wrote', render(rows), flush=True)


if __name__ == '__main__':
    main()
