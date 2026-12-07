#!/usr/bin/env python3
"""Matched V10 videos (EVALUATION ONLY, simulation): every walker on the SAME episode (seed, grip -> mu, mass placement, start).

    .venv/bin/python experiments/walk_v10/v10/v10_video.py --walkers V9D V8C A:<zip> ... --grip normal --seed N --placement v7_shell --out DIR --tag representative

Outputs in DIR:
  topdown_full_1x.mp4 / topdown_full.png - equal-scale top-down full walks (one panel per walker, identical axes, start-line frame:
      +x = commanded direction, y = cross-track): target line, torso path, both hip-pitch joint projections, both foot (sole) centers
      (left blue, right orange; dark while load-bearing), load-bearing touchdown marks with the achieved gap drawn between the feet,
      live travel vs commanded travel, cross-track, last gap and hip-relative landing per foot.
  startup_side_0.25x.mp4 - slow-motion (0.25x) side views of the startup (0 - 3.5 s), one row per walker, floor ruler, touchdown labels.
  traces_<walker>.csv, metrics.json, meta.json
"""
import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common10 as C10  # noqa: E402
import v10_eval as VE  # noqa: E402
import v9_video as V9V  # noqa: E402

COLORS = ['#555555', '#8a8a8a', '#2563eb', '#e8590c', '#0f8a6a', '#9333ea', '#b91c1c']
FOOT_COL = [(37, 99, 235), (232, 89, 12)]
PW, PH = 520, 190


def label(w):
    return {'V9D': 'V9-D 2000k (frozen)', 'V8C': 'V8-C 8500k (frozen)'}.get(w, f'V10-{w.split(":")[0]}')


def frame_of(r):
    T = r['trace9']
    xy0 = np.asarray(T[0]['torso_xy'], float)
    h = float(T[0]['yaw'])
    fwd, lat = np.array([math.cos(h), math.sin(h)]), np.array([-math.sin(h), math.cos(h)])
    P = lambda p: (float((np.asarray(p) - xy0) @ fwd), float((np.asarray(p) - xy0) @ lat))
    return P


def topdown(walkers, runs, out, fps=30):
    from PIL import Image, ImageDraw
    f, fb = V9V._font(11), V9V._font(13)
    xmax = max(max(frame_of(runs[w])(np.asarray(x['soles_xy'])[k])[0] for x in runs[w]['trace9'] for k in (0, 1)) for w in walkers) + 0.04
    xmax = max(xmax, 0.30)
    xmin = -0.06
    ymax = max(0.16, max(max(abs(frame_of(runs[w])(np.asarray(x['soles_xy'])[k])[1]) for x in runs[w]['trace9'] for k in (0, 1)) for w in walkers) + 0.03)
    sc = (PW - 50) / (xmax - xmin)
    if 2 * ymax * sc > PH - 40:
        sc = (PH - 40) / (2 * ymax)
    ncol = 2
    nrow = (len(walkers) + 1) // 2
    W, H = ncol * PW, nrow * PH + 30
    tmax = max(runs[w]['trace9'][-1]['t'] for w in walkers)
    fd = out / 'frames_td'
    fd.mkdir(exist_ok=True)
    times = np.arange(0.0, tmax + 1e-9, 1.0 / fps)
    for fi, t in enumerate(list(times) + [tmax] * 15):
        im = Image.new('RGB', (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        dr.text((8, 8), f'top-down, equal scale for every walker (1 px = {1000 / sc:.1f} mm); +x = commanded direction; t = {t:4.2f} s', fill=(30, 30, 30), font=fb)
        for i, w in enumerate(walkers):
            r, P = runs[w], frame_of(runs[w])
            ox, oy = (i % ncol) * PW, 30 + (i // ncol) * PH
            X = lambda u: ox + 40 + (u - xmin) * sc
            Y = lambda v: oy + PH / 2 - v * sc
            for k in range(0, int(xmax / 0.1) + 1):
                dr.line([(X(0.1 * k), oy + 18), (X(0.1 * k), oy + PH - 14)], fill=(238, 238, 238))
                dr.text((X(0.1 * k), oy + PH - 13), f'{100 * k}', fill=(140, 140, 140), font=f, anchor='ma')
            for yy in (-0.1, 0.1):
                if abs(yy) < ymax:
                    dr.line([(X(xmin), Y(yy)), (X(xmax), Y(yy))], fill=(236, 236, 236))
                    dr.text((ox + 6, Y(yy)), f'{1000 * yy:+.0f}', fill=(150, 150, 150), font=f, anchor='lm')
            dr.line([(X(xmin), Y(0)), (X(xmax), Y(0))], fill=(200, 40, 40), width=1)
            T = [x for x in r['trace9'] if x['t'] <= t + 1e-9] or r['trace9'][:1]
            tor = [P(x['torso_xy']) for x in T]
            if len(tor) > 1:
                dr.line([(X(a), Y(b)) for a, b in tor], fill=(150, 150, 150), width=2)
            for k in (0, 1):
                pts = [P(np.asarray(x['soles_xy'])[k]) for x in T]
                if len(pts) > 1:
                    dr.line([(X(a), Y(b)) for a, b in pts], fill=tuple(int(0.35 * c + 0.65 * 255) for c in FOOT_COL[k]), width=1)
                hp = [P(np.asarray(x['hip_each_xy'])[k]) for x in T]
                a, b = hp[-1]
                dr.rectangle([X(a) - 3, Y(b) - 3, X(a) + 3, Y(b) + 3], outline=FOOT_COL[k])
                cur = T[-1]
                a, b = P(np.asarray(cur['soles_xy'])[k])
                loaded = cur['loads'][k] >= 0.25
                col = (20, 20, 20) if loaded else FOOT_COL[k]
                dr.ellipse([X(a) - 5, Y(b) - 5, X(a) + 5, Y(b) + 5], fill=col)
            last = {}
            for td in r['tds']:
                if td['t_td'] > t + 1e-9 or td['max_load'] < 0.5:
                    continue
                k = int(td['foot'])
                x = min(r['trace9'], key=lambda q: abs(q['t'] - td['t_td']))
                a, b = P(np.asarray(x['soles_xy'])[k])
                dr.ellipse([X(a) - 2, Y(b) - 2, X(a) + 2, Y(b) + 2], fill=FOOT_COL[k])
                last[k] = (td, x)
            for k, (td, x) in last.items():
                a, b = P(np.asarray(x['soles_xy'])[k])
                c, d = P(np.asarray(x['soles_xy'])[1 - k])
                dr.line([(X(c), Y(b)), (X(a), Y(b))], fill=FOOT_COL[k], width=2)
            x_now, y_now = tor[-1]
            cmd = T[-1]['xc']
            dr.line([(X(cmd), Y(0) - 6), (X(cmd), Y(0) + 6)], fill=(200, 40, 40), width=2)
            st = f"  STOP {r['stop']} {r['stop_t']:.1f}s" if r['stop'] and t >= r['stop_t'] - 1e-9 else ''
            dr.text((ox + 8, oy + 2), f"{label(w)}{st}", fill=V9V.rgb(COLORS[i % len(COLORS)]), font=fb)
            g = ' '.join(f"{C10.FOOT_NAMES[k]} gap {1000 * last[k][0]['gap']:+.0f} hip {1000 * last[k][0]['hip_rel']:+.0f}" for k in sorted(last))
            dr.text((ox + 8, oy + 18), f'travel {1000 * x_now:.0f} / cmd {1000 * cmd:.0f} mm  cross-track {1000 * y_now:+.0f} mm  {g} mm', fill=(40, 40, 40), font=f)
        im = im.crop((0, 0, W - W % 2, H - H % 2))
        im.save(fd / f'f{fi:05d}.png')
        if fi == len(times) - 1:
            im.save(out / 'topdown_full.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
                    str(out / 'topdown_full_1x.mp4')], check=True)
    for p in fd.glob('*.png'):
        p.unlink()
    fd.rmdir()


def side_startup(walkers, runs, env, out, t1=3.5, fps_sim=120.0):
    from PIL import Image
    views = V9V.Views(env.env.model)
    fd = out / 'frames_side'
    fd.mkdir(exist_ok=True)
    times = np.arange(0.0, t1 + 1e-9, 1.0 / fps_sim)
    for fi, t in enumerate(times):
        rows = []
        for i, w in enumerate(walkers):
            r = runs[w]
            cap = r['capture']
            k = int(np.clip(np.searchsorted(np.asarray(cap['t']), t, side='right') - 1, 0, len(cap['t']) - 1))
            h = float(r['trace9'][0]['yaw'])
            o = np.asarray(r['trace9'][0]['torso_xy'], float)
            img = views.render(np.asarray(cap['qpos'][k]), 'side', h, o)
            tds = [td for td in r['tds'] if td['t_td'] <= t + 1e-9]
            lines = [(f'{label(w)}  t {t:4.2f} s  [0.25x]', V9V.rgb(COLORS[i % len(COLORS)]))]
            for td in tds[-2:]:
                lines.append((f"{C10.FOOT_NAMES[int(td['foot'])]} touchdown {td['t_td']:.2f}s: gap {1000 * td['gap']:+.0f} mm, ahead of own hip {1000 * td['hip_rel']:+.0f} mm, "
                              f"load {td['max_load']:.2f} BW", (20, 20, 20)))
            img = V9V.text(img, lines, size=11)
            rows.append(img)
        if len(rows) % 2:
            rows.append(np.full_like(rows[0], 255))
        grid = np.concatenate([np.concatenate(rows[j:j + 2], axis=1) for j in range(0, len(rows), 2)], axis=0)
        grid = grid[:grid.shape[0] - grid.shape[0] % 2, :grid.shape[1] - grid.shape[1] % 2]
        Image.fromarray(grid).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22',
                    str(out / 'startup_side_0.25x.mp4')], check=True)
    for p in fd.glob('*.png'):
        p.unlink()
    fd.rmdir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--walkers', nargs='+', required=True, help='V9D, V8C and/or <arm>:<checkpoint zip>')
    ap.add_argument('--grip', required=True, choices=VE.GRIPS)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--placement', default='v7_shell')
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mu = VE.grip_mu(a.grip, a.seed)
    env = VE._env()
    runs = {}
    for w in a.walkers:
        pol = w if w in ('V9D', 'V8C') else 'V10:' + w.split(':', 1)[1]
        r = VE.run(dict(policy=pol, placement=a.placement, kg=C10.EVAL_KG, seed=a.seed, grip=a.grip, mu=mu, trace=True, capture=True))
        runs[w] = r
        P = frame_of(r)
        with open(out / f"traces_{label(w).split(' ')[0]}.csv", 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['t_s', 'torso_x_mm', 'cross_track_mm', 'cmd_mm', 'L_sole_x', 'L_sole_y', 'R_sole_x', 'R_sole_y', 'L_hip_x', 'L_hip_y', 'R_hip_x', 'R_hip_y', 'L_load', 'R_load'])
            for x in r['trace9']:
                vals = [P(x['torso_xy'])] + [P(np.asarray(x['soles_xy'])[k]) for k in (0, 1)] + [P(np.asarray(x['hip_each_xy'])[k]) for k in (0, 1)]
                wr.writerow([f"{x['t']:.2f}", f'{1000 * vals[0][0]:.1f}', f'{1000 * vals[0][1]:.1f}', f"{1000 * x['xc']:.1f}"]
                            + [f'{1000 * c:.1f}' for v in vals[1:] for c in v] + [f"{x['loads'][0]:.2f}", f"{x['loads'][1]:.2f}"])
        with open(out / f"touchdowns_{label(w).split(' ')[0]}.csv", 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['t_s', 'foot', 'gap_mm', 'hip_rel_mm', 'width_mm', 'swing_travel_mm', 'clearance_mm', 'unloaded_ms', 'max_load_bw', 'alternating', 'credit', 'paid'])
            for td in r['tds']:
                wr.writerow([f"{td['t_td']:.2f}", C10.FOOT_NAMES[int(td['foot'])], f"{1000 * td['gap']:.1f}", f"{1000 * td['hip_rel']:.1f}", f"{1000 * td['width']:.1f}",
                             f"{1000 * td['fwd']:.1f}", f"{1000 * td['peak']:.1f}", f"{1000 * td['air']:.0f}", f"{td['max_load']:.2f}", int(td['alt']),
                             f"{td.get('credit', float('nan')):.3f}", f"{td.get('paid', float('nan')):.3f}"])
    topdown(a.walkers, runs, out)
    side_startup(a.walkers, runs, env, out)
    keep = [k for k in VE.KEYS if k in next(iter(runs.values()))] + ['stop']
    (out / 'metrics.json').write_text(json.dumps({label(w): {k: r.get(k) for k in keep} for w, r in runs.items()}, indent=1, default=float) + '\n')
    (out / 'meta.json').write_text(json.dumps({'tag': a.tag, 'walkers': {label(w): w for w in a.walkers}, 'grip': a.grip, 'mu': mu, 'seed': a.seed, 'placement': a.placement},
                                              indent=1) + '\n')
    print(f'video ({a.tag}) -> {out}; grip {a.grip} mu {mu:.2f} seed {a.seed} {a.placement}', flush=True)


if __name__ == '__main__':
    main()
