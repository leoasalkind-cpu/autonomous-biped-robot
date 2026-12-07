#!/usr/bin/env python3
"""Matched V11 videos (EVALUATION ONLY, simulation): every walker on the SAME episode (seed, grip -> mu, mass placement, start, profile).

    .venv/bin/python experiments/walk_v11/v11/v11_video.py --run <tag> --walkers parent=<stem> A=<stem> ... --grip normal --seed N \
        --placement v7_shell --seconds 20 --out DIR --tag representative

Outputs in DIR (rows = walkers, columns = side | front | top; equal camera distance for every walker; floor ruler every 50 mm along the
starting line; each panel labels time, the latest touchdown's width / gap and the latest expected swing's peak clearance per foot):
  walk_side_front_top_1x.mp4       the full walk at real time (30 fps)
  startup_side_front_0.25x.mp4     0 - 3 s at quarter speed
  touchdown_side_front_0.25x.mp4   quarter speed, -0.30 s .. +0.40 s around each walker's first established touchdown after 4 s
  swings_<walker>.csv, touchdowns_<walker>.csv, metrics.json, meta.json
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402
import v11_eval as VE  # noqa: E402
import v9_video as V9V  # noqa: E402

COLORS = ['#555555', '#2563eb', '#e8590c', '#0f8a6a', '#9333ea', '#b91c1c', '#a16207', '#0e7490', '#be185d']


def _frame(views, r, t, view):
    cap = r['capture']
    k = int(np.clip(np.searchsorted(np.asarray(cap['t']), t, side='right') - 1, 0, len(cap['t']) - 1))
    h = float(r['trace9'][0]['yaw'])
    o = np.asarray(r['trace9'][0]['torso_xy'], float)
    return views.render(np.asarray(cap['qpos'][k]), view, h, o)


def _labels(name, i, r, t, extra=''):
    lines = [(f'{name}  t {t:4.2f} s{extra}', V9V.rgb(COLORS[i % len(COLORS)]))]
    tds = [td for td in r['tds'] if td['t_td'] <= t + 1e-9 and td['alt']]
    sw = [s for s in r['swings'] if s['t0'] <= t]
    for f in (0, 1):
        s = [x for x in sw if int(x['foot']) == f]
        d = [x for x in tds if int(x['foot']) == f]
        lines.append((f"{C11.FOOT[f]}: swing peak {1000 * s[-1]['h']:.0f} mm" if s else f'{C11.FOOT[f]}: -', (20, 20, 20)))
        if d:
            lines[-1] = (lines[-1][0] + f" | td width {1000 * d[-1]['width']:.0f} mm gap {1000 * d[-1]['gap']:+.0f}", (20, 20, 20))
    if r['stop'] and t >= r['stop_t'] - 1e-9:
        lines.append((f"STOP: {r['stop']} at {r['stop_t']:.2f} s", (185, 28, 28)))
    return lines


def render(walkers, runs, views, out, name, times, views_list, extra='', align=None):
    from PIL import Image
    fd = out / f'frames_{name}'
    fd.mkdir(exist_ok=True)
    for fi, t in enumerate(times):
        rows = []
        for i, w in enumerate(walkers):
            r = runs[w]
            tt = t + (align[w] if align else 0.0)
            imgs = [_frame(views, r, tt, v) for v in views_list]
            imgs[0] = V9V.text(imgs[0], _labels(w, i, r, tt, extra), size=10)
            rows.append(np.concatenate(imgs, axis=1))
        grid = np.concatenate(rows, axis=0)
        grid = grid[:grid.shape[0] - grid.shape[0] % 2, :grid.shape[1] - grid.shape[1] % 2]
        Image.fromarray(grid).save(fd / f'f{fi:05d}.png')
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', '30', '-i', str(fd / 'f%05d.png'), '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '23',
                    str(out / f'{name}.mp4')], check=True)
    for p in fd.glob('*.png'):
        p.unlink()
    fd.rmdir()


def make(run_root, walkers, grip, seed, placement, seconds, out, tag='', H=0.025):
    cfg = C11.load_config(Path(run_root) / 'config_used.json')
    par = C11.load_parent(run_root)
    pstem = C11.PKG / par['stem']
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    mu = VE.grip_mu(cfg, grip, seed)
    runs = {}
    for w, stem in walkers.items():
        r = VE.run({'name': w, 'zip': str(stem) + '.zip', 'parent_stem': str(pstem), 'H': H, 'seconds': seconds, 'placement': placement, 'seed': seed, 'grip': grip,
                    'mu': mu, 'cfg_path': str(Path(run_root) / 'config_used.json'), 'trace': True, 'capture': True})
        runs[w] = r
        with open(out / f'swings_{w}.csv', 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['t_window_start_s', 'foot', 'peak_clearance_mm', 'target_mm', 'shortfall', 'window_ticks', 'toe_contact_ticks', 'toe_contact_after_peak_s'])
            for s in r['swings']:
                wr.writerow([f"{s['t0']:.2f}", C11.FOOT[int(s['foot'])], f"{1000 * s['h']:.1f}", f"{1000 * s['target']:.1f}", f"{s['short']:.2f}", s['n'], s['toe'],
                             '' if s['toe_after_peak_t'] is None else f"{s['toe_after_peak_t']:.2f}"])
        with open(out / f'touchdowns_{w}.csv', 'w', newline='') as fh:
            wr = csv.writer(fh)
            wr.writerow(['t_s', 'foot', 'alternating', 'max_load_bw', 'gap_mm', 'hip_rel_mm', 'width_mm', 'width_ratio', 'width_cost', 'frontal_deg', 'hip_roll_deg',
                         'pitch_deg', 'pitch_rate_before_dps', 'pitch_rate_after_dps'])
            for td in r['tds']:
                wr.writerow([f"{td['t_td']:.2f}", C11.FOOT[int(td['foot'])], int(td['alt']), f"{td['max_load']:.2f}", f"{1000 * td['gap']:.1f}", f"{1000 * td['hip_rel']:.1f}",
                             f"{1000 * td['width']:.1f}", f"{td.get('width_ratio', float('nan')):.2f}", f"{td.get('width_cost', float('nan')):.2f}",
                             f"{td.get('frontal_deg', float('nan')):.1f}", f"{td.get('hip_roll_deg', float('nan')):.1f}", f"{td.get('pitch_td', float('nan')):.1f}",
                             f"{td.get('pr_before', float('nan')):.1f}", f"{td.get('pr_after', float('nan')):.1f}"])
    from env_v11 import V11Env
    env = V11Env(C11.cfg_d_for(pstem, 'C1', cfg, clear_target=H, seconds=seconds))
    views = V9V.Views(env.env.model)
    names = list(walkers)
    tmax = max(runs[w]['capture']['t'][-1] for w in names)
    render(names, runs, views, out, 'walk_side_front_top_1x', np.arange(0.0, tmax + 1e-9, 1 / 30.0), ('side', 'front', 'top'))
    render(names, runs, views, out, 'startup_side_front_0.25x', np.arange(0.0, 3.0 + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x]')
    align = {}
    for w in names:
        td = [x for x in runs[w]['tds'] if x['alt'] and x['t_td'] >= 4.0]
        align[w] = td[0]['t_td'] if td else 4.0
    render(names, runs, views, out, 'touchdown_side_front_0.25x', np.arange(-0.30, 0.40 + 1e-9, 1 / 120.0), ('side', 'front'), extra='  [0.25x, aligned to its touchdown]', align=align)
    keep = [k for k in VE.KEYS if k in runs[names[0]]] + ['stop']
    (out / 'metrics.json').write_text(json.dumps({w: {k: runs[w].get(k) for k in keep} for w in names}, indent=1, default=float) + '\n')
    (out / 'meta.json').write_text(json.dumps({'tag': tag, 'walkers': {w: str(s) for w, s in walkers.items()}, 'grip': grip, 'mu': mu, 'seed': seed, 'placement': placement,
                                               'seconds': seconds, 'touchdown_alignment_s': align}, indent=1) + '\n')
    print(f'video ({tag}) -> {out}; grip {grip} mu {mu:.2f} seed {seed} {placement} {seconds:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--walkers', nargs='+', required=True, help='name=<checkpoint stem>')
    ap.add_argument('--grip', default='normal', choices=VE.GRIPS)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--placement', default='v7_shell')
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--H', type=float, default=0.025)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    W = {w.split('=', 1)[0]: Path(w.split('=', 1)[1]) for w in a.walkers}
    make(C11.run_root(a.run, fixture=a.fixture), W, a.grip, a.seed, a.placement, a.seconds, a.out, a.tag, a.H)


if __name__ == '__main__':
    main()
