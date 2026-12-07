#!/usr/bin/env python3
"""20 s V11 simulation replay on the MacBook (simulation only; uses the same code path as the Mac mini's matched videos, v11_video.make).

    ./sim.sh --list
    ./sim.sh --model v9b_c1 [--compare v9b_parent v9b_c2 ...] [--grip normal|low] [--seed 14600000] [--placement v7_shell|v7_cad]
             [--seconds 20] [--out out/<name>] [--open]

Every walker runs the SAME episode (seed, grip -> friction, mass placement 1.806 kg, start state, Pi profile 0 -> 0.025 m/s at 0.010 m/s^2,
then the Pi return to crouch). Outputs in --out: walk_side_front_top_1x.mp4 (rows = walkers; side | front | top; floor ruler every 50 mm),
startup_side_front_0.25x.mp4, touchdown_side_front_0.25x.mp4, swings_<walker>.csv, touchdowns_<walker>.csv, metrics.json, meta.json.
Seeds 14600000-14600059 are the held-out FINAL block of the overnight comparison (the same episodes as its report).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / 'models.json').read_text())


def ensure_ffmpeg():
    if shutil.which('ffmpeg'):
        return
    import imageio_ffmpeg
    d = ROOT / '.ffmpeg_bin'
    d.mkdir(exist_ok=True)
    link = d / 'ffmpeg'
    if not link.exists():
        link.symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
    os.environ['PATH'] = f"{d}{os.pathsep}{os.environ.get('PATH', '')}"


def listing():
    print(f"{'name':16s} {'Pi walker':22s} {'checkpoint':70s} {'20 s score11':>12s} {'travel m':>9s} {'stops':>6s} {'clear L/R mm':>13s}")
    for n, m in MODELS['names'].items():
        s = m.get('final_20s_both_grips') or {}
        f = lambda k, d=2: '-' if s.get(k) is None else f'{s[k]:.{d}f}'
        print(f"{n:16s} {m['walker']:22s} {m['stem']:70s} {f('score11', 3):>12s} {f('travel_m'):>9s} {f('stopped'):>6s} {f('clear_med_mm_L', 1):>6s}/{f('clear_med_mm_R', 1):<6s}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--model')
    ap.add_argument('--compare', nargs='*', default=[])
    ap.add_argument('--grip', default='normal', choices=('normal', 'low'))
    ap.add_argument('--seed', type=int, default=14600000)
    ap.add_argument('--placement', default='v7_shell', choices=('v7_shell', 'v7_cad'))
    ap.add_argument('--seconds', type=float, default=20.0)
    ap.add_argument('--H', type=float, default=0.025, help='clearance basis for the per-swing labels (m)')
    ap.add_argument('--out')
    ap.add_argument('--open', action='store_true', help='open the real-time video when done')
    a = ap.parse_args()
    if a.list or not a.model:
        listing()
        return
    names = [a.model] + [c for c in a.compare if c != a.model]
    bad = [n for n in names if n not in MODELS['names']]
    if bad:
        raise SystemExit(f'unknown model {bad}; ./sim.sh --list')
    ensure_ffmpeg()
    sys.path.insert(0, str(ROOT / 'experiments' / 'walk_v11' / 'v11'))
    import v11_video as VV
    first = MODELS['names'][names[0]]
    run_root = ROOT / 'experiments' / 'walk_v11' / 'runs' / first['run']
    walkers = {n: ROOT / MODELS['names'][n]['stem'] for n in names}
    out = Path(a.out) if a.out else ROOT / 'out' / f"{'_vs_'.join(names)}_{a.grip}_{a.seed}_{a.placement}"
    VV.make(run_root, walkers, a.grip, a.seed, a.placement, a.seconds, out, f'MacBook replay {names}', a.H)
    met = json.loads((out / 'metrics.json').read_text())
    keys = [('travel_m', 'travel m', 3), ('stopped', 'stopped', 0), ('stop', 'stop', None), ('clear_med_mm_L', 'clear L mm', 1), ('clear_med_mm_R', 'clear R mm', 1),
            ('hit25_L', 'hit25 L', 2), ('hit25_R', 'hit25 R', 2), ('toe_share_L', 'toe L', 2), ('toe_share_R', 'toe R', 2), ('slip_rate', 'slip mm/s', 1),
            ('width_ratio_L', 'width/W0 L', 2), ('width_ratio_R', 'width/W0 R', 2), ('frontal_deg_L', 'frontal L deg', 1), ('frontal_deg_R', 'frontal R deg', 1),
            ('xt_final_abs_m', 'end drift m', 3), ('score11', 'score11', 3)]
    print(f"{'':16s}" + ''.join(f'{n:>16s}' for n in names))
    for k, lab, d in keys:
        row = []
        for n in names:
            v = met[n].get(k)
            row.append(f'{v:>16}' if d is None or v is None else f'{v:>16.{d}f}')
        print(f'{lab:16s}' + ''.join(row))
    print(f'videos -> {out}')
    if a.open:
        subprocess.run(['open', str(out / 'walk_side_front_top_1x.mp4')], check=False)


if __name__ == '__main__':
    main()
