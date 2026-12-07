#!/usr/bin/env python3
"""After V7 training (EVALUATION ONLY, simulation): matched V06 / V7 comparison at 1.806 kg + videos + CSV traces.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python experiments/walk_v7/v7/v7_post.py --run experiments/walk_v7/runs/v7_A [--checkpoint <zip>]

Candidate = the run's best_safe.json checkpoint (or --checkpoint). The selection used only V7_DEV seeds (training monitor).
  1 V7_BASE (the SAME 96 episodes per profile as results/baseline): V06 vs V7, native 0.070 ramp and Pi 0.025 profile, paired.
  2 V7_FINAL (reserved, first use here, 64 seeds x 2 placements): the same comparison, once. Reported as the result.
  3 videos: native (V06 | V7) and Pi (V06 | V7 | Goal V2, real Goal V2 IMU pitch overlaid), side + front, 1x and 0.25x first two steps,
    traces_<walker>.csv on one clock.
-> <run>/post/{post.json, post.md, video_native/, video_pi/}. Nothing is deployed; powered robot tests are a separate step.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v7_eval as VE  # noqa: E402

KEYS = ['walk_ok', 'walk_score', 'stopped', 'pi_trip', 'pitch_fwd_2s', 'pitch_back_2s', 'pitch_fwd_3s', 'pitch_back_3s', 'pitch_rate_peak_2s',
        'clear_2s_mm', 'clear_mm', 'shuffle_frac', 'drag_2s_s', 'drag_share', 'track_rms_2s', 'track_rms', 'travel_m', 'travel_ratio', 'cruise_mps']


def compare(cand, block, n, P):
    s = VE.seeds(block, n)
    out = {}
    for prof in VE.PROFILES:
        rows, bad = VE.evaluate(['V06', cand], prof, VE.MASS_1806, s, P)
        out[prof] = {'n_dropped_unstandable': len(bad), 'V06': VE.summarize(rows, 'V06', prof), 'V7': VE.summarize(rows, cand, prof),
                     'V7_minus_V06': {k: VE.paired(rows, cand, 'V06', prof, k) for k in KEYS if k != 'cruise_mps' or prof == 'native'}}
    return out


def md(res, cand):
    L = [f'# V7 vs V06 at 1.806 kg (simulation): {cand}', '']
    for blk in [b for b in ('V7_BASE', 'V7_FINAL') if b in res]:
        for prof in VE.PROFILES:
            R = res[blk][prof]
            L += [f'## {blk}, {prof} profile', '', '| metric | V06 | V7 | V7 - V06 (95 % CI) |', '|---|---|---|---|']
            for k, d in R['V7_minus_V06'].items():
                L.append(f"| {k} | {R['V06'][k]:.3f} | {R['V7'][k]:.3f} | {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] |")
            L.append('')
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--checkpoint', default=None)
    ap.add_argument('--n-base', type=int, default=48)
    ap.add_argument('--n-final', type=int, default=64)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--blocks', nargs='+', default=['V7_BASE', 'V7_FINAL'], help='testing only: --blocks V7_BASE keeps V7_FINAL unused')
    a = ap.parse_args()
    run = Path(a.run)
    if a.checkpoint:
        ck = Path(a.checkpoint)
    else:
        best = json.loads((run / 'best_safe.json').read_text())
        ck = run / 'checkpoints' / f"{best['checkpoint']}.zip"
    out = run / 'post'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists and is not empty')
    out.mkdir(parents=True, exist_ok=True)
    cand = f'V7:{ck.resolve()}'
    with VE.pool() as P:
        res = {'candidate': str(ck)}
        for blk in a.blocks:
            res[blk] = compare(cand, blk, a.n_base if blk == 'V7_BASE' else a.n_final, P)
    (out / 'post.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    (out / 'post.md').write_text(md(res, ck.name))
    print((out / 'post.md').read_text())
    if not a.no_video:
        py, vid = sys.executable, str(CM.HERE / 'v7_video.py')
        subprocess.run([py, vid, '--walkers', 'V06', cand, '--profile', 'native', '--out', str(out / 'video_native')], check=True)
        subprocess.run([py, vid, '--walkers', 'V06', cand, 'GoalV2', '--profile', 'pi', '--physical', '--out', str(out / 'video_pi')], check=True)


if __name__ == '__main__':
    main()
