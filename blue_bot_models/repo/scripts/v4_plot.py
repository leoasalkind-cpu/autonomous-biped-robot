#!/usr/bin/env python3
"""Plots for Goal V4 (needs matplotlib - use Anaconda's python; the project venv has none). Reads only JSON / CSV.

    /opt/anaconda3/bin/python scripts/v4_plot.py gait results/v4/compare/*.json --out results/v4/compare/gait.png
    /opt/anaconda3/bin/python scripts/v4_plot.py curves runs_v2/walk_v4_human_gait_30m
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def gait(files, out):
    data = [json.loads(Path(f).read_text()) for f in files]
    fig, ax = plt.subplots(4, 2, figsize=(14, 13))
    for d in data:
        s = d['series']
        t = np.array([r['t'] for r in s])
        ph = np.array([r['phase'] for r in s])
        k = t > 2.0
        lab = d['tag']
        ax[0, 0].plot(t, [r['roll'] for r in s], label=lab)
        ax[0, 1].plot(t, [r['pitch'] for r in s], label=lab)
        for leg, ls in ((0, '-'), (1, '--')):
            ax[1, 0].plot(ph[k], np.array([r['foot_fwd'][leg] for r in s])[k] * 1000, '.', ms=2, label=f'{lab} {"L" if leg == 0 else "R"}')
            ax[1, 1].plot(ph[k], np.array([r['foot_lat'][leg] for r in s])[k] * 1000, '.', ms=2, label=f'{lab} {"L" if leg == 0 else "R"}')
        ax[2, 0].plot(t, np.array([r['com_fwd_v'] for r in s]) * 1000, label=f'{lab} forward')
        ax[2, 1].plot(t, np.array([r['com_lat_v'] for r in s]) * 1000, label=f'{lab} lateral')
        ax[3, 1].plot(t, np.array([r['com_lat'] for r in s]) * 1000, label=f'{lab} CoM lateral')
    base = len(data)
    for i, d in enumerate(data):                                 # contact raster: L / R loaded
        s = d['series']
        t = np.array([r['t'] for r in s])
        for leg in (0, 1):
            on = np.array([r['loaded'][leg] for r in s], bool)
            ax[3, 0].fill_between(t, i * 3 + leg, i * 3 + leg + 0.8, where=on, step='post', alpha=0.7)
        ax[3, 0].text(t[0], i * 3 + 2.0, f'{d["tag"]}: step {d["summary"].get("step_len_mm", float("nan")):.1f} mm, '
                      f'stride {d["summary"].get("stride_mm", float("nan")):.1f} mm, stop {d["summary"].get("stop") or "-"}', fontsize=8)
    titles = [('torso roll (deg) vs time', 'torso pitch (deg; < 0 = backward) vs time'),
              ('foot forward position vs CoM (mm) vs gait phase', 'foot lateral position vs CoM (mm) vs gait phase'),
              ('CoM forward speed (mm/s)', 'CoM lateral speed (mm/s)'),
              (f'foot contacts (rows: L / R per run, {base} runs)', 'CoM lateral position (mm)')]
    for i in range(4):
        for j in range(2):
            ax[i, j].set_title(titles[i][j], fontsize=10)
            ax[i, j].grid(alpha=0.3)
            if not (i == 3 and j == 0):
                ax[i, j].legend(fontsize=6, markerscale=4)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f'wrote {out}')


def curves(run):
    run = Path(run)
    q = list(csv.DictReader(open(run / 'progress.csv'))) if (run / 'progress.csv').exists() else []
    b = list(csv.DictReader(open(run / 'big_evals.csv'))) if (run / 'big_evals.csv').exists() else []
    fl = lambda r, k: float(r[k]) if r.get(k) not in (None, '') else np.nan
    keys = [('goal1m_success', 'v2_', '1 m success (quick)'), ('roll_rms_deg', 'v2_roll_rms_deg', 'roll RMS deg'),
            ('pitch_back_peak_deg', 'v2_pitch_back_peak_deg', 'backward pitch peak deg'), ('fwd_lat_ratio', 'v2_fwd_lat_ratio', 'swing fwd/lat'),
            ('step_len_mm', 'v2_step_len_mm', 'step length mm'), ('level_used', None, 'introduction level')]
    fig, ax = plt.subplots(3, 3, figsize=(15, 10))
    x = [int(r['new_steps']) / 1e6 for r in q]
    for i, (k, vk, title) in enumerate(keys):
        a = ax.flat[i]
        a.plot(x, [fl(r, k) for r in q], '.-', label='checkpoint (quick)')
        if vk and vk in (q[0] if q else {}):
            a.plot(x, [fl(r, vk) for r in q], 'k--', label='Goal V2 x1.15')
        a.set_title(title)
        a.set_xlabel('new steps (M)')
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    if b:
        xb = [int(r['new_steps']) / 1e6 for r in b]
        a = ax.flat[6]
        a.errorbar(xb, [fl(r, 'score') for r in b], yerr=[2 * fl(r, 'score_se') for r in b], fmt='o-', label='score (2 SE)')
        a.plot(xb, [fl(r, 'best_score') for r in b], 'g-', label='rolling BEST')
        a.axhline(0, color='k', ls='--', label='Goal V2')
        a.set_title('large evaluation score vs Goal V2')
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
        a = ax.flat[7]
        a.plot(xb, [fl(r, 'goal1m_unsafe') for r in b], 'r.-', label='1 m unsafe')
        a.plot(xb, [fl(r, 'success') for r in b], 'b.-', label='1 m success')
        a.plot(xb, [fl(r, 'backfall_success') for r in b], 'c.-', label='backfall success')
        a.set_title('safety / success (100 randomized trials)')
        a.legend(fontsize=7)
        a.grid(alpha=0.3)
    h = run / 'ppo_health.csv'
    if h.exists():
        hr = list(csv.DictReader(open(h)))
        a = ax.flat[8]
        a.semilogy([int(r['total_steps']) / 1e6 for r in hr], [max(fl(r, 'approx_kl'), 1e-6) for r in hr], ',')
        a.axhline(0.01, color='g', ls='--', label='target KL')
        a.axhline(0.08, color='r', ls='--', label='stop threshold (median)')
        a.set_title('PPO approx_kl per update')
        a.legend(fontsize=7)
    fig.tight_layout()
    out = run / 'learning_curves.png'
    fig.savefig(out, dpi=100)
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('gait', 'curves'))
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--out', default='gait_comparison.png')
    a = ap.parse_args()
    gait(a.paths, a.out) if a.mode == 'gait' else curves(a.paths[0])


if __name__ == '__main__':
    main()
