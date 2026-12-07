#!/usr/bin/env python3
"""results/pm_b2.json -> results/pm_b2_tables.md (+ results/pm_b2_*.png when matplotlib is available, e.g. /opt/anaconda3/bin/python)."""
import json, sys
from pathlib import Path
V6 = Path(__file__).resolve().parent.parent
R = json.loads((V6 / 'results' / 'pm_b2.json').read_text())
S, P, RS = R['summary'], R['paired_vs_v06a2_same_command'], R['residual']
names = ['v06a2', '100k', '200k', '300k', '350k']
keys = ['cruise_mps', 'cruise_ratio', 'unsafe_goal', 'unsafe_stiffslow3', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw', 'peak_max_bw',
        'td_vz_med', 'td_vz_p90', 'td_fast_frac', 'ds_med_ms', 'ds_lt30_frac', 'td_release_lt30', 'td_ds_long_frac', 'td_air_med', 'step_len_mm', 'cadence_steps_s',
        'reached_1m', 'time_to_1m_s', 'st_surge_mm_06', 'st_pitch_max', 'ho_rate_p_peak', 'speed_ratio_p99', 'tau_ratio_p99']
L = [f"# V06-B2 postmortem tables (evaluation only; legacy n = {R['n_legacy']} seeds x 12 goal cells, robot n = {R['n_robot']} x 12; seeds V06B3_PM 8.0M)\n"]
for blk, sm in S.items():
    v, start = blk.split('|')
    cols = [f'{n}@{v}' for n in names]
    L += [f'\n## {start} start, command {v} m/s\n', '| metric | ' + ' | '.join(names) + ' |', '|' + '---|' * (len(names) + 1)]
    for k in keys:
        L.append(f'| {k} | ' + ' | '.join(f"{sm[c].get(k, float('nan')):.4f}" for c in cols) + ' |')
L += ['\n## Paired differences vs V06-A2 commanded to the SAME speed (mean [95 % CI], n)\n', '| block | checkpoint | metric | mean | CI | n |', '|---|---|---|---|---|---|']
for k, (m, lo, hi, n) in P.items():
    v, start, ck, key = k.split('|')
    if key in ('unsafe', 'cruise_mps', 'broke', 'late', 'unsafe_stiffslow', 'step_len_mm', 'td_vz_med', 'td_release_lt30', 'ds_med_ms', 'st_surge_mm_06'):
        L.append(f'| {v} {start} | {ck.split("@")[0]} | {key} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} |')
L += ['\n## Cruising residual at 0.070 (6-12 s, nominal / m_shell / stiff_slow, 4 seeds each; action units, 1 = 14.3 deg)\n',
      '| policy | rho mean hip / knee / ankle / hip roll | |rho| | corr(rho, V05-A action) | joint range deg | joint mean deg |', '|---|---|---|---|---|---|']
for n, d in RS.items():
    if d:
        f = lambda key: ' / '.join(f"{d[key][g]:+.3f}" for g in ('hip_pitch', 'knee', 'ankle', 'hip_roll'))
        L.append(f"| {n} | {f('rho_mean')} | {f('rho_abs')} | {f('rho_corr_abase')} | {f('q_range')} | {f('q_mean')} |")
(V6 / 'results' / 'pm_b2_tables.md').write_text('\n'.join(L) + '\n')
print('tables ->', V6 / 'results' / 'pm_b2_tables.md')
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for i, (k, lab) in enumerate((('cruise_mps', 'cruise speed [m/s]'), ('unsafe_goal', 'unsafe'), ('unsafe_stiffslow3', 'stiff/slow unsafe'),
                                  ('unsafe_late', 'late failures'), ('broke_rate', '3 BW stops / episode'), ('ds_lt30_frac', 'touchdowns with DS < 30 ms'))):
        a = ax.flat[i]
        for start, ls in (('legacy', '-'), ('robot', '--')):
            for n, col in zip(names, ('k', '#56b4e9', '#0072b2', '#e69f00', '#d55e00')):
                ys = [S[f'{v:.3f}|{start}'][f'{n}@{v:.3f}'].get(k, float('nan')) for v in (0.065, 0.070, 0.075)]
                a.plot([0.065, 0.070, 0.075], ys, ls, color=col, marker='o', label=f'{n} {start}' if i == 0 else None)
        a.set_title(lab); a.set_xlabel('command [m/s]'); a.grid(alpha=0.3)
    ax.flat[0].legend(fontsize=7, ncol=2)
    fig.suptitle(f"V06-B2 checkpoints vs V06-A2 at matched commands (legacy solid n={R['n_legacy'] * 12}, robot dashed n<={R['n_robot'] * 12})")
    fig.tight_layout(); fig.savefig(V6 / 'results' / 'pm_b2_matched.png', dpi=110)
    print('plot ->', V6 / 'results' / 'pm_b2_matched.png')
except ImportError:
    print('(matplotlib not available here: run with /opt/anaconda3/bin/python for the plot)')
