#!/usr/bin/env python3
"""Diagnosis figure: real vs simulated startup pitch (needs matplotlib: /opt/anaconda3/bin/python plot_diagnosis.py)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
H = Path(__file__).resolve().parent
R = H / 'results'
real = json.loads((H.parent / 'pi_floor_logs' / 'ppo_floor_20261121_221432.json').read_text())
T = real['ticks']
t = np.array([x['t'] for x in T]); g = np.array([x['grav'] for x in T])
p = np.degrees(np.arctan2(g[:, 0], -g[:, 2])); p -= p[0]
sw = json.loads((R / 'com_sweep.json').read_text())
tr = json.loads((R / 'trace_goal_v2.json').read_text())
fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
ax = axs[0]
ax.plot(t, p, 'k-', lw=2.6, label='REAL robot, Goal V2 (22:14:32 floor trial)')
cols = {'-30': '#2b6cb0', '+0': '#2f855a', '+15': '#dd6b20', '+25': '#c53030'}
for c, col in cols.items():
    y = np.array(sw[f'v2_{c}']); ax.plot(0.02 * (1 + np.arange(len(y))), y, '-', color=col, lw=1.6, label=f'sim Goal V2, CoM {c} mm')
    if len(y) < 100:
        ax.plot(0.02 * len(y), y[-1], 'x', color=col, ms=10, mew=2.5)
ax.axhline(15, color='red', ls='--', lw=1); ax.text(0.03, 15.3, '15° floor tilt stop', color='red', fontsize=9)
ax.set_title('Policy running: forward lunge grows with forward CoM\n(x = simulated forward fall at CoM +25 mm)')
ax.set_xlabel('time since PPO start [s]'); ax.set_ylabel('pitch change from start [deg]  (+ = nose down / forward)')
ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc='lower left')
ax = axs[1]
ax.plot(t, p, 'k-', lw=2.6, label='REAL robot')
for c, col in cols.items():
    y = np.array(sw[f'ref_{c}']); ax.plot(0.02 * (1 + np.arange(len(y))), y, '--', color=col, lw=1.6, label=f'sim reference only (no policy), CoM {c} mm')
band = [np.array([r['pitch'] for r in v['rows']]) - v['rows'][0]['pitch'] for k, v in tr['cells'].items() if k.startswith('randomized')]
n = min(len(b) for b in band); B = np.array([b[:n] for b in band])
ax.fill_between(0.02 * (1 + np.arange(n)), B.min(0), B.max(0), color='grey', alpha=0.25, label='sim Goal V2, 6 randomized seeds (range)')
ax.axhline(15, color='red', ls='--', lw=1)
ax.set_title('Reference alone drifts slowly BACKWARD; the policy adds the forward lunge')
ax.set_xlabel('time since PPO start [s]'); ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc='lower left')
fig.suptitle('Blue Bot startup pitch: real floor trial vs simulation (Goal V2 evaluation environment, matched 0.025 m/s start)', fontsize=11.5)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(R / 'startup_pitch_real_vs_sim.png', dpi=180)
print(R / 'startup_pitch_real_vs_sim.png')
