#!/usr/bin/env python3
"""Plots for the V06-A2 diagnosis (run with a Python that has matplotlib, e.g. /opt/anaconda3/bin/python).
Reads results/diag_a2_summary.json + diag_a2_traces.json + diag_a2.json; writes results/diag_a2_*.png."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
V6 = Path(__file__).resolve().parent.parent
RES = V6 / 'results'
S = json.loads((RES / 'diag_a2_summary.json').read_text())
TR = json.loads((RES / 'diag_a2_traces.json').read_text())
M = S['mean_traces']
COL = {'ref': '#7f7f7f', 'v05a': '#e69f00', 'v06a': '#0072b2'}
LAB = {'ref': 'reference only', 'v05a': 'V05-A 450K', 'v06a': 'V06-A 350K'}
t = np.array(M['v05a']['t'])
def mark(ax):
    ax.axvspan(0, 0.6, color='#f3e9d2', alpha=0.5, lw=0); ax.axvline(1.5, color='k', lw=0.6, ls=':'); ax.axvline(2.5, color='k', lw=0.6, ls=':')
    ax.set_xlim(0, 2.5); ax.grid(alpha=0.3)
def fig(n, title):
    f, axs = plt.subplots(n, 1, figsize=(9, 2.3 * n), sharex=True); f.suptitle(title, fontsize=11); return f, np.atleast_1d(axs)
# 1 CoM
f, ax = fig(4, 'Forward CoM motion, robot start (mean of standable episodes); shaded = 0-0.6 s; dotted = fade 1.5-2.5 s')
for k in ('ref', 'v05a', 'v06a'):
    m = M[k]
    ax[0].plot(t, m['x_mm'], color=COL[k], label=LAB[k]); ax[1].plot(t, np.array(m['x_mm']) - np.array(m['xc_mm']), color=COL[k])
    ax[2].plot(t, m['vx'], color=COL[k]); ax[3].plot(t, m['ax'], color=COL[k])
ax[0].plot(t, M['v05a']['xc_mm'], 'k--', lw=0.8, label='commanded distance')
ax[0].set_ylabel('CoM x [mm]'); ax[1].set_ylabel('x - x_cmd [mm]'); ax[1].axhline(30, color='r', lw=0.6, ls='--'); ax[1].text(2.0, 32, 'V06-A surge cost saturates', fontsize=7, color='r')
ax[2].set_ylabel('CoM vx [m/s]'); ax[3].set_ylabel('CoM ax [m/s^2]'); ax[3].set_xlabel('t [s]')
for a in ax: mark(a)
ax[0].legend(fontsize=7, ncol=4); f.tight_layout(); f.savefig(RES / 'diag_a2_com.png', dpi=110); plt.close(f)
# 2 torso
f, ax = fig(4, 'Torso attitude (change since t = 0)')
for k in ('ref', 'v05a', 'v06a'):
    m = M[k]
    for i, key in enumerate(('pitch', 'roll', 'rate_p', 'rate_r')):
        ax[i].plot(t, m[key], color=COL[k], label=LAB[k])
for a, y in zip(ax, ('pitch [deg]', 'roll [deg]', 'pitch rate [deg/s]', 'roll rate [deg/s]')):
    a.set_ylabel(y); mark(a)
ax[0].legend(fontsize=7); ax[-1].set_xlabel('t [s]'); f.tight_layout(); f.savefig(RES / 'diag_a2_torso.png', dpi=110); plt.close(f)
# 3 joints: physical left / right sagittal
names = {1: 'L hip pitch', 2: 'L knee', 3: 'L ankle', 5: 'R hip pitch', 6: 'R knee', 7: 'R ankle'}
f, ax = plt.subplots(3, 2, figsize=(12, 7), sharex=True)
f.suptitle('Sagittal joints relative to home: actual (solid), commanded target (dashed), applied after bus delay (dotted)', fontsize=10)
for j, (idx, nm) in enumerate(names.items()):
    a = ax[j % 3, j // 3]
    for k in ('v05a', 'v06a'):
        a.plot(t, np.array(M[k]['q'])[:, idx], color=COL[k], label=f'{LAB[k]} actual')
        a.plot(t, np.array(M[k]['cmd_tgt'])[:, idx], color=COL[k], ls='--', lw=0.8)
        a.plot(t, np.array(M[k]['applied'])[:, idx], color=COL[k], ls=':', lw=0.8)
    a.plot(t, np.array(M['ref']['q'])[:, idx], color=COL['ref'], lw=0.8, label='reference only actual')
    a.set_title(nm, fontsize=9); a.set_ylabel('deg'); mark(a)
ax[0, 0].legend(fontsize=7); f.tight_layout(); f.savefig(RES / 'diag_a2_joints.png', dpi=110); plt.close(f)
# 4 correction vs base action
groups = {'hip pitch': [1, 5], 'knee': [2, 6], 'ankle': [3, 7], 'hip roll': [0, 4]}
f, ax = fig(5, 'V06-A 350K: V05-A residual action (orange) vs applied correction K w delta (blue), signed mean of L/R, action units (1 = 14.3 deg)')
for i, (g, idx) in enumerate(groups.items()):
    ab = np.array(M['v06a']['a_base'])[:, idx]; dl = np.array(M['v06a']['delta'])[:, idx]
    for s_, ls in zip(range(2), ('-', '--')):
        ax[i].plot(t, ab[:, s_], color=COL['v05a'], ls=ls, label='V05-A residual' if s_ == 0 else None)
        ax[i].plot(t, dl[:, s_], color=COL['v06a'], ls=ls, label='V06-A correction' if s_ == 0 else None)
    ax[i].axhline(0.6, color='r', lw=0.5, ls=':'); ax[i].axhline(-0.6, color='r', lw=0.5, ls=':')
    ax[i].set_ylabel(g); ax[i].set_ylim(-0.7, 0.7); mark(ax[i])
ax[0].legend(fontsize=7); ax[0].text(2.0, 0.62, 'authority +-0.6', fontsize=7, color='r')
ax[4].plot(t, M['v06a']['w'], color='k'); ax[4].set_ylabel('blend w(t)'); mark(ax[4]); ax[4].set_xlabel('t [s] (solid = left leg, dashed = right)')
f.tight_layout(); f.savefig(RES / 'diag_a2_correction.png', dpi=110); plt.close(f)
# 5 contact
f, ax = fig(3, 'Foot loads (fraction of body weight), double support and first lift-off')
for i, k in enumerate(('ref', 'v05a', 'v06a')):
    m = M[k]; ll, lr = np.array(m['load_l']), np.array(m['load_r'])
    ax[i].plot(t, ll, color='#009e73', label='left'); ax[i].plot(t, lr, color='#cc79a7', label='right')
    ds = np.mean([((np.array(tr['load_l']) > 0.05) & (np.array(tr['load_r']) > 0.05)).astype(float)[:125].tolist() + [np.nan] * (125 - min(125, len(tr['load_l']))) for tr in TR[k]], axis=0)
    ax[i].plot(t, ds, color='k', lw=0.8, ls='--', label='share in double support')
    ax[i].set_ylabel(LAB[k], fontsize=8); mark(ax[i])
ax[0].legend(fontsize=7, ncol=3); ax[-1].set_xlabel('t [s]'); f.tight_layout(); f.savefig(RES / 'diag_a2_contact.png', dpi=110); plt.close(f)
# 6 costs
f, ax = fig(3, "V06-A's own startup costs per tick (recomputed on these episodes) and surge-cost saturation")
for k in ('v05a', 'v06a'):
    ax[0].plot(t, M[k]['c_surge'], color=COL[k], label=LAB[k]); ax[1].plot(t, M[k]['c_att'], color=COL[k]); ax[2].plot(t, M[k]['sat'], color=COL[k])
ax[0].set_ylabel('surge cost / tick'); ax[1].set_ylabel('attitude cost / tick'); ax[2].set_ylabel('share saturated'); ax[2].set_xlabel('t [s]')
for a in ax: mark(a)
ax[0].legend(fontsize=7); f.tight_layout(); f.savefig(RES / 'diag_a2_costs.png', dpi=110); plt.close(f)
# 7 ablations
ab = S['paired_vs_v05a']
order = [k for k in ['v06a', 'auth_0.5', 'auth_1.5', 'auth_2', 'auth_3', 'delay_0.1', 'delay_0.2', 'end_0.6', 'end_1.0', 'end_3.5', 'only_hip', 'only_knee',
                     'only_ankle', 'only_hroll', 'no_ankle', 'cancel_sag_0.6', 'ref'] if k in ab]
f, ax = plt.subplots(1, 3, figsize=(14, 5), sharey=True)
y = np.arange(len(order))
for a, key, lab, req in ((ax[0], 'st_surge_mm_06', 'surge 0-0.6 s vs V05-A [mm]', -0.5 * S['ablations']['v05a']['st_surge_mm_06'][0]),
                         (ax[1], 'st_pitch_max', 'peak forward pitch vs V05-A [deg]', -2.0), (ax[2], 'unsafe', 'unsafe within 8 s vs V05-A', None)):
    m = [ab[k][key][0] for k in order]; h = [ab[k][key][1] for k in order]
    a.barh(y, m, xerr=h, color=['#0072b2' if k == 'v06a' else '#999999' if k in ('ref', 'cancel_sag_0.6') else '#56b4e9' for k in order])
    if req is not None:
        a.axvline(req, color='r', ls='--', lw=0.8); a.text(req, len(order) - 0.5, ' gate', color='r', fontsize=7)
    a.axvline(0, color='k', lw=0.6); a.set_xlabel(lab); a.grid(alpha=0.3, axis='x')
ax[0].set_yticks(y); ax[0].set_yticklabels(order, fontsize=8); f.suptitle('Evaluation-only ablations of the V06-A 350K correction (paired, 95 % CI)', fontsize=10)
f.tight_layout(); f.savefig(RES / 'diag_a2_ablations.png', dpi=110); plt.close(f)
print('plots ->', sorted(p.name for p in RES.glob('diag_a2_*.png')))
