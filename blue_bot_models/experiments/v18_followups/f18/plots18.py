"""V18 report figures (run with a Python that has matplotlib; reads only JSON). python3 -I plots18.py"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

RUNS = Path(__file__).resolve().parents[1] / 'runs'
G = RUNS / 'gallery'
G.mkdir(exist_ok=True)
INK, MUT, GRID = '#1b1b1b', '#5b5b5b', '#dcdcdc'
C = ['#2563eb', '#ea580c', '#0f8a6a', '#9333ea', '#b91c1c', '#6b7280']
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUT, 'axes.labelcolor': INK, 'xtick.color': MUT, 'ytick.color': MUT, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})


def stop_delay():
    rep = json.loads((RUNS / 'stop' / 'dev_tune.json').read_text())
    d = sorted(rep['delay'], key=float)
    x = [float(k) for k in d]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(x, [rep['delay'][k] for k in d], '-o', color=C[0], lw=2, ms=4, label='fixed delay after the command')
    for s, col in (('left swing', C[1]), ('double support', C[2]), ('right swing', C[3])):
        ax.plot(x, [rep['delay_by_swing'][s][k] for k in d], '-', color=col, lw=1.2, label=f'  of which commanded in {s} (n={rep["n_by_swing"][s]})')
    ax.axhline(rep['load'], color=MUT, ls='--', lw=1, label=f'simulator foot-load trigger ({rep["load"]})')
    ax.axhline(rep['never'], color=C[4], ls=':', lw=1, label=f'no handoff = V15 alone ({rep["never"]})')
    ax.axvline(0.8, color=INK, lw=0.8)
    ax.text(0.81, 3, 'frozen 0.8 s', color=INK, fontsize=8)
    ax.set_xlabel('handoff delay after Stop_and_Stand() [s]')
    ax.set_ylabel('full passes / 96 DEV stops')
    ax.set_title('DEV: S_hybrid_res 3500k, handoff timing sweep', loc='left', fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(G / 'stop_delay_dev.png', dpi=120)


def stop_slide():
    P = json.loads((RUNS / 'stop' / 'left_swing_probes.json').read_text())
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, f, nm in ((axs[0], 0, 'left foot'), (axs[1], 1, 'right foot')):
        for p in P:
            t = [s[0] for s in p['slide']]
            v = [s[1 + f] for s in p['slide']]
            ax.plot(t, v, color=C[4] if not p['success'] else C[2], lw=1.0, alpha=0.6)
        ax.axhline(5.0, color=INK, lw=1, ls='--')
        ax.set_title(f'{nm}: sole slide since standing', loc='left', fontsize=10)
        ax.set_xlabel('time in hold [s]')
        ax.set_ylim(0, 12)
    axs[0].set_ylabel('mm (limit 5)')
    axs[0].plot([], [], color=C[4], label=f'failed ({sum(not p["success"] for p in P)})')
    axs[0].plot([], [], color=C[2], label=f'passed ({sum(p["success"] for p in P)})')
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle('Fresh left-swing stops, S_hybrid_res 3500k + 0.8 s delay handoff: both feet creep through the hold', fontsize=10)
    fig.tight_layout()
    fig.savefig(G / 'stop_left_swing_slide.png', dpi=120)


def turn_err():
    rep = json.loads((RUNS / 'turn' / 'fresh_report.json').read_text())
    names = ['E0_existing', 'C2_closed_PI', 'H1_hybrid_stop', 'K3_PI+hybrid_stop']
    lab = {'E0_existing': 'existing finish', 'C2_closed_PI': 'closed-loop (PI) only', 'H1_hybrid_stop': 'improved stop only', 'K3_PI+hybrid_stop': 'both (K3)'}
    pts = ['err_brake', 'err_feet', 'err_stand', 'err_end']
    xl = ['brake onset', 'both feet settled', 'standing', 'end of hold']
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, d in zip(axs, ('left', 'right')):
        ax.axhspan(-5, 5, color=C[2], alpha=0.08)
        for i, n in enumerate(names):
            o = rep[n][d]
            x = np.arange(4) + (i - 1.5) * 0.12
            med = [o[p]['median'] for p in pts]
            lo = [o[p]['p10'] for p in pts]
            hi = [o[p]['p90'] for p in pts]
            ax.errorbar(x, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], fmt='-o', color=C[i], ms=4, lw=1.5, capsize=2, label=lab[n])
        ax.set_xticks(range(4), xl)
        ax.set_title(f'Turn_{d.capitalize()}(90): heading error (median, p10-p90)', loc='left', fontsize=10)
        ax.axhline(0, color=MUT, lw=0.8)
    axs[0].set_ylabel('deg (+ = turned too far), band = +-5')
    axs[1].legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(G / 'turn_heading_error.png', dpi=120)


def lift_sweep():
    rep = json.loads((RUNS / 'lift' / 'sweep_report.json').read_text())
    ramp = json.loads((RUNS / 'lift' / 'ramp_report.json').read_text())
    xs = sorted(rep, key=lambda n: float(n[3:]))
    x = [float(n[3:]) for n in xs]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.3))
    ax = axs[0]
    for f, nm, col in ((0, 'left', C[0]), (1, 'right', C[1])):
        ax.plot(x, [rep[n]['nominal']['lift_cm_LR'][f] for n in xs], '-o', color=col, lw=2, ms=4, label=f'{nm} foot')
    ax.axhline(2.0, color=INK, ls='--', lw=1)
    ax.text(x[0], 2.03, 'milestone 2 cm', fontsize=8)
    ax.set_xlabel('reference swing lift [mm] (current 8.6)')
    ax.set_ylabel('mean ankle lift [cm] (V16)')
    ax.set_ylim(0.8, 2.2)
    ax.set_title('Frozen V14 B 13000k: lift per foot (nominal)', loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    ax.plot(x, [rep[n]['nominal']['steps_per_ep'] for n in xs], '-o', color=C[2], lw=2, ms=4, label='raised from the start')
    rx = sorted(ramp, key=lambda n: float(n[4:]))
    ax.plot([float(n[4:]) for n in rx], [ramp[n]['nominal']['steps_per_ep'] for n in rx], '--s', color=C[3], lw=1.5, ms=4, label='ramped in at 3-5 s')
    ax.set_xlabel('reference swing lift [mm]')
    ax.set_ylabel('completed forward steps / episode')
    ax.set_title('...and whether it keeps walking', loc='left', fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(G / 'lift_sweep.png', dpi=120)


if __name__ == '__main__':
    for f in (stop_delay, stop_slide, turn_err, lift_sweep):
        try:
            f()
            print('ok', f.__name__)
        except Exception as ex:                                  # noqa: BLE001
            print('FAILED', f.__name__, repr(ex))
