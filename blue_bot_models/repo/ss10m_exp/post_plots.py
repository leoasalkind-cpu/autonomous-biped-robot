#!/usr/bin/env python3
"""Goal SS10M plots (run with /opt/anaconda3/bin/python; matplotlib only): PPO health, training-time validation metrics
with stage boundaries, final comparison. Reads <run>/{ppo_health.csv, metrics.csv, ss_state.json, review/*.json}."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

run = Path(sys.argv[1])
rev = run / 'review'
rev.mkdir(exist_ok=True)
rd = lambda p: list(csv.DictReader(open(p))) if p.exists() else []
state = json.loads((run / 'ss_state.json').read_text()) if (run / 'ss_state.json').exists() else {}
origin = state.get('origin') or 0
stages = [(s['stage'], s['start_new_steps']) for s in state.get('stages', [])]


def stage_lines(ax, scale=1e6):
    for st, x in stages[1:]:
        ax.axvline(x / scale, color='k', ls='--', lw=1)
        ax.text(x / scale, ax.get_ylim()[1], f' stage {st}', va='top', fontsize=8)


# PPO health
H = rd(run / 'ppo_health.csv')
if H:
    x = (np.array([float(r['total_steps']) for r in H]) - origin) / 1e6
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, k, lim in zip(axs, ('approx_kl', 'clip_fraction', 'explained_variance'), (0.01, None, None)):
        y = np.array([float(r[k]) for r in H])
        ax.plot(x, y, lw=1)
        if lim:
            ax.axhline(lim, color='r', ls=':', lw=1, label='target KL')
            ax.legend(fontsize=8)
        ax.set_title(k); ax.set_xlabel('new steps [M]'); ax.grid(alpha=0.3)
        stage_lines(ax)
    fig.suptitle('PPO health'); fig.tight_layout(); fig.savefig(rev / 'ppo_health.png', dpi=130); plt.close(fig)

# training-time validation (VAL_QUICK at every checkpoint, VAL_GATE at gates)
M = rd(run / 'metrics.csv')
if M:
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    keys = [('unsafe_all', 'unsafe (all cells)'), ('unsafe_stress', 'unsafe (stress cells)'), ('su_stop', 'startup stops (first 2 s)'),
            ('su_fwd_pitch_deg', 'startup forward pitch peak [deg]'), ('first_step_success', 'first-step success'),
            ('time_to_1m_s', 'time to 1 m [s]'), ('avg_speed_mps', 'average forward speed [m/s]'), ('step_len_mm', 'effective step length [mm]')]
    base = {g['checkpoint']: g.get('juan_500k', {}) for g in state.get('gates', [])}
    for ax, (k, t) in zip(axs.flat, keys):
        for kind, mk, col in (('quick', '.-', '#2b6cb0'), ('gate', 'o', '#c05621')):
            rows = [r for r in M if r['kind'] == kind]
            if rows:
                ax.plot([float(r['new_steps']) / 1e6 for r in rows], [float(r[k]) for r in rows], mk, color=col, ms=4, lw=1,
                        label=f'{kind} validation')
        jb = [g['juan_500k'].get(k) for g in state.get('gates', []) if g.get('juan_500k')]
        if jb:
            ax.axhline(jb[0], color='grey', ls='--', lw=1, label='Juan 500K (gate seeds)')
        ax.set_title(t, fontsize=10); ax.set_xlabel('new steps [M]'); ax.grid(alpha=0.3)
        stage_lines(ax)
    axs.flat[0].legend(fontsize=8)
    fig.suptitle('Goal SS10M: validation during training (independent seeds)'); fig.tight_layout()
    fig.savefig(rev / 'training_validation.png', dpi=130); plt.close(fig)

# final comparison
F = rev / 'selection_and_final.json'
if F.exists():
    out = json.loads(F.read_text())
    S = out['final']
    names = ['goal_v2', 'juan_zero_shot', 'juan_500k', 'best_new']
    cells = list(S['goal_v2']['cells'])
    fig, axs = plt.subplots(1, 3, figsize=(19, 5))
    w = 0.2
    for ax, key, title in zip(axs, ('unsafe', 'su_fwd_pitch_deg', 'time_to_1m_s'),
                              ('unsafe rate per cell', 'startup forward pitch peak [deg]', 'time to 1 m [s] (reached episodes)')):
        for i, n in enumerate(names):
            ax.bar(np.arange(len(cells)) + (i - 1.5) * w, [S[n]['cells'][c].get(key, np.nan) for c in cells], w, label=n)
        ax.set_xticks(np.arange(len(cells))); ax.set_xticklabels(cells, rotation=40, ha='right', fontsize=8)
        ax.set_title(title); ax.grid(alpha=0.3, axis='y')
    axs[0].legend(fontsize=8)
    fig.suptitle(f"LOCKED final evaluation ({out['final_n_per_cell']} seeds per cell); best = {out['best']}")
    fig.tight_layout(); fig.savefig(rev / 'final_comparison.png', dpi=130); plt.close(fig)
print('plots ->', rev)
