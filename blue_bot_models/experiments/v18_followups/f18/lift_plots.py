import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import lift18 as L
except ImportError:
    L = None
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'lift' / 'traj'
def main(lifts, zip_path=None, tag='frozen', arm='L_orig'):
    zip_path = zip_path or L.PARENT_ZIP
    OUT.mkdir(parents=True, exist_ok=True)
    D = {}
    for lm in lifts:
        R = L.traj({'zip': zip_path, 'lift_m': lm, 'seed': 22600000, 'placement': 'v7_cad', 'grip': 'normal', 'mu': 0.9, 'arm': arm})
        D[f'{1000*lm:.1f}'] = {k: R[k] for k in ('t', 'ach', 'req', 'ref', 'loads', 'stop', 'lift_m', 'ref_amp')}
    (OUT / f'traj_{tag}_data.json').write_text(json.dumps(D))
    print('saved', list(D))


def plot(tag):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    D = json.loads((OUT / f'traj_{tag}_data.json').read_text())
    n = len(D); fig, axs = plt.subplots(n, 1, figsize=(11, 2.3 * n), sharex=False, squeeze=False)
    summ = {}
    for ax, (k, R) in zip(axs[:, 0], D.items()):
        lm = R['lift_m']
        t = np.array(R['t']); a = 1000 * np.array(R['ach']); q = 1000 * np.array(R['req']); f = 1000 * np.array(R['ref']); ld = np.array(R['loads'])
        w = (t >= 6.0) & (t <= 8.5)
        if w.sum() < 10: w = t >= max(t[-1] - 2.5, 0)
        base_a = np.percentile(a[t > 2.0] if (t > 2.0).sum() > 10 else a, 5, axis=0); base_q = np.percentile(q[t > 2.0] if (t > 2.0).sum() > 10 else q, 5, axis=0)
        for f_, col, nm in ((0, '#2563eb', 'left'), (1, '#ea580c', 'right')):
            ax.plot(t[w], q[w, f_] - base_q[f_], '--', color=col, lw=1.4, label=f'{nm} requested')
            ax.plot(t[w], a[w, f_] - base_a[f_], '-', color=col, lw=2.0, label=f'{nm} achieved')
        sw = (ld[w, 0] < 0.02) * 1.0 - (ld[w, 1] < 0.02) * 1.0
        ax.fill_between(t[w], -3, -1, where=sw > 0, color='#2563eb', alpha=0.25, step='mid'); ax.fill_between(t[w], -3, -1, where=sw < 0, color='#ea580c', alpha=0.25, step='mid')
        ax.set_ylabel('mm above\nstance'); ax.set_ylim(-4, 45); ax.grid(alpha=0.3)
        ax.set_title(f'{k if not k.replace(".","").isdigit() else "reference lift %.1f mm" % (1000*lm)}  |  episode end {t[-1]:.1f} s  stop: {R["stop"] or "none (completed)"}', fontsize=9, loc='left')
        summ[f'{1000*lm:.1f}'] = {'stop': R['stop'], 'end_s': float(t[-1])}
    axs[0, 0].legend(ncol=4, fontsize=8, loc='upper right'); axs[-1, 0].set_xlabel('time [s] (window 6.0-8.5 s, or the last 2.5 s before a stop); shaded bars = foot unloaded')
    fig.suptitle(f'Requested (dashed) vs achieved (solid) ankle-axis height, consecutive left / right swings — {tag}', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / f'traj_{tag}.png', dpi=110)
    (OUT / f'traj_{tag}.json').write_text(json.dumps(summ, indent=1))
    print(summ)
if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'plot':
    plot(sys.argv[2])
elif __name__ == '__main__':
    main([L.CURRENT_LIFT_M, 0.011, 0.013, 0.016, 0.020, 0.025, 0.030])
