"""Plot the per-tick / per-step metrics of the V23 arm-C level-0.75 10 s trial (seed 24500001)."""
import csv
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

base = sys.argv[1]
R = list(csv.DictReader(open(base + '.csv')))
D = json.load(open(base + '.json'))
col = lambda k: [float(r[k]) for r in R]  # noqa: E731
t = col('t')
TD = D['touchdowns']
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6})


def fig(t1, name, title):
    f, ax = plt.subplots(5, 1, figsize=(10, 11.5), sharex=True, gridspec_kw={'height_ratios': [1.25, 0.9, 1.0, 1.0, 0.9]})
    m = [i for i, x in enumerate(t) if x <= t1]
    tt = [t[i] for i in m]
    g = lambda k: [col(k)[i] for i in m]  # noqa: E731
    # A toe height
    a = ax[0]
    a.plot(tt, g('toe_L_mm'), color=BLUE, lw=1.6)
    a.plot(tt, g('toe_R_mm'), color=ORANGE, lw=1.6)
    for s in TD:
        if s['t_td'] <= t1:
            tp = s['t_off'] + 0.5 * s['swing_s']
            a.annotate(str(s['n']), (tp, s['toe_peak_mm']), textcoords='offset points', xytext=(0, 4), ha='center', fontsize=8, color=INK2)
    big = TD[2]
    if t1 <= 4.0:
      a.annotate(f"step 3: the big step\n{big['toe_peak_mm']:.0f} mm toe, {big['swing_s']:.2f} s swing", (big['t_off'] + 0.5 * big['swing_s'], big['toe_peak_mm']),
                 textcoords='offset points', xytext=(38, -2), fontsize=8.5, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    a.set_ylabel('toe above floor (mm)')
    a.set_ylim(bottom=-5)
    a.legend(['physical left foot', 'physical right foot'], loc='upper right', frameon=False, ncol=2, fontsize=8.5)
    # B step length at touchdown
    a = ax[1]
    for foot, c in (('phys_left', BLUE), ('phys_right', ORANGE)):
        X = [s for s in TD if s['foot'] == foot and s['t_td'] <= t1]
        a.plot([s['t_td'] for s in X], [s['step_mm'] for s in X], color=c, lw=1.0, marker='o', ms=5, markeredgecolor='white', markeredgewidth=1.5)
    a.axhline(0, color='#bdbdbd', lw=0.8)
    a.set_ylabel('step length at\ntouchdown (mm)')
    a.legend(['left', 'right'], loc='upper right', frameon=False, ncol=2, fontsize=8.5)
    # C total tilt vs limits
    a = ax[2]
    a.plot(tt, g('tilt_deg'), color=INK, lw=1.4)
    a.plot(tt, g('pi_boundary_deg'), color='#ec4647', lw=1.0, ls='--')
    a.axhline(20.0, color=INK2, lw=0.9, ls=':')
    over = [i for i in range(len(tt)) if g('tilt_deg')[i] > g('pi_boundary_deg')[i]]
    if over:
        a.scatter([tt[i] for i in over], [g('tilt_deg')[i] for i in over], s=10, color='#ec4647', zorder=3)
    a.text(tt[-1], 20.0, ' level-0.75 stop 20°', va='center', fontsize=8, color=INK2)
    a.text(tt[-1], 15.2, ' Pi rule 15-15.5°', va='center', fontsize=8, color='#ec4647')
    a.set_ylabel('total tilt (deg)')
    a.set_ylim(0, 22)
    # D pitch / roll
    a = ax[3]
    a.plot(tt, g('pitch_deg'), color=AQUA, lw=1.4)
    a.plot(tt, g('roll_deg'), color=VIOLET, lw=1.4)
    a.axhline(0, color='#bdbdbd', lw=0.8)
    a.set_ylabel('torso angle (deg)')
    a.legend(['forward pitch (+ nose down)', 'roll (+ right side down)'], loc='lower right', frameon=False, ncol=2, fontsize=8.5)
    # E progress
    a = ax[4]
    a.plot(tt, [100 * x for x in g('x_m')], color=INK, lw=1.6)
    cmdx, acc = [], 0.0
    for v in g('v_cmd'):
        acc += 0.02 * v
        cmdx.append(100 * acc)
    a.plot(tt, cmdx, color=INK2, lw=1.0, ls='--')
    a.plot(tt, [100 * y for y in g('y_m')], color=BLUE, lw=1.0, alpha=0.6)
    a.set_ylabel('distance (cm)')
    a.legend(['forward along start line', 'commanded (0.02 m/s, 0.01 m/s² ramp)', 'sideways (+ left)'], loc='upper left', frameon=False, fontsize=8.5)
    a.set_xlabel('time from start of walking command (s)')
    a.set_xlim(0, t1)
    f.suptitle(title, x=0.06, ha='left', fontsize=11, color=INK)
    f.text(0.06, 0.955, 'V23 arm C  v23C_22500k at training level 0.75 (sim)  |  FINAL seed 24500001, mat-like, v7_cad, 1.76 kg  |  red dots = ticks the Pi tilt rule would stop',
           fontsize=8.5, color=INK2)
    f.tight_layout(rect=(0, 0, 0.97, 0.95))
    f.savefig(name, dpi=140, facecolor='white')
    plt.close(f)


fig(3.5, base + '_start.png', 'First 3.5 s: two short shuffle steps, then one big step, then the regular gait')
fig(10.0, base + '_full10s.png', 'Whole 10 s walk')
print('ok')
