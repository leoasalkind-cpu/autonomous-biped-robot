#!/usr/bin/env python3
"""V67 final comparison (SIMULATION ONLY): the original V60.2 + V17 stop + L1490 and the best TRAINED model of V67.1 / V67.2 / V67.3 on ONE
shared held-out seed set (never used for training or selection), every test, per-phase pitch, per-command excursions, plots, REPORT_V67.md.
Configs (walker V60.2 everywhere, LATE_SLOW4 30 s turn, 0.025 m/s):
  original   V17 stop (k_post 0.15) + L1490 turn
  V67.1      best trained V67.1 stop (its k_post) + L1490 turn
  V67.2      V17 stop + best trained V67.2 turn
  V67.3      best trained V67.3 stop + best trained V67.3 turn (k_post of the V67.3 stop)
Tests SS, SW, SL, SR, FULL on rug x N_RUG + parquet x N_O + friction 8 x N_O; robustness: SL, SR, FULL on the rug with slow servos (dead time
60-90 ms = ~95-125 ms command-to-motion, above the measured 70-90 ms) x N_SLOW. Plots: pitch, roll, forward speed, pitch rate, heading vs time
for a successful and a failed sequence per config (plots/).
    final_v67.py [--n 10,3,3,6]"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_v67 as EV  # noqa: E402
import pmap_v67 as PM  # noqa: E402

RES = HERE / 'results'
SEED = 68000000
TESTS = ('SS', 'SW', 'SL', 'SR', 'FULL')


def best_trained(k):
    """the highest-scoring NON-parent candidate of experiment k over its arms (+ whether the parent scored higher)"""
    p = RES / f'v67_{k}.json'
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    best = None
    for t, b in d['best'].items():
        tr = d['spec']['tracks'][t]
        for nm, sc in b['scores'].items():
            if nm == 'parent':
                continue
            if best is None or sc > best['score']:
                best = {'track': t, 'name': nm, 'score': sc, 'parent_score': b['parent_score'], 'zip': str(HERE / 'runs' / tr['run'] / 'checkpoints' / f'{nm}.zip'),
                        'k_post': float(tr['config'].get('k_post', 0.15)), 'kind': tr['config']['kind'], 'parts': b['all_parts'].get(nm), 'run': tr['run']}
    return best


def configs():
    s1 = json.loads((RES / 'v67_1.json').read_text())['spec'] if (RES / 'v67_1.json').exists() else json.loads((HERE / 'cycles/v67_1.json').read_text())
    W, S17, L1490 = s1['walker'], s1['base_stop'], s1['base_turn']
    C = {'original': {'walker': W, 'stop': S17, 'turn': L1490, 'k_post': 0.15, 'label': 'original V60.2 + V17 stop + L1490'}}
    b1, b2 = best_trained(1), best_trained(2)
    if b1:
        C['V67.1'] = {'walker': W, 'stop': b1['zip'], 'turn': L1490, 'k_post': b1['k_post'], 'label': f"V67.1 {b1['track']} {b1['name']} stop + L1490", 'src': b1}
    if b2:
        C['V67.2'] = {'walker': W, 'stop': S17, 'turn': b2['zip'], 'k_post': 0.15, 'label': f"V17 stop + V67.2 {b2['track']} {b2['name']} turn", 'src': b2}
    p3 = RES / 'v67_3.json'
    if p3.exists():
        d = json.loads(p3.read_text())
        pick = {}
        for t, b in d['best'].items():
            tr = d['spec']['tracks'][t]
            nn = [(sc, nm) for nm, sc in b['scores'].items() if nm != 'parent' and nm not in b.get('guard_excluded', [])]
            if not nn:
                nn = [(sc, nm) for nm, sc in b['scores'].items() if nm != 'parent']
            if nn:
                sc, nm = max(nn)
                pick[tr['config']['kind']] = {'track': t, 'name': nm, 'score': sc, 'zip': str(HERE / 'runs' / tr['run'] / 'checkpoints' / f'{nm}.zip'),
                                              'k_post': float(tr['config'].get('k_post', 0.15)), 'parent_score': b['parent_score']}
        st = pick.get('stop', {'zip': d['spec']['base_stop'], 'k_post': d['spec']['from']['stop']['k_post'], 'name': 'start'})
        tu = pick.get('turn', {'zip': d['spec']['base_turn'], 'name': 'start'})
        C['V67.3'] = {'walker': W, 'stop': st['zip'], 'turn': tu['zip'], 'k_post': st.get('k_post', 0.15),
                      'label': f"V67.3 stop {st.get('name')} + V67.3 turn {tu.get('name')}", 'src': {'stop': st, 'turn': tu}}
    return C


def main():
    a = sys.argv[1:]
    n = [int(x) for x in (a[a.index('--n') + 1] if '--n' in a else '10,3,3,6').split(',')]
    surf = {'rug': n[0], 'parquet': n[1], 'fric8': n[2]}
    C = configs()
    T = []
    for nm, c in C.items():
        for i, test in enumerate(TESTS):
            for t in EV.tasks(nm, test, c['walker'], c['stop'], c['turn'], SEED + 10000 * i, surf, surfaces=tuple(surf), k_post=c['k_post']):
                t['trace'] = t['surface'] == 'rug' and (t['seed'] - SEED - 10000 * i) < 4 and test in ('FULL', 'SL', 'SR')
                T.append(t)
        for i, test in enumerate(('SL', 'SR', 'FULL')):
            T += EV.tasks(nm + '|slow', test, c['walker'], c['stop'], c['turn'], SEED + 500000 + 10000 * i, {'rug': n[3]}, surfaces=('rug',), k_post=c['k_post'],
                          dead_ms=[60.0, 90.0])
    t0 = time.time()
    R = EV.pool(T, workers=10)
    print(f'{len(R)} sequences in {(time.time() - t0) / 60:.1f} min, errors {sum("error" in r for r in R)}', flush=True)
    S = EV.summarize(R)
    out = {'configs': C, 'summary': S, 'finished': time.strftime('%Y-%m-%d %H:%M:%S'), 'seed': SEED, 'n': surf, 'n_slow': n[3]}
    (RES / 'final_v67.json').write_text(json.dumps(out, indent=1, default=float))
    with open(RES / 'final_v67_rows.jsonl', 'w') as fh:
        for r in R:
            fh.write(json.dumps({k: v for k, v in r.items() if k != 'trace'}, default=float) + '\n')
    plots(R, C)
    report(out)


def plots(R, C):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as ex:                                               # noqa: BLE001
        print('plots skipped', ex)
        return
    (HERE / 'plots').mkdir(exist_ok=True)
    col = {'walk': '#e8f0fb', 'restart': '#e8f0fb', 'brake': '#fdebd3', 'stand': '#e3f4e1', 'turn_init': '#f8dede', 'turn': '#f3e8fb',
           'turn_brake': '#fdebd3', 'turn_stand': '#e3f4e1'}
    for nm in C:
        X = [r for r in R if r['name'] == nm and r.get('trace')]
        picks = []
        ok = [r for r in X if r.get('completed')]
        bad = [r for r in X if not r.get('completed')]
        for lab, Y in (('success', ok), ('failure', bad)):
            Y = sorted(Y, key=lambda r: ({'FULL': 0, 'SL': 1, 'SR': 2}.get(r['test'], 3), r['seed']))
            if Y:
                picks.append((lab, Y[0]))
        for lab, r in picks:
            tr = r['trace']
            t = np.array(tr['t'])
            fig, ax = plt.subplots(5, 1, figsize=(11, 10), sharex=True)
            for a_, key, yl in ((ax[0], 'pitch', 'pitch (deg, robot-eq.)'), (ax[1], 'roll', 'roll (deg)'), (ax[2], 'v_fwd', 'forward speed (m/s, 0.5 s avg)'),
                                (ax[3], 'pitch_rate', 'pitch rate (deg/s)'), (ax[4], 'heading_deg', 'heading (deg)')):
                a_.plot(t, tr[key], lw=1.0, color='#1f3b73')
                a_.set_ylabel(yl, fontsize=8)
                a_.grid(alpha=0.3)
                ph = tr['phase']
                i0 = 0
                for i in range(1, len(ph) + 1):
                    if i == len(ph) or ph[i] != ph[i0]:
                        a_.axvspan(t[i0], t[min(i, len(t) - 1)], color=col.get(ph[i0], '#ffffff'), lw=0)
                        i0 = i
            for lo, hi, c_ in ((8, 12, '#2a6fdb'), (5, 7, '#2e8b57')):
                ax[0].axhline(lo, color=c_, lw=0.6, ls='--')
                ax[0].axhline(hi, color=c_, lw=0.6, ls='--')
            ax[-1].set_xlabel('time (s)')
            fig.suptitle(f"{C[nm]['label']} - {r['test']} {r['surface']} seed {r['seed']} - {lab}"
                         f"{'' if r.get('completed') else ' (' + str((r.get('first_fail') or {}).get('why')) + ')'}\n"
                         'background: blue walk, orange braking, green standing, red turn start (first 3 s), violet turning', fontsize=9)
            fig.tight_layout()
            fig.savefig(HERE / 'plots' / f"{nm.replace('.', '_')}_{lab}.png", dpi=110)
            plt.close(fig)


def f2(v, d=2):
    return '-' if v is None else f'{float(v):.{d}f}'


def report(out):
    S, C = out['summary'], out['configs']
    names = list(C)
    L = ['# V67 transitions: stop, stand, turn start, combined (12-13, simulation only)', '',
         f"Written for: the BlueBot team before the next rug session. Generated {out['finished']}. Nothing was sent to the Pi. Shared held-out seeds "
         f"{out['seed']}+ (rug {out['n']['rug']}, parquet {out['n']['parquet']}, friction 8 {out['n']['fric8']} per test; slow-servo robustness rug x "
         f"{out['n_slow']}). 1.839 kg, measured Pi bus timing, Pi tilt rule, V60.2 walking everywhere, 30 s LATE_SLOW4 turn.", '',
         '## Configurations', ''] + [f"- **{nm}**: {c['label']} (stop hold authority k_post {c['k_post']:g})" for nm, c in C.items()] + ['']
    L += ['## Pitch scale', '', 'Robot-equivalent pitch = simulated torso pitch + 3.2 (IMU offset) + 2.24 (walking calibration) + a phase-dependent '
          'correction fitted to the two physical L1490 attempts: 0 while walking; +3.1 deg reached 1.5 s after a stop request (the robot stood '
          '3.1 deg more forward than the simulator); +3.1 rising to +4.7 in the first second of a turn (larger physical lunge), back to 0 by 6 s. '
          'Two attempts only: refit from the next logs.', '']
    hdr = '| | ' + ' | '.join(names) + ' |'
    sep = '|---|' + '---|' * len(names)
    g = lambda nm, te: S.get(nm, {}).get(te) or {}  # noqa: E731
    L += ['## 1-3. Completion and falls (all surfaces; rug in brackets)', '', hdr, sep]
    for te, lab in (('FULL', 'full sequence (walk, stop, L, R, walk, stop)'), ('SL', 'stop -> Turn_Left'), ('SR', 'stop -> Turn_Right'),
                    ('SW', 'stop -> stand -> walk -> stop'), ('SS', 'stop -> stand')):
        L.append(f'| {lab} | ' + ' | '.join(f"{f2(g(nm, te).get('completed'))} ({f2((g(nm, te).get('by_surface') or {}).get('rug'))})" for nm in names) + ' |')
    L.append('| forward falls (mean over tests) | ' + ' | '.join(f2(np.mean([g(nm, te).get('fall_fwd', 0) for te in TESTS])) for nm in names) + ' |')
    L.append('| backward falls (mean over tests) | ' + ' | '.join(f2(np.mean([g(nm, te).get('fall_back', 0) for te in TESTS])) for nm in names) + ' |')
    L += ['', '## 4-5. Pitch per phase: mean [min, max], share inside the target band (all tests pooled)', '', hdr, sep]
    for ph, band in (('walk', '8-12'), ('brake', 'toward 6'), ('stand', '5-7'), ('turn_init', '6-8'), ('turn', '8-12'), ('turn_stand', '5-7'), ('restart', '-')):
        cells = []
        for nm in names:
            Y = [g(nm, te).get('phase', {}).get(ph) for te in TESTS]
            Y = [y for y in Y if y]
            if not Y:
                cells.append('-')
                continue
            ib = [y['in_band'] for y in Y if y.get('in_band') is not None]
            cells.append(f"{np.mean([y['mean'] for y in Y]):.1f} [{min(y['min'] for y in Y):.1f}, {max(y['max'] for y in Y):.1f}]" +
                         (f", {100 * np.mean(ib):.0f} % in band" if ib else ''))
        L.append(f'| {ph} ({band}) | ' + ' | '.join(cells) + ' |')
    L += ['', '## 6. Pitch excursion after each command (mean rise above the pitch at the command; p95 of the maximum in brackets)', '', hdr, sep]
    for cmd, lab in (('S', 'Stop_and_Stand'), ('L', 'Turn_Left'), ('R', 'Turn_Right'), ('W', 'Walk_Forward')):
        cells = []
        for nm in names:
            E = [g(nm, te).get('events', {}).get(cmd) for te in TESTS]
            E = [e for e in E if e]
            if not E:
                cells.append('-')
                continue
            cells.append(f"1 s +{np.mean([e['exc_1s'] for e in E]):.1f} ({np.mean([e['max_1s_p95'] for e in E]):.1f}), 3 s +{np.mean([e['exc_3s'] for e in E]):.1f} "
                         f"({np.mean([e['max_3s_p95'] for e in E]):.1f}); at command {np.mean([e['p0'] for e in E]):.1f}")
        L.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 7-11. Standing, stopping, feet, speed, heading', '', hdr, sep]
    row = lambda lab, fn: L.append(f'| {lab} | ' + ' | '.join(fn(nm) for nm in names) + ' |')  # noqa: E731
    row('standing pitch mean / rate rms (deg/s)', lambda nm: f"{f2(np.mean([g(nm, te)['phase']['stand']['mean'] for te in TESTS if 'stand' in g(nm, te).get('phase', {})] or [np.nan]), 1)} / "
                                                        f"{f2(np.mean([g(nm, te)['phase']['stand']['rate_rms'] for te in TESTS if 'stand' in g(nm, te).get('phase', {})] or [np.nan]), 1)}")
    row('stopping distance m / settling s', lambda nm: f"{f2(np.mean([g(nm, te)['stop']['travel_m'] for te in TESTS if (g(nm, te).get('stop') or {}).get('travel_m') is not None] or [np.nan]), 3)} / "
                                                  f"{f2(np.mean([g(nm, te)['stop']['settle_s'] for te in TESTS if (g(nm, te).get('stop') or {}).get('settle_s') is not None] or [np.nan]), 2)}")
    row('sole apex L / R mm, drag share, slip mm/s', lambda nm: f"{f2(g(nm, 'FULL').get('feet', {}).get('apex_mm', [None, None])[0], 1)} / {f2(g(nm, 'FULL').get('feet', {}).get('apex_mm', [None, None])[1], 1)}, "
                                                           f"{f2(g(nm, 'FULL').get('feet', {}).get('drag_share'), 3)}, {f2(g(nm, 'FULL').get('feet', {}).get('slip_mmps'), 1)}")
    row('walking speed m/s (SW / FULL)', lambda nm: f"{f2(g(nm, 'SW').get('speed_mps'), 3)} / {f2(g(nm, 'FULL').get('speed_mps'), 3)}")
    for sg in ('L', 'R'):
        row(f'Turn_{"Left" if sg == "L" else "Right"}: heading ok / |final err| / overshoot deg',
            lambda nm, sg=sg: f"{f2(g(nm, 'S' + sg).get('turn_' + sg, {}).get('heading_ok'))} / {f2(g(nm, 'S' + sg).get('turn_' + sg, {}).get('final_err_abs'), 1)} / "
                              f"{f2(g(nm, 'S' + sg).get('turn_' + sg, {}).get('overshoot'), 1)}")
    row('left - right completion (asymmetry)', lambda nm: f2((g(nm, 'SL').get('completed') or 0) - (g(nm, 'SR').get('completed') or 0)))
    L += ['', '## 12. Slow servos (dead time 60-90 ms, ~95-125 ms command to motion; rug)', '', hdr, sep]
    for te in ('SL', 'SR', 'FULL'):
        L.append(f'| {te} completed | ' + ' | '.join(f2((S.get(nm + '|slow', {}).get(te) or {}).get('completed')) for nm in names) + ' |')
    L += ['', '## 13. Against the parents', '']
    o = lambda te: (g('original', te).get('completed') or 0)  # noqa: E731
    for nm in names[1:]:
        L.append(f"- {nm}: " + ', '.join(f"{te} {(g(nm, te).get('completed') or 0) - o(te):+.2f}" for te in TESTS) + ' (completion vs original, same seeds)')
    L += ['', 'Plots (plots/): ' + ', '.join(sorted(p.name for p in (HERE / 'plots').glob('*.png'))), '',
          'Selection details per experiment: V67_1.md, V67_2.md, V67_3.md. Commands: COMMANDS_V67.md.']
    (HERE / 'REPORT_V67.md').write_text('\n'.join(L) + '\n')
    print('REPORT_V67.md written')


if __name__ == '__main__':
    main()
