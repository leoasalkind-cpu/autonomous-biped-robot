#!/usr/bin/env python3
"""V126 wrap-up tables (MAC ONLY, read-only over results/eval; 12-18 17:30) -> results/tables_v126.md + .json.
All evaluations at each checkpoint's TRAINED governor lead (eval_v125 --gov own), self pace, standing start, 12 s.
  A. V125 (random floor mu 0.5-1.2): stage-1 recheck s1g_healthy_n400 / s1g_weak_n200, finals s1g_finals_h96 / _w48
  B. V126 per arm at its own friction: stage2_selection.json (+ the parent at that mu: v126_finals_mu*, xmu_pkg_mu*_weak)
  C. healthy full runs by floor friction (n 96): v126_finals_mu* (4 finals + parent) + xmu_extra_mu* (bests, V125 finals, fric2p5 8000k)
  D. weak right hip (n 48) by floor friction: xmu_pkg_mu*_weak_n48 (the 10 packaged walkers)
  E. stop reasons by floor friction (healthy)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
E = HERE / 'results' / 'eval'
MUS = (1.0, 1.5, 2.0, 2.5)
PARENT = 'v125_stable_34000k'
PKG = ['v126_fric1p5_final_19285k', 'v126_fric1_final_19837k', 'v126_fric1_8000k', 'v126_fric2_8000k', 'v126_fric2_final_18945k',
       'v126_fric2p5_10000k', 'v126_fric2p5_final_18141k', PARENT, 'v125_stable_final_48752k', 'v125_run60_final_47723k']
EXTRA = ['v126_fric2p5_8000k']


def load(tag):
    d = json.loads((E / f'{tag}.json').read_text())
    return {s['stem']: s for s in d['summary']}, d


def stops(s):
    return ', '.join(f'{k} {v}' for k, v in sorted(s['stops'].items())) or '-'


def main():
    md, J = ['# V126 wrap-up tables (trained governor lead, self pace, standing start, 12 s)', ''], {}
    # A
    H, _ = load('s1g_healthy_n400')
    W, _ = load('s1g_weak_n200')
    FH, _ = load('s1g_finals_h96')
    FW, _ = load('s1g_finals_w48')
    md += ['## A. V125 (random floor mu 0.5-1.2)', '',
           '| Checkpoint | Lead | Healthy full | Weak hip full | End speed (median) | Distance | Drift | Falls < 2 s | Stops (healthy) |',
           '|---|---|---|---|---|---|---|---|---|']
    J['A'] = {}
    for src_h, src_w in ((H, W), (FH, FW)):
        for k, h in src_h.items():
            w = src_w[k]
            J['A'][k] = {'h': [h['full'], h['n']], 'w': [w['full'], w['n']], 'v_end_med': h['v_end_med'], 'lead': h['gov_lead']}
            md.append(f"| `{k}` | {h['gov_lead']} | {h['full']}/{h['n']} ({100 * h['full_share']:.0f} %) | {w['full']}/{w['n']} "
                      f"({100 * w['full_share']:.0f} %) | {h['v_end_med']:.3f} | {h['dist_full_m']:.2f} m | {h['drift_med_cm_per_m']:.1f} cm/m | "
                      f"{h['falls_first_2s']} | {stops(h)} |")
    md.append('')
    # C + D + E
    HM, WM, seeds = {}, {}, {}
    for mu in MUS:
        a, da = load(f'v126_finals_mu{mu}_n96')
        b, db = load(f'xmu_extra_mu{mu}_n96')
        seeds[mu] = (da['seeds'] == db['seeds'])
        for k, s in {**a, **b}.items():
            HM.setdefault(k, {})[mu] = s
        c, _ = load(f'xmu_pkg_mu{mu}_weak_n48')
        for k, s in c.items():
            WM.setdefault(k, {})[mu] = s
    order = [k for k in PKG + EXTRA if k in HM]
    md += ['## C. Healthy servos: full 12 s runs out of 96 by floor friction (median end speed, m/s sim)', '',
           f'Same 96 seeds in every column: {all(seeds.values())}.', '',
           '| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Sum (of 384) | Worst |', '|---|---|---|---|---|---|---|']
    J['C'] = {}
    for k in order:
        d = HM[k]
        tot = sum(d[mu]['full'] for mu in MUS)
        J['C'][k] = {str(mu): [d[mu]['full'], d[mu]['v_end_med']] for mu in MUS}
        md.append(f'| `{k}` | ' + ' | '.join(f"{d[mu]['full']}, {d[mu]['v_end_med']:.2f}" for mu in MUS)
                  + f' | {tot} | {min(d[mu]["full"] for mu in MUS)} |')
    md += ['', '## D. Weak right hip servo: full 12 s runs out of 48 by floor friction (median end speed)', '',
           '| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 | Sum (of 192) |', '|---|---|---|---|---|---|']
    J['D'] = {}
    for k in [k for k in PKG if k in WM]:
        d = WM[k]
        J['D'][k] = {str(mu): [d[mu]['full'], d[mu]['v_end_med']] for mu in MUS}
        md.append(f'| `{k}` | ' + ' | '.join(f"{d[mu]['full']}, {d[mu]['v_end_med']:.2f}" for mu in MUS) + f" | {sum(d[mu]['full'] for mu in MUS)} |")
    md += ['', '## E. Healthy: how the failures end, by floor friction (broke = body collapse or impact over 3 bw; pi_tilt = the Pi tilt rule; '
           'falls in the first 2 s)', '', '| Walker | mu 1.0 | mu 1.5 | mu 2.0 | mu 2.5 |', '|---|---|---|---|---|']
    for k in order:
        d = HM[k]
        md.append(f'| `{k}` | ' + ' | '.join(f"{stops(d[mu])}; <2 s {d[mu]['falls_first_2s']}" for mu in MUS) + ' |')
    md += ['', '## F. Distance, drift and body motion at the walker\'s own friction (healthy, n 96)', '',
           '| Walker | mu | Distance (full runs) | Drift | Pitch rms | Roll rms | Impact max (median) | Airborne share |', '|---|---|---|---|---|---|---|---|']
    own = {'fric1_': 1.0, 'fric1p5': 1.5, 'fric2_': 2.0, 'fric2p5': 2.5}
    for k in order:
        mu = next((m for t, m in own.items() if t in k), 1.0)
        s = HM[k][mu]
        md.append(f"| `{k}` | {mu} | {s['dist_full_m']:.2f} m | {s['drift_med_cm_per_m']:.1f} cm/m | {s['pitch_rms_deg']:.1f}° | {s['roll_rms_deg']:.1f}° | "
                  f"{s['imp_max_med_bw']:.2f} bw | {100 * s['both_off_share']:.1f} % |")
    md.append('')
    (HERE / 'results' / 'tables_v126.md').write_text('\n'.join(md))
    (HERE / 'results' / 'tables_v126.json').write_text(json.dumps(J, indent=1))
    print('\n'.join(md))


if __name__ == '__main__':
    main()
