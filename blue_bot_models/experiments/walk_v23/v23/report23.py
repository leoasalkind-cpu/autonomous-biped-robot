"""V23 report: results/REPORT_V23.md (pre-registered acceptance, per-arm training, DEV selection, FINAL comparison table, recommendation, clips)."""
import json
from pathlib import Path

import common23 as C3
from report22 import table, f


def build(run):
    run = Path(run)
    st = json.loads((run / 'status.json').read_text())
    P = st['phases']
    pre = json.loads((C3.RESULTS / 'preregistration.json').read_text())
    A = C3.ACCEPT
    L = ['# BlueBot Walk V23 - high step, more reliable / stable / straight (SIMULATION ONLY)', '',
         f"Plan: `experiments/walk_v23/PLAN_V23.md`. Physical baseline unchanged unless recommended below: `v19_sess_t17p50`.", '',
         '## Pre-registered acceptance (written before training)', '',
         f"Under every Pi protection on FINAL seeds at the arm's primary command: toe apex (worse foot) >= {A['toe_apex_worse_foot_mm']:.0f} mm, "
         f"mean ankle swing lift >= {A['ankle_lift_mean_mm']:.0f} mm, mean step length >= {A['step_mean_mm']:.0f} mm "
         '(V13: toe 24-25 mm, ankle 13.4 mm; V21: toe 33-36 mm, ankle 17.6 mm, step 31 mm).', '',
         '## Arms', '', '| arm | idea | target pattern | command | parent | start level |', '|---|---|---|---|---|---|']
    for a, d in C3.ARMS.items():
        t = d['target']
        par = pre['parents'][a]
        L.append(f"| {a} | {d['desc']} | lift {1000 * t['lift_m']:.0f} mm, period {t['period']:.2f} s, swing {t['swing_frac']:.2f}, stride x{t.get('stride_scale', 1.0)} "
                 f"({2 / t['period']:.2f} steps/s) | {', '.join(f'{v} ({p:.0%})' for v, p in d['train_cmds'])} | `{Path(par['parent']).name}` | {par['cur0']:.2f} |")
    L += ['', '## Training (curriculum level c: 0 = V21 timing and relaxed stops, 1 = target pattern under every Pi protection)', '']
    for a in C3.ARMS:
        ts = run / f'train_{a}' / 'train_state.json'
        if not ts.exists():
            continue
        t = json.loads(ts.read_text())
        H = t['history']
        lv, prev = [], None
        for h in H:
            if h.get('cur') != prev:
                lv.append(f"{h.get('cur')} @ {h['steps'] / 1e6:.1f}M")
                prev = h.get('cur')
        last = H[-1] if H else {}
        L.append(f"- **{a}**: {t.get('final', {}).get('steps', 0):,} steps; final level {t.get('cur')}; levels: {', '.join(lv)}; last window: completion "
                 f"{f(last.get('completed'), 2)}, at-level completion {f(last.get('at_level_completed'), 2)}, worse-foot toe apex {f(last.get('at_level_apex_worse_foot_mm'))} mm, "
                 f"stops {last.get('stops')}")
    o3 = (P.get('P3_select') or {}).get('out')
    if o3:
        L += ['', '## DEV selection', ''] + [f"- {a}: `{o['best']}` (top level {o['top_level_reached']}) sha256 `{o['best_sha256'][:16]}`; accepted on DEV: "
                                               f"{o['accepted_on_dev'] or 'none'}. {o.get('note') or ''}" for a, o in o3.items()]
    s4 = C3.RESULTS / 'p4_final_summary.json'
    if s4.exists():
        S = json.loads(s4.read_text())['summary']
        order = ['V13_own', 'V21_R0', 'V22_rerun', 'V23A', 'V23B', 'V23C']
        keys = sorted(S, key=lambda k: (-float(k.split('|')[1]), order.index(k.split('|')[0]) if k.split('|')[0] in order else 9))
        L += ['', '## FINAL comparison (fresh held-out seeds, 160 starts per row: 40 seeds x parquet-like / mat-like x 2 cover placements; every Pi '
              'protection; every attempt counted; "retains" = the V23 acceptance)', ''] + table(S, keys)
        o4 = P.get('P4_final', {}).get('out', {})
        L += ['', f"Recommendation by the fixed rule: **{o4.get('recommended') or 'none - keep v19_sess_t17p50 as the physical baseline'}** "
              f"(eligible: {o4.get('eligible')})."]
    o5 = (P.get('P5_clips') or {}).get('out')
    if o5:
        L += ['', '## Clips', ''] + [f"- `{c['clip']}` ({c['kind']}, seed {c['seed']}): " +
                                     ', '.join(f"{k}: {'completed' if v['completed'] else 'STOP ' + str(v['stop'])}" for k, v in c['outcomes'].items()) for c in o5]
    (C3.RESULTS / 'REPORT_V23.md').write_text('\n'.join(L) + '\n')
    return {'report': str(C3.RESULTS / 'REPORT_V23.md')}
