"""V22 report: REPORT_V22.md (comparison table, frozen retiming, training, selection, clips) from results/ and the run's status.json."""
import json
from pathlib import Path

import common22 as C


def f(x, n=1):
    return '-' if x is None else f'{x:.{n}f}'


def table(S, keys):
    L = ['| condition | cmd | completed (worse surface) | stops: launch / later | main stop reasons | speed after ramp (m/s) | lateral drift cm/m (median) '
         '| abs heading err at end (deg) | failed runs: dist / abs drift | toe apex L / R (mm) | ankle swing lift (mm) | step L / R (mm) | retains V21 step | '
         'joint step > 0.12 rad | impacts > 3 BW | ankle commanded / achieved (deg) |', '|' + '---|' * 15]
    for k in keys:
        if k not in S:
            continue
        d = S[k]
        g, cr, fr = d['gait'], d['completed_runs'], d['failed_runs']
        ws = d['by_surface'][d['worse_surface']]
        stops = ', '.join(f'{a} {b}' for a, b in sorted(d['stops'].items(), key=lambda x: -x[1])[:3]) or '-'
        ak = d.get('ankle', {})
        am = '; '.join(f"{s[5:]} {f(v['commanded_min_max_deg'][0])}..{f(v['commanded_min_max_deg'][1])} / {f(v['achieved_min_max_deg'][0])}..{f(v['achieved_min_max_deg'][1])}"
                       for s, v in ak.items()) or '-'
        L.append(f"| {d['label']} | {d['cmd_mps']} | {d['completed']}/{d['n']} ({ws['completed']}/{ws['n']} {d['worse_surface']}) | "
                 f"{d['launch_0_3s']['stops']} / {d['sustained']['stops']} | {stops} | {f(cr['speed_after_ramp_mps_med'], 3)} | {f(cr['lat_cm_per_m_med'])} | "
                 f"{f(cr['head_end_abs_deg_med'])} | {f(fr['dist_m_med'], 2)} m / {f(fr['lat_abs_cm_med'])} cm | {f(g['toe_apex_mm']['phys_left'], 0)} / {f(g['toe_apex_mm']['phys_right'], 0)} | "
                 f"{f(d['gait_ankle_lift_mean_mm'])} | {f(g['step_mm']['phys_left'], 0)} / {f(g['step_mm']['phys_right'], 0)} | {'yes' if d['retains_gait'] else 'no'} | "
                 f"{d['joint_step']['attempts_with_step_over_0p12']} (max {f(d['joint_step']['max_step_deg_max'])} deg) | {d['impacts']['attempts_over_3bw']} | {am} |")
    return L


def build(run):
    run = Path(run)
    st = json.loads((run / 'status.json').read_text())
    P = st['phases']
    L = ['# BlueBot Walk V22 - straighter, balanced, Pi-feasible (SIMULATION ONLY)', '']
    pre = json.loads((C.RESULTS / 'preregistration.json').read_text())
    L += [f"Parent: `{pre['parent']}` sha256 `{pre['parent_sha256']}`. Physical baseline unchanged: `v19_sess_t17p50`.", '',
          '## Pre-registered retention thresholds (written before any V22 checkpoint was evaluated)', '',
          f"At least {int(100 * C.RETAIN_FRAC)} % of V21's gain over V13 on the same metrics (0.025 m/s, all attempts with >= 4 scheduled steps): "
          f"toe apex physical-left >= {C.MIN_RETAINED['toe_apex_mm']['phys_left']:.1f} mm, physical-right >= {C.MIN_RETAINED['toe_apex_mm']['phys_right']:.1f} mm, "
          f"mean step length >= {C.MIN_RETAINED['step_mm']:.1f} mm, mean ankle swing lift >= {C.MIN_RETAINED['ankle_lift_mm']:.1f} mm.", '']
    sw = json.loads((C.RESULTS / 'retime_reference_sweep.json').read_text())
    L += ['## 1. Feasible stepping pattern', '', 'Reference alone (V21 level-0.95 geometry, stride geometry held equal), 6 s from launch incl. the 1 s ramp, all 8 joints:', '',
          '| pattern | period (s) | swing fraction | cadence (steps/s) | max reference step 0.025 / 0.05 (deg / tick) |', '|---|---|---|---|---|']
    for n, p in C.PATTERNS.items():
        if n == 'V13':
            continue
        row = next((r for r in sw['rows'] if abs(r['period_s'] - round(p['period'], 4)) < 1e-3 and abs(r['swing_frac'] - round(p['swing_frac'], 4)) < 1e-3), None)
        L.append(f"| {n} | {p['period']:.3f} | {p['swing_frac']:.3f} | {p['cadence_steps_per_s']:.2f} | {f(row and row['max_ref_step_deg_0025'], 2)} / {f(row and row['max_ref_step_deg_005'], 2)} |")
    s1 = C.RESULTS / 'p1_frozen_retime_dev_summary.json'
    if s1.exists():
        S = json.loads(s1.read_text())['summary']
        L += ['', 'Frozen V21 best on each pattern (DEV seeds, 40 starts per row, every Pi protection):', ''] + table(S, sorted(S, key=lambda k: (float(k.split('|')[1]), k)))
        L += ['', f"Training pattern: **{P['P1_frozen_retime']['out']['training_pattern']}** ({P['P1_frozen_retime']['out']['rule']})."]
    ts = run / 'train' / 'train_state.json'
    if ts.exists():
        t = json.loads(ts.read_text())
        h = t['history'][-1] if t['history'] else {}
        L += ['', '## 2. Training', '', f"{t.get('final', {}).get('steps', 0):,} steps on {t['pattern_name']}; last window: {json.dumps(h)[:600]}"]
    if 'P3_select' in P and P['P3_select'].get('done'):
        o = P['P3_select']['out']
        L += ['', f"DEV checkpoint selection: best `{o['best']}` -> `{o['best_zip']}` (sha256 `{o['best_sha256']}`); final `{o['final_zip']}`. {o.get('note') or ''}"]
    s4 = C.RESULTS / 'p4_final_summary.json'
    if s4.exists():
        S = json.loads(s4.read_text())['summary']
        keys = sorted(S, key=lambda k: (float(k.split('|')[1]), ['V13_own', 'V21_R0'].index(k.split('|')[0]) if k.split('|')[0] in ('V13_own', 'V21_R0') else 5, k))
        L += ['', '## 3. FINAL comparison (fresh held-out seeds, 160 starts per row: 40 seeds x parquet-like / mat-like x 2 cover placements; every attempt counted)', '']
        L += table(S, keys)
        o4 = P.get('P4_final', {}).get('out', {})
        L += ['', f"Recommendation by the fixed rule: **{o4.get('recommended') or 'none - keep v19_sess_t17p50 as the physical baseline'}**."]
    o5 = P.get('P5_clips', {}).get('out')
    if o5:
        L += ['', '## Clips', ''] + [f"- `{c['clip']}` ({c['kind']}, seed {c['seed']}): {json.dumps(c['outcomes'])}" for c in o5]
    (C.RESULTS / 'REPORT_V22.md').write_text('\n'.join(L) + '\n')
    return {'report': str(C.RESULTS / 'REPORT_V22.md')}
