#!/usr/bin/env python3
"""V11 held-out comparison + matched videos (Mac, simulation only). Rules frozen in config11 (compare / select) and results/rules_frozen.json.

    .venv/bin/python experiments/walk_v11/v11/v11_final.py --run <tag>            # every finished branch; runs/<tag>/final/
    .venv/bin/python experiments/walk_v11/v11/v11_final.py --run <tag> --no-video

Policies: the frozen V11 parent, A25*, A50* (each branch's selected checkpoint), the shared A, B1*, B2*, C1*, C2* (those that exist), plus
frozen V9-B 6500k as the physical reference when the parent is not V9-B. FINAL seeds (disjoint from DEV / SELECT) x both mass placements x
low / normal grips x the 10 s AND 20 s Pi profiles; every policy on identical episodes; score11 at the shared A's clearance target.
Reported: per policy (startup / established / finishing separated); every stage vs its immediate parent AND vs the frozen V11 parent
(paired 95 % intervals); B1 / B2 vs the shared A (what each objective changes alone); C1 vs C2 head to head (TIE if the paired score11
interval contains 0 or |mean| < compare.tie); LOST: C1 vs B1, C2 vs B2, B vs A (clearance / straightness / width / balance regressions).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402
import v11_eval as VE  # noqa: E402

PAIR_KEYS = ('score11', 'travel_m', 'weak_hit25', 'weak_hit50', 'weak_toe_share', 'clear_q', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'straight_q',
             'width_q', 'bilateral', 'slip_rate', 'stopped', 'pitch_fwd_max', 'pitch_back_max', 'ret_success')
IMMEDIATE = {'A25': 'parent', 'A50': 'parent', 'B1': 'A', 'B2': 'A', 'C1': 'B1', 'C2': 'B2'}


def policies(root):
    par = C11.load_parent(root)
    P = {'parent': C11.PKG / par['stem']}
    for br in C11.BRANCHES:
        d = root / br
        if (d / 'DONE.json').exists():
            b = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
            lin = json.loads((d / 'lineage.json').read_text())
            P[br] = (d / 'checkpoints' / b['checkpoint']) if b and b['checkpoint'] != 'checkpoint_0k' else C11.PKG / lin['init'][:-4]
    sa = root / 'select_A.json'
    if sa.exists():
        P['A'] = C11.PKG / json.loads(sa.read_text())['stem']
    if par['zip_sha256'] != C11.sha(str(C11.V9B) + '.zip'):
        P['V9B_ref'] = C11.V9B
    return P


def lost(rows, new, old, cfg):
    C = cfg['compare']
    out = {}
    for k, sign, lab in (('weak_hit25', 1, 'clearance'), ('straight_q', 1, 'straightness'), ('width_q', 1, 'stance width'), ('stopped', -1, 'balance (stops)'),
                         ('pitch_fwd_max', -1, 'balance (forward pitch)')):
        p = VE.paired(rows, new, old, k)
        thr = C['lost_stops'] if k == 'stopped' else (1.0 if k == 'pitch_fwd_max' else C['lost_rate'])
        worse = (sign * p['mean'] < 0 and (p['ci'][1] < 0 if sign > 0 else p['ci'][0] > 0) and abs(p['mean']) >= thr)
        out[lab] = {'paired': p, 'lost': bool(worse)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--seeds', type=int, default=None)
    ap.add_argument('--workers', type=int, default=9)
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    cfg = C11.load_config(root / 'config_used.json')
    out = root / 'final'
    out.mkdir(exist_ok=True)
    P = policies(root)
    sa = root / 'select_A.json'
    H = json.loads(sa.read_text())['clear_target_m'] if sa.exists() else cfg['eval']['common_clear_m']
    par = C11.load_parent(root)
    pstem = C11.PKG / par['stem']
    n = a.seeds or cfg['eval']['final_seeds']
    sd = VE.seeds(cfg, 'FINAL', n)
    t0 = time.time()
    pool = VE.pool(a.workers)
    rows = []
    for sec in cfg['eval']['final_seconds']:
        for g in cfg['eval']['rank_grips']:
            rows += VE.evaluate({k: str(v) + '.zip' for k, v in P.items()}, g, sd, pool, pstem, H, float(sec), cfg, cfg_path=str(root / 'config_used.json'))
    pool.close()
    S = {k: {f'{sec}s': {g: VE.summarize([r for r in rows if r['grip'] == g and r['seconds'] == sec], k) for g in cfg['eval']['rank_grips']}
             | {'both': VE.summarize([r for r in rows if r['seconds'] == sec], k)} for sec in cfg['eval']['final_seconds']} for k in P}
    comp = {}
    for k in P:
        if k in ('parent', 'V9B_ref'):
            continue
        imm = IMMEDIATE.get(k, 'parent') if k != 'A' else 'parent'
        imm = imm if imm in P else 'parent'
        comp[k] = {'vs_immediate': imm, 'immediate': {m: VE.paired(rows, k, imm, m) for m in PAIR_KEYS},
                   'vs_parent': {m: VE.paired(rows, k, 'parent', m) for m in PAIR_KEYS}}
    head = None
    if 'C1' in P and 'C2' in P:
        d = VE.paired(rows, 'C1', 'C2', 'score11')
        tie = d['ci'][0] <= 0 <= d['ci'][1] or abs(d['mean']) < cfg['compare']['tie']
        head = {'paired_score11_C1_minus_C2': d, 'verdict': 'TIE' if tie else ('C1 (clearance -> straight -> width) better' if d['mean'] > 0 else 'C2 (clearance -> width -> straight) better'),
                'components': {m: VE.paired(rows, 'C1', 'C2', m) for m in PAIR_KEYS}}
    reg = {}
    for new, old in (('C1', 'B1'), ('C2', 'B2'), ('B1', 'A'), ('B2', 'A')):
        if new in P and old in P:
            reg[f'{new} vs {old}'] = lost(rows, new, old, cfg)
    res = {'run': a.run, 'parent': par['label'], 'parent_stem': par['stem'], 'policies': {k: str(Path(str(v) + '.zip').relative_to(C11.PKG)) if C11.PKG in Path(v).parents else str(v) for k, v in P.items()},
           'clear_target_m_for_score11': H, 'episodes': len(rows), 'seeds': n, 'summary': S, 'compare': comp, 'C1_vs_C2': head, 'regressions': reg,
           'minutes': round((time.time() - t0) / 60, 1), 'rules': {'compare': cfg['compare'], 'select': cfg['select']['_doc']}}
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    keys = [k for k in rows[0] if not isinstance(rows[0][k], (list, dict))]
    with open(out / 'episodes.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, '') for k in keys])
    (out / 'final.md').write_text(report_md(res, cfg))
    print((out / 'final.md').read_text())
    if not a.no_video:
        import v11_video as VV
        top = 'C1' if 'C1' in P else 'B1' if 'B1' in P else 'A' if 'A' in P else 'parent'
        R = [r for r in rows if r['name'] == top and r['grip'] == 'normal' and r['seconds'] == max(cfg['eval']['final_seconds'])]
        med = float(np.median([r['score11'] for r in R]))
        rep = min(R, key=lambda r: (abs(r['score11'] - med), r['seed']))
        Rf = [r for r in rows if r['name'] == top and r['seconds'] == max(cfg['eval']['final_seconds'])]
        fail = max(Rf, key=lambda r: (r['stopped'], 1 - r['weak_hit25'] + r['xt_final_abs_m'] / 0.1, -r['seed']))
        W = {k: v for k, v in P.items()}
        for tag, r in (('representative', rep), ('failure', fail)):
            VV.make(root, W, r['grip'], r['seed'], r['placement'], float(r['seconds']), out / f'video_{tag}', tag, H)
        (out / 'video_rule.json').write_text(json.dumps({'policy_ranked': top, 'representative': 'normal-grip 20 s episode of that policy with score11 closest to its median',
                                                         'failure': 'its 20 s episode with a stop, else the largest (1 - weaker-foot 25 mm hit rate + |final cross-track| / 100 mm)',
                                                         'chosen': {'representative': {k: rep[k] for k in ('seed', 'grip', 'placement')}, 'failure': {k: fail[k] for k in ('seed', 'grip', 'placement')}}}, indent=1) + '\n')


def _ci(p, mm=False, k=3):
    f = 1000 if mm else 1
    return f"{f * p['mean']:+.{k}f} [{f * p['ci'][0]:+.{k}f}, {f * p['ci'][1]:+.{k}f}]"


def report_md(res, cfg):
    sec = f"{max(cfg['eval']['final_seconds'])}s"
    L = [f"# V11 held-out comparison: run `{res['run']}` (parent {res['parent']})", '',
         f"FINAL seeds {res['seeds']} x 2 mass placements x low / normal grips x 10 s and 20 s; {res['episodes']} episodes; score11 clearance target {1000 * res['clear_target_m_for_score11']:.0f} mm. "
         'Simulation grips only.', '', f'## Summary (20 s profile, low + normal)', '',
         '| policy | score11 | travel mm | stops | stop triggers | weak hit 25 / 50 | clear L / R mm | toe share | xt peak / final mm | head max ° | width L / R mm (ratio) | step-through | slip mm/s | pitch fwd / back ° | return |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for k, s in res['summary'].items():
        b = s[sec]['both']
        L.append(f"| {k} | {b['score11']:.3f} | {1000 * b['travel_m']:.0f} | {b['stopped']:.2f} | {', '.join(f'{a}: {c}' for a, c in b['stops'].items()) or '-'} | "
                 f"{b['weak_hit25']:.2f} / {b['weak_hit50']:.2f} | {b['clear_med_mm_L']:.0f} / {b['clear_med_mm_R']:.0f} | {b['weak_toe_share']:.3f} | "
                 f"{1000 * b['xt_peak_m']:.0f} / {1000 * b['xt_final_abs_m']:.0f} | {b['head_max_deg']:.1f} | {b['width_med_mm_L']:.0f} / {b['width_med_mm_R']:.0f} "
                 f"({b['width_ratio_L']:.2f} / {b['width_ratio_R']:.2f}) | {b['bilateral']:.2f} | {b['slip_rate']:.1f} | {b['pitch_fwd_max']:.1f} / {b['pitch_back_max']:.1f} | {b['ret_success']:.2f} |")
    L += ['', '## Phases (20 s)', '', '| policy | startup travel mm (2.5 s) | startup cross-track mm | startup stops | startup hit25 L / R | established travel mm | established hit25 L / R | pitch rate before → after touchdown °/s | arrest share |', '|---|---|---|---|---|---|---|---|---|']
    for k, s in res['summary'].items():
        b = s[sec]['both']
        L.append(f"| {k} | {1000 * b['travel_2p5']:.0f} | {1000 * b['xt_2p5']:.0f} | {b['stop_startup']:.2f} | {b['hit25_startup_L']:.2f} / {b['hit25_startup_R']:.2f} | "
                 f"{1000 * b['travel_est']:.0f} | {b['hit25_est_L']:.2f} / {b['hit25_est_R']:.2f} | {b['pr_before']:.1f} → {b['pr_after']:.1f} | {b['arrest']:.2f} |")
    L += ['', '## Each stage vs its immediate parent and vs the frozen V11 parent (paired mean [95 %])', '',
          '| policy | vs | score11 | travel mm | weak hit25 | toe share | xt peak mm | width_q | stops |', '|---|---|---|---|---|---|---|---|---|']
    for k, c in res['compare'].items():
        for lab, d in ((c['vs_immediate'], c['immediate']), ('parent', c['vs_parent'])):
            L.append(f"| {k} | {lab} | {_ci(d['score11'])} | {_ci(d['travel_m'], True, 0)} | {_ci(d['weak_hit25'], k=2)} | {_ci(d['weak_toe_share'])} | {_ci(d['xt_peak_m'], True, 0)} | "
                     f"{_ci(d['width_q'], k=2)} | {_ci(d['stopped'], k=2)} |")
    if res['C1_vs_C2']:
        h = res['C1_vs_C2']
        L += ['', f"## C1 vs C2 (learning order): **{h['verdict']}**", '', f"paired score11 C1 − C2 {_ci(h['paired_score11_C1_minus_C2'])}", '']
        L += [f"- {m}: {_ci(p, m.endswith('_m'), 3)}" for m, p in h['components'].items()]
    if res['regressions']:
        L += ['', '## Lost what the predecessor had learned?', '']
        for k, d in res['regressions'].items():
            L.append(f"- **{k}**: " + '; '.join(f"{lab} {'LOST' if v['lost'] else 'kept'} ({_ci(v['paired'], k=3)})" for lab, v in d.items()))
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
