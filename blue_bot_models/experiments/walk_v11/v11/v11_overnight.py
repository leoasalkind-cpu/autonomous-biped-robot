#!/usr/bin/env python3
"""V11 overnight final (Mac, simulation only): both frozen parents and all twelve candidates on IDENTICAL held-out episodes, then the
forward-pitch allowance study, matched videos and the report. Resumable (each part is cached in the output folder).

    .venv/bin/python experiments/walk_v11/v11/v11_overnight.py --runs <tag V9-B> <tag V10-B> [--labels V9B V10B] [--no-video]

Policies per parent tree (prefix = its label): parent (frozen control), A25, A50 (each arm's DEV-selected checkpoint), A (the shared A,
if it differs from those), B1, B2, C1, C2 (DEV-selected). Each policy runs in V11Env built from its own run's frozen config (identical
physics, mass 1.806 kg, servo model and Pi profile for both parents; verified by the preflight), FINAL seeds (disjoint from DEV, SELECT,
LEAN) x 2 mass placements x low / normal grips x the 10 s and 20 s profiles, scored on the common 25 mm basis.
Outputs (runs/overnight_<tagA>__<tagB>/): episodes.csv (every episode), summary.csv (policy x profile x grip), final.json, report.md,
lineage.json / lineage.md (every checkpoint with sha256, each fork's init and parity), reward_config.json, lean/ (allowance study),
videos/ (matched representative + one failure per finalist, side / front / top with the floor ruler, quarter-speed startup + touchdown).
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common11 as C11  # noqa: E402
import v11_eval as VE  # noqa: E402
import v11_final as VF  # noqa: E402

ORDER = ('parent', 'A25', 'A50', 'A', 'B1', 'B2', 'C1', 'C2')
IMM = {'A25': 'parent', 'A50': 'parent', 'A': 'parent', 'B1': 'A', 'B2': 'A', 'C1': 'B1', 'C2': 'B2'}
SUMMARY_KEYS = ['score11', 'stopped', 'travel_m', 'prog_q', 'xt_peak_m', 'xt_final_abs_m', 'head_max_deg', 'head_end_deg', 'clear_med_mm_L', 'clear_med_mm_R',
                'clear_q25_L', 'clear_q25_R', 'hit25_L', 'hit25_R', 'hit50_L', 'hit50_R', 'toe_share_L', 'toe_share_R', 'kick_drag_L', 'kick_drag_R',
                'gate_fwd_share_L', 'gate_fwd_share_R', 'gap_med_mm_L', 'gap_med_mm_R', 'hip_med_mm_L', 'hip_med_mm_R', 'through_rate_L', 'through_rate_R',
                'bilateral', 'clean_step_share', 'slip_rate', 'drag_share', 'stance_lift_L', 'stance_lift_R', 'width_med_mm_L', 'width_med_mm_R',
                'width_ratio_L', 'width_ratio_R', 'frontal_deg_L', 'frontal_deg_R', 'lean_dev_deg_L', 'lean_dev_deg_R', 'width_q', 'lean_q', 'align_q',
                'straight_q', 'grip_q', 'pitch_fwd_max', 'pitch_back_max', 'roll_max', 'pr_before', 'pr_after', 'travel_2p5', 'xt_2p5', 'stop_startup',
                'travel_est', 'ret_success', 'phase_startup_score', 'phase_steady_score', 'phase_finish_score']


def tree(root, label):
    """{name: (stem, how)} for one parent tree (DEV-selected checkpoint of every finished branch)."""
    par = C11.load_parent(root)
    P = {f'{label}:parent': (C11.PKG / par['stem'], 'frozen parent')}
    for br in C11.BRANCHES:
        d = root / br
        if not (d / 'DONE.json').exists():
            continue
        b = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
        lin = json.loads((d / 'lineage.json').read_text())
        if b and b['checkpoint'] != 'checkpoint_0k':
            P[f'{label}:{br}'] = (d / 'checkpoints' / b['checkpoint'], f"{br} {b['checkpoint']} (DEV-selected)")
        else:
            P[f'{label}:{br}'] = (C11.PKG / lin['init'][:-4], f'{br} checkpoint_0k = its init (no eligible improvement)')
    sa = root / 'select_A.json'
    if sa.exists():
        s = json.loads(sa.read_text())
        st = C11.PKG / s['stem']
        if all(Path(v[0]).resolve() != st.resolve() for v in P.values()):
            P[f'{label}:A'] = (st, f"shared A = {s['choice']} {s['checkpoint']}")
    return P


def lineage(roots, labels):
    out = {}
    for root, L in zip(roots, labels):
        par = C11.load_parent(root)
        t = {'run': root.name, 'parent': {k: par[k] for k in ('label', 'stem', 'zip_sha256', 'vecnormalize_sha256', 'config_sha256', 'parity', 'selected')},
             'stack_sha256_16': par.get('stack_sha256_16'), 'branches': {}}
        for f in ('select_A.json', 'select_B.json'):
            if (root / f).exists():
                t[f[:-5]] = json.loads((root / f).read_text())
        for br in C11.BRANCHES:
            d = root / br
            if not (d / 'lineage.json').exists():
                continue
            lin = json.loads((d / 'lineage.json').read_text())
            cks = sorted(d.glob('checkpoints/checkpoint_*k.zip'), key=lambda p: int(re.findall(r'(\d+)k', p.name)[-1]))
            st = json.loads((d / 'v11_state.json').read_text()) if (d / 'v11_state.json').exists() else {'checkpoints': []}
            ver = {c['checkpoint']: c['verdict'] for c in st['checkpoints']}
            t['branches'][br] = {'init': lin['init'], 'init_sha256': lin['init_sha256'], 'init_how': lin['init_how'], 'clear_target_m': lin['clear_target_m'],
                                 'terms': lin['terms'], 'budget_steps': lin['budget_steps'], 'fork_parity': lin.get('fork_parity'),
                                 'done': json.loads((d / 'DONE.json').read_text()) if (d / 'DONE.json').exists() else None,
                                 'best': json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None,
                                 'checkpoints': [{'checkpoint': z.stem, 'zip_sha256': C11.sha(z), 'verdict': ver.get(z.stem, 'not monitored')} for z in cks]}
        out[L] = t
    return out


def lineage_md(lin):
    L = ['# V11 overnight checkpoint lineage', '']
    for lab, t in lin.items():
        p = t['parent']
        L += [f"## {lab}: run `{t['run']}`", '', f"Parent: {p['label']} `{p['stem']}` zip sha256 `{p['zip_sha256']}`", '']
        if 'select_A' in t:
            L.append(f"Shared A: {t['select_A']['choice']} `{t['select_A']['stem']}` sha256 `{t['select_A']['sha256'][:16]}` ({t['select_A']['source']}), clearance target {1000 * t['select_A']['clear_target_m']:.0f} mm")
        if 'select_B' in t:
            L.append(f"C1 <- B1 `{t['select_B']['B1']['checkpoint']}` ({t['select_B']['B1']['sha256'][:16]}), C2 <- B2 `{t['select_B']['B2']['checkpoint']}` ({t['select_B']['B2']['sha256'][:16]})")
        L += ['', '| branch | init | init sha256 | fork parity (max action diff) | budget | selected | checkpoints kept |', '|---|---|---|---|---|---|---|']
        for br, b in t['branches'].items():
            fp = b['fork_parity'][-1] if b['fork_parity'] else None
            L.append(f"| {br} | `{b['init']}` | `{b['init_sha256'][:16]}` | {'OK ' + format(fp['max_action_diff'], '.0e') if fp and fp['ok'] else 'FAIL' if fp else '-'} | "
                     f"{b['budget_steps'] / 1e6:.2f}M | {b['best']['checkpoint'] if b['best'] else 'checkpoint_0k'} | {len(b['checkpoints'])} |")
        L.append('')
    return '\n'.join(L) + '\n'


def fmt(v, k):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return '-'
    if k.endswith('_m') or k in ('travel_2p5', 'xt_2p5', 'travel_est'):
        return f'{1000 * v:.0f}'
    return f'{v:.2f}' if abs(v) < 100 else f'{v:.0f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs=2, required=True)
    ap.add_argument('--labels', nargs=2, default=None)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--no-video', action='store_true')
    a = ap.parse_args()
    roots = [C11.run_root(r, fixture=a.fixture) for r in a.runs]
    labels = a.labels or [re.sub(r'^(FIXTURE_)?p_', '', r).split('_')[0].upper() for r in a.runs]
    if len(set(labels)) < 2:
        labels = list(a.runs)
    out = (C11.RUNS_FIXTURE if a.fixture else C11.RUNS) / f'overnight_{a.runs[0]}__{a.runs[1]}'
    out.mkdir(parents=True, exist_ok=True)
    cfgs = [C11.load_config(r / 'config_used.json') for r in roots]
    cfg = cfgs[0]
    t0 = time.time()
    P, PS, CP = {}, {}, {}
    for root, L, c in zip(roots, labels, cfgs):
        for n, (stem, how) in tree(root, L).items():
            P[n] = (stem, how)
            PS[n] = C11.PKG / C11.load_parent(root)['stem']
            CP[n] = root / 'config_used.json'
    key = {n: C11.sha(str(s) + '.zip') for n, (s, _) in P.items()}
    H = cfg['eval']['common_clear_m']
    nseed = cfg['eval']['final_seeds']
    cache = out / 'rows.json'
    rows = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c['key'] == key and c['seeds'] == nseed:
            rows = c['rows']
            print(f'[overnight final] cached evaluation ({len(rows)} episodes)', flush=True)
    if rows is None:
        pool = VE.pool(a.workers)
        sd = VE.seeds(cfg, 'FINAL', nseed)
        tasks = []
        for sec in cfg['eval']['final_seconds']:
            for g in cfg['eval']['rank_grips']:
                for n, (stem, _) in P.items():
                    tasks += VE.tasks({n: str(stem) + '.zip'}, g, sd, PS[n], H, float(sec), cfg, cfg_path=str(CP[n]))
        rows = pool.map(VE.run, tasks, chunksize=1)
        pool.close()
        cache.write_text(json.dumps({'key': key, 'seeds': nseed, 'rows': rows}, default=float) + '\n')
    t_eval = time.time() - t0
    secs, grips = cfg['eval']['final_seconds'], cfg['eval']['rank_grips']
    S = {n: {f'{sec}s': {g: VE.summarize([r for r in rows if r['grip'] == g and r['seconds'] == sec], n) for g in grips}
             | {'both': VE.summarize([r for r in rows if r['seconds'] == sec], n)} for sec in secs} for n in P}
    # comparisons inside each tree + C1 vs C2 + lost skills; cross-parent pairs
    comp, heads, reg, cross = {}, {}, {}, {}
    for L in labels:
        for b in ORDER[1:]:
            n = f'{L}:{b}'
            if n not in P:
                continue
            imm = f'{L}:{IMM[b]}' if f'{L}:{IMM[b]}' in P else (f'{L}:A25' if IMM[b] == 'A' and f'{L}:A' not in P else f'{L}:parent')
            if IMM[b] == 'A' and f'{L}:A' not in P:
                s = json.loads((roots[labels.index(L)] / 'select_A.json').read_text()) if (roots[labels.index(L)] / 'select_A.json').exists() else None
                if s:
                    st = (C11.PKG / s['stem']).resolve()
                    imm = next((m for m in P if m.startswith(L + ':') and Path(P[m][0]).resolve() == st), f'{L}:parent')
            comp[n] = {'vs_immediate': imm, 'immediate': {m: VE.paired(rows, n, imm, m) for m in VF.PAIR_KEYS + ('align_q', 'weak_clear_q25', 'clean_step_share')},
                       'vs_parent': {m: VE.paired(rows, n, f'{L}:parent', m) for m in VF.PAIR_KEYS + ('align_q', 'weak_clear_q25', 'clean_step_share')}}
        if f'{L}:C1' in P and f'{L}:C2' in P:
            d = VE.paired(rows, f'{L}:C1', f'{L}:C2', 'score11')
            tie = d['ci'][0] <= 0 <= d['ci'][1] or abs(d['mean']) < cfg['compare']['tie']
            heads[L] = {'paired_score11_C1_minus_C2': d, 'verdict': 'TIE' if tie else ('C1 (clearance -> straight -> alignment) better' if d['mean'] > 0 else 'C2 (clearance -> alignment -> straight) better'),
                        'components': {m: VE.paired(rows, f'{L}:C1', f'{L}:C2', m) for m in VF.PAIR_KEYS + ('align_q',)}}
        for new, old in (('C1', 'B1'), ('C2', 'B2'), ('B1', 'A'), ('B2', 'A')):
            nn, oo = f'{L}:{new}', comp.get(f'{L}:{new}', {}).get('vs_immediate') if old == 'A' else f'{L}:{old}'
            if nn in P and oo in P:
                reg[f'{nn} vs {oo}'] = VF.lost(rows, nn, oo, cfg)
    for b in ORDER:
        x, y = f'{labels[1]}:{b}', f'{labels[0]}:{b}'
        if x in P and y in P:
            cross[f'{x} - {y}'] = {m: VE.paired(rows, x, y, m) for m in ('score11', 'travel_m', 'weak_clear_q25', 'align_q', 'straight_q', 'stopped')}
    res = {'runs': a.runs, 'labels': labels, 'policies': {n: {'stem': str(Path(str(s) + '.zip').relative_to(C11.PKG)) if C11.PKG in Path(s).parents else str(s), 'how': h, 'sha256': key[n]}
                                                         for n, (s, h) in P.items()},
           'episodes': len(rows), 'seeds': nseed, 'clear_basis_m': H, 'summary': S, 'compare': comp, 'C1_vs_C2': heads, 'regressions': reg, 'cross_parent': cross,
           'eval_minutes': round(t_eval / 60, 1), 'rules': {'compare': cfg['compare'], 'select': cfg['select']['_doc'], 'A_rule': cfg['select']['A_rule']['_doc']}}
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    keys = [k for k in rows[0] if not isinstance(rows[0][k], (list, dict))]
    with open(out / 'episodes.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k, '') for k in keys])
    with open(out / 'summary.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['policy', 'profile', 'grip', 'n'] + SUMMARY_KEYS + ['stop_reasons'])
        for n in P:
            for sec in secs:
                for g in list(grips) + ['both']:
                    s = S[n][f'{sec}s'][g]
                    w.writerow([n, f'{sec}s', g, s['n']] + [s.get(k, '') for k in SUMMARY_KEYS] + [json.dumps(s['stops'])])
    lin = lineage(roots, labels)
    (out / 'lineage.json').write_text(json.dumps(lin, indent=1, default=float) + '\n')
    (out / 'lineage.md').write_text(lineage_md(lin))
    rc = {'blocks': {k: cfg[k] for k in ('episode', 'shared', 'clearance', 'straight_b', 'width', 'terminal', 'stages', 'handoff', 'score11', 'select', 'compare', 'lean_study')},
          'ppo': cfg['train']['ppo'], 'budgets_frozen_per_run': {r.name: json.loads((r / 'budget.json').read_text()).get('steps') if (r / 'budget.json').exists() else cfg['budgets'] for r in roots}}
    (out / 'reward_config.json').write_text(json.dumps(rc, indent=1) + '\n')
    # forward-pitch allowance study: both parents + the C finalists
    lean_dir = out / 'lean'
    if not (lean_dir / 'lean_summary.json').exists():
        import v11_lean as VL
        LP = {n: str(P[n][0]) + '.zip' for n in P if n.split(':')[1] in ('parent', 'C1', 'C2')}
        VL.study(LP, {n: PS[n] for n in LP}, cfg, {n: CP[n] for n in LP}, lean_dir, workers=a.workers)
    lean = json.loads((lean_dir / 'lean_summary.json').read_text())
    # videos
    vids = {}
    if not a.no_video:
        import v11_video as VV
        fin = [n for n in P if n.split(':')[1] in ('C1', 'C2')]
        pars = [f'{L}:parent' for L in labels]
        top = max(secs)
        R20 = [r for r in rows if r['seconds'] == top and r['grip'] == 'normal' and r['name'] in fin]
        by_ep = {}
        for r in R20:
            by_ep.setdefault((r['seed'], r['placement']), []).append(r['score11'])
        mean_ep = {k: float(np.mean(v)) for k, v in by_ep.items() if len(v) == len(fin)}
        if mean_ep:
            med = float(np.median(list(mean_ep.values())))
            seed, pl = min(mean_ep, key=lambda k: (abs(mean_ep[k] - med), k[0]))
            d = out / 'videos' / 'representative'
            if not (d / 'meta.json').exists():
                VV.make(roots[0], {n.replace(':', '_'): P[n][0] for n in pars + fin}, 'normal', seed, pl, float(top), d, 'representative (matched episode)', H)
            vids['representative'] = {'seed': seed, 'placement': pl, 'grip': 'normal', 'walkers': pars + fin, 'dir': str(d.relative_to(C11.PKG))}
        for n in fin:
            Rn = [r for r in rows if r['name'] == n and r['seconds'] == top]
            if not Rn:
                continue
            f = min(Rn, key=lambda r: (-r['stopped'], r['score11'], r['seed']))
            L = n.split(':')[0]
            d = out / 'videos' / f"failure_{n.replace(':', '_')}"
            if not (d / 'meta.json').exists():
                VV.make(roots[labels.index(L)], {n.replace(':', '_'): P[n][0], f'{L}_parent': P[f'{L}:parent'][0]}, f['grip'], f['seed'], f['placement'], float(top), d,
                        f'failure of {n} (its worst 20 s episode)', H)
            vids[f'failure {n}'] = {'seed': f['seed'], 'placement': f['placement'], 'grip': f['grip'], 'stop': f['stop'], 'score11': f['score11'], 'dir': str(d.relative_to(C11.PKG))}
        (out / 'videos' / 'videos.json').write_text(json.dumps(vids, indent=1, default=float) + '\n')
    (out / 'report.md').write_text(report(res, lin, lean, vids, cfg, roots))
    print((out / 'report.md').read_text())
    print(f'[overnight final] {round((time.time() - t0) / 60, 1)} min -> {out.relative_to(C11.PKG)}', flush=True)


def report(res, lin, lean, vids, cfg, roots):
    top = f"{max(cfg['eval']['final_seconds'])}s"
    L = [f"# BlueBot V11 overnight: {' vs '.join(res['labels'])} (simulation only)", '',
         f"Held-out FINAL seeds {res['seeds']} x 2 mass placements (1.806 kg) x low / normal grips x 10 s and 20 s Pi profiles (0 -> 0.025 m/s at 0.010 m/s^2, return to crouch); "
         f"{res['episodes']} episodes; every policy on identical episodes; common 25 mm clearance basis. Simulation grips only (parquet / mat friction unmeasured).", '',
         f'## Summary ({top} profile, low + normal grips)', '',
         '| policy | score11 | travel mm | stops (triggers) | clearance L / R mm | 25 mm hit L / R | toe-contact L / R | kick-then-drag L / R | touchdown ahead of other foot L / R mm | ahead of own hip L / R mm | stance slip mm/s | stance lift | cross-track peak / final mm | heading max deg | width / W0 L / R | leg lean vs neutral L / R deg | bilateral clean steps | startup / steady / finish |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n in res['summary']:
        b = res['summary'][n][top]['both']
        trig = ', '.join(f'{k} {v}' for k, v in b['stops'].items()) or '-'
        L.append(f"| {n} | {b['score11']:.3f} | {1000 * b['travel_m']:.0f} | {b['stopped']:.2f} ({trig}) | {b['clear_med_mm_L']:.1f} / {b['clear_med_mm_R']:.1f} | {b['hit25_L']:.2f} / {b['hit25_R']:.2f} | "
                 f"{b['toe_share_L']:.2f} / {b['toe_share_R']:.2f} | {b['kick_drag_L']:.2f} / {b['kick_drag_R']:.2f} | {b['gap_med_mm_L']:.0f} / {b['gap_med_mm_R']:.0f} | "
                 f"{b['hip_med_mm_L']:.0f} / {b['hip_med_mm_R']:.0f} | {b['slip_rate']:.1f} | {b['stance_lift_L']:.2f} / {b['stance_lift_R']:.2f} | {1000 * b['xt_peak_m']:.0f} / {1000 * b['xt_final_abs_m']:.0f} | "
                 f"{b['head_max_deg']:.1f} | {b['width_ratio_L']:.2f} / {b['width_ratio_R']:.2f} | {b['lean_dev_deg_L']:+.1f} / {b['lean_dev_deg_R']:+.1f} | {b['bilateral']:.2f} | "
                 f"{b['phase_startup_score']:.2f} / {b['phase_steady_score']:.2f} / {b['phase_finish_score']:.2f} |")
    L += ['', f'## Low vs normal grip ({top})', '', '| policy | score11 low / normal | travel mm low / normal | stops low / normal | weaker-foot clear_q25 low / normal | stance slip low / normal |', '|---|---|---|---|---|---|']
    for n in res['summary']:
        lo, no = res['summary'][n][top]['low'], res['summary'][n][top]['normal']
        L.append(f"| {n} | {lo['score11']:.3f} / {no['score11']:.3f} | {1000 * lo['travel_m']:.0f} / {1000 * no['travel_m']:.0f} | {lo['stopped']:.2f} / {no['stopped']:.2f} | "
                 f"{lo['weak_clear_q25']:.2f} / {no['weak_clear_q25']:.2f} | {lo['slip_rate']:.1f} / {no['slip_rate']:.1f} |")
    L += ['', '## Each candidate vs its immediate parent and vs its frozen parent (paired mean [95 %], all FINAL episodes)', '',
          '| policy | vs | score11 | travel mm | weaker clear_q25 | toe share | align_q | cross-track peak mm | stops |', '|---|---|---|---|---|---|---|---|---|']
    for n, c in res['compare'].items():
        for lab, d in ((c['vs_immediate'], c['immediate']), (n.split(':')[0] + ':parent', c['vs_parent'])):
            L.append(f"| {n} | {lab} | {VF._ci(d['score11'])} | {VF._ci(d['travel_m'], True, 0)} | {VF._ci(d['weak_clear_q25'], k=2)} | {VF._ci(d['weak_toe_share'])} | "
                     f"{VF._ci(d['align_q'], k=2)} | {VF._ci(d['xt_peak_m'], True, 0)} | {VF._ci(d['stopped'], k=2)} |")
    for lab, h in res['C1_vs_C2'].items():
        L += ['', f"## {lab}: C1 vs C2 (does the learning order matter?) -> **{h['verdict']}**", '', f"paired score11 C1 - C2 {VF._ci(h['paired_score11_C1_minus_C2'])}"]
    if res['regressions']:
        L += ['', '## Lost what the predecessor had learned?', '']
        for k, d in res['regressions'].items():
            L.append(f"- **{k}**: " + '; '.join(f"{lab} {'LOST' if v['lost'] else 'kept'} ({VF._ci(v['paired'])})" for lab, v in d.items()))
    if res['cross_parent']:
        L += ['', '## Same stage, different parent (paired, ' + ' - '.join(reversed(res['labels'])) + ')', '', '| pair | score11 | travel mm | weaker clear_q25 | align_q | straight_q | stops |', '|---|---|---|---|---|---|---|']
        for k, d in res['cross_parent'].items():
            L.append(f"| {k} | {VF._ci(d['score11'])} | {VF._ci(d['travel_m'], True, 0)} | {VF._ci(d['weak_clear_q25'], k=2)} | {VF._ci(d['align_q'], k=2)} | {VF._ci(d['straight_q'], k=2)} | {VF._ci(d['stopped'], k=2)} |")
    L += ['', '## Forward-pitch allowance study (simulation; the Pi and every reference evaluation keep 15.0 deg)', '']
    import v11_lean as VL
    L += VL.report(lean).split('\n')[3:]
    if vids:
        L += ['', '## Videos', ''] + [f"- {k}: `{v['dir']}` (seed {v['seed']}, {v['placement']}, {v['grip']} grip" + (f", stop {v['stop'] or 'none'}, score11 {v['score11']:.3f}" if 'stop' in v else '') + ')' for k, v in vids.items()]
    L += ['', 'Lineage and hashes: `lineage.md` / `lineage.json`. Episodes: `episodes.csv`; per policy / profile / grip: `summary.csv`; reward config: `reward_config.json`.']
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
