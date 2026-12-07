#!/usr/bin/env python3
"""V11 stage selections (Mac, simulation only). Resumable: evaluations are cached; the choice is a separate, explicit step.

    .venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag>                    # evaluate + recommend (writes select_A_eval.*)
    .venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag> --choose auto      # freeze the frozen rule's choice
    .venv/bin/python experiments/walk_v11/v11/v11_select.py A --run <tag> --choose A50@3000k # manual override (before B starts)
    .venv/bin/python experiments/walk_v11/v11/v11_select.py B --run <tag>                    # freeze B1's and B2's selected checkpoints for C1 / C2

A: candidates = the frozen parent (A at 0k) + the top ELIGIBLE checkpoints of A25 and of A50 by DEV score. SELECT seeds (disjoint from DEV
   and FINAL) x 2 mass placements x low / normal grips, 20 s Pi profile, identical episodes, common absolute 25 mm basis; the frozen
   config11 select.A_rule decides (gates vs the parent, A_score, tie-break). select_A.json = the ONE checkpoint both B branches start
   from (+ its clearance target, which B and C keep). Once B1 or B2 has started, select_A.json cannot change: a
   different shared A is a new run (new tag).
B: select_B.json = B1's and B2's best.json checkpoints (the identical within-branch rule) -> C1 / C2 inits. Frozen once C starts.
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


def best_stem(root, branch):
    d = root / branch
    if not (d / 'DONE.json').exists():
        raise SystemExit(f'{branch} has not finished (no DONE.json) - run its stage first')
    b = json.loads((d / 'best.json').read_text()) if (d / 'best.json').exists() else None
    lin = json.loads((d / 'lineage.json').read_text())
    if not b or b['checkpoint'] == 'checkpoint_0k':
        return C11.PKG / lin['init'][:-4], 'checkpoint_0k (= its init: no eligible improvement)', lin
    return d / 'checkpoints' / b['checkpoint'], b['checkpoint'], lin


def rel(p):
    p = Path(p)
    return str(p.relative_to(C11.PKG)) if C11.PKG in p.parents else str(p)


def a_candidates(root, cfg):
    """the frozen parent (= A at 0k) + the top_per_branch ELIGIBLE monitored checkpoints of A25 and of A50 by DEV score."""
    R = cfg['select']['A_rule']
    par = C11.load_parent(root)
    pstem = C11.PKG / par['stem']
    cands = {'parent': (pstem, 'parent (0k)', None, 0)}
    for br in ('A25', 'A50'):
        d = root / br
        if not (d / 'DONE.json').exists():
            raise SystemExit(f'{br} has not finished (no DONE.json) - run stage A first')
        lin = json.loads((d / 'lineage.json').read_text())
        st = json.loads((d / 'v11_state.json').read_text())
        el = sorted([c for c in st['checkpoints'] if c['verdict'] == 'ELIGIBLE' and c['checkpoint'] != 'checkpoint_0k'], key=lambda c: (-c['score'], c['steps']))
        for c in el[:R['top_per_branch']]:
            cands[f"{br}@{c['steps'] // 1000}k"] = (d / 'checkpoints' / c['checkpoint'], c['checkpoint'], lin, int(c['steps']))
    return cands, pstem


def a_score(b, R):
    W = R['w']
    return (W['clear25'] * b['weak_clear_q25'] + W['toe'] * (1.0 - min(1.0, b['weak_toe_share'] / R['toe_full'])) + W['bilateral'] * b['bilateral']
            + W['prog'] * b['prog_q'])


def select_A(a, root, cfg):
    R = cfg['select']['A_rule']
    cands, pstem = a_candidates(root, cfg)
    key = {n: C11.sha(str(c[0]) + '.zip') for n, c in cands.items()}
    sec = float(cfg['eval'].get('select_seconds', cfg['episode']['walk_ticks'] * 0.02))
    cache = root / 'select_A_rows.json'
    rows = None
    if cache.exists():
        c = json.loads(cache.read_text())
        if c['key'] == key and c['n_seeds'] == a.seeds and c.get('seconds') == sec:
            rows = c['rows']
            print(f'[select A] using cached evaluation ({len(rows)} episodes)')
    if rows is None:
        pool = VE.pool(a.workers)
        sd = VE.seeds(cfg, 'SELECT', a.seeds)
        rows = []
        for g in cfg['eval']['rank_grips']:
            rows += VE.evaluate({n: str(c[0]) + '.zip' for n, c in cands.items()}, g, sd, pool, pstem, cfg['eval']['common_clear_m'], sec, cfg,
                                cfg_path=str(root / 'config_used.json'))
        pool.close()
        cache.write_text(json.dumps({'key': key, 'n_seeds': a.seeds, 'seconds': sec, 'rows': rows}, default=float) + '\n')
    grips = cfg['eval']['rank_grips']
    S = {n: {g: VE.summarize([r for r in rows if r['grip'] == g], n) for g in grips} | {'both': VE.summarize(rows, n)} for n in cands}
    p = S['parent']
    ev = {}
    for n in cands:
        c = S[n]
        gates = {f'stops {g} <= parent + {R["max_stop_increase"]}': c[g]['stopped'] <= p[g]['stopped'] + R['max_stop_increase'] + 1e-9 for g in grips}
        gates[f'travel >= {R["min_travel_frac"]} x parent'] = c['both']['travel_m'] >= R['min_travel_frac'] * p['both']['travel_m'] - 1e-9
        gates[f'stance slip <= {R["max_slip_ratio"]} x parent + {R["slip_allow_mmps"]} mm/s'] = c['both']['slip_rate'] <= R['max_slip_ratio'] * p['both']['slip_rate'] + R['slip_allow_mmps'] + 1e-9
        gates[f'bilateral clean steps >= parent - {R["max_bilateral_drop"]}'] = c['both']['bilateral'] >= p['both']['bilateral'] - R['max_bilateral_drop'] - 1e-9
        gates[f'peak forward pitch <= parent + {R["max_pitch_increase_deg"]} deg'] = c['both']['pitch_fwd_max'] <= p['both']['pitch_fwd_max'] + R['max_pitch_increase_deg'] + 1e-9
        ev[n] = {'checkpoint': cands[n][1], 'steps': cands[n][3], 'A_score': a_score(c['both'], R), 'gates': gates, 'passes': all(gates.values()) or n == 'parent',
                 'paired_vs_parent': {k: VE.paired(rows, n, 'parent', k) for k in ('score11', 'weak_clear_q25', 'weak_toe_share', 'bilateral', 'travel_m', 'stopped')} if n != 'parent' else None}
    ok = [n for n in cands if ev[n]['passes']]
    top = max(ev[n]['A_score'] for n in ok)
    tied = [n for n in ok if top - ev[n]['A_score'] < R['tie']]
    order = lambda n: (S[n]['both']['weak_toe_share'], -S[n]['both']['weak_clear_q25'], ev[n]['steps'], 0 if n.startswith(('parent', 'A25')) else 1)  # noqa: E731
    rec = sorted(tied, key=order)[0]
    why = (f"highest A_score {ev[rec]['A_score']:.3f} among {len(ok)} gate-passing candidates" if len(tied) == 1 else
           f"{len(tied)} candidates within the tie margin {R['tie']} of the top A_score {top:.3f} -> less weaker-foot toe contact, then clearance, then fewer steps, then A25")
    out = {'evaluated': time.strftime('%Y-%m-%dT%H:%M:%S'), 'episodes': len(rows), 'seeds': a.seeds, 'seconds': sec, 'basis': 'common 25 mm', 'rule': R['_doc'],
           'candidates': {n: {'stem': rel(c[0]), 'checkpoint': c[1], 'steps': c[3], 'sha256': key[n]} for n, c in cands.items()},
           'summary': S, 'evaluation': ev, 'recommendation': rec, 'why': why, 'inconclusive': False}
    (root / 'select_A_eval.json').write_text(json.dumps(out, indent=1, default=float) + '\n')
    write_md(root, out)
    print(f"[select A] recommendation: {rec} ({why})")
    for n in cands:
        b = S[n]['both']
        print(f"  {n:12s} A_score {ev[n]['A_score']:.3f} | score11 {b['score11']:.3f} | travel {1000 * b['travel_m']:.0f} mm | stops {b['stopped']:.2f} | weak clear_q25 {b['weak_clear_q25']:.2f} "
              f"| clear L/R {b['clear_med_mm_L']:.0f}/{b['clear_med_mm_R']:.0f} mm | toe {b['weak_toe_share']:.3f} | bilateral {b['bilateral']:.2f} | slip {b['slip_rate']:.1f} | "
              f"gates {'PASS' if ev[n]['passes'] else 'FAIL: ' + ', '.join(k for k, v in ev[n]['gates'].items() if not v)}", flush=True)
    if not a.choose:
        print('  nothing frozen. Freeze with --choose auto (the frozen rule) or --choose <candidate name> (manual).')
        return
    choice = rec if a.choose == 'auto' else a.choose
    if choice in ('A25', 'A50'):                                        # manual shorthand: that arm's best DEV checkpoint
        choice = max((n for n in cands if n.startswith(choice + '@')), key=lambda n: (ev[n]['A_score']), default=None)
        if choice is None:
            raise SystemExit(f'[select A] {a.choose} has no eligible checkpoint')
    if choice not in cands:
        raise SystemExit(f'[select A] unknown candidate {choice}; candidates: {list(cands)}')
    freeze_A(root, cfg, choice, cands, key, source='simulation rule (A_rule)' if a.choose == 'auto' else 'manual choice', rec=rec)


def freeze_A(root, cfg, choice, cands, key, source, rec):
    f = root / 'select_A.json'
    started = [b for b in ('B1', 'B2') if (root / b / 'lineage.json').exists()]
    if f.exists():
        cur = json.loads(f.read_text())
        if cur['choice'] == choice and cur['sha256'] == key[choice]:
            print(f'[select A] already frozen: {choice} - unchanged')
            return
        if started:
            raise SystemExit(f'[select A] REFUSED: {started} already started from {cur["choice"]}. A different shared A is a new run (new tag).')
    s, ck, lin, _steps = cands[choice]
    H = lin['clear_target_m'] if lin else cfg['select']['A_rule'].get('clear_target_if_parent', cfg['eval']['common_clear_m'])
    rec_ = {'choice': choice, 'checkpoint': ck, 'stem': rel(s), 'sha256': key[choice], 'clear_target_m': H, 'source': source, 'simulation_recommendation': rec,
            'frozen': time.strftime('%Y-%m-%dT%H:%M:%S')}
    f.write_text(json.dumps(rec_, indent=1) + '\n')
    print(f'[select A] FROZEN shared A = {choice} {ck} ({rel(s)}, sha {key[choice][:12]}), clearance target {1000 * H:.0f} mm, source: {source} -> {f.relative_to(C11.PKG)}')


def select_B(a, root, cfg):
    sa = json.loads((root / 'select_A.json').read_text())
    out = {'clear_target_m': sa['clear_target_m'], 'frozen': time.strftime('%Y-%m-%dT%H:%M:%S'), 'rule': cfg['select']['_doc']}
    for br in ('B1', 'B2'):
        s, ck, lin = best_stem(root, br)
        out[br] = {'checkpoint': ck, 'stem': rel(s), 'sha256': C11.sha(str(s) + '.zip')}
    f = root / 'select_B.json'
    if f.exists():
        cur = json.loads(f.read_text())
        same = all(cur[b]['sha256'] == out[b]['sha256'] for b in ('B1', 'B2'))
        if same:
            print('[select B] already frozen - unchanged')
            return
        if any((root / c / 'lineage.json').exists() for c in ('C1', 'C2')):
            raise SystemExit('[select B] REFUSED: C already started from the frozen B checkpoints')
    f.write_text(json.dumps(out, indent=1) + '\n')
    print(f"[select B] FROZEN C1 <- B1 {out['B1']['checkpoint']}, C2 <- B2 {out['B2']['checkpoint']} -> {f.relative_to(C11.PKG)}")


def write_md(root, out):
    L = [f"# V11 shared-A selection ({out['evaluated']})", '', f"Rule (frozen before training): {out['rule']}", '', f"Choice: **{out['recommendation']}**: {out['why']}", '',
         '| candidate | checkpoint | A_score | score11 | travel mm | stops | weaker-foot clear_q25 | clearance L / R mm | weaker-foot toe share | bilateral | slip mm/s | fwd pitch deg | gates |',
         '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n, c in out['candidates'].items():
        b = out['summary'][n]['both']
        e = out['evaluation'][n]
        L.append(f"| {n} | {c['checkpoint']} | {e['A_score']:.3f} | {b['score11']:.3f} | {1000 * b['travel_m']:.0f} | {b['stopped']:.2f} | {b['weak_clear_q25']:.2f} | "
                 f"{b['clear_med_mm_L']:.0f} / {b['clear_med_mm_R']:.0f} | {b['weak_toe_share']:.3f} | {b['bilateral']:.2f} | {b['slip_rate']:.1f} | {b['pitch_fwd_max']:.1f} | "
                 f"{'PASS' if e['passes'] else 'FAIL: ' + ', '.join(k for k, v in e['gates'].items() if not v)} |")
    (root / 'select_A_eval.md').write_text('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('A', 'B'))
    ap.add_argument('--run', required=True)
    ap.add_argument('--fixture', action='store_true')
    ap.add_argument('--choose', help='auto | A25 | A50 | parent | a candidate name such as A25@1500k')
    ap.add_argument('--seeds', type=int, default=None)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    root = C11.run_root(a.run, fixture=a.fixture)
    cfg = C11.load_config(root / 'config_used.json')
    a.seeds = a.seeds or cfg['eval']['select_seeds']
    (select_A if a.stage == 'A' else select_B)(a, root, cfg)


if __name__ == '__main__':
    main()
