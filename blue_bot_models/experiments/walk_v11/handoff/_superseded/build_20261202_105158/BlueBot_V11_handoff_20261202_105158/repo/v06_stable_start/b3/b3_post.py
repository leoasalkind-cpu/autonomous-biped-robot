#!/usr/bin/env python3
"""V06-B3 consolidated comparison (EVALUATION ONLY): per-experiment selection -> ONE locked final -> mastery decision on the locked
data -> REVIEW.md / review.json -> registry -> videos.

    .venv/bin/python v06_stable_start/b3/b3_post.py --runs A=runs_v2/v06_B3_A B=runs_v2/v06_B3_B C=runs_v2/v06_B3_C [--video]
    .venv/bin/python v06_stable_start/b3/b3_post.py --runs ... --selftest          # tiny development-seed pipeline check, no lock

CANDIDATES per experiment (from its b3_state.json; training-time data only): checkpoints that passed a mastery block, the best safe
checkpoint, and the last checkpoint whose screen was safe (max 4). Experiments with no safe checkpoint are reported, not evaluated.
SELECTION (V06B3_SELECT, new; legacy 16 x 12 + robot 10 x 12 at 0.070, 32 s): candidates + V06-A2 at 0.065 and 0.070 on identical
seeds. Per experiment the selected checkpoint is the one passing the most mastery criteria, then the best score. FINAL_LOCK_B3.json is
written BEFORE the locked final; the locked final is never used for selection or tuning (a rerun needs --allow-final-reuse).
LOCKED FINAL (V06B3_FINAL, new, 40 seeds / goal cell, both start protocols): V06-A2 400K and each experiment's selection at 0.065,
0.070 and 0.075 m/s; Goal V2, V04-A 500K, V05-A 450K at 0.070; Goal V2 at 0.05.
DECISION: an experiment 'passed 0.070 mastery' if its selection meets every mastery criterion (b3_criteria.mastery, M1-M10) on the
LOCKED final at 0.070. Among those, the strongest = highest score; ties are broken by safety (lower unsafe, then stiff/slow). If none
passes, V06-A2 400K remains the promoted model. 0.075 training is NOT started automatically.
"""
import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
V6 = HERE.parent
for p in (str(V6), str(V6 / 'a2'), str(V6 / 'b'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_post as P  # noqa: E402
import a2_eval as AE  # noqa: E402
import b_common as B  # noqa: E402
import b3_criteria as K  # noqa: E402
import b3_train as T3  # noqa: E402

ROOT = V6.parent


def tk(v):
    return f'{v:.3f}'


def candidates(run):
    st = json.loads((run / 'b3_state.json').read_text())
    safe = [s['checkpoint'] for s in st['screens'] if s.get('final') == 'OK']
    names = [m['checkpoint'] for m in st['mastery'] if m['passed']]
    if st.get('best_safe'):
        names.append(st['best_safe']['checkpoint'])
    if safe:
        names.append(safe[-1])
    names = [n for n in dict.fromkeys(names) if (run / 'checkpoints' / f'{n}.zip').exists()][:4]
    return names, st


def evaluate(pols, seeds_l, seeds_r, pool, rob_s=32.0):
    rr, unst = AE.VV.standable_only(AE.evaluate(pols, seeds_r, pool, start='robot', seconds_goal=rob_s))
    rl = AE.evaluate(pols, seeds_l, pool, start='legacy')
    K.add_late(rr); K.add_late(rl)
    v_of = {n: p[2] for n, p in pols.items()}
    return {'robot': rr, 'legacy': rl}, {'robot': AE.summarize(rr, v_of), 'legacy': AE.summarize(rl, v_of)}, unst


def view(R, Sm, cand, b5, b7):
    """rename to the criteria's names (cand / a2_065 / a2_070)."""
    m = {cand: 'cand', b5: 'a2_065', b7: 'a2_070'}
    return ({p: {m[n]: R[p][n] for n in m} for p in R}, {p: {m[n]: Sm[p][n] for n in m} for p in Sm})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='EXP=run_dir ...')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--final-n', type=int, default=40)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--allow-final-reuse', action='store_true')
    a = ap.parse_args()
    runs = {kv.split('=', 1)[0]: Path(kv.split('=', 1)[1]).resolve() for kv in a.runs}
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = V6 / 'results' / (f'selftest_b3_{stamp}' if a.selftest else f'review_B3_{stamp}')
    out.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    info, cand = {}, {}
    for e, run in runs.items():
        if not (run / 'b3_state.json').exists():
            info[e] = {'run': str(run), 'status': 'no training state (did not run or failed before the first checkpoint)'}
            continue
        names, st = candidates(run)
        done = json.loads((run / 'DONE.json').read_text()) if (run / 'DONE.json').exists() else {}
        info[e] = {'run': str(run), 'init': T3.EXPS[e]['init_zip'] or 'V06-A2 400K (zero residual)', 'hypothesis': T3.EXPS[e]['hypothesis'],
                   'steps': st.get('new_steps'), 'stop_kind': st.get('stop_kind'), 'stopped': st.get('stopped'), 'best_safe': st.get('best_safe'),
                   'mastery_passes_training': [m['checkpoint'] for m in st['mastery'] if m['passed']], 'rollbacks': st.get('rollbacks', []),
                   'confirmed_bad': st.get('confirmed_bad', []), 'candidates': names, 'training_mastered': done.get('mastered', False)}
        for n in names:
            cand[f'{e}:{n}'] = (B.b_spec(str(run / 'checkpoints' / n) + '.zip'), 'v2', T3.TARGET)
    sel = {}
    if cand:
        sl = AE.seed_set('V06B3_DEV', 2, AE.VV.GOAL_CELLS, offset=700) if a.selftest else AE.seed_set('V06B3_SELECT', 16, AE.VV.GOAL_CELLS)
        sr = AE.seed_set('V06B3_DEV', 2, AE.VV.GOAL_CELLS, offset=750) if a.selftest else AE.seed_set('V06B3_SELECT', 10, AE.VV.GOAL_CELLS, offset=500)
        pols = {**cand, 'a2_065': (B.b_spec(None), 'v2', 0.065), 'a2_070': (B.b_spec(None), 'v2', T3.TARGET)}
        R, Sm, _ = evaluate(pols, sl, sr, pool)
        for k in cand:
            Rv, Sv = view(R, Sm, k, 'a2_065', 'a2_070')
            ok, cond = K.mastery(Rv, Sv)
            sel[k] = {'n_pass': sum(c[1] for c in cond), 'passed': ok, 'score': K.score(Sv), 'failing': [c[0] for c in cond if not c[1]]}
        for e in info:
            ks = [k for k in sel if k.startswith(f'{e}:')]
            if ks:
                best = max(ks, key=lambda k: (sel[k]['n_pass'], sel[k]['score']))
                info[e]['selected'] = best.split(':', 1)[1]
                info[e]['selection'] = {k.split(':', 1)[1]: sel[k] for k in ks}
    print(f'[V06B3 select] ' + '; '.join(f"{e}: {i.get('selected', '-')}" for e, i in info.items()) + f' ({time.time() - t0:.0f}s)', flush=True)
    chosen = {e: i['selected'] for e, i in info.items() if i.get('selected')}
    lock = {'runs': {e: str(r) for e, r in runs.items()}, 'selected': chosen, 'specs': {e: list(B.b_spec(str(runs[e] / 'checkpoints' / n) + '.zip')) for e, n in chosen.items()},
            'locked_at': stamp, 'final_seed_set': 'V06B3_DEV offsets 800/850, n 2 (SELFTEST - not the locked set)' if a.selftest else 'V06B3_FINAL',
            'final_n': 2 if a.selftest else a.final_n}
    lock_path = V6 / 'results' / 'FINAL_LOCK_B3.json'
    if not a.selftest:
        if lock_path.exists() and not a.allow_final_reuse:
            raise SystemExit(f'{lock_path} exists: the B3 locked final seeds were already used (rerun only with --allow-final-reuse)')
        lock_path.write_text(json.dumps(lock, indent=1, default=float))
    speeds = (0.065, 0.070, 0.075)
    fpols = {f'goal_v2@{tk(0.05)}': (str(C.V2_BEST), 'v2', 0.05)}
    for v in speeds:
        fpols[f'v06a2@{tk(v)}'] = (B.b_spec(None), 'v2', v)
        for e, sp in lock['specs'].items():
            fpols[f'{e}@{tk(v)}'] = (tuple(sp), 'v2', v)
    for nm, sp in (('goal_v2', str(C.V2_BEST)), ('v04a_500k', (str(C.V04A) + '.zip', str(C.V04A) + '_vecnormalize.pkl')),
                   ('v05a_450k', (str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'))):
        fpols[f'{nm}@{tk(0.070)}'] = (sp, 'v2', 0.070)
    fl = AE.seed_set('V06B3_DEV', 2, AE.VV.GOAL_CELLS, offset=800) if a.selftest else AE.seed_set('V06B3_FINAL', a.final_n, AE.VV.GOAL_CELLS)
    fr = AE.seed_set('V06B3_DEV', 2, AE.VV.GOAL_CELLS, offset=850) if a.selftest else AE.seed_set('V06B3_FINAL', a.final_n, AE.VV.GOAL_CELLS, offset=500)
    R, Sm, unst = evaluate(fpols, fl, fr, pool)
    pool.close(); pool.join()
    final = {}
    for e in lock['specs']:
        Rv, Sv = view(R, Sm, f'{e}@{tk(0.070)}', f'v06a2@{tk(0.065)}', f'v06a2@{tk(0.070)}')
        ok, cond = K.mastery(Rv, Sv)
        final[e] = {'passed_mastery': ok, 'conditions': cond, 'score': K.score(Sv)}
    passers = [e for e in final if final[e]['passed_mastery']]
    strongest = max(passers, key=lambda e: (final[e]['score'], -Sm['legacy'][f'{e}@{tk(0.070)}']['unsafe_goal'])) if passers else None
    pairs = {}
    es = list(lock['specs'])
    for i, x in enumerate(es):
        for y in es[i + 1:]:
            for p in ('legacy', 'robot'):
                for key in ('unsafe', 'cruise_mps', 'late', 'st_surge_mm_06'):
                    pairs[f'{p}|{key}|{x}-{y}@0.070'] = K.pair(R[p], f'{x}@{tk(0.070)}', f'{y}@{tk(0.070)}', key)
                pairs[f'{p}|stiffslow|{x}-{y}@0.070'] = K.pair(R[p], f'{x}@{tk(0.070)}', f'{y}@{tk(0.070)}', 'unsafe', [c for c in K.SS if c in R[p][f'{x}@{tk(0.070)}']])
    secs = time.time() - t0
    show = ['cruise_mps', 'cruise_ratio', 'unsafe_goal', 'unsafe_stiffslow3', 'unsafe_early', 'unsafe_late', 'broke_rate', 'hard25_per_td', 'peak_p99_bw', 'peak_max_bw',
            'ds_med_ms', 'ds_lt30_frac', 'st_surge_mm_06', 'st_pitch_max', 'st_roll_absmax', 'ho_rate_p_peak', 'ho_osc_p', 'step_len_mm', 'cadence_steps_s',
            'forward_m', 'reached_1m', 'time_to_1m_s', 'speed_ratio_p99', 'tau_ratio_p99']
    L = [f"# V06-B3 review{' (SELFTEST - development seeds, not a result)' if a.selftest else ''}: 0.070 m/s mastery, three experiments\n",
         f"Locked final on {'V06B3_DEV (selftest)' if a.selftest else 'V06B3_FINAL'} ({2 if a.selftest else a.final_n} seeds / goal cell, both start protocols); {secs / 60:.1f} min. "
         f"Robot start excludes {len(unst)} starts that cannot stand.\n",
         f"**Strongest model passing 0.070 mastery: {strongest or 'NONE - V06-A2 400K remains the promoted model'}.** 0.075 training is not started automatically.\n",
         '## Experiments\n', '| exp | start | steps | stop | best safe (training) | mastery passes (training) | roll-backs | selected | locked-final mastery |', '|---|---|---|---|---|---|---|---|---|']
    for e, i in info.items():
        L.append(f"| {e} | {Path(str(i.get('init', '-'))).name} | {i.get('steps', '-')} | {i.get('stop_kind', '-')} | {(i.get('best_safe') or {}).get('checkpoint', '-')} | "
                 f"{', '.join(i.get('mastery_passes_training', [])) or '-'} | {len(i.get('rollbacks', []))} | {i.get('selected', '-')} | "
                 f"{('PASS' if final[e]['passed_mastery'] else 'fail') if e in final else '-'} |")
    for e in final:
        L += [f'\n### {e}: locked-final mastery at 0.070 ({"PASS" if final[e]["passed_mastery"] else "FAIL"})\n', '| criterion | ok | detail |', '|---|---|---|']
        L += [f'| {n} | {"yes" if o else "**NO**"} | {d} |' for n, o, d in final[e]['conditions']]
    for v in speeds:
        names = [f'v06a2@{tk(v)}'] + [f'{e}@{tk(v)}' for e in lock['specs']] + ([f'{n}@{tk(0.070)}' for n in ('goal_v2', 'v04a_500k', 'v05a_450k')] if v == 0.070 else [])
        for p in ('legacy', 'robot'):
            L += [f'\n## {p} start, command {v:.3f} m/s\n', P.table(Sm[p], names, show)]
    L += ['\n## Paired comparisons between experiments at 0.070 (identical episodes; 95 % CI)\n', '| comparison | mean | 95 % CI | n |', '|---|---|---|---|']
    L += [f"| {k} | {x['mean']:+.4f} | [{x['lo']:+.4f}, {x['hi']:+.4f}] | {x['n']} |" for k, x in pairs.items()]
    (out / 'REVIEW.md').write_text('\n'.join(L) + '\n')
    review = {'selftest': a.selftest, 'experiments': info, 'selection': sel, 'lock': lock, 'final_mastery': {e: {**f, 'conditions': [list(c) for c in f['conditions']]} for e, f in final.items()},
              'strongest': strongest, 'pairs': pairs, 'final': {p: {n: {k: v for k, v in s.items() if k != 'cells'} for n, s in Sm[p].items()} for p in Sm},
              'specs': {n: (list(x[0]) if isinstance(x[0], tuple) else x[0]) for n, x in fpols.items()}, 'seconds': secs}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    print(f"[V06B3 review] strongest passing 0.070 mastery: {strongest} -> {out / 'REVIEW.md'}", flush=True)
    if not a.selftest:
        (V6 / 'results' / 'LATEST_REVIEW_B3.txt').write_text(str(out) + '\n')
        reg = ROOT / 'model_registry' / 'V06_stable_start.json'
        R0 = json.loads(reg.read_text())
        R0.setdefault('results', {})['V06-B3'] = {'review': str(out), 'evaluated': stamp, 'strongest': strongest,
                                                  'experiments': {e: {'selected': info[e].get('selected'), 'run': info[e]['run'], 'stop_kind': info[e].get('stop_kind'),
                                                                      'locked_final_mastery_0.070': final.get(e, {}).get('passed_mastery')} for e in info}}
        R0['status'] = f"V06-B3 evaluated: {'0.070 mastered by ' + strongest if strongest else 'no experiment mastered 0.070; V06-A2 remains promoted'}"
        reg.write_text(json.dumps(R0, indent=1) + '\n')
    if a.video and lock['specs']:
        py = str(ROOT / '.venv' / 'bin' / 'python')
        for start in ('robot', 'legacy'):
            subprocess.run([py, str(HERE / 'b3_video.py'), str(out), '--start', start] + (['--selftest-frames'] if a.selftest else []), check=False)


if __name__ == '__main__':
    main()
