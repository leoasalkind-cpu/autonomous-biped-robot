#!/usr/bin/env python3
"""V06-A2 post-training: selection -> FRESH locked final -> promotion gate -> REVIEW.md / review.json -> registry -> videos.
EVALUATION ONLY.

    .venv/bin/python v06_stable_start/a2/a2_post.py runs_v2/v06_A2_startup [--video]
    .venv/bin/python v06_stable_start/a2/a2_post.py <run> --selftest          # tiny development-seed pipeline check, no lock

Candidates: the 3 best non-BAD development checkpoints (dev score) + the last checkpoint.
SELECTION on V06A2_SELECT (16 seeds / goal cell; new): candidates, V05-A 450K and V06-A 350K at 0.065 m/s, robot protocol
(standable starts) and legacy protocol, full 32 s. Best selection score among candidates without a safety flag (unsafe on
either protocol > V05-A + 0.03, hard landings > 1 % / touchdown, handover pitch-rate peak > V05-A + 10 deg/s).
FINAL_LOCK_A2.json is written before the final (a rerun needs --allow-final-reuse). V06-A's locked-final seeds (V06_FINAL)
and data are not used anywhere.
LOCKED FINAL on V06A2_FINAL (40 seeds / goal cell; new): Goal V2 (0.05), V05-A 450K, V06-A 350K, V06-A2 (0.065), both start
protocols, 12 goal cells (+ the sequence cell for Goal V2).
PROMOTION GATE = V06-A's gate UNCHANGED (v06_post.gate_a vs V05-A: forward surge -50 % with CI upper < 0, forward pitch peak
-2.0 deg with CI upper < 0, pitch rate or RMS, backward pitch, roll, startup stops, first-step success, stall, slip, impact;
full walk on both protocols: unsafe vs V05-A and vs Goal V2 @0.05, stiff/slow, hard landings, 3 BW stops, late failures,
walking progress) PLUS handover stability over the fade-out 1.4-3.0 s (no new oscillation), robot protocol vs V05-A:
pitch-rate peak <= +5 deg/s, roll-rate peak <= +10 deg/s, pitch / roll rate half-oscillations <= +0.3 each.
On PASS: results/V06A_PASSED.json (the V06-B unlock) names the V06-A2 module and its gain.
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
for p in (str(V6), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import v06_common as C  # noqa: E402
import v06_startup as S  # noqa: E402
import v06_post as P  # noqa: E402
import a2_eval as AE  # noqa: E402
from a2_train import K_A2  # noqa: E402

ROOT = V6.parent
HO_GATE = dict(rate_p=5.0, rate_r=10.0, osc=0.3)
SAME = [None]


def evaluate_both(pols, seeds, pool):
    raw = AE.evaluate(pols, seeds, pool, start='robot')
    common = set.intersection(*[set(by) for by in raw.values()])
    per = [{(c, r['seed']) for c, rows in by.items() if c in common for r in rows if r.get('standable', 1.0) < 0.5} for by in raw.values()]
    SAME[0] = all(x == per[0] for x in per)
    rr, unst = AE.VV.standable_only(raw)
    rl = AE.evaluate(pols, seeds, pool, start='legacy')
    v_of = {n: p[2] for n, p in pols.items()}
    return {'robot': rr, 'legacy': rl}, {'robot': AE.summarize(rr, v_of), 'legacy': AE.summarize(rl, v_of)}, unst


def gate(R, Sm, cand):
    ok, cond, Pd = P.gate_a(R, Sm, cand)
    x, b = Sm['robot'][cand], Sm['robot']['v05a_450k']
    for name, key, m in (('handover: pitch-rate peak <= V05-A + 5 dps', 'ho_rate_p_peak', HO_GATE['rate_p']),
                         ('handover: roll-rate peak <= V05-A + 10 dps', 'ho_rate_r_peak', HO_GATE['rate_r']),
                         ('handover: pitch-rate oscillations <= V05-A + 0.3', 'ho_osc_p', HO_GATE['osc']),
                         ('handover: roll-rate oscillations <= V05-A + 0.3', 'ho_osc_r', HO_GATE['osc'])):
        cond.append((name, bool(np.isfinite(x[key]) and x[key] <= b[key] + m), f'{x[key]:.2f} vs {b[key]:.2f}'))
    for k in ('ho_rate_p_peak', 'ho_rate_r_peak', 'ho_osc_p', 'ho_osc_r', 'st_vx_peak_06', 'st_t_first_lift'):
        Pd[f'robot|{k}'] = P.pair(R['robot'], cand, 'v05a_450k', k)
    for k in ('st_surge_mm_06', 'st_pitch_max', 'st_vx_peak_06', 'unsafe', 'ho_rate_p_peak'):
        Pd[f'robot|{k}|vs_v06a350k'] = P.pair(R['robot'], cand, 'v06a_350k', k)
    Pd['legacy|unsafe|vs_v06a350k'] = P.pair(R['legacy'], cand, 'v06a_350k', 'unsafe')
    return all(c[1] for c in cond), cond, Pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--select-n', type=int, default=16)
    ap.add_argument('--final-n', type=int, default=40)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--allow-final-reuse', action='store_true')
    a = ap.parse_args()
    run = Path(a.run).resolve()
    names, rows = P.candidates(run)
    if not names:
        raise SystemExit(f'no checkpoints in {run}')
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = V6 / 'results' / (f'selftest_a2_{stamp}' if a.selftest else f'review_A2_{stamp}')
    out.mkdir(parents=True, exist_ok=True)
    pool = mp.get_context('spawn').Pool(a.workers)
    t0 = time.time()
    v05a = ((str(C.V05A) + '.zip', str(C.V05A) + '_vecnormalize.pkl'), 'v2', AE.VV.OP_V)
    v06a = (S.spec(str(AE.V06A_350K)), 'v2', AE.VV.OP_V)
    mk = lambda n: (S.spec(str(run / 'checkpoints' / n) + '.zip', K_A2), 'v2', AE.VV.OP_V)
    pols = {n: mk(n) for n in names}
    pols.update({'v05a_450k': v05a, 'v06a_350k': v06a})
    sel_seeds = AE.seed_set('V06A2_DEV', 2, AE.VV.GOAL_CELLS, offset=400) if a.selftest else AE.seed_set('V06A2_SELECT', a.select_n, AE.VV.GOAL_CELLS)
    R, Sm, unst = evaluate_both(pols, sel_seeds, pool)
    sel = {}
    for n in names:
        x, xl, b, bl = Sm['robot'][n], Sm['legacy'][n], Sm['robot']['v05a_450k'], Sm['legacy']['v05a_450k']
        flag = [f for f, bad in (('robot unsafe', x['unsafe_goal'] > b['unsafe_goal'] + 0.03), ('legacy unsafe', xl['unsafe_goal'] > bl['unsafe_goal'] + 0.03),
                                 ('hard landings', max(x['hard25_per_td'], xl['hard25_per_td']) > 0.01),
                                 ('handover', x['ho_rate_p_peak'] > b['ho_rate_p_peak'] + 10.0)) if bad]
        sel[n] = {'score': AE.VV.dev_score(x, xl), 'flags': flag, 'surge_ratio': x['st_surge_mm_06'] / max(b['st_surge_mm_06'], 1e-6),
                  'pitch_drop': b['st_pitch_max'] - x['st_pitch_max']}
    best = max([n for n in names if not sel[n]['flags']] or names, key=lambda n: sel[n]['score'])
    print(f"[V06A2 select] {names}; best {best} {sel[best]}; {time.time() - t0:.0f}s", flush=True)
    (out / 'select_rows.json').write_text(json.dumps(R, default=float))
    lock_path = V6 / 'results' / 'FINAL_LOCK_A2.json'
    lock = {'run': str(run), 'best': best, 'spec': list(mk(best)[0]), 'selection': sel, 'locked_at': stamp, 'final_seed_set': 'V06A2_FINAL', 'final_n': a.final_n}
    if not a.selftest:
        if lock_path.exists() and not a.allow_final_reuse:
            raise SystemExit(f'{lock_path} exists: the V06-A2 locked final seeds were already used (rerun only with --allow-final-reuse)')
        lock_path.write_text(json.dumps(lock, indent=1, default=float))
    fin = AE.seed_set('V06A2_DEV', 2, offset=450) if a.selftest else AE.seed_set('V06A2_FINAL', a.final_n)
    fpols = {'goal_v2': P.base_pols()['goal_v2'], 'v05a_450k': v05a, 'v06a_350k': v06a, 'v06a2': mk(best)}
    R, Sm, unst = evaluate_both(fpols, fin, pool)
    pool.close(); pool.join()
    ok, cond, Pd = gate(R, Sm, 'v06a2')
    names_f = list(fpols)
    labels = [f'{n} @{fpols[n][2]:.3f}' for n in names_f]
    secs = time.time() - t0
    ST = P.ST_SHOW
    L = [f"# V06-A2 review{' (SELFTEST - development seeds, not a result)' if a.selftest else ''}\n",
         f"Run `{run}`; candidates {names}; selected **{best}** (flags: {sel[best]['flags'] or 'none'}; selection surge ratio "
         f"{sel[best]['surge_ratio']:.2f} x V05-A, pitch {sel[best]['pitch_drop']:+.2f} deg lower). Selection on {'V06A2_DEV' if a.selftest else 'V06A2_SELECT'}, "
         f"locked final on {'V06A2_DEV (selftest)' if a.selftest else 'V06A2_FINAL'} ({2 if a.selftest else a.final_n} seeds / cell); {secs / 60:.1f} min.\n",
         f"Robot protocol excludes {len(unst)} starts that cannot stand (identical across policies: {SAME[0]}). Legacy protocol keeps every start.\n",
         f"## Promotion gate: **{'PASS' if ok else 'FAIL'}**" + (' -> V06-B (progressive speed) unlocked' if ok and not a.selftest else '') + '\n',
         '| condition | ok | detail |', '|---|---|---|'] + [f'| {n} | {"yes" if o else "**NO**"} | {d} |' for n, o, d in cond]
    for proto in ('robot', 'legacy'):
        L += [f'\n## {proto} protocol - startup (0-2 s) and handover (1.4-3.0 s)\n', P.table(Sm[proto], names_f, ST + AE.HO_KEYS, labels),
              f'\n## {proto} protocol - full-walk safety and touchdowns\n', P.table(Sm[proto], names_f, P.SAFE_SHOW, labels),
              f'\n## {proto} protocol - walking\n', P.table(Sm[proto], names_f, P.WALK_SHOW, labels)]
    L += ['\n## Paired differences (identical episodes; 95 % CI). Default reference V05-A; "vs_v06a350k" rows vs V06-A 350K\n',
          '| comparison | mean | 95 % CI | n |', '|---|---|---|---|'] + [f"| {k} | {v['mean']:+.4f} | [{v['lo']:+.4f}, {v['hi']:+.4f}] | {v['n']} |" for k, v in Pd.items()]
    (out / 'REVIEW.md').write_text('\n'.join(L) + '\n')
    review = {'mode': 'A2', 'selftest': a.selftest, 'run': str(run), 'candidates': names, 'selection': sel, 'lock': lock, 'passed': ok,
              'conditions': [{'name': n, 'ok': o, 'detail': d} for n, o, d in cond], 'paired': Pd, 'unstandable_robot_starts': unst,
              'unstandable_identical_across_policies': SAME[0],
              'final': {p: {n: {k: v for k, v in s.items() if k != 'cells'} for n, s in Sm[p].items()} for p in Sm},
              'targets': {n: fpols[n][2] for n in fpols}, 'specs': {n: (list(fpols[n][0]) if isinstance(fpols[n][0], tuple) else fpols[n][0]) for n in fpols},
              'seconds': secs}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (out / 'final_rows.json').write_text(json.dumps(R, default=float))
    print(f"[V06A2 review] gate {'PASS' if ok else 'FAIL'} -> {out / 'REVIEW.md'}", flush=True)
    if not a.selftest:
        (V6 / 'results' / 'LATEST_REVIEW_A2.txt').write_text(str(out) + '\n')
        passed = V6 / 'results' / 'V06A_PASSED.json'
        if ok and not passed.exists():
            passed.write_text(json.dumps({'review': str(out), 'stage': 'V06-A2', 'module_zip': lock['spec'][1], 'spec': lock['spec'],
                                          'checkpoint': best, 'run': str(run)}, indent=1))
        reg = ROOT / 'model_registry' / 'V06_stable_start.json'
        R0 = json.loads(reg.read_text())
        R0.setdefault('results', {})['V06-A2'] = {'status': 'promoted' if ok else 'not promoted (gate failed)', 'review': str(out), 'selected': best,
                                                  'spec': lock['spec'], 'gate_failures': [n for n, o, _ in cond if not o], 'evaluated': stamp}
        R0['status'] = f"V06-A2 evaluated: {'PASS' if ok else 'FAIL'}"
        reg.write_text(json.dumps(R0, indent=1) + '\n')
    if a.video:
        py = str(ROOT / '.venv' / 'bin' / 'python')
        for start in ('robot', 'legacy'):
            subprocess.run([py, str(HERE / 'a2_video.py'), str(out), '--start', start] + (['--selftest-frames'] if a.selftest else []), check=False)


if __name__ == '__main__':
    main()
