#!/usr/bin/env python3
"""Night V19 FINAL evaluation on fresh held-out seeds (SIMULATION ONLY; run by the supervisor after the training cutoff, after checkpoint selection):

  turn   transition test (dev4 tasks, FINAL block): walk -> STOP -> hold -> turn +-90 from rest -> hold -> walk-away -> STOP, for V17 half speed (baseline),
         V3 best frozen at the DEV-selected profile, the V4 child's best and final checkpoints and every turn pilot's best (results/final_turn_candidates.json).
         Choice: highest weaker-direction strict success; a trained child replaces the simpler frozen V3 profile only if better on its weaker direction
         by a one-sided exact McNemar test on the paired attempts (p < 0.05).
  walk   matched parquet-like / mat-like episodes at 0.025 and 0.05 m/s (FINAL block) for the parent and the walking child's best / final; the child
         qualifies only if, at 0.025 m/s on BOTH surfaces, it keeps completion (>= parent - 1 of 32), forward travel (>= 0.9 x parent), straightness
         (mean |lateral at end| <= parent + 10 mm) and raises each foot's mean ankle lift by >= 10 %.
  stop   stop19 matrix on FINAL seeds for A (clearance gait + S_hybrid_res stop) and B (clearance gait + its own residual) and R (S_hybrid_res alone).
  pres   presentation sequences (both orders, both surfaces, FINAL block) for the baseline, each one-component change and the combination.
  clips  synchronized clips (typical success + representative failure; recommended vs baseline on the same episode) and the gallery + REPORT_V19.md.
    .venv/bin/python experiments/night_v19/n19/final19.py <turn|walk|stop|pres|clips> [--workers N]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
PKG = EXP.parents[1]
sys.path.insert(0, str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import common4 as C4  # noqa: E402

RES = EXP / 'results'
RUN = EXP / 'runs' / 'n19_20261206'
GAL = RUN / 'gallery'
TC = RES / 'final_turn_candidates.json'


def mcnemar_one_sided(b, c):
    from math import comb
    n = b + c
    return sum(comb(n, k) for k in range(b, n + 1)) / 2 ** n if n else 1.0


def turn_candidates():
    C = {'T17_halfspeed_P50': {'zip': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'kind': 'frozen baseline (Pi v17_turn_k3_2500k_p50)'},
         'V3best_LATE_tight': {'zip': 'V3', 'profile': 'LATE', 'v_turn': 0.015, 'kind': 'frozen V3 best at the DEV-selected profile / radius'}}
    run = C4.RUNS / 'v4_20261206'
    for tag in ('best', 'final'):
        z = sorted((run / tag).glob('*.zip')) if (run / tag).exists() else []
        if tag == 'final' and not z:
            ck = sorted((run / 'checkpoints').glob('ckpt_*.zip'), key=lambda p: p.stat().st_mtime)
            z = ck[-1:] if ck else []
        if z:
            C[f'V4_{tag}_{z[0].stem}'] = {'zip': str(z[0]), 'profile': 'LATE', 'v_turn': 0.015, 'kind': f'V4 child ({tag})'}
    if TC.exists():
        C.update(json.loads(TC.read_text()))
    return C


def cmd_turn(a):
    import dev4
    import frozen4 as F4
    import seq4
    C = turn_candidates()
    T = []
    for n, c in C.items():
        T += dev4.tasks(c['zip'], n, c['profile'], c['v_turn'], a.seeds, block='FINAL')
    t0 = time.time()
    rows = seq4.pool(T, a.workers, F4.run)
    for r in rows:
        r.pop('trace', None)
    (RES / 'final_turn_rows.json').write_text(C4.dumps(rows))
    S = {n: dev4.summarize([r for r in rows if r['name'] == n]) for n in C}
    # choice
    frozen = 'V3best_LATE_tight'
    key = lambda n: (S[n]['weaker_rate'], -S[n]['protective'])   # noqa: E731
    best = max(S, key=key)
    test = {}
    choice = best
    if best not in ('T17_halfspeed_P50', frozen):
        wd = 'left' if S[best]['left']['rate'] <= S[best]['right']['rate'] else 'right'
        idx = lambda n: {(r['seed'], r['placement'], r['grip']): bool(len(r['segs']) > 1 and r['segs'][1].get('turn_strict')) for r in rows if r['name'] == n and r['dir'] == wd}   # noqa: E731
        A, B = idx(best), idx(frozen)
        b = sum(1 for k in A if A[k] and not B.get(k))
        c = sum(1 for k in A if B.get(k) and not A[k])
        p = mcnemar_one_sided(b, c)
        test = {'weaker_dir': wd, 'child_only': b, 'frozen_only': c, 'p_one_sided': p}
        choice = best if p < 0.05 else frozen
    out = {'summary': S, 'candidates': C, 'best_by_weaker': best, 'choice': choice, 'mcnemar': test, 'seeds': a.seeds, 'block': 'FINAL',
           'wall_s': round(time.time() - t0, 1), 'built': time.strftime('%Y-%m-%d %H:%M:%S')}
    (RES / 'final_turn.json').write_text(C4.dumps(out))
    print('turn choice', choice, test, flush=True)


def cmd_walk(a):
    import walk19 as W
    root = EXP / 'runs' / 'w19_20261206'
    lane = root / W.LANE
    Z = {'parent_V13CLclr': W.PARENT_STEM_ABS()}
    for tag, pat in (('best', 'best.json'),):
        try:
            b = json.loads((lane / pat).read_text())
            stem = b.get('stem') or b.get('checkpoint') or b.get('best')
            if stem:
                z = lane / 'checkpoints' / (Path(stem).name.replace('.zip', '') + '.zip')
                if z.exists():
                    Z[f'child_best_{z.stem}'] = str(z)
        except Exception:                                      # noqa: BLE001
            pass
    ck = sorted((lane / 'checkpoints').glob('checkpoint_*k.zip'), key=lambda p: int(p.stem.split('_')[1][:-1])) if (lane / 'checkpoints').exists() else []
    if ck:
        Z[f'child_final_{ck[-1].stem}'] = str(ck[-1])
    extra = RES / 'final_walk_candidates.json'
    if extra.exists():
        Z.update(json.loads(extra.read_text()))
    T = W.tasks(Z, 'FINAL', a.seeds, root / 'config_used.json', root / 'calibration.json')
    t0 = time.time()
    rows = W.pool_map(T, a.workers)
    S = W.summarize(rows)
    (RES / 'final_walk_rows.json').write_text(json.dumps(rows, default=float))
    qual = {}
    P = 'parent_V13CLclr'
    for n in Z:
        if n == P:
            continue
        ok, why = True, []
        for surf in ('parquet', 'mat'):
            c, p = S[f'{n}|{surf}|0.025|none'], S[f'{P}|{surf}|0.025|none']
            if c['completed'] < p['completed'] - max(1, round(p['n'] / 32)):
                ok = False
                why.append(f'{surf}: completion {c["completed"]}/{c["n"]} < parent {p["completed"]}/{p["n"]}')
            if (c['travel_m'] or 0) < 0.9 * (p['travel_m'] or 0):
                ok = False
                why.append(f'{surf}: travel {c["travel_m"]:.3f} < 0.9 x parent {p["travel_m"]:.3f}')
            if abs(c['lat_end_m'] or 0) > abs(p['lat_end_m'] or 0) + 0.010:
                ok = False
                why.append(f'{surf}: |lateral end| {abs(c["lat_end_m"]):.3f} > parent {abs(p["lat_end_m"]):.3f} + 0.010')
            for f in 'LR':
                if (c[f'lift_mean_{f}_m'] or 0) < 1.10 * (p[f'lift_mean_{f}_m'] or 0):
                    ok = False
                    why.append(f'{surf}: lift {f} {1000 * (c[f"lift_mean_{f}_m"] or 0):.1f} mm < 1.10 x parent {1000 * (p[f"lift_mean_{f}_m"] or 0):.1f} mm')
        qual[n] = {'qualifies': ok, 'why_not': why}
    best = [n for n in qual if qual[n]['qualifies']]
    choice = max(best, key=lambda n: min(S[f'{n}|parquet|0.025|none']['completed'], S[f'{n}|mat|0.025|none']['completed'])) if best else P
    out = {'summary': S, 'zips': Z, 'qualification': qual, 'choice': choice, 'seeds': a.seeds, 'wall_s': round(time.time() - t0, 1), 'built': time.strftime('%Y-%m-%d %H:%M:%S')}
    (RES / 'final_walk.json').write_text(json.dumps(out, indent=1, default=float))
    print('walk choice', choice, qual, flush=True)


def cmd_stop(a):
    import subprocess
    subprocess.run([sys.executable, str(HERE / 'stop19.py'), '--block', 'FINAL', '--seeds', str(a.seeds), '--workers', str(a.workers)], check=True)


def cmd_pres(a):
    import pres19 as P
    import seq4
    reg = json.loads(P.REG.read_text()) if P.REG.exists() else {}
    ft = json.loads((RES / 'final_turn.json').read_text()) if (RES / 'final_turn.json').exists() else {}
    fw = json.loads((RES / 'final_walk.json').read_text()) if (RES / 'final_walk.json').exists() else {}
    fs = json.loads((RES / 'stop19_FINAL.json').read_text()) if (RES / 'stop19_FINAL.json').exists() else {}
    names = ['C0_baseline', 'C1_turnV3']
    tc = (ft.get('candidates') or {})
    best_child = [n for n in tc if n.startswith('V4_best')] + [n for n in tc if n.startswith('P_')]
    turn_pick = ft.get('choice')
    for n in best_child[:2]:
        c = tc[n]
        reg[f'C2_turn_{n}'] = {'turn': c['zip'], 'profile': c['profile'], 'v_turn': c['v_turn'], 'stop': 'S17', 'doc': f'only the turn changed: {n}'}
        names.append(f'C2_turn_{n}')
    wch = fw.get('choice')
    if wch and wch != 'parent_V13CLclr':
        reg['C3_walk_child'] = {'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'stop': 'S17', 'walker_zip': fw['zips'][wch], 'doc': f'only the walker changed: {wch}'}
        names.append('C3_walk_child')
    stop_pick = 'S17'
    try:
        S = fs['summary']
        def rate(c):
            return min(S[f'{c}|{s}|0.025']['strict_hold'] / max(S[f'{c}|{s}|0.025']['n'], 1) for s in ('parquet', 'mat'))
        if rate('B_clr_ownstop') > rate('A_clr_S17stop') + 0.05:
            stop_pick = 'W'
            reg['C4_stop_own'] = {'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'stop': 'W', 'doc': 'only the stop changed: the walker\'s own residual through the v1 stop'}
            names.append('C4_stop_own')
    except Exception:                                          # noqa: BLE001
        pass
    if turn_pick:
        c = tc[turn_pick]
        comb = {'turn': c['zip'], 'profile': c['profile'], 'v_turn': c['v_turn'], 'stop': stop_pick, 'doc': f'combination: turn {turn_pick}, walker {wch or "parent"}, stop {stop_pick}'}
        if wch and wch != 'parent_V13CLclr':
            comb['walker_zip'] = fw['zips'][wch]
        reg['C5_combined'] = comb
        names.append('C5_combined')
    P.REG.write_text(json.dumps(reg, indent=1))
    t0 = time.time()
    T = P.tasks(names, 'FINAL', a.seeds)
    for t in T:
        t['trace'] = True
    rows = seq4.pool(T, a.workers)
    (RES / 'final_pres_rows.json').write_text(C4.dumps(rows))
    S, rank = P.summarize(rows)
    (RES / 'final_pres.json').write_text(C4.dumps({'summary': S, 'ranking': rank, 'candidates': {n: reg.get(n) or P.BASE_CANDS[n] for n in names}, 'seeds': a.seeds,
                                                   'wall_s': round(time.time() - t0, 1), 'built': time.strftime('%Y-%m-%d %H:%M:%S')}))
    print('pres ranking', rank, flush=True)


def cmd_clips(a):
    import clip19
    import pres19 as P
    import seq4
    GAL.mkdir(parents=True, exist_ok=True)
    F = json.loads((RES / 'final_pres.json').read_text())
    rows = json.loads((RES / 'final_pres_rows.json').read_text())
    rec = F['ranking'][0]
    base = 'C0_baseline'
    reg = P.registry()
    key = lambda r: (r['seed'], r['placement'], r['grip'], r['order'])   # noqa: E731
    R = {key(r): r for r in rows if r['name'] == rec}
    B = {key(r): r for r in rows if r['name'] == base}
    succ = [k for k, r in R.items() if r['completed']]
    fail = [k for k, r in R.items() if not r['completed']]

    def typical(keys):
        if not keys:
            return None
        def dur(k):
            return R[k]['segs'][-1]['t_end_glob']
        m = float(np.median([dur(k) for k in keys]))
        return min(keys, key=lambda k: abs(dur(k) - m))

    def representative_fail(keys):
        if not keys:
            return None
        cnt = {}
        for k in keys:
            f = R[k]['first_fail'] or {}
            cnt.setdefault((f.get('segment'), f.get('why')), []).append(k)
        return max(cnt.values(), key=len)[0]
    clips = []
    for tag, k in (('typical_success', typical(succ)), ('representative_failure', representative_fail(fail))):
        if k is None:
            continue
        cols = []
        for n in ([base, rec] if rec != base else [base]):
            c = reg[n]
            t = {'name': n, 'turn': c['turn'], 'profile': c['profile'], 'v_turn': c['v_turn'], 'stop': c.get('stop', 'S17'), 'seed': k[0], 'placement': k[1], 'grip': k[2],
                 'surface': 'parquet' if k[2] == 'low' else 'mat', 'order': k[3], 'seq': seq4.presentation_seq(+1 if k[3] == 'LR' else -1,
                                                                                                             t_stop=float(np.random.default_rng([k[0], 1919]).uniform(4.0, 7.0)), hold=3.0, walk2=6.0),
                 'trace': True, 'capture': True}
            if c.get('walker_zip'):
                t['walker_zip'] = c['walker_zip']
            cols.append((f'{n}', seq4.run_sequence(t)))
        out = clip19.make_clip(cols, GAL / f'{tag}_{rec}_vs_{base}.mp4', tag)
        clips.append({'tag': tag, 'file': out.name, 'episode': {'seed': k[0], 'placement': k[1], 'grip': k[2], 'order': k[3]},
                      'results': {n: {'completed': r['completed'], 'first_fail': r['first_fail']} for n, r in cols}})
    (RES / 'final_clips.json').write_text(json.dumps(clips, indent=1, default=str))
    print('clips', [c['file'] for c in clips], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['turn', 'walk', 'stop', 'pres', 'clips'])
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seeds', type=int, default=16)
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    {'turn': cmd_turn, 'walk': cmd_walk, 'stop': cmd_stop, 'pres': cmd_pres, 'clips': cmd_clips}[a.cmd](a)


if __name__ == '__main__':
    main()
