#!/usr/bin/env python3
"""Night V19 PRESENTATION SEQUENCE evaluation (SIMULATION ONLY): one continuous MuJoCo state per attempt, no push / catch / reset / re-homing:

  walk 0.025 m/s -> STOP mid-stride (random time 4-7 s = any gait phase) -> hold 3 s -> turn LEFT 90 from rest -> hold 3 s -> walk 6 s along the
  new heading -> STOP -> hold 3 s -> turn RIGHT 90 from rest -> hold 3 s          (order 'LR'; and the reverse order 'RL')

Both surfaces (parquet-like = low grip, mat-like = normal grip), both cover mass placements, 1.76 kg, 50 Hz, the robust servo / bus model, every
protective stop, the clock-anchored turn watchdog only during intentional turns. Every attempted sequence counts, including failures before the
first turn; the first failed transition is recorded. Candidates change ONE component at a time against the frozen baseline before combining.
Ranking (fixed): unassisted full-sequence completion on the candidate's WORSE surface, then the weaker turn direction, then straightness
(median |lateral| / advance over the walk segments), then speed (median walk advance).
    .venv/bin/python experiments/night_v19/n19/pres19.py --block DEV --seeds 6 --cands C0_baseline,C1_turnV3 --workers 1 --tag _frozen
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / 'experiments' / 'turn_models' / 'turn_90_v4' / 't4'))
import numpy as np  # noqa: E402

import common4 as C4  # noqa: E402
import seq4  # noqa: E402

RES = HERE.parent / 'results'
REG = RES / 'pres19_candidates.json'
SEEDS = {'DEV': 25400000, 'FINAL': 25900000}
BASE_CANDS = {
    'C0_baseline': {'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'stop': 'S17', 'doc': 'V13 CL clearance walk + S_hybrid_res stop + V17 T_signed half speed (K3, hybrid stop) = existing Pi pieces'},
    'C1_turnV3': {'turn': 'V3', 'profile': 'LATE', 'v_turn': 0.015, 'stop': 'S17', 'doc': 'turn -> V3 best ckpt_15418k at the DEV-selected LATE profile, tighter arc (only the turn changed)'},
}


def registry():
    R = dict(BASE_CANDS)
    if REG.exists():
        R.update(json.loads(REG.read_text()))
    return R


def tasks(cands, block, n_seeds, orders=('LR', 'RL')):
    T = []
    reg = registry()
    for surf, grip in (('parquet', 'low'), ('mat', 'normal')):
        for i in range(n_seeds):
            s = SEEDS[block] + i
            t_stop = float(np.random.default_rng([s, 1919]).uniform(4.0, 7.0))
            for pl in ('v7_shell', 'v7_cad'):
                for od in orders:
                    seq = seq4.presentation_seq(+1 if od == 'LR' else -1, t_stop=t_stop, hold=3.0, walk2=6.0, second_turn=True)
                    for n in cands:
                        c = reg[n]
                        t = {'name': n, 'turn': c['turn'], 'profile': c['profile'], 'v_turn': c['v_turn'], 'stop': c.get('stop', 'S17'), 'seed': s, 'placement': pl,
                             'grip': grip, 'surface': surf, 'order': od, 'seq': seq, 'set': block}
                        if c.get('walker_zip'):
                            t['walker_zip'] = c['walker_zip']
                        T.append(t)
    return T


def summarize(rows):
    out = {}
    for n in sorted({r['name'] for r in rows}):
        R = [r for r in rows if r['name'] == n]
        d = {'n': len(R)}
        for surf in ('parquet', 'mat'):
            X = [r for r in R if r['surface'] == surf]
            k = sum(1 for r in X if r['completed'])
            d[surf] = {'n': len(X), 'completed': k, 'rate': k / max(len(X), 1), 'ci95': C4.wilson(k, len(X)), 'strict': sum(1 for r in X if r['strict'])}
        d['worse_surface_rate'] = min(d['parquet']['rate'], d['mat']['rate'])
        d['completed'] = sum(1 for r in R if r['completed'])
        d['completed_ci95'] = C4.wilson(d['completed'], len(R))
        d['strict'] = sum(1 for r in R if r['strict'])
        ff = {}
        for r in R:
            f = r['first_fail']
            if f:
                key = f"{f['segment']}: {f['why']}"
                ff[key] = ff.get(key, 0) + 1
        d['first_fail'] = dict(sorted(ff.items(), key=lambda x: -x[1]))
        turns = {'L': [0, 0], 'R': [0, 0]}
        for r in R:                                          # every commanded turn the sequence reached
            for s in r['segs']:
                if s['kind'] == 'turn':
                    dk = 'L' if s['angle'] > 0 else 'R'
                    turns[dk][1] += 1
                    turns[dk][0] += int(bool(s.get('turn_strict')))
        att = {'L': 0, 'R': 0}
        for r in R:                                          # turns that were COMMANDED in the plan, counted even when the sequence failed earlier
            att['L'] += 1
            att['R'] += 1
        d['turn_L'] = {'strict': turns['L'][0], 'reached': turns['L'][1], 'planned': att['L'], 'rate_of_planned': turns['L'][0] / max(att['L'], 1)}
        d['turn_R'] = {'strict': turns['R'][0], 'reached': turns['R'][1], 'planned': att['R'], 'rate_of_planned': turns['R'][0] / max(att['R'], 1)}
        d['weaker_turn_rate'] = min(d['turn_L']['rate_of_planned'], d['turn_R']['rate_of_planned'])
        W = [s for r in R for s in r['segs'] if s['kind'] == 'walkstop' and not s['protective']]
        d['walk_adv_med_m'] = float(np.median([s['advance_m'] for s in W])) if W else None
        d['walk_lat_ratio_med'] = float(np.median([abs(s['lateral_m']) / max(s['advance_m'], 0.02) for s in W])) if W else None
        restarts = [(r['segs'][i], r['seg_ok'][i]) for r in R for i in range(1, len(r['segs'])) if r['seg_ok'][i - 1]]
        d['restart_after_hold'] = {'attempted': len(restarts), 'ok': sum(1 for _, o in restarts if o)}
        stops = [s for r in R for s in r['segs'] if s['kind'] == 'walkstop']
        d['stops'] = {'n': len(stops), 'stand_hold_ok': sum(1 for s in stops if seq4.seg_ok(dict(s, advance_m=1.0))),
                      'settle_s_med': float(np.median([s['settle_s'] for s in stops if s['settle_s'] is not None])) if any(s['settle_s'] is not None for s in stops) else None}
        out[n] = d
    rank = sorted(out, key=lambda n: (-out[n]['worse_surface_rate'], -out[n]['weaker_turn_rate'], out[n]['walk_lat_ratio_med'] or 9, -(out[n]['walk_adv_med_m'] or 0)))
    return out, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', default='DEV')
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--cands', required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--tag', default='')
    ap.add_argument('--keep-trace', action='store_true')
    a = ap.parse_args()
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names = a.cands.split(',')
    T = tasks(names, a.block, a.seeds)
    if a.keep_trace:
        for t in T:
            t['trace'] = True
    print(f'[pres19] {len(T)} sequences ({len(names)} candidates) on {a.workers} workers', flush=True)
    rows = seq4.pool(T, a.workers)
    base = f'pres19_{a.block}{a.tag}'
    (RES / f'{base}_rows.json').write_text(C4.dumps(rows))
    S, rank = summarize(rows)
    (RES / f'{base}.json').write_text(C4.dumps({'summary': S, 'ranking': rank, 'candidates': {n: registry()[n] for n in names}, 'block': a.block, 'seeds': a.seeds,
                                                'wall_s': round(time.time() - t0, 1), 'per_sequence_wall_s': round((time.time() - t0) * a.workers / max(len(T), 1), 2),
                                                'built': time.strftime('%Y-%m-%d %H:%M:%S')}))
    for n in rank:
        d = S[n]
        print(f"{n:22s} completed {d['completed']}/{d['n']} (parquet {d['parquet']['completed']}/{d['parquet']['n']}, mat {d['mat']['completed']}/{d['mat']['n']}) "
              f"turn L {d['turn_L']['strict']}/{d['turn_L']['planned']} R {d['turn_R']['strict']}/{d['turn_R']['planned']} first fails {d['first_fail']}", flush=True)
    print(f'wall {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
