"""extra clip (2026-12-06 20:59): FINAL attempts where the parent's INITIAL walk had a balance stop and the learned correction's did not;
first 3 s after the walk command, parent | learned, same attempt (seed, surface, placement, stress)."""
import json, sys
sys.path.insert(0, '.')
import numpy as np
import common20 as C20, run20, clip20
rows = json.loads((C20.RESULTS / 'final_rows.json').read_text())
key = lambda r: (r['seed'], r['surface'], r['placement'], r['stress'], r['family'], r['order'])
P = {key(r): r for r in rows if r['name'] == 'P0_t17p50'}
L = {key(r): r for r in rows if r['name'] == 'L_t17p50'}
ini = lambda r: next(s for s in r['starts'] if s['label'] == 'initial')
cand = [k for k in P if k in L and C20.is_balance(ini(P[k]).get('stop')) and not C20.is_balance(ini(L[k]).get('stop'))]
print(len(cand), 'attempts; first', cand[:3])
sel = json.loads((C20.RESULTS / 'dev_ckpt_selection.json').read_text())
out = []
for k in cand[:2]:
    cols = []
    for nm, corr in (('P0_t17p50 (parent)', None), ('L_t17p50 (learned correction)', str(C20.PKG / sel['best_ckpt']))):
        t = {'name': nm, 'parent': 't17p50', 'blend': 'B0', 'corr': corr, 'turn': 'T17', 'profile': 'P50', 'v_turn': 0.025, 'stop': 'S17', 'seed': k[0],
             'placement': k[2], 'grip': dict(C20.SURFACES)[k[1]], 'surface': k[1], 'stress': k[3], 'family': k[4], 'order': k[5],
             'seq': run20.family_seq(k[4], +1 if k[5] == 'LR' else -1, float(np.random.default_rng([k[0], 2020]).uniform(4.0, 7.0))), 'set': 'FINAL',
             'capture': True, 'keep_trace': True, 'capture_s': 4.0}
        r = run20.run_sequence(t)
        cols.append((nm, r))
        print(nm, k, 'initial:', {x: ini(r).get(x) for x in ('stop', 'stop_t', 'pitch_max', 'rate_max')})
    p = C20.EXP / 'runs' / 's20_20261206' / 'clips' / f'initial_walk_{k[3]}_{k[1]}_{k[2]}_s{k[0]}.mp4'
    clip20.make_start_clip(cols, ['initial'], p)
    out.append(str(p))
print(out)
