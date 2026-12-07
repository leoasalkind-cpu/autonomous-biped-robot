#!/usr/bin/env python3
"""turn_90_v4 checkpoint SELECTION re-test (SIMULATION ONLY, DEV block, NEW seeds offset 100.. = disjoint from the per-checkpoint DEV test and from
FINAL): the 32-per-direction DEV test is too noisy to separate checkpoints (two checkpoints 15k steps apart differed by up to 4 / 32), so the
candidates are re-tested on 16 more seeds (64 per direction) and the selection uses the POOLED DEV result (96 per direction).
    .venv/bin/python experiments/turn_models/turn_90_v4/t4/sel4.py --workers 5 --cands name=zip,... """
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common4 as C4  # noqa: E402
import dev4  # noqa: E402
import frozen4 as F4  # noqa: E402
import seq4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cands', required=True, help='name=zip,name=zip (zip may be V3 / T17)')
    ap.add_argument('--seeds', type=int, default=16)
    ap.add_argument('--offset', type=int, default=100)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--out', default=str(C4.RESULTS / 'selection_dev_pooled.json'))
    a = ap.parse_args()
    C = dict(x.split('=', 1) for x in a.cands.split(','))
    T = []
    for n, z in C.items():
        T += dev4.tasks(z, n, 'LATE', 0.015, a.seeds, block='DEV', offset=a.offset)
    t0 = time.time()
    rows = seq4.pool(T, a.workers, F4.run)
    for r in rows:
        r.pop('trace', None)
    Path(a.out[:-5] + '_rows.json').write_text(C4.dumps(rows))
    out = {}
    for n, z in C.items():
        new = dev4.summarize([r for r in rows if r['name'] == n])
        stem = Path(z).stem
        old = None
        for f in (C4.RESULTS / 'dev').glob(f'*_{stem}.json'):
            if Path(z).parent.parent.name in f.name:
                old = json.loads(f.read_text())
        if old is None and z == 'V3':
            old = json.loads((C4.RESULTS / 'frozen_dev_combo_LATE_Rtight.json').read_text())
        pooled = {}
        for d in ('left', 'right'):
            k = new[d]['strict'] + (old[d]['strict'] if old else 0)
            nn = new[d]['n'] + (old[d]['n'] if old else 0)
            pooled[d] = {'strict': k, 'n': nn, 'rate': k / max(nn, 1), 'ci95': C4.wilson(k, nn)}
        pooled['weaker_rate'] = min(pooled['left']['rate'], pooled['right']['rate'])
        pooled['protective'] = new['protective'] + (old['protective'] if old else 0)
        out[n] = {'zip': z, 'new_seeds': new, 'pooled': pooled}
    rank = sorted(out, key=lambda n: (-out[n]['pooled']['weaker_rate'], out[n]['pooled']['protective']))
    Path(a.out).write_text(C4.dumps({'results': out, 'ranking': rank, 'seeds_new': a.seeds, 'offset': a.offset, 'wall_s': round(time.time() - t0, 1),
                                     'built': time.strftime('%Y-%m-%d %H:%M:%S')}))
    for n in rank:
        p = out[n]['pooled']
        print(f"{n:22s} pooled L {p['left']['strict']}/{p['left']['n']} R {p['right']['strict']}/{p['right']['n']} weaker {p['weaker_rate']:.3f} prot {p['protective']} | "
              f"new L {out[n]['new_seeds']['left']['strict']} R {out[n]['new_seeds']['right']['strict']}", flush=True)


if __name__ == '__main__':
    main()
