"""DEV stage of the trigger comparison (S_hybrid_res 3500k): traces, load trigger, fixed-delay sweep."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop18 as S

OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
DEV_SEED = 23100000

def main():
    eps = S.episodes(DEV_SEED, 24, 'dev')
    T = []
    for i, ep in enumerate(eps):
        T.append({**ep, 'name': 'trace', 'pol': 'res3500', 'trig': {'kind': 'never'}, 'trace': True, 'ep': i})
        T.append({**ep, 'name': 'load', 'pol': 'res3500', 'trig': {'kind': 'load'}, 'ep': i})
        for d in [round(0.4 + 0.1 * k, 1) for k in range(13)]:
            T.append({**ep, 'name': f'delay{d}', 'pol': 'res3500', 'trig': {'kind': 'delay', 'delay_s': d}, 'ep': i})
    t0 = time.time()
    P = S.E17.pool(9)
    rows = []
    for k, r in enumerate(P.imap_unordered(S.run, T, chunksize=4)):
        rows.append(r)
        if k % 100 == 0:
            print(f'{k}/{len(T)} {time.time() - t0:.0f}s', flush=True)
    P.close()
    (OUT / 'dev_rows.json').write_text(json.dumps(rows, default=float))
    print('done', time.time() - t0, flush=True)

if __name__ == '__main__':
    main()
