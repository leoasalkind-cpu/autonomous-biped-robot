"""Frozen-policy reference sweep (V14 B 13000k), LIFT DEV-style block 23300000, nominal + robust sets."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift18 as L
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'lift'
LIFTS = [L.CURRENT_LIFT_M, 0.011, 0.013, 0.016, 0.020, 0.025, 0.030]
def main():
    T = L.tasks(LIFTS, 23300000, 8)
    P = __import__("multiprocessing").get_context("spawn").Pool(5)
    rows, t0 = [], time.time()
    for k, r in enumerate(P.imap_unordered(L.run, T, chunksize=2)):
        rows.append(r)
        if k % 50 == 0: print(f'{k}/{len(T)} {time.time()-t0:.0f}s', flush=True)
    P.close()
    (OUT / 'sweep_rows.json').write_text(json.dumps(rows, default=float))
    print('done', time.time() - t0, flush=True)
if __name__ == '__main__':
    main()
