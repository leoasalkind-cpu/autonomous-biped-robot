import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lift18 as L
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'lift'
def main():
    T = L.tasks([L.CURRENT_LIFT_M, 0.013, 0.016, 0.020, 0.025], 23300000, 8, name_fmt='ramp{mm:.1f}', ramp=(3.0, 5.0))
    P = __import__('multiprocessing').get_context('spawn').Pool(4); t0 = time.time()
    rows = list(P.imap_unordered(L.run, T, chunksize=2)); P.close()
    (OUT / 'ramp_rows.json').write_text(json.dumps(rows, default=float)); print('done', time.time() - t0, flush=True)
if __name__ == '__main__':
    main()
