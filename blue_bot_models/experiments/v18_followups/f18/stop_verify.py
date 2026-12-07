import json, sys, time, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop18 as S, stop_tune as U
def main():
    OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
    rows = json.loads((OUT / 'dev_rows.json').read_text())
    by = {}
    for r in rows: by.setdefault(U.ekey(r), {})[r['name']] = r
    eps = sorted(by); traces = [by[k]['trace']['x18']['trace'] for k in eps]
    delays = [round(0.4 + 0.1 * k, 1) for k in range(13)]
    def pred(g, q, qs):
        return sum(by[k][f'delay{min(delays, key=lambda d: abs(d - U.fire_time(traces[i], g, q, qs, 0.3, 1.2)))}']['success'] for i, k in enumerate(eps))
    tight = max(itertools.product([0.15, 0.25], [0.3, 0.5, 0.8], [0.06, 0.1, 0.2]), key=lambda x: pred(*x))
    rules = [(0.6, 0.5, 0.06), (0.6, 0.8, 0.2), (0.4, 0.8, 0.06), tight]
    print('tight', tight, pred(*tight), flush=True)
    base = S.episodes(23100000, 24, 'dev')
    T = [{**ep, 'name': f'sensor_g{g}_q{q}_s{qs}', 'pol': 'res3500', 'trig': {'kind': 'sensor', 'gyro_th': g, 'qd_th': q, 'quiet_s': qs, 'min_after_req_s': 0.3, 't_max_s': 1.2}}
         for (g, q, qs) in rules for ep in base]
    P = S.E17.pool(9); t0 = time.time()
    out = list(P.imap_unordered(S.run, T, chunksize=4)); P.close()
    (OUT / 'dev_verify_rows.json').write_text(json.dumps(out, default=float))
    for g, q, qs in rules:
        n = f'sensor_g{g}_q{q}_s{qs}'; R = [r for r in out if r['name'] == n]
        print(n, 'exact', int(sum(r['success'] for r in R)), 'pred', pred(g, q, qs), 'classes', {c: sum(S.classify(r) == c for r in R) for c in ('early', 'on_time', 'late', 'none')}, flush=True)
    print('done', time.time() - t0)


if __name__ == '__main__':
    main()
