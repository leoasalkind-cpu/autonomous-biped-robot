import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop18 as S
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
FROZEN = {'load': {'kind': 'load'}, 'delay0.8': {'kind': 'delay', 'delay_s': 0.8},
          'sensor': {'kind': 'sensor', 'gyro_th': 0.6, 'qd_th': 0.8, 'quiet_s': 0.2, 'min_after_req_s': 0.3, 't_max_s': 1.2}}
def main():
    (OUT / 'frozen_triggers.json').write_text(json.dumps({'frozen_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'triggers': FROZEN, 'dev_seed_block': 23100000,
                                                         'fresh_seed_block': 23700000}, indent=1))
    eps = S.episodes(23700000, 24, 'fresh')
    T = [{**ep, 'name': f'{p}|{k}', 'pol': p, 'trig': tr} for ep in eps for p in ('res3500', 'untrained') for k, tr in FROZEN.items()]
    c = S.C17
    B = [{**ep, 'name': n, 'zip': z, 'parent_stem': c.V13_STR, 'mode': m, 'run': 'S17', 'kind': n} for ep in eps
         for n, z, m in (('v1', str(c.PKG / c.V13_STR) + '.zip', 'parent'), ('V15', str(c.PKG / c.V15_STR_FINAL) + '.zip', 'learner'))]
    P = S.E17.pool(9); t0 = time.time()
    rows = list(P.imap_unordered(S.run, T, chunksize=4))
    base = list(P.imap_unordered(S.E17.run_stop, B, chunksize=4)); P.close()
    for r in base: r.pop('pitch_trace', None)
    (OUT / 'fresh_rows.json').write_text(json.dumps(rows + base, default=float))
    print('done', time.time() - t0)
if __name__ == '__main__':
    main()
