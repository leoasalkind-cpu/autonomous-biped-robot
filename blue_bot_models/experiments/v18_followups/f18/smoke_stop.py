import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import stop18 as S
ep = S.episodes(23100000, 1, 'dev')[0]
for trig in ({'kind': 'load'}, {'kind': 'delay', 'delay_s': 0.9}, {'kind': 'sensor', 'gyro_th': 0.5, 'qd_th': 1.0, 'quiet_s': 0.1, 'min_after_req_s': 0.3, 't_max_s': 2.0}, {'kind': 'never'}):
    t0 = time.time()
    r = S.run({**ep, 'name': trig['kind'], 'pol': 'res3500', 'trig': trig, 'trace': True})
    tr = r['x18']['trace']
    print(trig['kind'], f'{time.time()-t0:.1f}s', 'succ', r['success'], 'swing', r['swing_at_req'], 'handoff', r['handoff']['after_req_s'], 'tload', r['x18']['t_load_after_req'],
          'cls', S.classify(r), 'slide', [round(v, 1) for v in r['x18']['foot_slide_mm']], 'fails', [k for k, v in r['checks'].items() if not v], 'ntrace', len(tr))
print([tuple(round(v, 2) for v in x) for x in tr[::5]][:40])
