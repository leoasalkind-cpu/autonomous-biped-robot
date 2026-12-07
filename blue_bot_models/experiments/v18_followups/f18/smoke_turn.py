import sys, time
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import turn18 as T
V = {'existing': {'fin': {'kind': 'existing'}, 'stop': {'kind': 'turn'}},
     'closed': {'fin': {'kind': 'closed', 'bias_deg': 0.0, 'tol_deg': 1.5, 'rate_dps': 3.0, 'hold_s': 0.1}, 'stop': {'kind': 'turn'}},
     'hybrid': {'fin': {'kind': 'existing'}, 'stop': {'kind': 'hybrid', 'k_post': 0.15, 'handoff_s': 0.3, 'trigger': {'kind': 'load'}}}}
tk = T.tasks(V, 23200000, 1)
for t in tk[:6]:
    t0 = time.time(); r = T.run(t)
    print(r['name'], r['dir'], f'{time.time()-t0:.0f}s', 'succ', r['success'], 'v17', r['v17_success'], 'strict', r['strict_hold'], 'head', r['heading_ok'], 'prot', r['protective_stop'],
          'turn_s', r['turn_s'], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r['m18'].items()}, [k for k, v in (r['strict_checks'] or {}).items() if not v])
