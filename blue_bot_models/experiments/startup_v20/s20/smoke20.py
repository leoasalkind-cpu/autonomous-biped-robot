import sys, time, json
sys.path.insert(0, '.')
import common20 as C20, run20
c = {'P0': {'parent': 't17p50', 'blend': 'B0'}, 'B2': {'parent': 't17p50', 'blend': 'B2'}}
T = run20.tasks(c, 'DEV', 1, stresses=('fwd_lag',), fams=('TT',), orders=('LR',))[:2]
for t in T:
    t0 = time.time(); r = run20.run_sequence(t)
    print(t['name'], 'wall %.1f' % (time.time() - t0), 'completed', r['completed'], r['first_fail'], 'phys', r['phys'])
    for s in r['starts']:
        print('  ', {k: s[k] for k in ('label', 'pitch_max', 'pitch_min', 'rate_max', 'tilt_max', 'first_step_t', 'useful_t', 'prog_3', 'prog_6', 'stop', 'stop_t', 'tgt_jump_max_deg', 'tgt_jump_t')})
