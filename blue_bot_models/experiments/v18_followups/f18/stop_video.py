"""Videos (v1 vs S_hybrid_res 3500k + frozen 0.8 s delay trigger) of left-swing stops, and per-tick slide traces of every failed left-swing stop."""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stop18 as S
OUT = Path(__file__).resolve().parents[1] / 'runs' / 'stop'
TRIG = {'kind': 'delay', 'delay_s': 0.8}
ARM = 'V18|res3500|delay0.8'

def _install():
    import torch as th
    th.set_num_threads(1)
    key = ('stop', ARM, S.CFG17)
    if key not in S.E17._W:
        env = S.TriggerStop(S.C17.cfg_d_stop(S.C17.load_config(S.CFG17), 'S_hybrid_res'), TRIG)
        S.C17.push_state(env)
        S.E17._W[key] = env

def walker():
    return {'name': 'V18', 'zip': S.ZIP['res3500'], 'parent_stem': S.C17.V13_STR, 'mode': 'hybrid', 'arm': ARM, 'cfg17': S.CFG17, 'run': 'S17', 'kind': 'selected',
            'label': 'S_hybrid_res 3500k + 0.8 s delay handoff'}

def vjob(j):
    _install()
    import video17_stop as VS
    return VS.job(j)

def probe(r):
    _install()
    import video17_stop as VS
    t = {**walker(), 'placement': r['placement'], 'seed': r['seed'], 'grip': r['grip'], 'mu': r['mu'], 'stop': r['stop_spec'], 'set': 'probe', 'cfg': str(S.C17.S15_ROOT / 'config_used.json')}
    out = VS.simulate(t)
    env = S.E17._W[('stop', ARM, S.CFG17)]
    P = [p for p in out['probe'] if 'slide_mm' in p]
    t0 = P[0]['t'] if P else None
    return {'seed': r['seed'], 'placement': r['placement'], 'grip': r['grip'], 'success': out['success'], 'req_t': out['req_t'], 'standing_t': out['standing_t'],
            'handoff_after_req_s': env.m17['handoff_after_req_s'], 'loads_at_handoff': env.x18['loads_at_handoff'], 'extra_steps': out['extra_steps'],
            'slide': [(round(p['t'] - t0, 2), round(p['slide_mm'][0], 2), round(p['slide_mm'][1], 2)) for p in P][::5]}

def main():
    R = [r for r in json.loads((OUT / 'fresh_rows.json').read_text()) if r['name'] == 'res3500|delay0.8' and r.get('swing_at_req') == 'left swing']
    fails = [r for r in R if not r['success']]; passes = [r for r in R if r['success']]
    med = np.median([max(r['x18']['foot_slide_mm']) for r in fails])
    f0 = sorted(fails, key=lambda r: abs(max(r['x18']['foot_slide_mm']) - med))[0]
    p0 = sorted(passes, key=lambda r: r['seed'])[0]
    c = S.C17
    jobs = []
    for tag, r in (('failed_left_swing', f0), ('passed_left_swing', p0)):
        ep = {'seed': r['seed'], 'placement': r['placement'], 'grip': r['grip'], 'mu': r['mu'], 'stop': r['stop_spec'], 'set': 'video', 'cfg': str(c.S15_ROOT / 'config_used.json')}
        W = [{'name': 'v1', 'zip': str(c.PKG / c.V13_STR) + '.zip', 'parent_stem': c.V13_STR, 'mode': 'parent', 'run': 'S17', 'kind': 'v1', 'label': 'v1 scripted stop'},
             {**walker(), 'expect': r}]
        jobs.append({'name': f'stop_{tag}_seed{r["seed"]}_{r["placement"]}_{r["grip"]}', 'run': 'S17', 'out': str(OUT / 'videos'), 'walkers': W, 'episode': ep})
    (OUT / 'videos').mkdir(exist_ok=True)
    P = S.E17.pool(8)
    rs = [P.apply_async(vjob, (j,)) for j in jobs]
    pr = P.map(probe, fails + passes[:8], chunksize=1)
    for r in rs:
        try: print('[video]', str(r.get(timeout=3600))[:200], flush=True)
        except Exception as ex: print('[video] FAILED', repr(ex)[:300], flush=True)
    P.close()
    (OUT / 'left_swing_probes.json').write_text(json.dumps(pr, default=float))
    print('done')
if __name__ == '__main__':
    main()
