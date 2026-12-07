import sys, json, math
sys.path.insert(0, '/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import numpy as np, tip_scenarios as S, tip_sim as SIM
V = {'A_base15': {},
     'G_big': {'stroke_max_m': 0.022, 'pivot_s': 0.8, 'pivot_hold_s': 0.3},
     'H_big_fast': {'stroke_max_m': 0.022, 'pivot_s': 0.8, 'pivot_hold_s': 0.3, 'ramp_s': 0.6, 'reset_min_amp': 0.35, 'fade_s': 0.35, 'blend_s': 0.3},
     'I_big_fast_base': {'stroke_max_m': 0.022, 'pivot_s': 0.8, 'pivot_hold_s': 0.3, 'ramp_s': 0.6, 'reset_min_amp': 0.35, 'fade_s': 0.35, 'blend_s': 0.3, 'walker_mode': 'base'},
     'J_fast': {'ramp_s': 0.6, 'reset_min_amp': 0.35, 'fade_s': 0.35, 'blend_s': 0.3, 'pivot_hold_s': 0.3},
     'K_big_slowpivot': {'stroke_max_m': 0.022, 'pivot_s': 1.2, 'pivot_hold_s': 0.5}}
def run(a):
    cell, seed, ang, v = a
    r = S.run_episode(dict(cell=cell, seed=seed, angle_deg=ang, params=V[v], post_hold_s=2.0))
    return dict(cell=cell, seed=seed, ang=ang, v=v, standable=r['standable'], unsafe=r['unsafe_reason'], err=r['heading_err_deg'], over=r['overshoot_deg'],
                maxd=r['max_dist_mm'], turn_s=r['turn_s'], steps=r['steps'], slip=r['slip_turn_mm'])
if __name__ == '__main__':
    import multiprocessing as mp
    tasks = [(c, s, a, v) for c in ('nominal', 'rand', 'grip_low', 'grip_high', 'stiff_slow', 'soft') for s in SIM.seed_list('TIP_DEV', c, 3) for a in (15.0, -15.0) for v in V]
    with mp.get_context('spawn').Pool(7) as pool:
        rows = list(pool.imap_unordered(run, tasks))
    json.dump(rows, open('/private/tmp/claude-501/-Users-leo-Downloads-BlueBot-models-20261123/917c89c7-aa57-4d3e-a92a-7ca490b408ee/scratchpad/reset3.json', 'w'))
    print('non-standable', sum(not r['standable'] for r in rows), 'of', len(rows))
    for v in V:
        rs = [r for r in rows if r['v'] == v and r['standable']]
        ok = [r for r in rs if not r['unsafe']]
        f = lambda k, q: round(float(np.percentile([abs(r[k]) for r in ok], q)), 1) if ok else None
        print(v, 'n', len(rs), 'unsafe', [r['unsafe'] for r in rs if r['unsafe']], '| err p50/p95', f('err', 50), f('err', 95), '| over p95', f('over', 95),
              '| maxd p50/p95', f('maxd', 50), f('maxd', 95), '| turn_s p50', f('turn_s', 50), '| steps p50', f('steps', 50), '| slip p50', f('slip', 50))
