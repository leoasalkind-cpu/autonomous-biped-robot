import sys, json, math
sys.path.insert(0, '/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import numpy as np, tip_scenarios as S
def run(a):
    cell, seed, ang, rr = a
    r = S.run_episode(dict(cell=cell, seed=seed, angle_deg=ang, params={'reset_residual': rr}, post_hold_s=2.0), trace=True)
    tr = r['trace']; x = np.array(tr['x']); y = np.array(tr['y']); yaw0 = tr['yaw'][0]
    d = np.c_[x - x[0], y - y[0]]; f = np.array([math.cos(yaw0), math.sin(yaw0)])
    fwd = d @ f; lat = d @ np.array([-f[1], f[0]])
    return dict(cell=cell, seed=seed, ang=ang, rr=rr, unsafe=r['unsafe_reason'], err=round(r['heading_err_deg'], 2), over=round(r['overshoot_deg'],2),
                maxd=round(r['max_dist_mm']), fwd_end=round(1000*fwd[-1]), lat_end=round(1000*lat[-1]), turn_s=r["turn_s"], steps=r['steps'], slip=r["slip_turn_mm"])
if __name__ == '__main__':
    import multiprocessing as mp
    tasks = [(c, s, a, rr) for c in ('nominal', 'rand', 'grip_low', 'soft') for s in (13100001, 13100002) for a in (15.0, -15.0) for rr in ('walker', 'stand')]
    with mp.get_context('spawn').Pool(7) as pool:
        for r in pool.imap(run, tasks): print(json.dumps(r), flush=True)
