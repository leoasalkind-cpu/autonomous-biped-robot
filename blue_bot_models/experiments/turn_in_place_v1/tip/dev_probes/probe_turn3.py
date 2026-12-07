import sys, math, json
sys.path.insert(0, '/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import numpy as np, tip_sim as T
from bluebot_portable import Controller
import multiprocessing as mp
W = '/Users/leo/Downloads/BlueBot_models_20261123/portable/v06b3a_300k'

def run(a):
    cell, seed, s_mm, resid, width = a
    p = T.TurnPlant(cell, seed)
    p.tref.__init__(p.env.reference, ds_width=width); p.env._ref_targets = p.tref.targets
    w = Controller(W)
    y0 = p.yaw_true; S0 = p.sim_state(); xy0 = S0['xy'].copy()
    tw = 0.0; rec = []; dmax = 0
    for k in range(int(8.0 / p.dt)):
        amp = min(1.0, tw / 1.0); amp = amp*amp*(3-2*amp)
        a = w.act(p.obs, tw) if resid else np.zeros(8)
        p.env.command.heading_target = p.env.yaw()
        p.step({'cmd': 0.0, 'amp': amp, 'action': a, 'turn_s': s_mm / 1000})
        tw += p.dt
        if p.done: return dict(cell=cell, s=s_mm, resid=resid, wd=width, fail=p.reason, t=round(tw,2), yaw=round(math.degrees(p.yaw_true-y0),1))
        rec.append(p.yaw_true - y0); dmax = max(dmax, float(np.linalg.norm(p.sim_state()['xy'] - xy0)))
    rec = np.degrees(rec)
    rate = (rec[-1] - rec[int(2.0/p.dt)]) / 6.0
    S = p.sim_state()
    return dict(cell=cell, s=s_mm, resid=resid, wd=width, rate=round(float(rate),2), dmax_mm=round(1000*dmax,1), slip_mm=round(1000*float(S['slip_m'].sum()),0), fail=None)

if __name__ == '__main__':
    tasks = [(c, 13_000_001, s, r, wd) for c in ('nominal', 'rand') for s in (8, 15, -15, 25) for r in (True, False) for wd in (1.0, 2.0)]
    with mp.get_context('spawn').Pool(7) as pool:
        for r in pool.imap(run, tasks):
            print(json.dumps(r), flush=True)
