import sys, math, json
sys.path.insert(0, '/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import numpy as np, tip_sim as T
from tip_reference import yaw_rate_to_v
from bluebot_portable import Controller
import multiprocessing as mp
W = '/Users/leo/Downloads/BlueBot_models_20261123/portable/v06b3a_300k'

def run(a):
    cell, seed, wdeg, resid = a
    p = T.TurnPlant(cell, seed)
    w = Controller(W)
    y0 = p.yaw_true; xy0 = p.sim_state()['xy'].copy()
    tw = 0.0; rec = []
    for k in range(int(6.0 / p.dt)):
        t = tw
        amp = min(1.0, t / 1.0); amp = amp*amp*(3-2*amp)
        a = w.act(p.obs, tw) if resid else np.zeros(8)
        p.env.command.heading_target = p.env.yaw()
        out = {'cmd': 0.0, 'amp': amp, 'action': a, 'turn_v': wdeg * amp}
        p.step(out); tw += p.dt
        if p.done: return dict(a=a[:4] if False else list(a[:0]), cell=cell, seed=seed, w=wdeg, resid=resid, fail=p.reason, t=tw)
        rec.append(p.yaw_true - y0)
    rec = np.degrees(rec)
    rate = (rec[-1] - rec[int(2.0/p.dt)]) / 4.0
    d = float(np.linalg.norm(p.sim_state()['xy'] - xy0))
    return dict(cell=cell, seed=seed, w=wdeg, resid=resid, rate=round(float(rate),2), total=round(float(rec[-1]),1), disp_mm=round(1000*d,1), fail=None)

if __name__ == '__main__':
    tasks = [(c, s, w, r) for c in ('nominal', 'rand') for s in (13_000_001,) for w in (0.01, 0.02, 0.035, 0.05, -0.035) for r in (True, False)]
    with mp.get_context('spawn').Pool(7) as pool:
        for r in pool.imap(run, tasks):
            print(json.dumps(r), flush=True)
