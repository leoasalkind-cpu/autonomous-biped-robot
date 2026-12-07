import sys, math, json
sys.path.insert(0, '/Users/leo/Downloads/BlueBot_models_20261123/experiments/turn_in_place_v1/tip')
import numpy as np, tip_sim as T
from blue_bot_rl.v2.reference import leg_ik, leg_fk
import multiprocessing as mp

def run(a):
    cell, seed, d_mm, ramp = a
    p = T.TurnPlant(cell, seed)
    home = p.env.home_joint.copy()
    f0, z0 = leg_fk(home[1], home[2])
    y0 = p.yaw_true; S0 = p.sim_state(); xy0 = S0['xy'].copy(); feet0 = S0['feet_xy'].copy(); slip0 = S0['slip_m'].copy()
    res = []
    for k in range(int((ramp + 1.0) / p.dt)):
        t = k * p.dt
        s = min(t / ramp, 1.0); s = s*s*(3-2*s)
        q = home.copy()
        for leg, (ip, ik, ia) in enumerate(((1, 2, 3), (5, 6, 7))):
            dx = (+1 if leg == 1 else -1) * d_mm / 1000 * s      # RIGHT forward, LEFT back
            h, kn = leg_ik(f0 + dx, z0)
            q[ip], q[ik], q[ia] = h, kn, home[ia] - ((h + kn) - (home[ip] + home[ik]))
        a = (q - home) / 0.25
        p.step({'cmd': 0.0, 'amp': 0.0, 'action': np.clip(a, -1, 1)})
        p.env.command.heading_target = p.env.yaw()
        if p.done: return dict(cell=cell, d=d_mm, fail=p.reason)
    S = p.sim_state()
    return dict(cell=cell, seed=seed, d_mm=d_mm, ramp=ramp, yaw_deg=round(math.degrees(p.yaw_true - y0), 2),
                ideal_deg=round(math.degrees(2 * d_mm / 1000 / 0.131), 2),
                feet_move_mm=[round(1000*float(np.linalg.norm(S['feet_xy'][i]-feet0[i])),1) for i in (0,1)],
                torso_mm=round(1000*float(np.linalg.norm(S['xy']-xy0)),1), fail=None)

if __name__ == '__main__':
    tasks = [(c, 13_000_001, d, r) for c in ('nominal', 'rand', 'grip_low', 'grip_high', 'soft') for d in (4, 8, 15) for r in (0.6,)]
    with mp.get_context('spawn').Pool(7) as pool:
        for r in pool.imap(run, tasks):
            print(json.dumps(r), flush=True)
