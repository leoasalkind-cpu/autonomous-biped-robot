"""DEV probe (SIMULATION ONLY): which Pi-side steering input makes the frozen walker yaw while walking?
M_none: straight; M_head: rotate the walker's heading target at the arc rate (v/R); M_diff: differential stride turn_s;
M_both. Walk ~0.25 m from HOLD_HOME on TIP_DEV seeds; report mean yaw rate over the cruise window and the path."""
import json, math, sys
from pathlib import Path
import numpy as np
EXP = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXP.parent / 'turn_in_place_v1' / 'tip'))
import tip_sim as SIM
from sas_controller import StopAndStandV1, I_YAWERR

def run(cell, seed, R, mode, ts=0.0, dist=0.25, sign=1):
    p = SIM.TurnPlant(cell, seed)
    c = StopAndStandV1()
    c.begin(p.obs, p.yaw())
    dt = p.dt
    out_tr = []
    t_cmd = 1.0
    started = False
    s_odo, yaw0i, anchor = 0.0, None, None
    for k in range(int(25 / dt)):
        t = p.env.episode.t
        if not started and t >= t_cmd:
            c.move_forward(dist, command_id='F'); started = True
        req = c.pre_tick(dt)
        if req.get('reset_clock') and sign < 0:
            req['phase0'] = 0.5
        req['turn_anchor'] = bool(req.get('reset_clock'))
        obs = p.apply_reset(req)
        if req.get('reset_clock'):
            yaw0i = p.yaw()
        h = sign * s_odo / R if mode in ('head', 'both') and yaw0i is not None else 0.0
        if yaw0i is not None:
            obs = obs.copy()
            e = SIM.wrap(p.yaw() - (yaw0i + h))
            obs[I_YAWERR] = [math.sin(e), math.cos(e)]
        out = c.tick(obs, p.yaw(), dt)
        s_odo = c.est
        out = dict(out)
        if mode in ('diff', 'both') and c.mode != c.STANDING:
            out['turn_s'] = sign * ts
        if yaw0i is not None:
            out['heading_rel'] = SIM.math.radians(0) + (p.yaw_true - p.anchor)  # guard follows truth: probe only, never trips
        p.step(out)
        S = p.sim_state()
        out_tr.append((p.env.episode.t, S['xy'][0], S['xy'][1], S['yaw_u'], c.mode, s_odo))
        if p.done:
            return {'unsafe': p.reason, 'tr': out_tr}
        if started and c.mode == c.STANDING and p.env.episode.t > t_cmd + 2:
            break
    return {'unsafe': '', 'tr': out_tr}

def summarize(r):
    tr = np.array([(a, b, c_, d, f) for a, b, c_, d, e, f in r['tr']])
    modes = [e for *_, e, f in r['tr']]
    i0 = next(i for i, m in enumerate(modes) if m == 'walking')
    T, X, Y, Yw = tr[:, 0], tr[:, 1], tr[:, 2], tr[:, 3]
    y0 = Yw[i0]; Rm = np.array([[math.cos(y0), math.sin(y0)], [-math.sin(y0), math.cos(y0)]])
    P = (Rm @ np.vstack([X - X[i0], Y - Y[i0]])).T
    cr = [i for i in range(i0, len(T)) if T[i] - T[i0] > 2.0 and modes[i] == 'walking']
    rate = float(np.degrees((Yw[cr[-1]] - Yw[cr[0]]) / (T[cr[-1]] - T[cr[0]]))) if len(cr) > 10 else float('nan')
    return {'yaw_total_deg': float(np.degrees(Yw[-1] - y0)), 'cruise_rate_dps': rate, 'end_xy_mm': (1000 * P[-1]).round(1).tolist(), 'unsafe': r['unsafe']}

if __name__ == '__main__':
    cases = [('none', 0), ('head', 0), ('diff', 0.01), ('diff', 0.02), ('both', 0.02)]
    res = {}
    seeds = [(c, next(s for s in SIM.seed_list('TIP_DEV', c, 10, 900) if SIM.TurnPlant(c, s).standable)) for c in ('nominal', 'rand')]
    for cell, seed in seeds:
        for sg in (1, -1):
            for mode, ts in cases:
                r = summarize(run(cell, seed, 0.2, mode, ts, sign=sg))
                key = f'{cell}/{"L" if sg > 0 else "R"}/{mode}/{ts}'
                res[key] = r
                print(key, r, flush=True)
    (EXP / 'results' / 'dev_steer_probe.json').write_text(json.dumps(res, indent=1))
