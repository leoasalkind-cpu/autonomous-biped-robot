"""Onset analysis: physical Goal V2 (2 runs) vs simulated Goal V2 (matched start + 96-episode ensemble), t = 0 at the first walking tick.

Signals compared at the robot's own sample times:
  pitch, roll           100 Hz IMU samples (robot) vs sim gravity pitch/roll at the same instants
  gyro x/y/z            100 Hz IMU samples
  q_cmd (8)             50 Hz ticks (identical tick clock in sim)
  track (8)             at every robot joint read: measured angle - the last command sent before that read; sim: true angle at the
                        same instant - the sim's last command (includes the normal servo response in both)
Divergence for a signal = first time from which BOTH robot runs are outside the sim ensemble's p05..p95 band on the SAME side for
>= HOLD s (pitch/gyro) or for 3 consecutive samples (commands, reads). The matched-start sim is reported alongside.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phys as P  # noqa: E402

J = P.JOINTS
LO, HI = 5, 95
HOLD = 0.04


def load_sim():
    return json.loads((HERE / 'results' / 'sim_traces.json').read_text())


def sim_at(o, t, key, j=None):
    """sim fine-trace value at times t (nan after the sim episode ended)."""
    f = o['fine']
    tf = np.asarray(f['t'])
    v = np.asarray(f[key], float)
    if j is not None:
        v = v[:, j]
    out = np.interp(t, tf, v)
    out[(t > tf[-1]) | (t < tf[0])] = np.nan
    return out


def sim_cmd_at(o, t, j):
    """the last sim command sent at or before t."""
    tt = np.asarray(o['tick']['t'])
    qc = np.asarray(o['tick']['q_cmd'])[:, j]
    i = np.searchsorted(tt, t + 1e-9) - 1
    out = np.where(i >= 0, qc[np.clip(i, 0, None)], np.nan)
    out[t > tt[-1] + 0.02] = np.nan
    return out


def phys_cmd_at(T, t, j):
    i = np.searchsorted(T['t'], t + 1e-9) - 1
    return np.where(i >= 0, T['q_cmd'][np.clip(i, 0, None), j], np.nan)


def band(vals):
    v = np.asarray(vals)
    with np.errstate(all='ignore'):
        return np.nanpercentile(v, LO, axis=0), np.nanmedian(v, axis=0), np.nanpercentile(v, HI, axis=0)


def onset(t, sides_per_run, need):
    """sides_per_run: list of arrays in {-1,0,+1} (outside band below/above). First t from which every run is on the same nonzero side
    for `need` consecutive samples (common grid)."""
    s = np.array(sides_per_run)
    same = (s[0] != 0) & np.all(s == s[0], axis=0)
    run = 0
    for i, ok in enumerate(same):
        run = run + 1 if ok else 0
        if run >= need:
            return float(t[i - need + 1]), int(s[0][i - need + 1])
    return None, 0


def side(x, lo, hi):
    return np.where(x > hi, 1, np.where(x < lo, -1, 0))


def compute():
    runs = [P.load(n) for n in P.RUNS]
    S = load_sim()
    ens = S['ensemble']
    res = {'signals': {}}
    grid = np.round(np.arange(0.0, 0.70, 0.01), 3)          # 100 Hz common grid (IMU rate)
    # ---- attitude / gyro (interp robot IMU onto the 10 ms grid; robot samples are ~10 ms apart)
    for key, comp in (('pitch', None), ('roll', None), ('gyro_x', 0), ('gyro_y', 1), ('gyro_z', 2)):
        sk = 'gyro' if comp is not None else key
        ev = [sim_at(o, grid, sk, comp) for o in ens]
        lo, med, hi = band(ev)
        sides, phys = [], []
        for r in runs:
            I = r['imu']
            v = I[sk][:, comp] if comp is not None else I[key]
            pv = np.interp(grid, I['t'], v)
            pv[grid > I['t'][-1]] = np.nan
            phys.append(pv)
            sides.append(side(pv, lo, hi))
        t_on, sgn = onset(grid, sides, int(round(HOLD / 0.01)))
        res['signals'][key] = {'onset_s': t_on, 'side': sgn, 'grid': grid.tolist(), 'ens_lo': lo.tolist(), 'ens_med': med.tolist(),
                               'ens_hi': hi.tolist(), 'phys': [p.tolist() for p in phys],
                               'matched': [sim_at(S['matched'][r['name']], grid, sk, comp).tolist() for r in runs]}
    # ---- commands on the 50 Hz tick grid
    tg = np.round(np.arange(0.0, 0.66, 0.02), 3)
    for j in range(8):
        ev = [sim_cmd_at(o, tg, j) for o in ens]
        lo, med, hi = band(ev)
        phys = [phys_cmd_at(r['ticks'], tg, j) for r in runs]
        for p, r in zip(phys, runs):
            p[tg > r['ticks']['t'][-1]] = np.nan
        t_on, sgn = onset(tg, [side(p, lo, hi) for p in phys], 3)
        res['signals'][f'cmd_{J[j]}'] = {'onset_s': t_on, 'side': sgn, 'grid': tg.tolist(), 'ens_lo': lo.tolist(), 'ens_med': med.tolist(),
                                         'ens_hi': hi.tolist(), 'phys': [p.tolist() for p in phys],
                                         'matched': [sim_cmd_at(S['matched'][r['name']], tg, j).tolist() for r in runs]}
    # ---- tracking at the robot's read instants (each run's own instants); band from the sim at those instants
    for j in range(8):
        per = []
        for r in runs:
            rd = r['reads'][J[j]]
            tr, qm = rd[:, 0], rd[:, 1]
            keep = tr >= 0
            tr, qm = tr[keep], qm[keep]
            err = qm - phys_cmd_at(r['ticks'], tr, j)
            ev = [sim_at(o, tr, 'q', j) - sim_cmd_at(o, tr, j) for o in ens]
            lo, med, hi = band(ev)
            mo = S['matched'][r['name']]
            per.append({'t': tr, 'err': err, 'lo': lo, 'med': med, 'hi': hi, 'side': side(err, lo, hi),
                        'matched': sim_at(mo, tr, 'q', j) - sim_cmd_at(mo, tr, j), 'meas': qm,
                        'sim_meas_matched': sim_at(mo, tr, 'q', j)})
        # reads are at different instants per run: onset = later of each run's first 2-consecutive-outside streak on a common side
        firsts = []
        for p in per:
            s, t = p['side'], p['t']
            f = None
            for i in range(1, len(s)):
                if s[i] != 0 and s[i] == s[i - 1]:
                    f = (float(t[i - 1]), int(s[i]))
                    break
            firsts.append(f)
        ok = all(firsts) and len({f[1] for f in firsts}) == 1
        res['signals'][f'track_{J[j]}'] = {'onset_s': max(f[0] for f in firsts) if ok else None, 'side': firsts[0][1] if ok else 0,
                                           'per_run_first': firsts,
                                           'runs': [{k: np.asarray(v).tolist() for k, v in p.items()} for p in per]}
    res['meta'] = [r['meta'] for r in runs]
    res['matched_info'] = {n: {k: o[k] for k in ('floor_tilt_deg', 'start_pitch_roll_sim', 'start_q_minus_home_deg', 'stop', 'stop_t', 'mass_kg')}
                           for n, o in S['matched'].items()}
    st = [o['stop_t'] for o in ens if o['stop']]
    res['ensemble_info'] = {'n': len(ens), 'stops_by_1p5s': len(st), 'stop_t': st,
                            'stops_by_0p8s': sum(1 for x in st if x <= 0.8)}
    return res, runs, S


if __name__ == '__main__':
    res, runs, S = compute()
    for k, v in res['signals'].items():
        extra = f" per-run {v['per_run_first']}" if 'per_run_first' in v else ''
        print(f"{k:18s} onset {v['onset_s']}  side {v['side']:+d}{extra}")
    print(json.dumps(res['matched_info'], default=float))
    print(json.dumps(res['ensemble_info'], default=float))
