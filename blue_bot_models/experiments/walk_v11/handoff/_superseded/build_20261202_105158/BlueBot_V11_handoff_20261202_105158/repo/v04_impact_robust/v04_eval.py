"""V04 evaluation (SIMULATION ONLY). v03_eval's 13 cells / episode loop (ss10m_exp/ss_eval.run_episode, identical seeds
for every policy) + the PHYSICS-RATE touchdown monitor used in training (touchdown.TouchdownMonitor, read-only spy):

  per episode   touchdowns, hard landings (> 2.5 BW filtered), peak list, double support < 30 ms, cadence
  per policy    unsafe (all / stress / stiff_slow / stiff_only / slow_only / early <= 2 s / late), broke (3 BW stop) rate,
                hard landings per touchdown, peak force median / p90 / p99 / max, DS median, share DS < 30 ms,
                startup stops + pitch, first-step success, slip, edge, speed, step length, cadence, 1 m success + time
  paired        95 % CI of (A - B) on identical (cell, seed) episodes

Seed sets (NEW; disjoint from every earlier set: SS10M 1.7-1.9M, V03 2.1-2.6M, V04 diagnosis 2.70-2.71M):
  V04_DEV 3.10M     every 50k checkpoint during training (guard + development ranking)
  V04_SELECT 3.30M  post-training candidate selection
  V04_FINAL 3.60M   LOCKED: evaluated once, after the candidate is selected (v04_post.py writes results/FINAL_LOCK.json)
The 'Mean of empty slice' RuntimeWarning of V03 came from ss_eval.summarize's per-cell np.nanmean over two columns that
are NaN by design (stand_drift_mm outside the sequence cell, time_to_1m_s inside it); no aggregate, gate or selection
used them. It is silenced here for exactly that message.
"""
import math
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT), str(ROOT / 'juan_imitation'), str(ROOT / 'ss10m_exp'), str(ROOT / 'v03_balance_juan'), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ss_eval as E  # noqa: E402
import v03_eval as VE  # noqa: E402

CELLS = VE.CELLS
BASELINES = VE.BASELINES                 # goal_v2 (v2 ref), juan_zero_shot, juan_500k (juan ref); arch 'base'
SEEDS = {'V04_DEV': 3_100_000, 'V04_SELECT': 3_300_000, 'V04_FINAL': 3_600_000}
_LAST = {}


def seed_set(name, n):
    base = SEEDS[name]
    if not 0 < n <= 1000:
        raise ValueError(n)
    return {c: list(range(base + 1000 * i, base + 1000 * i + n)) for i, c in enumerate(CELLS)}


def _attach(env):
    from touchdown import TouchdownMonitor, foot_vz
    mon, ev, flag, vz = TouchdownMonitor(env.model.opt.timestep), [], [False], np.zeros(2)
    act, ff = env._actuate, env.foot_forces

    def actuate(a):
        flag[0] = True
        try:
            return act(a)
        finally:
            flag[0] = False

    def foot_forces():
        f = ff()
        if flag[0]:
            F = np.asarray(f, float) / env.weight
            ev.extend(mon.feed(F, foot_vz(env, F, vz)))
        return f
    env._actuate, env.foot_forces = actuate, foot_forces
    _LAST.update(mon=mon, ev=ev)


def run_episode(task):
    VE._install('base')
    make = E._make

    def make_spy(t):
        env, obs, cfg_d = make(t)
        _attach(env)
        return env, obs, cfg_d
    E._make = make_spy
    try:
        row = E.run_episode(task)
    finally:
        E._make = make
    ev = _LAST['ev'] + _LAST['mon'].flush()
    pk = [round(e['peak_bw'], 3) for e in ev]
    ds = [e['ds_ms'] for e in ev if e['ds_ms'] is not None]
    row.update({'td': float(len(ev)), 'hard25': float(sum(p > 2.5 for p in pk)), 'peaks': pk,
                'ds_lt30': float(sum(d < 30.0 for d in ds)), 'ds_n': float(len(ds)), 'ds_med_ms': float(np.median(ds)) if ds else float('nan'),
                'cadence_steps_s': row['steps'] / max(row['seconds'], 1e-6)})
    return row


def evaluate(policies, seeds, pool, cells=None, seconds_goal=32.0, seconds_seq=27.0):
    """policies {name: (policy dir | (zip, pkl), ref 'v2' | 'juan')} -> {name: {cell: [rows]}} on IDENTICAL seeds."""
    cells = cells or list(seeds)
    tasks = []
    for n, spec in policies.items():
        pol, ref = spec[0], spec[1]
        for c in cells:
            case, mass, stress, kind = CELLS[c]
            for s in seeds[c]:
                tasks.append(dict(tag=n, policy=pol, ref=ref, arch='base', case=case, mass=mass, stress=stress, task=kind, seed=s, cell=c,
                                  target=1.0, seconds=seconds_seq if kind == 'sequence' else seconds_goal))
    rows = pool.map(run_episode, tasks, chunksize=1)
    return {n: {c: sorted([r for r in rows if r['tag'] == n and r['cell'] == c], key=lambda r: r['seed']) for c in cells} for n in policies}


def summarize(res):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Mean of empty slice', category=RuntimeWarning)
        S = VE.summarize({n: {c: [{k: v for k, v in r.items() if k != 'peaks'} for r in rows] for c, rows in by.items()} for n, by in res.items()})
    for n, by in res.items():
        allr = [r for rows in by.values() for r in rows]
        goal = [r for c, rows in by.items() if CELLS[c][3] == 'goal' for r in rows]
        pk = np.array([p for r in allr for p in r['peaks']]) if allr else np.zeros(0)
        td = sum(r['td'] for r in allr)
        S[n].update({'touchdowns': float(td), 'hard25_per_td': sum(r['hard25'] for r in allr) / max(td, 1),
                     'hard25_eps': float(np.mean([r['hard25'] > 0 for r in allr])),
                     'peak_med_bw': float(np.median(pk)) if pk.size else float('nan'),
                     'peak_p90_bw': float(np.percentile(pk, 90)) if pk.size else float('nan'),
                     'peak_p99_bw': float(np.percentile(pk, 99)) if pk.size else float('nan'),
                     'peak_max_bw': float(pk.max()) if pk.size else float('nan'),
                     'ds_med_ms': float(np.nanmedian([r['ds_med_ms'] for r in allr])),
                     'ds_lt30_frac': sum(r['ds_lt30'] for r in allr) / max(sum(r['ds_n'] for r in allr), 1),
                     'cadence_steps_s': float(np.mean([r['cadence_steps_s'] for r in goal])) if goal else float('nan')})
        for c, rows in by.items():
            t = sum(r['td'] for r in rows)
            S[n]['cells'][c]['hard25_per_td'] = sum(r['hard25'] for r in rows) / max(t, 1)
    return S


def paired(res, a, b, key='unsafe', cells=None):
    """mean and 95 % CI of (a - b) over identical (cell, seed) episodes."""
    d = []
    for c in (cells or res[a]):
        ra, rb = {r['seed']: r for r in res[a][c]}, {r['seed']: r for r in res[b][c]}
        d += [float(ra[s][key]) - float(rb[s][key]) for s in ra if s in rb]
    d = np.array(d, float)
    if d.size < 2:
        return {'mean': float('nan'), 'lo': float('nan'), 'hi': float('nan'), 'n': int(d.size)}
    h = 1.96 * d.std(ddof=1) / math.sqrt(d.size)
    return {'mean': float(d.mean()), 'lo': float(d.mean() - h), 'hi': float(d.mean() + h), 'n': int(d.size)}


def v04_score(s):
    """RANKING ONLY (guards and gates use explicit thresholds): ss_eval.safety_score (unsafe x4, worst cell, startup,
    1 m success, time, slip) - 2 x stiff/slow unsafe - 1 x late unsafe - 10 x hard landings per touchdown - 2 x broke rate."""
    return E.safety_score(s) - 2.0 * s.get('unsafe_stiff_slow', 0.0) - 1.0 * s.get('unsafe_late', 0.0) - 10.0 * s.get('hard25_per_td', 0.0) - 2.0 * s.get('broke_rate', 0.0)


def advance_decision(cand, v2, j500, parent, ci_v2, ci_j500):
    """V05 (speed optimisation) eligibility on the LOCKED set. Fixed thresholds; never relaxed to pass.
    ci_*: paired 95 % CI of (candidate - baseline) all-cell unsafe on the same episodes."""
    c = {
        # promotion rule: not substantially less safe than Goal V2
        'unsafe_all <= Goal V2 + 0.02': cand['unsafe_all'] <= v2['unsafe_all'] + 0.02,
        'paired CI upper (cand - Goal V2) <= +0.04': ci_v2['hi'] <= 0.04,
        'stiff/slow unsafe <= Goal V2 + 0.05': cand['unsafe_stiff_slow'] <= v2['unsafe_stiff_slow'] + 0.05,
        # clear, meaningful improvement over the faster Juan gait
        'significantly safer than Juan 500K (paired CI upper < 0)': ci_j500['hi'] < 0.0,
        'stiff/slow unsafe <= Juan 500K - 0.15': cand['unsafe_stiff_slow'] <= j500['unsafe_stiff_slow'] - 0.15,
        # impacts
        '3 BW stops (broke) <= 0.02 of episodes': cand['broke_rate'] <= 0.02,
        'hard landings (> 2.5 BW) <= 1.0 % of touchdowns': cand['hard25_per_td'] <= 0.010,
        # startup and late walking
        'startup failures <= best baseline + 0.01': cand['unsafe_early'] <= min(v2['unsafe_early'], j500['unsafe_early']) + 0.01,
        'late failures <= best baseline + 0.01': cand['unsafe_late'] <= min(v2['unsafe_late'], j500['unsafe_late']) + 0.01,
        # still walks (anti-exploit: no standing still, no shuffling)
        'forward >= 0.9 x Goal V2': cand['forward_m'] >= 0.9 * v2['forward_m'],
        '1 m success >= Goal V2 - 0.05': cand['reached_1m'] >= v2['reached_1m'] - 0.05,
        'first-step success >= Goal V2 - 0.05': cand['first_step_success'] >= v2['first_step_success'] - 0.05,
        'cadence >= 0.8 x parent': cand['cadence_steps_s'] >= 0.8 * parent['cadence_steps_s'],
    }
    return all(c.values()), c
