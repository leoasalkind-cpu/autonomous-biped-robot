#!/usr/bin/env python3
"""C91 reward check BEFORE any PPO (SIMULATION ONLY; c90_0k policy frozen; nothing trains).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/reward_check.py equiv      # Env91 + old weights == Env90 reward
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/reward_check.py record     # T91_AUDIT episodes, components per tick
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/reward_check.py analyse    # rescore, checks, weight choice
RECORD: the C91 training environment (revised controller, 60/25/15 deck replaced by a fixed queue: every T91_AUDIT (cell, seed) at
  90 / 45 / 15 deg, left and right), the frozen c90_0k policy acting deterministically AND stochastically (its own log-std, as PPO
  samples): successes, heading misses, hold failures, protective stops before braking (early) and after braking began (late),
  timeouts if any. Every tick's reward components are stored, so any weights rescore the same episodes exactly.
CHECKS for a weight set (all with the total return AND the training discount gamma = 0.99):
  K1 ordering   success > hold failure > heading miss > timeout > protective stop (medians, and the worst success above the best
                failure of the other kinds at the same start where both exist: matched examples)
  K2 stop early at every tick of every non-stop episode, stopping now (the protective-stop penalty) must score below continuing to
                what actually happened (undiscounted: the rest of the return; discounted: the discounted rest)
  K3 wait longer adding k idle ticks (standing: the per-tick time cost) before HOLD_HOME, k up to 6 s (the settle cap), must never
                raise the score (discounted: postponing a negative terminal must not pay), and stalling to the timeout must score
                below finishing with any outcome
  K4 signal     at braking start, the discounted terminal gap success - heading miss vs the spread of the discounted shaping that
                follows (the quantity PPO's advantage sees)
OUTPUT results/reward_equiv.json, results/reward_audit_episodes.npz + _meta.json, results/reward_check.json
"""
import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t91_env as E  # noqa: E402

GAMMA = 0.99
DT = 0.02
IDLE_MAX = 300


def revised_spec():
    import t91_sim as M
    p = C.RESULTS / 'c91_controller.json'
    v = json.loads(p.read_text())['variant'] if p.exists() else {}
    return M.spec_for('C90', v), v


# ---------------------------------------------------------------------------------------------------- equivalence
def equiv(n=6):
    import t90_train as TR
    import t91_sim as M
    import arc_policy as AP
    B = TR.Branch('C90')
    pol = AP.load_arc_policy(str(C.STEP0['C90']) + '.actor.npz')
    Env90 = B.env_cls()
    e90 = Env90(39)                          # T90_TRAIN worker 39: never used by turn_90_v1 training (workers 0-6)
    out = []
    for _ in range(n):
        o, _ = e90.reset()
        q = [(e90.cell, e90.plant.seed, e90.A, 1.0 if e90.target > 0 else -1.0)]
        r90 = []
        while True:
            o, r, te, tr, inf = e90.step(np.clip(pol.mean(o[:AP.N_ACTOR].astype(float)), -1, 1))
            r90.append(r)
            if te or tr:
                break
        Env91 = E.make_env_cls(M.spec_for('C90', {}), E.W_OLD, block='T91_AUDIT')
        e91 = Env91(0, queue=q)
        o, _ = e91.reset()
        r91, comps = [], []
        while True:
            o, r, te, tr, inf = e91.step(np.clip(pol.mean(o[:AP.N_ACTOR].astype(float)), -1, 1))
            r91.append(r)
            comps.append(inf.get('comp'))
            if te or tr:
                term = inf['term']
                break
        resc = E.episode_rewards(E.W_OLD, comps, term)
        out.append({'episode': q[0], 'ticks': (len(r90), len(r91)), 'max_abs_reward_diff_env90_vs_env91': float(np.abs(np.array(r90) - np.array(r91)).max()) if len(r90) == len(r91) else None,
                    'max_abs_rescore_diff': float(np.abs(resc - np.array(r91)).max()), 'return_env90': float(sum(r90)), 'outcome': term['kind']})
    ok = all(x['max_abs_reward_diff_env90_vs_env91'] is not None and x['max_abs_reward_diff_env90_vs_env91'] < 1e-9 and x['max_abs_rescore_diff'] < 1e-9 for x in out)
    res = {'ok': ok, 'episodes': out}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    (C.RESULTS / 'reward_equiv.json').write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return res


# ---------------------------------------------------------------------------------------------------- record
def _rec(job):
    import arc_policy as AP
    spec, _ = revised_spec()
    Env91 = E.make_env_cls(spec, E.W_OLD, block='T91_AUDIT')
    pol = AP.load_arc_policy(str(C.STEP0['C90']) + '.actor.npz')
    std = np.exp(np.array(json.loads(job['log_std_json'])))
    rng = np.random.default_rng([C.SEEDS['T91_AUDIT'], job['worker'], 7])
    env = Env91(job['worker'], queue=list(job['queue']))
    out = []
    for ep in job['queue']:
        try:
            o, _ = env.reset()
        except StopIteration:
            break
        comps = []
        while True:
            m = pol.mean(o[:AP.N_ACTOR].astype(float))
            a = np.clip(m + (std * rng.normal(size=m.shape) if job['mode'] == 'stochastic' else 0.0), -1, 1)
            o, r, te, tr, inf = env.step(a)
            comps.append(inf.get('comp'))
            if te or tr:
                break
        term = inf['term']
        k = term['kind']
        if k == 'hold':
            cat = 'success' if term['success'] else ('heading_miss' if term['err_deg'] > C.HEAD_TOL_DEG else 'hold_fail')
        elif k == 'timeout':
            cat = 'timeout'
        else:
            cat = 'late_stop' if term.get('braking_started') else 'early_stop'
        arr = np.array([[c['prog'], c['path'], c['slip'], c['tilt'], c['act']] if c else [np.nan] * 5 for c in comps], np.float32)
        # the index of braking start (for K4): first tick the controller is stopping
        out.append({'cell': env.cell, 'seed': int(env.ep_seed), 'A': float(env.A), 'sign': float(1.0 if env.target > 0 else -1.0),
                    'mode': job['mode'], 'cat': cat, 'term': term, 'ticks': len(comps), 'comp': arr.tolist()})
    return out


def record(workers, n90, nreg):
    import multiprocessing as mp
    import zipfile
    import io
    import torch as th
    C.assert_blocks()
    C.assert_baseline_hardware()
    with zipfile.ZipFile(str(C.STEP0['C90']) + '.zip') as z:
        ls = th.load(io.BytesIO(z.read('policy.pth')), map_location='cpu')['log_std'].numpy().tolist()
    eps = [(cl, s, float(A), sg) for A, n in ((90, n90), (45, nreg), (15, nreg)) for cl in C.CS.CELL_NAMES
           for s in C.seed_list('T91_AUDIT', cl, n, 0) for sg in (+1.0, -1.0)]
    jobs = []
    for mode in ('deterministic', 'stochastic'):
        for w in range(workers):
            jobs.append({'worker': w + (0 if mode == 'deterministic' else 20), 'mode': mode, 'queue': eps[w::workers], 'log_std_json': json.dumps(ls)})
    t0 = time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        res = [r for part in pool.imap_unordered(_rec, jobs) for r in part]
    spec, v = revised_spec()
    meta = [{k: r[k] for k in ('cell', 'seed', 'A', 'sign', 'mode', 'cat', 'term', 'ticks')} for r in res]
    comp = {f'e{i}': np.array(r['comp'], np.float32) for i, r in enumerate(res)}
    np.savez_compressed(C.RESULTS / 'reward_audit_episodes.npz', **comp)
    (C.RESULTS / 'reward_audit_meta.json').write_text(json.dumps({'controller_variant': v, 'log_std': ls, 'wall_s': time.time() - t0,
                                                                  'episodes': meta}, default=float))
    cats = {}
    for m in meta:
        cats[(m['mode'], m['cat'])] = cats.get((m['mode'], m['cat']), 0) + 1
    print('recorded', len(meta), 'episodes in', round(time.time() - t0), 's', {f'{a}/{b}': n for (a, b), n in sorted(cats.items())})


# ---------------------------------------------------------------------------------------------------- rescoring
def load():
    meta = json.loads((C.RESULTS / 'reward_audit_meta.json').read_text())
    z = np.load(C.RESULTS / 'reward_audit_episodes.npz')
    eps = []
    for i, m in enumerate(meta['episodes']):
        a = z[f'e{i}']
        comps = [None if np.isnan(x[0]) else {'prog': float(x[0]), 'path': float(x[1]), 'slip': float(x[2]), 'tilt': float(x[3]), 'act': float(x[4])}
                 for x in a]
        eps.append({**m, 'comps': comps})
    return meta, eps


def disc_tail(r, g=GAMMA):
    """discounted return-to-go at every tick (vectorised)."""
    n = len(r)
    w = g ** np.arange(n)
    return np.cumsum((r * w)[::-1])[::-1] / w


def prep(eps):
    for e in eps:
        if '_A' in e:
            continue
        A = np.array([[np.nan] * 5 if c is None else [c['prog'], c['path'], c['slip'], c['tilt'], c['act']] for c in e['comps']], float)
        e['_A'], e['_nan'] = np.nan_to_num(A), np.isnan(A[:, 0])
    return eps


def rewards(W, e):
    A = e['_A']
    r = W['shaping'] * (W['prog'] * A[:, 0] - W['path'] * A[:, 1] - W['slip'] * A[:, 2] - W['tilt'] * A[:, 3] - W['act'] * A[:, 4] - W['time'])
    r[e['_nan']] = 0.0
    r[-1] += E.terminal_reward(W, e['term'])
    return r


ORDER = ['success', 'hold_fail', 'heading_miss', 'timeout', 'late_stop', 'early_stop']


def evaluate(W, eps, detail=True):
    G, G0, per = {}, {}, []
    k2 = {'undisc_violations': 0, 'disc_violations': 0, 'ticks_checked': 0, 'episodes_with_violation': {}, 'worst_margin_disc': float('inf'),
          'worst_margin_undisc': float('inf')}
    k3 = {'wait_violations_undisc': 0, 'wait_violations_disc': 0, 'stall_violations': 0, 'episodes_checked': 0, 'by_cat': {}}
    k4 = []
    idle = W['shaping'] * (-W['time'])                # a still robot: no progress, path, slip or tilt cost, no action
    for e in eps:
        r = rewards(W, e)
        gd = disc_tail(r)
        g = float(r.sum())
        G.setdefault(e['cat'], []).append(g)
        G0.setdefault(e['cat'], []).append(float(gd[0]))
        per.append((e, g, float(gd[0])))
        if e['cat'] not in ('early_stop', 'late_stop'):
            und = np.cumsum(r[::-1])[::-1]
            v_u, v_d = und - W['unsafe'], gd - W['unsafe']
            k2['ticks_checked'] += len(r)
            nu, nd = int((v_u <= 0).sum()), int((v_d <= 0).sum())
            k2['undisc_violations'] += nu
            k2['disc_violations'] += nd
            if nu or nd:
                k2['episodes_with_violation'][e['cat']] = k2['episodes_with_violation'].get(e['cat'], 0) + 1
            k2['worst_margin_disc'] = min(k2['worst_margin_disc'], float(v_d.min()))
            k2['worst_margin_undisc'] = min(k2['worst_margin_undisc'], float(v_u.min()))
        if e['term']['kind'] == 'hold':
            V = float(r[-1])                              # the HOLD_HOME tick (its shaping + the terminal)
            k3['episodes_checked'] += 1
            if idle > 1e-12:
                k3['wait_violations_undisc'] += 1
            ks = np.array([1, 10, 50, 100, 200, IDLE_MAX], float)
            dv = idle * (1 - GAMMA ** ks) / (1 - GAMMA) + (GAMMA ** ks - 1) * V
            if (dv > 1e-9).any():
                k3['wait_violations_disc'] += 1
                k3['by_cat'][e['cat']] = k3['by_cat'].get(e['cat'], 0) + 1
            remaining = max(int(round((10.0 + 30.0 + 0.8 * e['A'] - e['term']['t']) / DT)), 1)
            stall = idle * (1 - GAMMA ** remaining) / (1 - GAMMA) + GAMMA ** remaining * W['timeout']
            if stall >= V - 1e-9:
                k3['stall_violations'] += 1
            # counterfactual TIMEOUT of the same episode: identical up to the HOLD_HOME tick, then standing still until t_max
            g_to = float(r[:-1].sum()) + (V - E.terminal_reward(W, e['term'])) + idle * remaining + W['timeout']
            G.setdefault('timeout', []).append(g_to)
            per.append(({**e, 'cat': 'timeout'}, g_to, float('nan')))
            if abs(e['A']) == 90 and e['term'].get('brake_tick') is not None:
                k4.append((e, r))
    q = lambda v, p: float(np.percentile(v, p)) if v else None
    G0.setdefault('timeout', [])
    dist = {c: {'n': len(G.get(c, [])), 'G_p05': q(G.get(c, []), 5), 'G_median': q(G.get(c, []), 50), 'G_p95': q(G.get(c, []), 95),
                'G0disc_p05': q(G0.get(c, []), 5), 'G0disc_median': q(G0.get(c, []), 50), 'G0disc_p95': q(G0.get(c, []), 95)}
            for c in ORDER}
    present = [c for c in ORDER if dist[c]['n']]
    md = {c: dist[c]['G_median'] for c in present}
    stop_med = max([md[c] for c in ('late_stop', 'early_stop') if c in md], default=-float('inf'))
    conds = [md['success'] > md.get('hold_fail', -1e18), md['success'] > md.get('heading_miss', -1e18),
             min(md.get('hold_fail', 1e18), md.get('heading_miss', 1e18)) > md.get('timeout', -1e18), md.get('timeout', 1e18) > stop_med]
    k1 = {'order_required': 'success > hold failure and heading miss > timeout > protective stops (early and late stops are one class)',
          'medians': md, 'medians_ok': all(conds),
          'timeout_note': 'no episode timed out; every timeout here is the counterfactual of a recorded episode that reached HOLD_HOME '
                          '(same ticks up to HOLD_HOME, then standing still to t_max, then the timeout penalty)'}
    by = {}
    for e, g, g0 in per:
        by.setdefault((e['cell'], e['seed'], e['A'], e['sign']), []).append((e['cat'], g))
    STOPS, FAIL = {'late_stop', 'early_stop'}, {'hold_fail', 'heading_miss', 'timeout'}
    inv = tot = 0
    kinds = {}
    for v in by.values():
        for (c1, g1), (c2, g2) in itertools.combinations(v, 2):
            for (ca, ga), (cb, gb) in (((c1, g1), (c2, g2)), ((c2, g2), (c1, g1))):
                must = (ca == 'success' and cb in FAIL | STOPS) or (ca in FAIL and cb in STOPS) or (ca in ('hold_fail', 'heading_miss') and cb == 'timeout')
                if must:
                    tot += 1
                    if ga <= gb:
                        inv += 1
                        kinds[f'{ca}<={cb}'] = kinds.get(f'{ca}<={cb}', 0) + 1
    k1.update(matched_pairs_checked=tot, matched_pairs_where_better_outcome_scores_lower=inv, inversions_by_kind=kinds)
    k1['ok'] = k1['medians_ok'] and inv == 0
    k4r = None
    if k4:
        gaps, sh = [], []
        for e, r in k4:
            b = e['term']['brake_tick']
            n = len(r) - b
            gaps.append(GAMMA ** n)
            shap = r.copy()
            shap[-1] -= E.terminal_reward(W, e['term'])
            sh.append(float(disc_tail(shap)[b]))
        gap = (W['success'] + W['miss']) * float(np.median(gaps))
        k4r = {'discounted_success_minus_miss_terminal_gap_median': gap, 'braking_to_hold_ticks_median': float(np.median([len(r) - e['term']['brake_tick'] for e, r in k4])),
               'shaping_return_sd_from_braking': float(np.std(sh)), 'signal_to_spread': gap / max(float(np.std(sh)), 1e-9), 'episodes': len(k4)}
    ok = k1['ok'] and k2['undisc_violations'] == 0 and k2['disc_violations'] == 0 and k3['wait_violations_undisc'] == 0 and \
        k3['wait_violations_disc'] == 0 and k3['stall_violations'] == 0
    return {'ok': ok, 'distributions': dist, 'K1_ordering': k1, 'K2_stop_early': k2, 'K3_wait_longer': k3, 'K4_signal_at_braking': k4r}


def grid():
    """the old weights fail K1-K4 (results: 'old'); the grid keeps the parent's shaping terms (scaled), replaces the negative slide /
    drift terminal by a positive stillness bonus (hold_q), and varies the success bonus, stop penalty, time cost and path weight."""
    base = dict(E.W_OLD)
    for s, path, succ, unsafe, tm, hq in itertools.product((0.25, 0.1), (0.5, 0.25), (50.0, 100.0, 200.0), (-200.0, -300.0), (0.02, 0.05),
                                                           (0.0, 10.0, 20.0)):
        yield {**base, 'shaping': s, 'path': path, 'success': succ, 'unsafe': unsafe, 'timeout': -150.0, 'time': tm, 'slide_w': 0.0,
               'hold_drift': 0.0, 'hold_q': hq, 'miss': 0.0}


def analyse():
    meta, eps = load()
    prep(eps)
    old = evaluate(E.W_OLD, eps)
    rows = []
    for W in grid():
        ev = evaluate(W, eps)
        mag = max(abs(W['unsafe']), W['success'] + W['hold_bonus'] + W['hold_q'], abs(W['timeout']))
        rows.append({'W': W, 'ok': ev['ok'], 'magnitude': mag,
                     'k4_signal_to_spread': (ev['K4_signal_at_braking'] or {}).get('signal_to_spread'),
                     'k2_disc_violations': ev['K2_stop_early']['disc_violations'], 'k2_undisc_violations': ev['K2_stop_early']['undisc_violations'],
                     'k1_ok': ev['K1_ordering']['ok'], 'k1_inv': ev['K1_ordering']['matched_pairs_where_better_outcome_scores_lower'],
                     'k3_disc': ev['K3_wait_longer']['wait_violations_disc'], 'k3_stall': ev['K3_wait_longer']['stall_violations']})
    passing = [x for x in rows if x['ok'] and (x['k4_signal_to_spread'] or 0) >= 1.0]
    # choice rule (fixed before looking at the passing list): smallest largest-term magnitude (keeps the value scale and PPO's
    # advantage normalisation close to the parent's), then the larger shaping scale (denser guidance), then the larger K4 signal
    best = min(passing, key=lambda x: (x['magnitude'], -x['W']['shaping'], -(x['k4_signal_to_spread'] or 0))) if passing else None
    chosen = None if best is None else best['W']
    new = evaluate(chosen, eps) if chosen else None
    # matched examples: same start, different outcomes
    ex = []
    if chosen:
        by = {}
        for e in eps:
            by.setdefault((e['cell'], e['seed'], e['A'], e['sign']), []).append(e)
        for k, v in by.items():
            cats = {e['cat'] for e in v}
            if len(cats) > 1:
                ex.append({'start': {'cell': k[0], 'seed': k[1], 'angle_deg': k[2] * k[3]},
                           'runs': [{'mode': e['mode'], 'outcome': e['cat'], 'ticks': e['ticks'],
                                     'old_G': float(E.episode_rewards(E.W_OLD, e['comps'], e['term']).sum()),
                                     'old_G0disc': float(disc_tail(E.episode_rewards(E.W_OLD, e['comps'], e['term']))[0]),
                                     'new_G': float(E.episode_rewards(chosen, e['comps'], e['term']).sum()),
                                     'new_G0disc': float(disc_tail(E.episode_rewards(chosen, e['comps'], e['term']))[0])} for e in v]})
        ex = sorted(ex, key=lambda x: str(x['start']))[:8]
    res = {'gamma': GAMMA, 'episodes': len(eps), 'categories': {c: sum(e['cat'] == c for e in eps) for c in
                                                                  ('success', 'hold_fail', 'heading_miss', 'timeout', 'late_stop', 'early_stop')},
           'controller_variant': meta['controller_variant'], 'old_weights': E.W_OLD, 'old': old,
           'grid_size': len(rows), 'grid_passing': len(passing), 'choice_rule': 'all of K1-K3 pass with zero violations and K4 signal >= 1; '
           'then the smallest largest-term magnitude, then the larger shaping scale, then the larger K4 signal',
           'chosen_weights': chosen, 'new': new, 'matched_examples': ex,
           'passing_examples': [{'W': {k: x['W'][k] for k in ('shaping', 'path', 'success', 'unsafe', 'timeout', 'time', 'hold_q')},
                                 'magnitude': x['magnitude'], 'k4': x['k4_signal_to_spread']} for x in sorted(passing, key=lambda x: x['magnitude'])[:10]]}
    (C.RESULTS / 'reward_check.json').write_text(json.dumps(res, indent=1, default=float))
    print('old weights ok', old['ok'], 'K1', old['K1_ordering']['ok'], 'K2 viol', old['K2_stop_early']['undisc_violations'],
          old['K2_stop_early']['disc_violations'], 'K3', old['K3_wait_longer'], 'K4', old['K4_signal_at_braking'])
    print('grid passing', len(passing), '/', len(rows), 'chosen', chosen and {k: chosen[k] for k in ('shaping', 'path', 'success', 'unsafe', 'timeout', 'time', 'hold_q')})
    if new:
        print('new K2', new['K2_stop_early'], 'K3', new['K3_wait_longer'], 'K4', new['K4_signal_at_braking'])
        for c, d in new['distributions'].items():
            print(f"  {c:13s} n {d['n']:3d}  old G median {old['distributions'][c]['G_median']}  new G median {d['G_median']}  new G0disc median {d['G0disc_median']}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['equiv', 'record', 'analyse'])
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--n90', type=int, default=20)
    ap.add_argument('--nreg', type=int, default=10)
    a = ap.parse_args()
    if a.mode == 'equiv':
        equiv()
    elif a.mode == 'record':
        record(a.workers, a.n90, a.nreg)
    else:
        analyse()


if __name__ == '__main__':
    main()
