#!/usr/bin/env python3
"""turn_90_v1 post-training review of P90 / C90 (SIMULATION ONLY, evaluation only; T90_DEV seeds; T90_FINAL never read; nothing trains).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/review_runs.py replay --branch P90
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/review_runs.py reward --branch P90
REPLAY (matched T90_DEV pairs, offset 600; +-90 n=20, +-45 / +-15 n=10): every checkpoint runs the SAME (cell, seed, angle) in the
  same worker. On +-90 the step-0 episode records every learner input x (the policy sees exactly what the controller fed it) and the
  trained checkpoints' residuals are computed on those identical x (open loop: pure weight change, same states). Each trained
  episode is then compared tick by tick with step 0 (closed loop: where the trajectories first separate, in which phase, and whether
  the outcome changed). Step 0 is run twice on the first seed of each cell to confirm the simulator is deterministic.
REWARD (T90_TRAIN seeds from worker ids 33-39, never used by training, which ran workers 0-6): the training environment itself,
  deterministic actions, step 0 vs a trained checkpoint: return split into per-tick shaping and the terminal term, by outcome.
OUTPUT results/review/<branch>_replay.json (+ _rows.json), results/review/<branch>_reward.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402

OUT = C.RESULTS / 'review'
CKPTS = {'P90': {'step0': 'p90_0k', 'raw_best': 'p90_200k', 'nearest_eligible': 'p90_100k', 'final': 'p90_3000k'},
         'C90': {'step0': 'c90_0k', 'raw_best': 'c90_700k', 'nearest_eligible': 'c90_300k', 'final': 'c90_2000k'}}
OFFSET, N90, NREG = 600, 20, 10


def npz_of(branch, ck):
    return str(C.EXP / 'runs' / branch / 'checkpoints' / f'{ck}.actor.npz')


# ------------------------------------------------------------------------------------------------ replay worker
def _worker(task):
    import t90_dispatch  # noqa: F401
    import controllers_v2  # noqa: F401
    import motion_trace as MT
    import t90_train as TR
    try:
        return _run_pair(task, MT, TR)
    except Exception as ex:
        import traceback
        return {'pair': (task['cell'], task['seed'], task['angle_deg']), 'error': repr(ex), 'tb': traceback.format_exc()}


def _run_pair(task, MT, TR):
    B = TR.Branch(task['branch'])
    P = B.P
    loader = 'load_arc_policy' if B.kind == 'arc' else 'load_turn_policy'
    cur = {}
    base_rec = MT.Recorder

    class Rec(base_rec):
        def __init__(self):
            super().__init__()
            cur['rec'] = self
    calls = []

    class Logging:
        def __init__(self, inner):
            self.inner = inner

        def __call__(self, obs, feats, a_base):
            x = P.features(self.inner.walker, obs, feats, a_base)
            out = self.inner(obs, feats, a_base)
            calls.append((len(cur['rec'].rows), x.astype(np.float64), np.asarray(out, float).copy(), np.asarray(a_base, float).copy()))
            return out
    orig_load, orig_te = getattr(P, loader), C.traced_episode
    last = {}

    def te(t):
        r = orig_te(t)
        last['v'] = r
        return r
    MT.Recorder, C.traced_episode = Rec, te
    out = {'pair': (task['cell'], task['seed'], task['angle_deg']), 'rows': {}, 'open_loop': {}, 'closed_loop': {}}
    traces = {}
    try:
        names = list(task['ckpts'])
        if task.get('repeat0'):
            names = names + ['step0#repeat']
        for role in names:
            ck = task['ckpts'][role.split('#')[0]]
            record = task['record'] and role == 'step0'
            if record:
                setattr(P, loader, lambda p, _o=orig_load: Logging(_o(p)))
            t = dict(cand=B.cand(npz_of(task['branch'], ck), name=ck), cell=task['cell'], seed=task['seed'], angle_deg=task['angle_deg'],
                     post_hold_s=C.HOLD_S, sweep=abs(task['angle_deg']) == 90.0)
            row = C.diagnose(t)
            setattr(P, loader, orig_load)
            r0, rows = last['v']
            row.pop('heading_series', None)
            row['role'], row['ckpt'], row['branch'] = role, ck, task['branch']
            out['rows'][role] = row
            m = C.phase_marks(r0, rows, t['cand']) if rows else None
            traces[role] = (rows, m)
    finally:
        MT.Recorder, C.traced_episode = base_rec, orig_te
        setattr(P, loader, orig_load)
    rows0, m0 = traces['step0']
    if task.get('repeat0'):
        ra = traces['step0#repeat'][0]
        out['deterministic'] = len(ra) == len(rows0) and all(a['yaw'] == b['yaw'] and np.array_equal(a['target'], b['target'])
                                                             for a, b in zip(ra, rows0))
    ph = lambda i: C.phase_at(m0, i) if m0 else 'start'
    # open loop: identical recorded inputs -> residual of each trained checkpoint vs step 0
    if calls:
        X = np.stack([c[1] for c in calls])
        D0 = np.stack([c[2] for c in calls])
        AB = np.stack([c[3] for c in calls])
        phs = [ph(c[0]) for c in calls]
        pol0 = getattr(P, loader)(npz_of(task['branch'], task['ckpts']['step0']))
        chk = np.stack([_resid(P, B.kind, pol0, x) for x in X[:20]])
        out['open_loop']['recompute_step0_maxdiff'] = float(np.abs(chk - D0[:20]).max())
        for role, ck in task['ckpts'].items():
            if role == 'step0':
                continue
            pol = getattr(P, loader)(npz_of(task['branch'], ck))
            Dk = np.stack([_resid(P, B.kind, pol, x) for x in X])
            dd = Dk - D0
            o = {}
            for p in C.PHASES + ('all',):
                sel = np.array([(q == p) or p == 'all' for q in phs])
                if not sel.any():
                    continue
                o[p] = {'calls': int(sel.sum()), 'mean_abs_diff': float(np.abs(dd[sel]).mean()), 'max_abs_diff': float(np.abs(dd[sel]).max()),
                        'p95_abs_diff': float(np.quantile(np.abs(dd[sel]), 0.95)), 'mean_abs_step0_resid': float(np.abs(D0[sel]).mean()),
                        'mean_abs_trained_resid': float(np.abs(Dk[sel]).mean()), 'mean_abs_scripted': float(np.abs(AB[sel]).mean()),
                        'frac_calls_any_channel_diff_gt_0p01': float((np.abs(dd[sel]).max(axis=1) > 0.01).mean()),
                        'per_channel_mean_abs_diff': np.abs(dd[sel]).mean(axis=0).round(5).tolist(),
                        'mean_signed_diff': dd[sel].mean(axis=0).round(5).tolist()}
            o['identical_inputs'] = int(len(X))
            out['open_loop'][role] = o
    # closed loop: where does each trained episode first separate from step 0?
    for role in task['ckpts']:
        if role == 'step0' or role not in traces:
            continue
        rk = traces[role][0]
        n = min(len(rk), len(rows0))
        i_t = next((i for i in range(n) if np.abs(np.asarray(rk[i]['target']) - np.asarray(rows0[i]['target'])).max() > 0.5), None)
        i_y = next((i for i in range(n) if abs(math.degrees(rk[i]['yaw'] - rows0[i]['yaw'])) > 1.0), None)
        t0 = rows0[m0['i0']]['t'] if m0 else 0.0
        out['closed_loop'][role] = {
            'first_joint_target_sep_0p5deg': None if i_t is None else {'t': rows0[i_t]['t'] - t0, 'phase': ph(i_t)},
            'first_heading_sep_1deg': None if i_y is None else {'t': rows0[i_y]['t'] - t0, 'phase': ph(i_y)},
            'len_step0': len(rows0), 'len_trained': len(rk)}
    return out


def _resid(P, kind, pol, x):
    m = pol.mean(x)
    return P.scale(m) if kind == 'arc' else P.K_LEARN * np.clip(m, -1.0, 1.0)


# ------------------------------------------------------------------------------------------------ replay driver
def replay(branch, workers):
    import multiprocessing as mp
    C.assert_blocks()
    ck = CKPTS[branch]
    C.book_dev('post-training review P90/C90', OFFSET, N90, [branch] + list(ck.values()), [90, 45, 15])
    tasks = []
    for A, n in ((90.0, N90), (45.0, NREG), (15.0, NREG)):
        for cl in C.CS.CELL_NAMES:
            for j, s in enumerate(C.seed_list('T90_DEV', cl, n, OFFSET)):
                for sg in (+1, -1):
                    tasks.append(dict(branch=branch, cell=cl, seed=s, angle_deg=sg * A, ckpts=ck, record=(A == 90.0),
                                      repeat0=(A == 90.0 and j == 0)))
    t0 = time.time()
    res = []
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1)):
            res.append(r)
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{branch}] {i + 1}/{len(tasks)} pairs, {time.time() - t0:.0f} s', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{branch}_replay_rows.json').write_text(json.dumps(res, default=float))
    s = summarise_replay(branch, res)
    s['wall_s'] = time.time() - t0
    (OUT / f'{branch}_replay.json').write_text(json.dumps(s, indent=1, default=float))
    return s


def summarise_replay(branch, res):
    errs = [r for r in res if 'error' in r]
    ok = [r for r in res if 'error' not in r]
    ck = CKPTS[branch]
    s = {'branch': branch, 'checkpoints': ck, 'dev_offset': OFFSET, 'n90': N90, 'nreg': NREG, 'errors': len(errs),
         'error_examples': [e['error'] for e in errs[:3]],
         'deterministic_repeats': [r['deterministic'] for r in ok if 'deterministic' in r], 'per_ckpt': {}, 'paired': {}, 'open_loop': {},
         'closed_loop': {}}
    for role in ck:
        for A in (90.0, 45.0, 15.0):
            rows = [r['rows'][role] for r in ok if abs(r['pair'][2]) == A and role in r['rows'] and 'error' not in r['rows'][role]]
            sm = C.summarise(rows)
            st = [r for r in rows if r.get('standable', True) and r['outcome'] != 'excluded']
            fw = {}
            for r in st:
                if r['outcome'] != 'success':
                    k = f"{r['outcome']}/{(r.get('first_wrong') or {}).get('phase', '?')}"
                    fw[k] = fw.get(k, 0) + 1
            mk = lambda key, f: C._q([r['marks'][key][f] for r in st if (r.get('marks') or {}).get(key)], 50)
            keys = ('n', 'success', 'success_rate', 'stops', 'stop_reasons', 'heading_miss', 'hold_fail', 'hold_fail_limits', 'no_hold',
                    'excluded_not_standable', 'turn_s_median', 'time_to_qualified_s_median', 'overshoot_p95_deg', 'heading_abs_err_p95_deg', 'heading_err_median_deg',
                    'hold_foot_slide_p95_mm', 'swept_area_cm2_p95', 'clearance_radius_p95_mm', 'footprint_err_p95_mm', 'reached_hold_within_3deg')
            s['per_ckpt'].setdefault(role, {})[f'{A:.0f}'] = {
                **{d: {k: sm[d].get(k) for k in keys if k in sm[d]} for d in ('left', 'right', 'both')},
                'first_wrong': fw,
                'median_at_brake': {f: mk('brake', f) for f in ('t', 'heading_deg', 'rate_dps', 'err_deg')},
                'median_at_hold': {f: mk('hold', f) for f in ('t', 'heading_deg', 'rate_dps', 'err_deg')}}
    for role in ck:
        if role == 'step0':
            continue
        for A in (90.0, 45.0, 15.0):
            tr = {}
            for r in ok:
                if abs(r['pair'][2]) != A:
                    continue
                a, b = r['rows'].get('step0'), r['rows'].get(role)
                if not a or not b or a['outcome'] == 'excluded':
                    continue
                k = f"{a['outcome']}->{b['outcome']}"
                tr[k] = tr.get(k, 0) + 1
            s['paired'].setdefault(role, {})[f'{A:.0f}'] = dict(sorted(tr.items(), key=lambda kv: -kv[1]))
        ol = [r['open_loop'][role] for r in ok if role in r.get('open_loop', {})]
        agg = {}
        for p in C.PHASES + ('all',):
            xs = [o[p] for o in ol if p in o]
            if not xs:
                continue
            w = np.array([x['calls'] for x in xs], float)
            agg[p] = {'episodes': len(xs), 'calls': int(w.sum()),
                      **{k: float(np.average([x[k] for x in xs], weights=w)) for k in
                         ('mean_abs_diff', 'mean_abs_step0_resid', 'mean_abs_trained_resid', 'mean_abs_scripted', 'frac_calls_any_channel_diff_gt_0p01')},
                      'max_abs_diff': float(max(x['max_abs_diff'] for x in xs)),
                      'per_channel_mean_abs_diff': np.average([x['per_channel_mean_abs_diff'] for x in xs], axis=0, weights=w).round(4).tolist(),
                      'mean_signed_diff': np.average([x['mean_signed_diff'] for x in xs], axis=0, weights=w).round(4).tolist()}
        s['open_loop'][role] = agg
        cl = [r['closed_loop'][role] for r in ok if role in r.get('closed_loop', {})]
        sep = {}
        for key in ('first_joint_target_sep_0p5deg', 'first_heading_sep_1deg'):
            ph, ts = {}, []
            for c in cl:
                v = c[key]
                p = 'never' if v is None else v['phase']
                ph[p] = ph.get(p, 0) + 1
                if v is not None:
                    ts.append(v['t'])
            sep[key] = {'phase_counts': ph, 't_median': C._q(ts, 50) if ts else None}
        s['closed_loop'][role] = sep
    s['open_loop_recompute_step0_maxdiff'] = max((r['open_loop'].get('recompute_step0_maxdiff', 0.0) for r in ok), default=None)
    return s


# ------------------------------------------------------------------------------------------------ reward audit
def _reward_worker(job):
    import t90_train as TR
    B = TR.Branch(job['branch'])
    P = B.P
    Env = B.env_cls()
    out = []
    for role, ck in job['ckpts'].items():
        pol = (P.load_arc_policy if B.kind == 'arc' else P.load_turn_policy)(npz_of(job['branch'], ck))
        env = Env(job['worker'])          # fresh env per policy -> the SAME episode sequence (seeds + angle deck) for every checkpoint
        for e in range(job['episodes']):
            obs, _ = env.reset()
            rs, n = [], 0
            while True:
                a = np.clip(pol.mean(obs[:P.N_ACTOR].astype(float)), -1.0, 1.0)
                obs, r, term, trunc, info = env.step(a)
                rs.append(float(r))
                n += 1
                if term or trunc:
                    break
            o = 'stop' if 'unsafe' in info else 'timeout' if info.get('timeout') else 'success' if info.get('success') else \
                'hold_not_success' if info.get('hold') else 'other'
            out.append({'role': role, 'ckpt': ck, 'worker': job['worker'], 'ep': e, 'A': env.A, 'cell': env.cell, 'outcome': o,
                        'unsafe': info.get('unsafe'), 'return': float(sum(rs)), 'shaping': float(sum(rs[:-1])), 'terminal': rs[-1],
                        'ticks': n, 'err_deg': info.get('err_deg'), 'slide_mm': info.get('hold_slide_mm')})
    return out


def reward(branch, workers, episodes):
    import multiprocessing as mp
    ck = {k: v for k, v in CKPTS[branch].items() if k in ('step0', 'raw_best', 'final')}
    jobs = [dict(branch=branch, worker=w, episodes=episodes, ckpts=ck) for w in range(33, 33 + workers)]
    t0 = time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        rows = [r for part in pool.map(_reward_worker, jobs) for r in part]
    res = {'branch': branch, 'checkpoints': ck, 'seeds': 'T90_TRAIN, worker ids 33-%d (training used 0-6)' % (32 + workers),
           'episodes_per_worker': episodes, 'wall_s': time.time() - t0, 'by': {}}
    for role in ck:
        for A in ('90', 'short'):
            rr = [r for r in rows if r['role'] == role and ((r['A'] >= 89) == (A == '90'))]
            g = {}
            for o in sorted({r['outcome'] for r in rr}):
                x = [r for r in rr if r['outcome'] == o]
                g[o] = {'n': len(x), 'return_mean': float(np.mean([r['return'] for r in x])), 'shaping_mean': float(np.mean([r['shaping'] for r in x])),
                        'terminal_mean': float(np.mean([r['terminal'] for r in x])), 'ticks_mean': float(np.mean([r['ticks'] for r in x])),
                        'shaping_per_tick': float(np.mean([r['shaping'] / max(r['ticks'] - 1, 1) for r in x]))}
            res['by'].setdefault(role, {})[A] = {'n': len(rr), 'return_mean': float(np.mean([r['return'] for r in rr])) if rr else None,
                                                 'outcomes': g}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'{branch}_reward.json').write_text(json.dumps(res, indent=1, default=float))
    (OUT / f'{branch}_reward_rows.json').write_text(json.dumps(rows, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['replay', 'reward', 'summarise'])
    ap.add_argument('--branch', required=True, choices=sorted(CKPTS))
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--episodes', type=int, default=6)
    a = ap.parse_args()
    if a.mode == 'replay':
        s = replay(a.branch, a.workers)
    elif a.mode == 'summarise':
        s = summarise_replay(a.branch, json.loads((OUT / f'{a.branch}_replay_rows.json').read_text()))
        (OUT / f'{a.branch}_replay.json').write_text(json.dumps(s, indent=1, default=float))
    else:
        s = reward(a.branch, a.workers, a.episodes)
    print(json.dumps(s, indent=1, default=float)[:6000])


if __name__ == '__main__':
    main()
