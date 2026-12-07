"""Gated policy selection (Goal V3.1). SIMULATION ONLY. Used by scripts/v31_select.py (after a run) and by
callbacks_goal31.GoalV31Gate (protected evaluation during a run).

Why (Goal V3 post-mortem, results/v31/GOAL_V3_POSTMORTEM.md): v3_select_goal.py chose checkpoint_1500k although Goal
V2 was far better, because
  * the baseline was evaluated but never a candidate (`min(cands, ...)` without 'baseline');
  * the key ranked "unsafe share" first: a policy that barely moves is rarely unsafe -> 1500k (0.24 m, 1.05 steps/s)
    beat 500k; the "collapse" penalty only entered the third, tie-break element, so it never mattered;
  * joint-limit violations were a tie-break weight (/50), not a failure;
  * np.nanmean dropped episodes without a stop phase and stop drift starts at 0.0, so an episode that fell before it
    could stop looked like PERFECT stopping (checkpoint_25000k: unsafe 100 %, stop drift 0.0 cm);
  * Goal V2 was evaluated with the gait gate OFF and the candidates with it ON (different conditions).

Here every policy - baseline included - is evaluated on the SAME cells with the SAME gate setting:
  core_<case>_1.0   Goal V2's own task: 1 m goal, gait gate OFF (walking ability; must be preserved)
  stop_vel_<case>   fixed walk-stop-walk sequence, gate ON (speed control + stopping)
  stop_goal_randomized_1.0   1 m goal with the gate ON (stop at the target)
Eligibility is MANDATORY (any failure disqualifies): complete & finite metrics, safety not worse than the baseline,
real locomotion (forward displacement, alternating steps, clearance), zero joint-limit violations. Stopping is only
credited for episodes that survived the whole sequence. Only an eligible candidate that measurably IMPROVES on the
baseline can become the best overall policy; otherwise the verdict is NO IMPROVEMENT and the baseline stays best.
"""
import math

import numpy as np

from blue_bot_rl.v2 import goal3_eval

CASES = ('randomized', 'backfall')
CORE = tuple(f'core_{c}_1.0' for c in CASES)
STOP_VEL = tuple(f'stop_vel_{c}' for c in CASES)
STOP_GOAL = ('stop_goal_randomized_1.0',)
CELLS = CORE + STOP_VEL + STOP_GOAL


def _seq_distance():
    from blue_bot_rl.v2.env_goal3 import EVAL_SEQUENCE
    return float(sum(v * d for v, d in EVAL_SEQUENCE))


FULL_SEEDS = {'core_randomized_1.0': list(range(997000, 997024)), 'core_backfall_1.0': list(range(998000, 998012)),
              'stop_vel_randomized': list(range(999000, 999012)), 'stop_vel_backfall': list(range(999000, 999012)),
              'stop_goal_randomized_1.0': list(range(997000, 997024))}
QUICK_SEEDS = {'core_randomized_1.0': list(range(996000, 996008)), 'core_backfall_1.0': list(range(996500, 996504)),
               'stop_vel_randomized': list(range(996800, 996804))}

# tolerances relative to the baseline measured on the SAME seeds; QUICK = small-sample protected gate during training
FULL_TOL = dict(unsafe=0.05, unsafe_abs=0.15, success=0.10, forward=0.80, forward_abs=0.5, alt=0.80, alt_abs=2.0,
                clear=0.85, clear_abs=8.0, stop_forward_abs=0.30, stop_alt_abs=2.0, stop_drift_ok_m=0.05)
QUICK_TOL = {**FULL_TOL, 'unsafe': 0.15, 'unsafe_abs': 0.30, 'success': 0.25}
IMPROVE = dict(stop_ok=0.20, stop_unsafe=0.15, core_success=0.10)


def _tasks(model_zip, vecnorm, cfg_d, seeds):
    out = []
    for cell, ss in seeds.items():
        kind, case, target, gate = _cell_spec(cell)
        out += [((cell, model_zip), (model_zip, vecnorm, cfg_d, kind, case, target, s, gate)) for s in ss]
    return out


def _cell_spec(cell):
    """cell name -> (episode kind, physics case, target, gate). The gate setting depends on the CELL, never the policy."""
    if cell.startswith('core_'):
        _, case, t = cell.split('_')
        return 'goal', case, float(t), False
    if cell.startswith('stop_vel_'):
        return 'velocity', cell.split('_')[2], 0.0, True
    if cell.startswith('stop_goal_'):
        _, _, case, t = cell.split('_')
        return 'goal', case, float(t), True
    raise ValueError(cell)


def evaluate(pool, policies, cfg_d, seeds=None):
    """policies: {name: (model_zip, vecnorm)} -> {name: {cell: aggregated metrics}} (identical seeds and gate per cell)."""
    seeds = seeds or FULL_SEEDS
    keyed = []
    for name, (mz, vz) in policies.items():
        keyed += [(name, cell, t) for (cell, _), t in _tasks(mz, vz, cfg_d, seeds)]
    rows = pool.map(goal3_eval.run_episode, [t for _, _, t in keyed], chunksize=1)
    out = {name: {} for name in policies}
    for name in policies:
        for cell in seeds:
            eps = [m for (n, c, _), (_, m) in zip(keyed, rows) if n == name and c == cell]
            out[name][cell] = aggregate(eps, cell, expected=len(seeds[cell]))
    return out


def aggregate(eps, cell, expected):
    """Per-cell metrics from per-episode results. An unsafe episode never counts as a good stop; NaN stays NaN."""
    unsafe = [max(m['fell'], m['hw_stop'], m['stop_tilt'], m['stop_gyro'], m['stop_heading']) for m in eps]
    fin = lambda xs: [x for x in xs if x is not None and math.isfinite(x)]
    mean = lambda k: float(np.mean(fin([m[k] for m in eps]))) if fin([m[k] for m in eps]) else float('nan')
    r = {'n': len(eps), 'n_expected': expected, 'unsafe': float(np.mean(unsafe)) if eps else float('nan'),
         'success': mean('reached'), 'forward_m': mean('forward_m'), 'alt_per_s': mean('alt_per_s'), 'clear_mm': mean('clear_mm'),
         'lim_ticks': mean('lim_ticks'), 'lim_episodes': float(np.mean([m['lim_ticks'] > 0 for m in eps])) if eps else float('nan'),
         'abs_lateral_m': mean('abs_lateral_m'), 'heading_dev_deg': mean('heading_dev_deg'), 'final_distance_m': mean('final_distance_m'),
         'vel_rmse_moving': mean('vel_rmse_moving'), 'moving_alt_per_s': mean('moving_alt_per_s'),
         'stop_reasons': {k: float(np.mean([m[f'stop_{k}'] for m in eps])) if eps else float('nan') for k in ('tilt', 'gyro', 'heading')}}
    surv = [m for m, u in zip(eps, unsafe) if not u]
    drift = fin([m['stop_drift_m'] for m in surv])
    after = fin([abs(m['travel_after_stop_m']) for m in surv])
    r['survived'] = len(surv) / max(len(eps), 1)
    r['stop_drift_survivors_m'] = float(np.mean(drift)) if drift else float('nan')
    r['travel_after_stop_survivors_m'] = float(np.mean(after)) if after else float('nan')
    ok = [(not u) and math.isfinite(m['stop_drift_m']) and m['stop_drift_m'] <= FULL_TOL['stop_drift_ok_m']
          for m, u in zip(eps, unsafe)]
    r['stop_ok'] = float(np.mean(ok)) if eps else float('nan')     # unsafe / never-stopped episodes count as FAILED stops
    return r


def _pool(res, cells, k, w=None):
    cs = [res[c] for c in cells if c in res]
    if not cs:
        return float('nan')
    ws = [c['n'] for c in cs] if w is None else w
    vals = [c[k] for c in cs]
    return float(np.average(vals, weights=ws)) if all(math.isfinite(v) for v in vals) and sum(ws) > 0 else float('nan')


def check(res, base, tol=FULL_TOL, cells=None):
    """Mandatory eligibility of one policy against the baseline (both measured on the same cells / seeds).
    Returns {'eligible': bool, 'failures': [...]}; any failure disqualifies."""
    cells = cells or list(base.keys())
    fail = []
    for c in cells:
        r, b = res.get(c), base.get(c)
        if r is None or b is None:
            fail.append(f'{c}: missing')
            continue
        if r['n'] != r['n_expected'] or r['n'] == 0:
            fail.append(f'{c}: {r["n"]}/{r["n_expected"]} episodes')
        need = ['unsafe', 'forward_m', 'alt_per_s', 'clear_mm', 'lim_episodes'] + (['success'] if c.startswith(('core_', 'stop_goal_')) else [])
        bad = [k for k in need if not math.isfinite(r[k])]
        if bad:
            fail.append(f'{c}: non-finite {",".join(bad)}')
            continue
        if r['lim_episodes'] > 0:
            fail.append(f'{c}: joint-limit violations in {100 * r["lim_episodes"]:.0f}% of episodes ({r["lim_ticks"]:.1f} ticks/episode)')
        if r['unsafe'] > b['unsafe'] + tol['unsafe'] + 1e-9:
            fail.append(f'{c}: unsafe {r["unsafe"]:.2f} > baseline {b["unsafe"]:.2f} + {tol["unsafe"]:.2f}')
        if c.startswith('core_'):
            if r['unsafe'] > tol['unsafe_abs'] + 1e-9:
                fail.append(f'{c}: unsafe {r["unsafe"]:.2f} > {tol["unsafe_abs"]:.2f}')
            if r['success'] < b['success'] - tol['success'] - 1e-9:
                fail.append(f'{c}: 1 m success {r["success"]:.2f} < baseline {b["success"]:.2f} - {tol["success"]:.2f}')
            lo = max(tol['forward'] * b['forward_m'], tol['forward_abs'])
            if r['forward_m'] < lo:
                fail.append(f'{c}: forward {r["forward_m"]:.2f} m < {lo:.2f} m (no real locomotion)')
            lo = max(tol['alt'] * b['alt_per_s'], tol['alt_abs'])
            if r['alt_per_s'] < lo:
                fail.append(f'{c}: alternating steps {r["alt_per_s"]:.2f}/s < {lo:.2f}/s (gait collapsed)')
            lo = max(tol['clear'] * b['clear_mm'], tol['clear_abs'])
            if r['clear_mm'] < lo:
                fail.append(f'{c}: clearance {r["clear_mm"]:.1f} mm < {lo:.1f} mm (shuffling)')
        if c.startswith('stop_vel_'):
            if r['forward_m'] < tol['stop_forward_abs']:
                fail.append(f'{c}: forward {r["forward_m"]:.2f} m < {tol["stop_forward_abs"]:.2f} m while commanded '
                            f'{_seq_distance():.2f} m (does not walk when told to)')
            if not math.isfinite(r['moving_alt_per_s']) or r['moving_alt_per_s'] < tol['stop_alt_abs']:
                fail.append(f'{c}: alternating steps while commanded to walk {r["moving_alt_per_s"]:.2f}/s < {tol["stop_alt_abs"]:.1f}/s')
    return {'eligible': not fail, 'failures': fail}


def score(res):
    """Ranking score among policies (higher = better); only meaningful between ELIGIBLE policies."""
    s = _pool(res, CORE, 'success') - 2.0 * _pool(res, CORE, 'unsafe')
    if any(c in res for c in STOP_VEL + STOP_GOAL):
        s += _pool(res, STOP_VEL + STOP_GOAL, 'stop_ok') - 1.0 * _pool(res, STOP_VEL + STOP_GOAL, 'unsafe')
    return s if math.isfinite(s) else -1e9


def improvement(res, base):
    """Measured improvements of an (eligible) policy over the baseline; empty list = no improvement."""
    imp = []
    sv = STOP_VEL + STOP_GOAL
    d = _pool(res, sv, 'stop_ok') - _pool(base, sv, 'stop_ok')
    if d >= IMPROVE['stop_ok']:
        imp.append(f'stopping: good stops +{100 * d:.0f} pts')
    d = _pool(base, sv, 'unsafe') - _pool(res, sv, 'unsafe')
    if d >= IMPROVE['stop_unsafe']:
        imp.append(f'stop/velocity safety: unsafe -{100 * d:.0f} pts')
    d = _pool(res, CORE, 'success') - _pool(base, CORE, 'success')
    if d >= IMPROVE['core_success']:
        imp.append(f'1 m goal success +{100 * d:.0f} pts')
    return imp


def select(results, baseline='baseline', tol=FULL_TOL):
    """results: {policy: cells} including the baseline. Returns the verdict, best overall and best NEW separately."""
    base = results[baseline]
    rep = {}
    for name, res in results.items():
        chk = check(res, base, tol)
        rep[name] = {**chk, 'score': score(res), 'improvements': improvement(res, base) if chk['eligible'] and name != baseline else []}
    rep[baseline]['is_baseline'] = True
    new = [n for n in results if n != baseline]
    ranked_new = sorted(new, key=lambda n: (not rep[n]['eligible'], len(rep[n]['failures']), -rep[n]['score']))
    better = [n for n in ranked_new if rep[n]['eligible'] and rep[n]['improvements']]
    best_overall = max(better, key=lambda n: rep[n]['score']) if better else baseline
    verdict = 'IMPROVEMENT' if better else 'NO IMPROVEMENT'
    best_new = ranked_new[0] if ranked_new else None
    preserving = [n for n in ranked_new if rep[n]['eligible']]
    return {'verdict': verdict, 'best_overall': best_overall, 'best_new': best_new,
            'best_new_eligible': bool(best_new and rep[best_new]['eligible']),
            'continue_training_approved': bool(preserving), 'preserving_candidates': preserving,
            'baseline_self_check': rep[baseline]['failures'], 'policies': rep}
