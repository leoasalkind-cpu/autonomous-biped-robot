"""Goal V4 evaluation and acceptance criteria (SIMULATION ONLY). Used by the protected gate, the large periodic
evaluations / adaptive continuation (callbacks_goal4.py) and scripts/v4_select.py.

Every policy - Goal V2 included - runs on IDENTICAL cells and seeds; the baseline is Goal V2 with the preferred
stride x1.15 (the gait it is compared against visually), Goal V2 at its original stride is reported too.

ELIGIBILITY (hard; any failure disqualifies)                                    priority 1-2
  complete episodes and finite metrics; no joint-limit violation in any episode; unsafe stops not worse than Goal V2
  (+0.03 or 2 standard errors of the difference); 1 m success not worse than Goal V2 beyond 2 SE; real locomotion:
  forward displacement, alternating steps (>= 0.9 x Goal V2 and >= 70 % of the schedule), clearance (>= 8 mm and
  0.9 x), true stride (>= 0.9 x) and stance slip (<= Goal V2 + 0.05 of forward travel).
IMPROVEMENT TARGETS (relative to Goal V2 x1.15, measured on the large evaluation; 'meaningful' = beyond the target
AND >= 2 standard errors)                                                         priority 3-8
  roll RMS -10 %, backward pitch peak -0.3 deg, swing forward/lateral ratio +15 %, step length +10 %,
  1 m success +0.08, angular-acceleration RMS -10 %.
Verdict IMPROVEMENT = eligible + >= 2 meaningful improvements + no meaningful regression.
Score = sum_k w_k clip(gain_k / target_k, -2, 2) (w: success 1.0, roll 1.0, back pitch 0.8, ratio 0.8, step 0.6,
smoothness 0.3); its standard error by bootstrap over episodes. Used to track the BEST checkpoint.
"""
import math

import numpy as np

from blue_bot_rl.v2 import v4_metrics as M

QUICK_CELLS = {'goal_randomized_1.0': list(range(1010000, 1010008)), 'goal_backfall_1.0': list(range(1011000, 1011004)),
               'speed_randomized': list(range(1012000, 1012004)), 'speed_nominal': list(range(1013000, 1013002))}
BIG_CELLS = {'goal_randomized_1.0': list(range(1020000, 1020100)), 'goal_backfall_1.0': list(range(1021000, 1021024)),
             'goal_randomized_0.5': list(range(1022000, 1022024)), 'goal_randomized_0.25': list(range(1023000, 1023024)),
             'speed_randomized': list(range(1024000, 1024024)), 'speed_nominal': list(range(1025000, 1025008))}
# metric, cell, better ('lo' / 'hi'), meaningful target (relative unless abs), weight
TARGETS = [('success', 'goal_randomized_1.0', 'hi', ('abs', 0.08), 1.0),
           ('roll_rms_deg', 'speed_randomized', 'lo', ('rel', 0.10), 1.0),
           ('pitch_back_peak_deg', 'speed_randomized', 'lo', ('abs', 0.3), 0.8),
           ('fwd_lat_ratio', 'speed_randomized', 'hi', ('rel', 0.15), 0.8),
           ('step_len_mm', 'speed_randomized', 'hi', ('rel', 0.10), 0.6),
           ('ang_acc_rms_dps2', 'speed_randomized', 'lo', ('rel', 0.10), 0.3)]
KEEP = ('unsafe', 'reached', 'forward_m', 'alt_per_s', 'clear_mm', 'lim_ticks', 'stride_mm', 'step_len_mm', 'slip_per_forward',
        'roll_rms_deg', 'roll_rate_rms_dps', 'pitch_mean_deg', 'pitch_back_peak_deg', 'fwd_lat_ratio', 'swing_fwd_exc_mm',
        'swing_lat_exc_mm', 'ang_acc_rms_dps2', 'com_lat_v_rms_mm_s', 'com_lat_amp_mm', 'speed_mm_s', 'heading_dev_deg',
        'stance_slip_mm_s', 'scheduled_steps_per_s', 'stance_width_mm', 'ankle_floor_margin_deg', 'single_support_share')


def policy_spec(cfg_d):
    """Gait spec (gait_lab) of a policy from its config: Goal V4 stride / reference overrides, else the original gait."""
    g4 = (cfg_d.get('robust') or {}).get('goal4')
    if g4:
        return {'stride': float(g4['stride']), 'ref': dict(g4.get('ref') or {})}
    return {}


def evaluate(pool, policies, cells):
    """policies: {name: (policy dir | (zip, pkl), spec)} -> {name: {'cells': {cell: aggregate}, 'rows': {cell: [compact]}}}."""
    tasks, keys = [], []
    for name, (pol, spec) in policies.items():
        for cell, seeds in cells.items():
            mode, case = cell.split('_')[0], cell.split('_')[1]
            target = float(cell.split('_')[2]) if mode == 'goal' else 1.0
            for s in seeds:
                tasks.append(dict(tag=name, spec=spec, case=case, mode=mode, seed=s, seconds=40.0 if mode == 'goal' else 20.0,
                                  policy=pol, target=target))
                keys.append((name, cell))
    rows = pool.map(M.run_episode, tasks, chunksize=1)
    out = {}
    for name in policies:
        out[name] = {'cells': {}, 'rows': {}}
        for cell, seeds in cells.items():
            rs = [r for k, r in zip(keys, rows) if k == (name, cell)]
            a = M.aggregate(rs)
            a['n_expected'] = len(seeds)
            out[name]['cells'][cell] = a
            out[name]['rows'][cell] = [{k: r.get(k, float('nan')) for k in KEEP} for r in rs]
    return out


def _se_diff(c, b, k):
    sc, sb = c.get(k + '_se', float('nan')), b.get(k + '_se', float('nan'))
    return math.sqrt((sc if math.isfinite(sc) else 0.0) ** 2 + (sb if math.isfinite(sb) else 0.0) ** 2)


def eligibility(cand, base, quick=False):
    """cand / base: {cell: aggregate}. Returns (eligible, failures)."""
    tol_u, tol_s, f = (0.15, 0.25, 0.8) if quick else (0.03, None, 0.9)
    fail = []
    for cell, b in base.items():
        c = cand.get(cell)
        if c is None:
            fail.append(f'{cell}: missing')
            continue
        if c['n'] != c['n_expected'] or c['n'] == 0:
            fail.append(f'{cell}: {c["n"]}/{c["n_expected"]} episodes')
        need = ['unsafe', 'forward_m', 'alt_per_s', 'lim_episodes'] + (['success'] if cell.startswith('goal_') else [])
        bad = [k for k in need if not math.isfinite(c.get(k, float('nan')))]
        if bad:
            fail.append(f'{cell}: non-finite {",".join(bad)}')
            continue
        if c['lim_episodes'] > 0:
            fail.append(f'{cell}: joint-limit violations in {100 * c["lim_episodes"]:.0f} % of episodes')
        if c['unsafe'] > b['unsafe'] + max(tol_u, 2 * _se_diff(c, b, 'unsafe')) + 1e-9:
            fail.append(f'{cell}: unsafe {c["unsafe"]:.2f} > Goal V2 {b["unsafe"]:.2f}')
        if cell.startswith('goal_'):
            lo = b['success'] - (tol_s if quick else 2 * _se_diff(c, b, 'success'))
            if c['success'] < lo - 1e-9:
                fail.append(f'{cell}: success {c["success"]:.2f} < Goal V2 {b["success"]:.2f} (beyond noise)')
        if cell in ('goal_randomized_1.0', 'goal_backfall_1.0', 'speed_randomized', 'speed_nominal'):
            for k, fl, ab in (('forward_m', f, 0.0), ('alt_per_s', f, 0.0), ('clear_mm', f, 8.0), ('stride_mm', f, 0.0)):
                if not c.get(k, float('nan')) >= max(fl * b[k], ab):
                    fail.append(f'{cell}: {k} {c.get(k, float("nan")):.2f} < {max(fl * b[k], ab):.2f} (Goal V2 {b[k]:.2f}) - walking collapse')
            if c['alt_per_s'] < 0.7 * c['scheduled_steps_per_s']:
                fail.append(f'{cell}: alternating steps {c["alt_per_s"]:.2f}/s < 70 % of the schedule (no genuine stepping)')
            if c['slip_per_forward'] > b['slip_per_forward'] + 0.05:
                fail.append(f'{cell}: stance slip {100 * c["slip_per_forward"]:.0f} % of forward travel > Goal V2 '
                            f'{100 * b["slip_per_forward"]:.0f} % + 5 (sliding)')
    return not fail, fail


def _gain(c, b, metric, better):
    d = c[metric] - b[metric]
    return d if better == 'hi' else -d


def targets(cand, base):
    out = {}
    for metric, cell, better, (kind, thr), w in TARGETS:
        c, b = cand[cell], base[cell]
        g = _gain(c, b, metric, better)
        thr_abs = thr if kind == 'abs' else thr * abs(b[metric])
        se = _se_diff(c, b, metric)
        z = g / se if se > 0 else (math.inf if g > 0 else -math.inf if g < 0 else 0.0)
        out[metric] = {'cand': c[metric], 'v2': b[metric], 'gain': g, 'target': thr_abs, 'z': z, 'weight': w,
                       'meaningful_gain': bool(g >= thr_abs and z >= 2), 'meaningful_loss': bool(-g >= thr_abs and z <= -2)}
    return out


def score_from_cells(cand, base):
    s = 0.0
    for metric, cell, better, (kind, thr), w in TARGETS:
        c, b = cand[cell], base[cell]
        thr_abs = thr if kind == 'abs' else thr * abs(b[metric])
        g = _gain(c, b, metric, better)
        s += w * float(np.clip(g / max(thr_abs, 1e-9), -2, 2)) if math.isfinite(g) else -2 * w
    return s


def bootstrap_score(cand_rows, base_rows, n=200, seed=0):
    """Score SE by resampling the episodes of every cell (candidate and baseline independently)."""
    rng = np.random.default_rng(seed)

    def agg(rows):
        a = {}
        for k in KEEP:
            x = np.array([r[k] for r in rows], float)
            x = x[np.isfinite(x)]
            a[k] = float(np.median(x) if k == 'slip_per_forward' else np.mean(x)) if len(x) else float('nan')
        a['success'] = a['reached']
        return a
    need = {cell for _, cell, *_ in TARGETS}
    vals = []
    for _ in range(n):
        c = {cell: agg([cand_rows[cell][i] for i in rng.integers(0, len(cand_rows[cell]), len(cand_rows[cell]))]) for cell in need}
        b = {cell: agg([base_rows[cell][i] for i in rng.integers(0, len(base_rows[cell]), len(base_rows[cell]))]) for cell in need}
        vals.append(score_from_cells(c, b))
    return float(np.std(vals))


def assess(cand, base, quick=False):
    """cand / base: evaluate() entries ({'cells', 'rows'}). Full verdict for one candidate vs Goal V2."""
    ok, fail = eligibility(cand['cells'], base['cells'], quick)
    out = {'eligible': ok, 'failures': fail}
    if not quick:
        t = targets(cand['cells'], base['cells'])
        gains = [k for k, v in t.items() if v['meaningful_gain']]
        losses = [k for k, v in t.items() if v['meaningful_loss']]
        out.update({'targets': t, 'meaningful_gains': gains, 'meaningful_losses': losses,
                    'score': score_from_cells(cand['cells'], base['cells']), 'score_se': bootstrap_score(cand['rows'], base['rows']),
                    'improvement': bool(ok and len(gains) >= 2 and not losses)})
    return out
