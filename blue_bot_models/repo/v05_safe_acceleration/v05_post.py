#!/usr/bin/env python3
"""V05 post-training comparison (EVALUATION ONLY; run by the user after both arms - run_v05.sh does it automatically):

    .venv/bin/python v05_safe_acceleration/v05_post.py runs_v2/v05_A_cons runs_v2/v05_B_fast [--video]

1 SELECT (V05_SELECT seeds, 16 per cell): per arm the candidates = the 3 best non-BAD checkpoints by development score + the
  last checkpoint, at 0.05 (13 cells) and at the arm's target (12 goal cells), next to V04-A 500K and Goal V2 on the same
  seeds. Arm BEST = highest v05_score among candidates with unsafe at 0.05 <= V04-A at 0.05 + 0.02 AND unsafe at the target
  <= V04-A at 0.05 (goal cells) + 0.03 (FLAG if none). STRONGEST V05 (for the video / registry headline) = unflagged first,
  then target unsafe within V04-A + 0.02, then the higher cruise speed at its target.
2 the selection is written to results/FINAL_LOCK.json BEFORE the locked set is touched (a second run refuses unless
  --allow-final-reuse, which is then recorded in the report).
3 LOCKED FINAL (V05_FINAL seeds, 40 per cell; new, never used before): Goal V2, Juan 500K, V04-A 500K, V05-A best, V05-B
  best - EVERY policy at EVERY target (0.05 = the original V04 walking target, 0.065 = V05-A's, 0.08 = V05-B's), so a speed
  gain cannot hide a robustness loss. Paired 95 % CIs on identical episodes; the V05 promotion gate
  (v05_eval.promotion_decision) per arm.
4 writes results/review_<time>/{REVIEW.md, review.json, select_rows.json, final_rows.json, impact_hist.png}, the pointer
  results/LATEST_REVIEW.txt and the registry entry model_registry/V05_safe_acceleration.json. --video then renders Goal V2,
  Juan 500K, V04-A and the strongest V05 (v05_video.py: operating targets, and all at the V05 target).
--selftest: development seeds only (V05_DEV, small n), output to --out, no lock, no registry, no pointer.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v05_train as T  # noqa: E402  (sets sys.path)
import v05_eval as V  # noqa: E402

LOCK = HERE / 'results' / 'FINAL_LOCK.json'
REGISTRY = T.ROOT / 'model_registry' / 'V05_safe_acceleration.json'
TARGETS = (0.05, 0.065, 0.08)
SAFETY = ['unsafe_all', 'unsafe_goal', 'unsafe_stress', 'unsafe_stiff_slow', 'unsafe_stiff_only', 'unsafe_slow_only', 'unsafe_early', 'unsafe_late',
          'unsafe_sequence', 'broke_rate']
IMPACT = ['hard25_per_td', 'hard25_eps', 'peak_med_bw', 'peak_p90_bw', 'peak_p99_bw', 'peak_max_bw', 'ds_med_ms', 'ds_lt30_frac', 'touchdowns']
STARTUP = ['su_stop', 'su_fwd_pitch_deg', 'su_back_pitch_deg', 'su_pitch_rate_dps', 'first_step_success']
WALK = ['cruise_mps', 'cruise_ratio', 'avg_speed_mps', 'forward_m', 'step_len_mm', 'cadence_steps_s', 'reached_1m', 'time_to_1m_s', 'ideal_1m_s',
        'slip_mm_s', 'edge_frac']
ACT = ['sat_frac', 'speed_ratio_p99', 'tau_ratio_p99']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def fmt(x):
    return f'{x:.3f}' if isinstance(x, (float, int)) and np.isfinite(x) else '-'


def table(S, cols, keys):
    """cols: [(label, target key, policy name)]"""
    lines = ['| metric | ' + ' | '.join(c[0] for c in cols) + ' |', '|---|' + '---|' * len(cols)]
    for k in keys:
        lines.append(f'| {k} | ' + ' | '.join(fmt(S[t][n].get(k, float('nan'))) for _, t, n in cols) + ' |')
    return lines


def load_arms(runs):
    arms = {}
    for r in runs:
        run = Path(r).resolve()
        infos = sorted(run.glob('run_info_*.json'))
        if not infos:
            raise SystemExit(f'{run}: no run_info_*.json (not a V05 run directory)')
        info = json.loads(infos[-1].read_text())
        rows = list(csv.DictReader(open(run / 'metrics.csv'))) if (run / 'metrics.csv').exists() else []
        avail = {p.name[:-4] for p in (run / 'checkpoints').glob('checkpoint_*k.zip')}
        if not avail:
            raise SystemExit(f'{run}: no checkpoints')
        good = sorted([x for x in rows if x['bad'] == 'False' and x['checkpoint'] in avail], key=lambda x: -float(x['score']))
        cands = [x['checkpoint'] for x in good[:3]] + [max(avail, key=lambda n: int(n.split('_')[1][:-1]))]
        arms[info['arm']] = {'run': run, 'target': float(info['target_mps']), 'cands': list(dict.fromkeys(cands)),
                             'n_bad': sum(x['bad'] == 'True' for x in rows), 'n_warn': sum(x.get('warn') == 'True' for x in rows),
                             'done': json.loads((run / 'DONE.json').read_text()) if (run / 'DONE.json').exists() else {}}
    return arms


def merge(*rs):
    out = {}
    for r in rs:
        for t, by in r.items():
            out.setdefault(t, {}).update(by)
    return out


def paired_set(RF, x, tgt):
    b, t = V.tkey(0.05), V.tkey(tgt)
    G = V.GOAL_CELLS
    pc = V.paired_cross
    return {'b_vs_v04a_b': V.paired(RF[b], x, 'v04a_500k'),
            'b_vs_v2_b': V.paired(RF[b], x, 'goal_v2'),
            't_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'unsafe', cells=G),
            't_vs_v04a_t': V.paired(RF[t], x, 'v04a_500k', cells=G),
            't_vs_v2_b': pc(RF[t], x, RF[b], 'goal_v2', 'unsafe', cells=G),
            't_vs_j500_b': pc(RF[t], x, RF[b], 'juan_500k', 'unsafe', cells=G),
            't_ss_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'unsafe', cells=V.STIFFSLOW_CELLS),
            't_hard25_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'hard25', cells=G),
            't_broke_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'broke', cells=G),
            't_cruise_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'cruise_mps', cells=G),
            't_reached_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'reached_1m', cells=G),
            't_avg_speed_vs_v04a_b': pc(RF[t], x, RF[b], 'v04a_500k', 'avg_speed_mps', cells=G)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--select-n', type=int, default=16)
    ap.add_argument('--final-n', type=int, default=40)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--video', action='store_true')
    ap.add_argument('--allow-final-reuse', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    if a.selftest and not a.out:
        raise SystemExit('--selftest needs --out')
    sel_set, fin_set = ('V05_DEV', 'V05_DEV') if a.selftest else ('V05_SELECT', 'V05_FINAL')
    reuse = False
    if not a.selftest and LOCK.exists():
        if not a.allow_final_reuse:
            raise SystemExit(f'{LOCK} exists: the locked final set was already used. Re-running needs --allow-final-reuse (recorded in the report).')
        reuse = True
    out = Path(a.out) if a.out else HERE / 'results' / f"review_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    arms = load_arms(a.runs)
    tb = V.tkey(0.05)
    pol = lambda arm, ck: ((str(arms[arm]['run'] / 'checkpoints' / ck) + '.zip', str(arms[arm]['run'] / 'checkpoints' / ck) + '_vecnormalize.pkl'), 'v2')
    v04a = ((str(T.PARENT) + '.zip', str(T.PARENT) + '_vecnormalize.pkl'), 'v2')
    base = {'v04a_500k': v04a, 'goal_v2': V.W.BASELINES['goal_v2'][:2]}
    pool = mp.get_context('spawn').Pool(a.workers)
    try:
        seeds = V.seed_set(sel_set, a.select_n)
        allc = {f'{arm}:{c}': pol(arm, c) for arm in arms for c in arms[arm]['cands']}
        parts = [V.evaluate({**allc, **base}, seeds, pool, targets=(0.05,))]
        for arm in arms:
            parts.append(V.evaluate({**{f'{arm}:{c}': pol(arm, c) for c in arms[arm]['cands']}, **base}, seeds, pool, targets=(arms[arm]['target'],)))
        RS = merge(*parts)
        SS = V.summarize(RS)
        best = {}
        for arm in arms:
            tt = V.tkey(arms[arm]['target'])
            pb = SS[tb]['v04a_500k']
            names = [f'{arm}:{c}' for c in arms[arm]['cands']]
            ok = [n for n in names if SS[tb][n]['unsafe_all'] <= pb['unsafe_all'] + 0.02 and SS[tt][n]['unsafe_goal'] <= pb['unsafe_goal'] + 0.03]
            pick = max(ok or names, key=lambda n: V.v05_score(SS[tb][n], SS[tt][n]))
            best[arm] = {'name': pick, 'checkpoint': pick.split(':')[1], 'score': V.v05_score(SS[tb][pick], SS[tt][pick]),
                         'select_unsafe_b': SS[tb][pick]['unsafe_all'], 'select_unsafe_t': SS[tt][pick]['unsafe_goal'], 'select_cruise_t': SS[tt][pick]['cruise_mps'],
                         'flag': None if ok else f'no candidate within V04-A + 0.02 (at 0.05) and + 0.03 (at {tt}) on {sel_set}'}
            print(f"{arm}: best {pick} (score {best[arm]['score']:.2f}){' FLAG' if not ok else ''}", flush=True)
        pbu = SS[tb]['v04a_500k']['unsafe_goal']
        order = sorted(arms, key=lambda arm: (best[arm]['flag'] is not None, best[arm]['select_unsafe_t'] > pbu + 0.02, -best[arm]['select_cruise_t']))
        strongest = order[0]
        lock = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'selection_set': sel_set, 'best': best, 'strongest': strongest,
                'runs': {k: str(v['run']) for k, v in arms.items()}, 'targets': {k: v['target'] for k, v in arms.items()}, 'reuse': reuse}
        if not a.selftest:
            LOCK.parent.mkdir(exist_ok=True)
            LOCK.write_text(json.dumps(lock, indent=1) + '\n')
        fpols = {**base, 'juan_500k': V.W.BASELINES['juan_500k'][:2]}
        fpols.update({f'V05-{arm}': pol(arm, best[arm]['checkpoint']) for arm in arms})
        RF = V.evaluate(fpols, V.seed_set(fin_set, a.final_n), pool, targets=TARGETS)
        SF = V.summarize(RF)
    finally:
        pool.close(); pool.join()
    ci, adv = {}, {}
    pb = SF[tb]['v04a_500k']
    for arm in arms:
        x, tt = f'V05-{arm}', V.tkey(arms[arm]['target'])
        ci[arm] = paired_set(RF, x, arms[arm]['target'])
        adv[arm] = V.promotion_decision(SF[tb][x], SF[tt][x], pb, ci[arm])
    if len(arms) == 2:
        A_, B_ = list(arms)
        ci['A_vs_B_at_0.05'] = V.paired(RF[tb], f'V05-{A_}', f'V05-{B_}')
    promoted = [arm for arm in arms if adv[arm][0]]
    recommended = max(promoted, key=lambda arm: SF[V.tkey(arms[arm]['target'])][f'V05-{arm}']['cruise_mps']) if promoted else None
    pols_order = ['goal_v2', 'juan_500k', 'v04a_500k'] + [f'V05-{arm}' for arm in arms]
    md = ['# V05 Safe Acceleration - review' + (' (SELFTEST: development seeds, not a result)' if a.selftest else ''), '',
          f"Selection on {sel_set} ({a.select_n} seeds/cell), locked final on {fin_set} ({a.final_n} seeds/cell): every policy at every walking target "
          f"(0.05 = original V04 target, 13 cells; 0.065 and 0.08 = the V05 targets, 12 goal cells - the target-independent sequence cell only at 0.05)."
          + (' **The locked final set had been used before (--allow-final-reuse).**' if reuse else ''), '',
          '| arm | target | stopped | new steps | final cap | BAD / WARN checkpoints | best checkpoint | promoted |', '|---|---|---|---|---|---|---|---|']
    for arm, v in arms.items():
        p, c, imp = adv[arm]
        md.append(f"| V05-{arm} | {v['target']:.3f} | {v['done'].get('stopped')} | {v['done'].get('new_steps')} | {fmt(v['done'].get('final_speed_cap', float('nan')))} | "
                  f"{v['n_bad']} / {v['n_warn']} | `{arms[arm]['run'] / 'checkpoints' / best[arm]['checkpoint']}.zip`"
                  f"{' (FLAG: ' + best[arm]['flag'] + ')' if best[arm]['flag'] else ''} | "
                  f"{'YES' if p else 'no - fails: ' + '; '.join(k for k, x in c.items() if not x)} |")
    md += ['', f'Strongest V05 candidate (selected before the locked set): **V05-{strongest}**. '
           + (f'Recommended (passes the gate, fastest): **V05-{recommended}**.' if recommended else 'No V05 arm passes the promotion gate.'), '']
    cols_b = [(n, tb, n) for n in pols_order]
    md += ['## At the ORIGINAL walking target (0.05 m/s) - robustness must not be lost', '']
    for title, keys in (('Safety', SAFETY), ('Foot impacts', IMPACT), ('Startup', STARTUP), ('Walking', WALK), ('Actuators', ACT)):
        md += [f'### {title}', ''] + table(SF, cols_b, keys) + ['']
    for v in TARGETS[1:]:
        t = V.tkey(v)
        cols = [('V04-A @0.05', tb, 'v04a_500k'), ('Goal V2 @0.05', tb, 'goal_v2')] + [(f'{n} @{t}', t, n) for n in pols_order]
        md += [f'## At the V05 target {t} m/s (goal cells) vs today\'s robots at 0.05', '']
        for title, keys in (('Safety', SAFETY), ('Foot impacts', IMPACT), ('Startup', STARTUP), ('Walking', WALK), ('Actuators', ACT)):
            md += [f'### {title}', ''] + table(SF, cols, keys) + ['']
    md += ['## Unsafe rate per cell (each policy at each target)', '', '| cell | ' + ' | '.join(f'{n} @{V.tkey(v)}' for v in TARGETS for n in pols_order) + ' |',
           '|---|' + '---|' * (len(TARGETS) * len(pols_order))]
    for c in V.CELLS:
        md.append(f'| {c} | ' + ' | '.join(fmt(SF[V.tkey(v)][n]['cells'].get(c, {}).get('unsafe', float('nan'))) for v in TARGETS for n in pols_order) + ' |')
    md += ['', '## Paired differences (identical (cell, seed) episodes; 95 % CI)', '']
    for arm in arms:
        for k, d in ci[arm].items():
            md.append(f"* V05-{arm} {k}: {d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}] (n {d['n']})")
    if 'A_vs_B_at_0.05' in ci:
        d = ci['A_vs_B_at_0.05']
        md.append(f"* V05-A minus V05-B unsafe at 0.05: {d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    md += ['', '## Promotion gate (fixed; v05_eval.promotion_decision)', '']
    for arm in arms:
        p, c, imp = adv[arm]
        md += [f'**V05-{arm}: {"PASS" if p else "FAIL"}**', ''] + [f"* {'OK ' if x else 'NO '} {k}" for k, x in c.items()]
        md += ['  * improvement routes: ' + '; '.join(f"{k}: {'yes' if x else 'no'}" for k, x in imp.items()), '']
    md += ['## Decision', '',
           (f"V05-{recommended} is the safest-acceptable faster walk on the locked set (promotion gate passed). Simulation only; deployment would also need the "
            f"Pi goal controller's v_max raised from 0.05 to {arms[recommended]['target']:.3f} m/s (not done here)." if recommended else
            'No V05 arm passes: keep V04-A 500K at 0.05 m/s. A faster model that is credibly less safe than V04-A or Goal V2 is not promoted.'),
           '', 'Simulation only; nothing was deployed.', '']
    (out / 'REVIEW.md').write_text('\n'.join(md) + '\n')
    strip = lambda S: {t: {n: {k: v for k, v in s.items() if k != 'cells'} for n, s in by.items()} for t, by in S.items()}
    review = {'experiment': 'V05 Safe Acceleration', 'selftest': a.selftest, 'lock': lock, 'targets': TARGETS,
              'arms': {k: {**{x: str(y) for x, y in v.items() if x != 'done'}, 'done': v['done']} for k, v in arms.items()},
              'select_summary': strip(SS), 'final': SF, 'paired': ci,
              'promotion': {k: {'pass': p, 'conditions': c, 'improvement': imp} for k, (p, c, imp) in adv.items()},
              'promoted': promoted, 'recommended': recommended}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (out / 'select_rows.json').write_text(json.dumps(RS, default=float))
    (out / 'final_rows.json').write_text(json.dumps(RF, default=float))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        bins = np.linspace(0.8, 3.4, 53)
        for n, t in [('v04a_500k', tb), ('goal_v2', tb)] + [(f'V05-{arm}', V.tkey(arms[arm]['target'])) for arm in arms]:
            pk = [p for rows in RF[t][n].values() for r in rows for p in r['peaks']]
            axs[0].hist(pk, bins=bins, histtype='step', density=True, linewidth=1.6, label=f"{n} @{t} (hard {100 * SF[t][n]['hard25_per_td']:.2f} %)")
        axs[0].axvline(2.5, color='0.4', ls='--', lw=1); axs[0].axvline(3.0, color='0.2', lw=1)
        axs[0].set_yscale('log'); axs[0].set_xlabel('touchdown peak force, 5 ms filtered [BW]'); axs[0].set_title('Touchdown impacts (locked final)')
        axs[0].legend(fontsize=7)
        for n in pols_order:
            axs[1].plot(TARGETS, [SF[V.tkey(v)][n]['unsafe_goal'] for v in TARGETS], marker='o', label=n)
        axs[1].set_xlabel('walking target v_max [m/s]'); axs[1].set_ylabel('unsafe (goal cells)'); axs[1].set_title('Robustness vs walking target')
        axs[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / 'impact_and_speed.png', dpi=130)
    except ImportError:
        print('(matplotlib not available: impact_and_speed.png skipped; the data is in final_rows.json)')
    if not a.selftest:
        (HERE / 'results' / 'LATEST_REVIEW.txt').write_text(str(out) + '\n')
        reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        reg.setdefault('history', []).append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'review': str(out)})
        reg.update({'status': 'evaluated', 'review': str(out), 'results': {}, 'strongest': f'V05-{strongest}',
                    'recommended': f'V05-{recommended}' if recommended else None})
        keys = SAFETY + IMPACT + STARTUP + WALK + ACT
        for arm in arms:
            z = Path(str(arms[arm]['run'] / 'checkpoints' / best[arm]['checkpoint']) + '.zip')
            tt = V.tkey(arms[arm]['target'])
            reg['results'][f'V05-{arm}'] = {
                'checkpoint': str(z), 'vecnormalize': str(z)[:-4] + '_vecnormalize.pkl', 'config': str(z)[:-4] + '_config.json', 'sha256': sha256(z),
                'target_mps': arms[arm]['target'], 'flag': best[arm]['flag'], 'promoted': adv[arm][0],
                'failed_conditions': [k for k, x in adv[arm][1].items() if not x],
                'final_at_0.05': {k: SF[tb][f'V05-{arm}'].get(k) for k in keys}, f'final_at_{tt}': {k: SF[tt][f'V05-{arm}'].get(k) for k in keys},
                'paired': ci[arm]}
        reg['baselines_final'] = {f'{n}@{V.tkey(v)}': {k: SF[V.tkey(v)][n].get(k) for k in keys} for n in ('goal_v2', 'juan_500k', 'v04a_500k') for v in TARGETS}
        REGISTRY.write_text(json.dumps(reg, indent=1, default=float) + '\n')
    print('\n'.join(md[:10]))
    print('review ->', out / 'REVIEW.md')
    print('json   ->', out / 'review.json')
    if a.video and not a.selftest:
        for mode in ('operating', 'same'):
            subprocess.run([sys.executable, str(HERE / 'v05_video.py'), str(out), '--targets', mode], check=False)


if __name__ == '__main__':
    main()
