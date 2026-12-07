#!/usr/bin/env python3
"""V04 post-training comparison (EVALUATION ONLY; run by the user after both arms):

    .venv/bin/python v04_impact_robust/v04_post.py runs_v2/v04_A_v2 runs_v2/v04_B_j500 [--video]

1 SELECT (V04_SELECT seeds, 16 per cell x 13 cells): per arm the candidates = the 3 best non-BAD checkpoints by the
  development score + the last checkpoint, next to Goal V2 and Juan 500K on the same seeds. Arm BEST = highest v04_score
  among candidates whose all-cell unsafe <= the arm's PARENT on the same seeds (FLAG if none). STRONGEST V04 = among
  the arm bests: not flagged first, then all-cell unsafe <= Goal V2 + 0.02, then the highest v04_score.
2 the selection is written to results/FINAL_LOCK.json BEFORE the locked set is touched (a second run refuses unless
  --allow-final-reuse, which is then recorded in the report).
3 LOCKED FINAL (V04_FINAL seeds, 40 per cell): Goal V2, Juan 500K, V04-A best, V04-B best. Paired 95 % CIs on identical
  episodes; the V05 (speed optimisation) gate v04_eval.advance_decision per arm.
4 writes results/review_<time>/{REVIEW.md, review.json, select_rows.json, final_rows.json, impact_hist.png}, the pointer
  results/LATEST_REVIEW.txt and the registry entry model_registry/V04_impact_robust.json. --video then renders Goal V2 vs
  Juan 500K vs the strongest V04 (v04_video.py). Nothing else is written; no policy is changed.
--selftest: development seeds only (V04_DEV, small n), output to --out, no lock, no registry, no pointer (tests the script
without consuming the selection or final seeds).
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
import v04_train as T  # noqa: E402  (sets sys.path)
import v04_eval as W  # noqa: E402

LOCK = HERE / 'results' / 'FINAL_LOCK.json'
REGISTRY = T.ROOT / 'model_registry' / 'V04_impact_robust.json'
SAFETY = ['unsafe_all', 'unsafe_stress', 'unsafe_stiff_slow', 'unsafe_stiff_only', 'unsafe_slow_only', 'unsafe_early', 'unsafe_late', 'unsafe_sequence', 'broke_rate']
IMPACT = ['hard25_per_td', 'hard25_eps', 'peak_med_bw', 'peak_p90_bw', 'peak_p99_bw', 'peak_max_bw', 'ds_med_ms', 'ds_lt30_frac', 'touchdowns']
STARTUP = ['su_stop', 'su_fwd_pitch_deg', 'su_back_pitch_deg', 'su_pitch_rate_dps', 'first_step_success']
WALK = ['slip_mm_s', 'edge_frac', 'avg_speed_mps', 'forward_m', 'step_len_mm', 'cadence_steps_s', 'reached_1m', 'time_to_1m_s']


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def table(S, names, keys):
    lines = ['| metric | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for k in keys:
        lines.append(f'| {k} | ' + ' | '.join(f"{S[n].get(k, float('nan')):.3f}" for n in names) + ' |')
    return lines


def load_arms(runs):
    arms = {}
    for r in runs:
        run = Path(r).resolve()
        infos = sorted(run.glob('run_info_*.json'))
        if not infos:
            raise SystemExit(f'{run}: no run_info_*.json (not a V04 run directory)')
        info = json.loads(infos[-1].read_text())
        rows = list(csv.DictReader(open(run / 'metrics.csv'))) if (run / 'metrics.csv').exists() else []
        avail = {p.name[:-4] for p in (run / 'checkpoints').glob('checkpoint_*k.zip')}
        if not avail:
            raise SystemExit(f'{run}: no checkpoints')
        good = sorted([x for x in rows if x['bad'] == 'False' and x['checkpoint'] in avail], key=lambda x: -float(x['score']))
        cands = [x['checkpoint'] for x in good[:3]] + [max(avail, key=lambda n: int(n.split('_')[1][:-1]))]
        arms[info['arm']] = {'run': run, 'init': info['init'], 'eval_ref': info['eval_ref'], 'reference': info['reference'],
                             'cands': list(dict.fromkeys(cands)), 'n_bad': sum(x['bad'] == 'True' for x in rows),
                             'done': json.loads((run / 'DONE.json').read_text()) if (run / 'DONE.json').exists() else {}}
    return arms


def stem(arms, arm, ck):
    return arms[arm]['run'] / 'checkpoints' / ck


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
    sel_set, fin_set = ('V04_DEV', 'V04_DEV') if a.selftest else ('V04_SELECT', 'V04_FINAL')
    reuse = False
    if not a.selftest and LOCK.exists():
        if not a.allow_final_reuse:
            raise SystemExit(f'{LOCK} exists: the locked final set was already used. Re-running needs --allow-final-reuse (recorded in the report).')
        reuse = True
    out = Path(a.out) if a.out else HERE / 'results' / f"review_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=False)
    arms = load_arms(a.runs)
    pol = lambda arm, ck: ((str(stem(arms, arm, ck)) + '.zip', str(stem(arms, arm, ck)) + '_vecnormalize.pkl'), arms[arm]['eval_ref'])
    base = {'goal_v2': W.BASELINES['goal_v2'][:2], 'juan_500k': W.BASELINES['juan_500k'][:2]}
    pool = mp.get_context('spawn').Pool(a.workers)
    try:
        pols = {f'{arm}:{c}': pol(arm, c) for arm in arms for c in arms[arm]['cands']}
        pols.update(base)
        RS = W.evaluate(pols, W.seed_set(sel_set, a.select_n), pool)
        SS = W.summarize(RS)
        best = {}
        for arm in arms:
            parent = SS[arms[arm]['init']]
            names = [f'{arm}:{c}' for c in arms[arm]['cands']]
            ok = [n for n in names if SS[n]['unsafe_all'] <= parent['unsafe_all']]
            pick = max(ok or names, key=lambda n: W.v04_score(SS[n]))
            best[arm] = {'name': pick, 'checkpoint': pick.split(':')[1], 'score': W.v04_score(SS[pick]),
                         'flag': None if ok else f"no candidate with all-cell unsafe <= parent ({arms[arm]['init']}) on {sel_set}"}
            print(f"{arm}: best {pick} (score {best[arm]['score']:.2f}){' FLAG' if not ok else ''}", flush=True)
        order = sorted(arms, key=lambda arm: (best[arm]['flag'] is not None, SS[best[arm]['name']]['unsafe_all'] > SS['goal_v2']['unsafe_all'] + 0.02,
                                              -best[arm]['score']))
        strongest = order[0]
        lock = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'selection_set': sel_set, 'best': best, 'strongest': strongest,
                'runs': {k: str(v['run']) for k, v in arms.items()}, 'reuse': reuse}
        if not a.selftest:
            LOCK.write_text(json.dumps(lock, indent=1) + '\n')
        fpols = dict(base)
        fpols.update({f'V04-{arm}': pol(arm, best[arm]['checkpoint']) for arm in arms})
        RF = W.evaluate(fpols, W.seed_set(fin_set, a.final_n), pool)
        SF = W.summarize(RF)
    finally:
        pool.close(); pool.join()
    names = ['goal_v2', 'juan_500k'] + [f'V04-{arm}' for arm in arms]
    ci = {}
    for arm in arms:
        n = f'V04-{arm}'
        ci[arm] = {'vs_goal_v2': W.paired(RF, n, 'goal_v2'), 'vs_juan_500k': W.paired(RF, n, 'juan_500k'),
                   'stiff_slow_vs_goal_v2': W.paired(RF, n, 'goal_v2', cells=['stiff_slow']),
                   'stiff_slow_vs_juan_500k': W.paired(RF, n, 'juan_500k', cells=['stiff_slow']),
                   'hard25_vs_parent': W.paired(RF, n, arms[arm]['init'], key='hard25')}
    if len(arms) == 2:
        ci['A_vs_B'] = W.paired(RF, names[2], names[3])
    adv = {arm: W.advance_decision(SF[f'V04-{arm}'], SF['goal_v2'], SF['juan_500k'], SF[arms[arm]['init']], ci[arm]['vs_goal_v2'], ci[arm]['vs_juan_500k'])
           for arm in arms}
    eligible = [arm for arm in arms if adv[arm][0]]
    md = ['# V04 Impact-Aware Robust Walking - review' + (' (SELFTEST: development seeds, not a result)' if a.selftest else ''), '',
          f"Selection on {sel_set} ({a.select_n} seeds/cell), locked final on {fin_set} ({a.final_n} seeds/cell, 13 cells = {13 * a.final_n} episodes per policy)."
          + (' **The locked final set had been used before (--allow-final-reuse).**' if reuse else ''), '',
          '| arm | parent | gait | stopped | new steps | BAD checkpoints | best checkpoint | V05-eligible |', '|---|---|---|---|---|---|---|---|']
    for arm, v in arms.items():
        p, c = adv[arm]
        md.append(f"| V04-{arm} | {v['init']} | {v['reference']} | {v['done'].get('stopped')} | {v['done'].get('new_steps')} | {v['n_bad']} | "
                  f"`{stem(arms, arm, best[arm]['checkpoint'])}.zip`{' (FLAG: ' + best[arm]['flag'] + ')' if best[arm]['flag'] else ''} | "
                  f"{'YES' if p else 'no - fails: ' + '; '.join(k for k, x in c.items() if not x)} |")
    md += ['', f'Strongest V04 candidate (selected before the locked set): **V04-{strongest}**.', '']
    for title, keys in (('Safety (unsafe = tilt / gyro / heading / 3 BW stop; lower is better)', SAFETY), ('Foot impacts (physics-rate touchdown monitor)', IMPACT),
                        ('Startup', STARTUP), ('Walking', WALK)):
        md += [f'## {title}', ''] + table(SF, names, keys) + ['']
    md += ['## Unsafe rate per cell', '', '| cell | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in SF['goal_v2']['cells']:
        md.append(f'| {c} | ' + ' | '.join(f"{SF[n]['cells'][c]['unsafe']:.3f}" for n in names) + ' |')
    md += ['', '## Hard landings (> 2.5 BW) per touchdown, per cell', '', '| cell | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
    for c in SF['goal_v2']['cells']:
        md.append(f'| {c} | ' + ' | '.join(f"{SF[n]['cells'][c]['hard25_per_td']:.4f}" for n in names) + ' |')
    md += ['', '## Paired differences (identical episodes; 95 % CI)', '']
    for arm in arms:
        for k, v in ci[arm].items():
            md.append(f"* V04-{arm} {k}: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] (n {v['n']})")
    if 'A_vs_B' in ci:
        v = ci['A_vs_B']
        md.append(f"* V04-A minus V04-B all-cell unsafe: {v['mean']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    md += ['', '## V05 decision', '',
           (f"V05 speed optimisation may start from: {', '.join('V04-' + x for x in eligible)} (all gate conditions met on the locked set)." if eligible else
            'No V04 arm meets the V05 gate: do NOT start speed optimisation. Promotion rule kept: no faster model that is substantially less safe than Goal V2.'),
           '', 'Gate conditions (fixed, never relaxed): v04_eval.advance_decision. Simulation only; nothing was deployed.', '']
    (out / 'REVIEW.md').write_text('\n'.join(md) + '\n')
    review = {'experiment': 'V04 Impact-Aware Robust Walking', 'selftest': a.selftest, 'lock': lock,
              'arms': {k: {**{x: str(y) for x, y in v.items() if x != 'done'}, 'done': v['done']} for k, v in arms.items()},
              'select_summary': {k: {x: y for x, y in v.items() if x != 'cells'} for k, v in SS.items()},
              'final': SF, 'paired': ci, 'advance': {k: {'pass': p, 'conditions': c} for k, (p, c) in adv.items()}, 'v05_eligible': eligible}
    (out / 'review.json').write_text(json.dumps(review, indent=1, default=float))
    (out / 'select_rows.json').write_text(json.dumps(RS, default=float))
    (out / 'final_rows.json').write_text(json.dumps(RF, default=float))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4.5))
        bins = np.linspace(0.8, 3.4, 53)
        for n in names:
            pk = [p for rows in RF[n].values() for r in rows for p in r['peaks']]
            ax.hist(pk, bins=bins, histtype='step', density=True, label=f"{n} (hard {100 * SF[n]['hard25_per_td']:.2f} %)", linewidth=1.6)
        ax.axvline(2.5, color='0.4', ls='--', lw=1); ax.axvline(3.0, color='0.2', lw=1)
        ax.set_yscale('log'); ax.set_xlabel('touchdown peak force, 5 ms filtered [body weights]'); ax.set_ylabel('density')
        ax.set_title('Touchdown impact distribution (locked final set)'); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / 'impact_hist.png', dpi=130)
    except ImportError:
        print('(matplotlib not available in this Python: impact_hist.png skipped; the data is in final_rows.json)')
    if not a.selftest:
        (HERE / 'results' / 'LATEST_REVIEW.txt').write_text(str(out) + '\n')
        REGISTRY.parent.mkdir(exist_ok=True)
        reg = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        reg.setdefault('history', []).append({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'review': str(out)})
        reg['status'] = 'evaluated'
        reg['review'] = str(out)
        reg['results'] = {}
        for arm in arms:
            z = Path(str(stem(arms, arm, best[arm]['checkpoint'])) + '.zip')
            reg['results'][f'V04-{arm}'] = {
                'checkpoint': str(z), 'vecnormalize': str(z)[:-4] + '_vecnormalize.pkl', 'sha256': sha256(z), 'flag': best[arm]['flag'],
                'v05_eligible': adv[arm][0], 'failed_conditions': [k for k, x in adv[arm][1].items() if not x],
                'final': {k: SF[f'V04-{arm}'][k] for k in SAFETY + IMPACT + STARTUP + WALK}}
        reg['strongest'] = f'V04-{strongest}'
        reg['baselines_final'] = {n: {k: SF[n][k] for k in SAFETY + IMPACT + STARTUP + WALK} for n in ('goal_v2', 'juan_500k')}
        REGISTRY.write_text(json.dumps(reg, indent=1, default=float) + '\n')
    print('\n'.join(md[:10]))
    print('review ->', out / 'REVIEW.md')
    print('json   ->', out / 'review.json')
    if a.video and not a.selftest:
        subprocess.run([sys.executable, str(HERE / 'v04_video.py'), str(out)], check=False)


if __name__ == '__main__':
    main()
