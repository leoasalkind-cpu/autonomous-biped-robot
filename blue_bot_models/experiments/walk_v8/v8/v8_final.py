#!/usr/bin/env python3
"""V8 held-out selection (EVALUATION ONLY, simulation): the parent and each branch's selected checkpoint (best_safe.json, chosen on
V8_DEV only) on IDENTICAL held-out V8_FINAL episodes, paired changes with 95 % intervals per grip band, the FROZEN selection rule
(results/selection_rule_frozen.json, written before training), and the matched videos.

    .venv/bin/python experiments/walk_v8/v8/v8_final.py --runs experiments/walk_v8/runs [--no-video] [--n 48]
    .venv/bin/python experiments/walk_v8/v8/v8_final.py --write-rule          # (preparation only) freeze the rule; refuses to overwrite

-> experiments/walk_v8/results/final/{final.json, final.md, episodes.csv, WINNER.json, video_slippery/, video_normal/}
Conditions: Pi floor profile at grip A (very slippery), B (moderately slippery), N (normal/high, mu ~ U(0.5, 1.2) per seed, the same for
every policy) + V06-A2's native 0.065 m/s profile at grip N (regression). 48 seeds x {v7_shell, v7_cad} = 96 episodes per condition and
policy; EVERY attempted episode is counted. Nothing is deployed.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as CM  # noqa: E402
import v8_eval as VE  # noqa: E402

RULE_FILE = CM.RESULTS / 'selection_rule_frozen.json'
RULE = {
    'statement': ('Prefer more actual forward travel with less stance-foot slip on low grip, subject to no material regression in '
                  'normal-grip walking, protective stops or the finish (return to crouch). If no branch passes, retain V06-A2.'),
    'low_conditions': [['pi', 'A'], ['pi', 'B']],
    'low_gain': 'mean paired change in walk_score over the pooled low-grip episodes (pi A + pi B), branch - parent',
    'eligible_if': {
        'low_gain_ci_lower_gt': 0.0,
        'low_travel_change_ge': 0.0,             # pooled low-grip mean change in travel_m (m)
        'low_slide_rate_change_le': 0.0,          # pooled low-grip mean change in planted-foot slide rate (mm/s)
        'normal_walk_score_change_ge': -0.03,    # pi N
        'normal_walk_ok_change_ge': -0.03,       # pi N
        'stops_change_le_every_condition': 0.03,
        'return_success_change_ge_every_pi_condition': -0.03,
        'native_walk_score_change_ge': -0.05,
        'native_stops_change_le': 0.03},
    'winner': 'the eligible branch with the largest low_gain; none eligible -> V06-A2 retained',
    'checkpoint_per_branch': 'best_safe.json of the branch (selected on V8_DEV only); a branch without a SAFE checkpoint is not eligible',
    'held_out': {'seed_block': 'V8_FINAL', 'n_seeds': 48, 'placements': ['v7_shell', 'v7_cad']}}
CONDS = [('pi', 'A'), ('pi', 'B'), ('pi', 'N'), ('native', 'N')]
SHOW = ['walk_score', 'walk_ok', 'completed', 'stopped', 'ret_success', 'travel_m', 'slide_rate', 'slide_mm', 'steps', 'clear_mm',
        'shuffle_frac', 'drag_share', 'lat_max_m', 'head_max_deg', 'pitch_fwd_15', 'pitch_back_15', 'roll_abs_15']


def write_rule():
    if RULE_FILE.exists():
        raise SystemExit(f'{RULE_FILE} exists (frozen)')
    RULE_FILE.write_text(json.dumps({**RULE, 'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                                     'friction_frozen_sha256': CM.sha(CM.RESULTS / 'friction_frozen.json')}, indent=1) + '\n')
    print(f'rule frozen -> {RULE_FILE}')


def pooled(rows, a, b, conds, key):
    sub = [r for r in rows if (r['profile'], r['grip']) in conds]
    return VE.paired(sub, a, b, key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(CM.RUNS_V8))
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--write-rule', action='store_true')
    ap.add_argument('--out', default=str(CM.RESULTS / 'final'))
    a = ap.parse_args()
    if a.write_rule:
        write_rule()
        return
    rule = json.loads(RULE_FILE.read_text())
    out = Path(a.out)
    if out.exists() and (out / 'final.json').exists():
        raise SystemExit(f'{out}/final.json exists (the held-out comparison is run once)')
    out.mkdir(parents=True, exist_ok=True)
    fr = CM.frozen_friction()
    cands = {}
    for b in CM.BRANCHES:
        rd = Path(a.runs) / f'v8_{b}'
        bs = rd / 'best_safe.json'
        if bs.exists():
            ck = json.loads(bs.read_text())['checkpoint']
            cands[b] = str((rd / 'checkpoints' / f'{ck}.zip').resolve())
    pols = ['PARENT'] + [f'V8:{z}' for z in cands.values()]
    name = {'PARENT': 'parent', **{f'V8:{z}': f'V8-{b}' for b, z in cands.items()}}
    s = VE.seeds('V8_FINAL', a.n)
    rows = []
    t0 = time.time()
    with VE.pool() as P:
        for prof, grip in CONDS:
            rows += VE.evaluate(pols, prof, grip, s, P, fr)
            print(f'[V8 final] {prof} {grip}: {len(rows)} episodes, {(time.time() - t0) / 60:.1f} min', flush=True)
    res = {'rule_file': str(RULE_FILE), 'rule_sha256': CM.sha(RULE_FILE), 'friction': {k: fr[k] for k in ('A', 'B', 'C')}, 'candidates': cands,
           'n_per_condition_and_policy': 2 * a.n, 'conditions': {}, 'branches': {}}
    for prof, grip in CONDS:
        sub = [r for r in rows if r['profile'] == prof and r['grip'] == grip]
        C = {'parent': VE.summarize(sub, 'PARENT')}
        for p in pols[1:]:
            C[name[p]] = VE.summarize(sub, p)
            C[f'{name[p]}_minus_parent'] = {k: VE.paired(sub, p, 'PARENT', k) for k in SHOW}
        res['conditions'][f'{prof}_{grip}'] = C
    E = rule['eligible_if']
    low = [tuple(c) for c in rule['low_conditions']]
    for b, z in cands.items():
        p = f'V8:{z}'
        lg = pooled(rows, p, 'PARENT', low, 'walk_score')
        lt = pooled(rows, p, 'PARENT', low, 'travel_m')
        ls = pooled(rows, p, 'PARENT', low, 'slide_rate')
        dN = res['conditions']['pi_N'][f'V8-{b}_minus_parent']
        dnat = res['conditions']['native_N'][f'V8-{b}_minus_parent']
        checks = {'low_gain_ci_lower > 0': lg['ci'][0] > E['low_gain_ci_lower_gt'],
                  'low travel change >= 0': lt['mean'] >= E['low_travel_change_ge'],
                  'low slide-rate change <= 0': ls['mean'] <= E['low_slide_rate_change_le'],
                  'normal walk_score change >= -0.03': dN['walk_score']['mean'] >= E['normal_walk_score_change_ge'],
                  'normal walk_ok change >= -0.03': dN['walk_ok']['mean'] >= E['normal_walk_ok_change_ge'],
                  'stops change <= +0.03 in every condition': all(res['conditions'][f'{pr}_{g}'][f'V8-{b}_minus_parent']['stopped']['mean']
                                                                <= E['stops_change_le_every_condition'] for pr, g in CONDS),
                  'return success change >= -0.03 in every pi condition': all(res['conditions'][f'pi_{g}'][f'V8-{b}_minus_parent']['ret_success']['mean']
                                                                             >= E['return_success_change_ge_every_pi_condition'] for g in 'ABN'),
                  'native walk_score change >= -0.05': dnat['walk_score']['mean'] >= E['native_walk_score_change_ge'],
                  'native stops change <= +0.03': dnat['stopped']['mean'] <= E['native_stops_change_le']}
        res['branches'][b] = {'checkpoint': z, 'low_gain': lg, 'low_travel_change_m': lt, 'low_slide_rate_change': ls, 'checks': checks,
                              'eligible': all(checks.values())}
    elig = {b: r['low_gain']['mean'] for b, r in res['branches'].items() if r['eligible']}
    winner = max(elig, key=elig.get) if elig else None
    res['winner'] = {'branch': winner, 'checkpoint': cands.get(winner), 'decision': f'V8-{winner}' if winner else 'retain V06-A2 400K (no branch passed the frozen rule)'}
    res['minutes'] = (time.time() - t0) / 60
    (out / 'final.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    (out / 'WINNER.json').write_text(json.dumps(res['winner'], indent=1) + '\n')
    with open(out / 'episodes.csv', 'w', newline='') as f:
        cols = ['policy', 'profile', 'grip', 'placement', 'seed', 'mu', 'mass_kg'] + VE.KEYS + ['stop', 'ret_reason']
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([name.get(r['policy'], r['policy']) if c == 'policy' else r.get(c, '') for c in cols])
    L = ['# V8 held-out comparison (simulation, 1.806 kg, V8_FINAL seeds)', '', f"**Decision: {res['winner']['decision']}**", '',
         f"Frozen rule: {rule['statement']}", '']
    for b, r in res['branches'].items():
        L.append(f"- V8-{b}: low-grip gain {r['low_gain']['mean']:+.3f} [{r['low_gain']['ci'][0]:+.3f}, {r['low_gain']['ci'][1]:+.3f}], travel "
                 f"{1000 * r['low_travel_change_m']['mean']:+.1f} mm, slide rate {r['low_slide_rate_change']['mean']:+.1f} mm/s -> "
                 f"{'ELIGIBLE' if r['eligible'] else 'not eligible: ' + ', '.join(k for k, v in r['checks'].items() if not v)}")
    for b in CM.BRANCHES:
        if b not in cands:
            L.append(f'- V8-{b}: no SAFE checkpoint (not eligible)')
    for key, C in res['conditions'].items():
        names = [n for n in C if not n.endswith('_minus_parent')]
        L += ['', f'## {key} ({C["parent"]["n"]} episodes per policy)', '', '| metric | ' + ' | '.join(names) + ' | ' +
              ' | '.join(f'{n} - parent (95 % CI)' for n in names[1:]) + ' |', '|' + '---|' * (1 + 2 * len(names) - 1)]
        for k in SHOW:
            vals = ' | '.join(f"{C[n][k]:.3f}" for n in names)
            ds = ' | '.join(f"{C[f'{n}_minus_parent'][k]['mean']:+.3f} [{C[f'{n}_minus_parent'][k]['ci'][0]:+.3f}, {C[f'{n}_minus_parent'][k]['ci'][1]:+.3f}]"
                            for n in names[1:])
            L.append(f'| {k} | {vals} | {ds} |')
        L.append('')
        L.append('stops: ' + '; '.join(f"{n} {C[n]['stop_reasons']}" for n in names) + ' | return failures: '
                 + '; '.join(f"{n} {C[n]['ret_reasons']}" for n in names))
    (out / 'final.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L[:12]))
    if not a.no_video:
        import subprocess
        walkers = ['PARENT'] + [f'{b}:{z}' for b, z in cands.items()]
        for grip, sub in (('A', 'video_slippery'), ('N', 'video_normal')):
            subprocess.run([sys.executable, str(CM.HERE / 'v8_video.py'), '--walkers', *walkers, '--grip', grip, '--out', str(out / sub)], check=False)


if __name__ == '__main__':
    main()
