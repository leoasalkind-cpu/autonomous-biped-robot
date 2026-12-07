#!/usr/bin/env python3
"""turn_90_v2 preflight (SIMULATION ONLY; evaluation only). Writes results/t91_preflight.json.
Q1 seed blocks disjoint, T90_FINAL reserved and never referenced as a block by turn_90_v2 code
Q2 integrity (protected, turn_compare_v1, turn_90_v1 incl. p90_0k / c90_0k, frozen turn_90_v2 code) + baseline hardware profile active,
   new-hardware profile a placeholder that no code loads
Q3 step zero: the turn_90_v2 'current' controllers reproduce turn_90_v1 step 0 exactly (P90 and C90, matched T91_DEV pairs, offset 950)
Q4 reward: Env91 + old weights == turn_90_v1's reward (reward_equiv.json); the revised weights pass K1-K4 (reward_check.json)
Q5 trainer preflight passed (t91_train_preflight.json); launcher dry run passed (launcher_dry_run.json)
Q6 no training has been started: runs/ holds no C91 run
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import t91_integrity as TI  # noqa: E402


def _eq(task):
    sys.path.insert(0, str(C.V1T))
    import t91_sim as M
    import t90_train as TR
    import cmp_scenarios as SC
    b = task['branch']
    cand = TR.Branch(b).cand(str(C.STEP0[b]) + '.actor.npz')
    r1 = SC.run_episode(dict(cand=cand, cell=task['cell'], seed=task['seed'], angle_deg=task['angle_deg'], post_hold_s=5.0, sweep=abs(task['angle_deg']) == 90.0))
    r2 = M.run_plain(M.spec_for(b, {}), task['cell'], task['seed'], task['angle_deg'])
    keys = ('unsafe_reason', 'turn_s', 'heading_err_deg', 'hold_foot_slide_mm', 'hold_drift_mm', 'overshoot_deg', 'end_err_mm', 'clearance_radius_mm')
    same = all((r1.get(k) == r2.get(k)) or (r1.get(k) != r1.get(k) and r2.get(k) != r2.get(k)) for k in keys)
    return {**task, 'identical': same, 'outcome': C.outcome(r1)[0]}


def main():
    import multiprocessing as mp
    out = {}
    out['Q1_blocks'] = {k: list(v) for k, v in C.assert_blocks().items()}
    refs = []
    for p in sorted(HERE.glob('*.py')):
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if re.search(r"seed_list\(\s*'T90_FINAL'|SEEDS\[\s*'T90_FINAL'\s*\]", line) and not line.lstrip().startswith('RESERVED'):
                refs.append(f'{p.name}:{i}')
    out['Q1_T90_FINAL_reads'] = refs
    v = TI.verify(quiet=True)
    out['Q2_integrity_ok'] = v['ok']
    out['Q2_hardware'] = {'active': C.assert_baseline_hardware(),
                          'new_hardware_loaded_by_code': [p.name for p in HERE.glob('*.py') if 'new_hardware_UNIDENTIFIED' in p.read_text()
                                                          and p.name not in ('t91_common.py', 't91_preflight.py')]}
    C.book_dev('preflight step-zero equivalence', 950, 2, ['P90 current', 'C90 current'], [90, 45, 15])
    tasks = [dict(branch=b, cell=cl, seed=s, angle_deg=sg * A) for b in ('P90', 'C90') for A in (90.0, 45.0, 15.0) for cl in C.CS.CELL_NAMES
             for s in C.seed_list('T91_DEV', cl, 2 if A == 90 else 1, 950) for sg in (+1, -1)]
    with mp.get_context('spawn').Pool(7) as pool:
        eq = pool.map(_eq, tasks, chunksize=1)
    out['Q3_step0_equivalence'] = {'episodes': len(eq), 'identical': sum(e['identical'] for e in eq),
                                   'outcomes': {o: sum(e['outcome'] == o for e in eq) for o in sorted({e['outcome'] for e in eq})}}
    re_ = json.loads((C.RESULTS / 'reward_equiv.json').read_text())
    rc = json.loads((C.RESULTS / 'reward_check.json').read_text())
    out['Q4_reward'] = {'old_weights_reproduced': re_['ok'], 'old_weights_pass_checks': rc['old']['ok'], 'revised_pass_checks': rc['new']['ok'],
                        'revised_weights': rc['chosen_weights']}
    tp = json.loads((C.RESULTS / 't91_train_preflight.json').read_text())
    dr = json.loads((C.RESULTS / 'launcher_dry_run.json').read_text())
    out['Q5_trainer_preflight'] = {'stop_path': tp['stop_rule_path'], 'reload': tp['reload_torch_vs_numpy_max_abs'],
                                   'step0_vs_c90_0k': tp['step0_reload_vs_c90_0k_npz_max_abs'], 'init': tp['init_check']}
    out['Q5_launcher_dry_run'] = dr
    out['Q6_no_training_started'] = not (C.RUNS / 'C91').exists()
    ok = (not refs and out['Q2_integrity_ok'] and not out['Q2_hardware']['new_hardware_loaded_by_code'] and
          out['Q3_step0_equivalence']['identical'] == len(eq) and re_['ok'] and rc['new']['ok'] and not rc['old']['ok'] and dr['ok'] and
          out['Q6_no_training_started'])
    out['ok'] = bool(ok)
    (C.RESULTS / 't91_preflight.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != 'Q1_blocks'}, indent=1, default=str)[:4000])
    print('TURN_90_V2 PREFLIGHT', 'OK' if ok else 'FAILED')


if __name__ == '__main__':
    main()
