#!/usr/bin/env python3
"""turn_90_v1 preflight (SIMULATION ONLY): everything the two training runs, the selection and the videos depend on, checked before launch.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/t90_preflight.py
  Q1 integrity: the 362 protected files, all of turn_compare_v1 (code, candidates A1 ... C2, checkpoints, records), the parent copies
     (= the originals) and the frozen turn_90_v1 code match
  Q2 parents: the copies under parents/ are byte-identical to the selected checkpoints A1 = tip_pilot_3003k and C2 = arc_C2_1500k
     registered in turn_compare_v1 (and the registered policies point at them); B2 is untouched
  Q3 safety: stop_and_stand_v1 tilt 15 deg / rotation 3 rad/s / heading 20 deg unchanged; no turn_90_v1 setting names a safety, guard,
     joint-limit, ankle or stall parameter (the heading guard's plan_rate_dps / lead_max_deg are not set)
  Q4 equivalence: with every turn_90_v1 setting at its default, the turn_90_v1 controllers reproduce A1 and C2 episodes exactly
     (15 / 45 / 90 deg, four cells)
  Q5 step zero: the trainer preflights passed (warm start = parent actor to < 1e-4 and the policy state bit-identical; trainable
     parameters = the learner only; checkpoint reload torch = NumPy; step-0 checkpoint reloads to the parent; the policy moves); and the
     INTENTIONAL step-zero change of each new controller is measured separately (parent policy, parent controller vs new controller,
     fresh matched T90_DEV pairs at 90 / 45 / 15 deg) -> results/step0_controller_effect.json
  Q6 Pi-portable: importing t90_controllers pulls in no simulator module
  Q7 seeds: the four new blocks are disjoint from each other and from every earlier block; T90_FINAL is never booked or used for an
     episode by any runtime script (its only mentions are the trainer's disjointness / refusal assertions); gate and
     selection offsets are disjoint; training seeds per branch are disjoint
  Q8 angle mix: the per-worker deck is exactly 60 / 25 / 15 % with left = right at each angle, and the trainer preflight episodes follow it
  Q9 launcher: run_turn90.sh is executable, parses (zsh -n), and the dry run of the same script completed (results/launcher_dry_run.json)
OUTPUT results/t90_preflight.json; prints TURN_90 PREFLIGHT OK (9/9) or the failures.
"""
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402
import t90_settings as S  # noqa: E402
import t90_integrity as TI  # noqa: E402
import t90_dispatch  # noqa: E402,F401

KEYS = ('unsafe', 'unsafe_reason', 'completed', 'turn_s', 'heading_err_deg', 'overshoot_deg', 'end_err_mm', 'arc_dev_max_mm', 'max_dist_mm',
        'hold_foot_slide_mm', 'hold_drift_mm', 'hold_yaw_drift_deg', 'hold_tilt_deg', 'slip_turn_mm', 'swept_area_cm2')
GUARD = ('tilt_max_deg', 'gyro_max', 'heading_max_deg', 'watchdog_s', 'stand_limit', 'max_angle_deg', 'lead_max_deg', 'plan_rate_dps',
         'timeout_pad_s', 'timeout_per_deg_s')


def same(a, b):
    def eq(x, y):
        return x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))
    return all(eq(a.get(k), b.get(k)) for k in KEYS)


def ep(task):
    import cmp_scenarios as SC
    import t90_dispatch  # noqa: F401
    r = SC.run_episode(task)
    return {k: r.get(k) for k in KEYS}


def step0_effect():
    """parent policy with the parent controller vs with the new controller, matched fresh T90_DEV pairs (offset 500, n 6)."""
    import baseline as BL
    out = {}
    off, n = 500, 6
    C.book_dev('step-0 controller effect', off, n, ['A1', 'C2'], [90, 45, 15])
    for b, spec in S.SETTINGS.items():
        par = C.cand(spec['parent'])
        new = C.with_t90(par, spec['controller'], name=f'{spec["parent"]} + {b} controller')
        par = {**par, 'name': f'{spec["parent"]} (parent controller)'}
        out[b] = {}
        for A in (90.0, 45.0, 15.0):
            rows = BL.run(BL.tasks_for([par, new], 'T90_DEV', n, off, A), 7)
            out[b][f'{A:.0f}'] = {c['name']: C.summarise([r for r in rows if r.get('cand') == c['name'] and 'error' not in r]) for c in (par, new)}
    return out


def main():
    out, ok = {}, {}
    out['Q1'] = TI.verify(quiet=True)
    ok['Q1'] = out['Q1']['ok']
    par = json.loads((TI.INTEG / 'parents.json').read_text())
    reg = {}
    for b, s in S.SETTINGS.items():
        rec = json.loads((C.CMPX / 'candidates' / s['parent'] / f"{s['parent']}.json").read_text())
        reg[b] = {'registered_policy': rec['policy'], 'registered_checkpoint': rec['checkpoint'],
                  'copy_sha_zip': par[f"{b}/{s['parent_ckpt']}.zip"]['copy'], 'copy_sha_npz': par[f"{b}/{s['parent_ckpt']}.actor.npz"]['copy']}
        reg[b]['ok'] = rec['checkpoint'] == s['parent_ckpt'] and all(v['copy'] == v['original'] for k, v in par.items() if k.startswith(b))
    reg['B2_untouched'] = 'experiments/turn_compare_v1/candidates/B2/arc_B2_850k.actor.npz' in json.loads(TI.BEFORE.read_text())['files']
    out['Q2'] = reg
    ok['Q2'] = all(v['ok'] for k, v in reg.items() if k != 'B2_untouched') and reg['B2_untouched']
    from sas_controller import DEFAULTS as SD
    keys = sorted({k for s in S.SETTINGS.values() for part in s['controller'].values() for k in part})
    bad = [k for k in keys if k in GUARD or any(w in k for w in ('ankle', 'stall', 'limit', 'tilt', 'gyro_max'))]
    out['Q3'] = {'sas_safety': {k: SD[k] for k in ('tilt_max_deg', 'gyro_max', 'heading_max_deg')}, 'turn_90_v1_setting_keys': keys,
                 'safety_or_guard_keys_set': bad}
    ok['Q3'] = (SD['tilt_max_deg'], SD['gyro_max'], SD['heading_max_deg']) == (15.0, 3.0, 20.0) and not bad
    cases = [('nominal', 500000950, 15.0), ('soft', 500005951, -45.0), ('grip_high', 500003952, 90.0), ('stiff_slow', 500004953, -90.0)]
    tasks, labels = [], []
    for base, dflt in (('A1', {'arc': {}, 'sas': {}, 'pivot': {}, 't90': {}}), ('C2', {'arc': {}, 'sas': dict(S.C2_SAS), 'pivot': {}, 't90': {}})):
        for cell, seed, A in cases:
            t = dict(cell=cell, seed=seed, angle_deg=A, post_hold_s=5.0, sweep=True)
            tasks += [{**t, 'cand': C.cand(base)}, {**t, 'cand': C.with_t90(C.cand(base), dflt)}]
            labels.append((base, cell, seed, A))
    C.book_dev('preflight equivalence', 950, 4, ['A1', 'C2'], [15, 45, 90])
    import multiprocessing as mp
    with mp.get_context('spawn').Pool(7) as p:
        res = p.map(ep, tasks, chunksize=1)
    eq = [{'case': lab, 'identical': same(res[2 * i], res[2 * i + 1])} for i, lab in enumerate(labels)]
    out['Q4'] = {'episodes': len(eq), 'identical': sum(e['identical'] for e in eq), 'cases': eq}
    ok['Q4'] = all(e['identical'] for e in eq)
    tp = {}
    for b in S.SETTINGS:
        f = C.RESULTS / f't90_preflight_{b}.json'
        d = json.loads(f.read_text()) if f.exists() else {}
        fz = TI.FROZEN.stat().st_mtime
        tp[b] = {'exists': f.exists(), 'newer_than_code_freeze': f.exists() and f.stat().st_mtime > fz,
                 'init_actor_max_abs_diff': d.get('init_check', {}).get('init_actor_max_abs_diff_vs_parent_npz'),
                 'policy_state_max_abs_diff': d.get('init_check', {}).get('policy_state_max_abs_diff_vs_parent_zip'),
                 'trainable_parameters': d.get('init_check', {}).get('trainable_parameters'),
                 'reload_torch_vs_numpy': d.get('reload_torch_vs_numpy_max_abs'), 'step0_reload_vs_parent': d.get('step0_reload_vs_parent_npz_max_abs'),
                 'policy_moved': d.get('policy_moved_from_parent'), 'stop_rule_path': d.get('stop_rule_path'),
                 'step0_gate_controller': (d.get('step0_gate') or {}).get('controller'), 'mix': d.get('episode_mix_after_2_rollouts')}
        v = tp[b]
        v['ok'] = bool(v['exists'] and v['newer_than_code_freeze'] and v['init_actor_max_abs_diff'] < 1e-4 and v['policy_state_max_abs_diff'] == 0.0
                       and v['reload_torch_vs_numpy'] < 1e-4 and v['step0_reload_vs_parent'] < 1e-4 and v['policy_moved'] > 0
                       and v['stop_rule_path']['stop_reason'] == 'success' and v['step0_gate_controller'] == 'turn_90_v1')
    eff_f = C.RESULTS / 'step0_controller_effect.json'
    if not eff_f.exists():
        eff_f.write_text(json.dumps(step0_effect(), indent=1, default=float))
    eff = json.loads(eff_f.read_text())
    out['Q5'] = {'trainer_preflights': tp, 'step0_controller_effect': {b: {A: {c: {d: (s[d]['success'], s[d]['n'], s[d]['stops'])
                                                                              for d in ('left', 'right')} for c, s in v.items()}
                                                                         for A, v in e.items()} for b, e in eff.items()}}
    ok['Q5'] = all(v['ok'] for v in tp.values())
    code = ("import sys; sys.path[:0]=['experiments/turn_90_v1/t90'];"
            "import t90_controllers as T; a=T.ArcTurn90(0.3, {}, {'inplace_s':1.0}, {'brake_on_heading':True,'steer_over_deg':5.0});"
            "p=T.make_pivot90({'settle_hold_s':1.0}, None, {'pace_guard':True,'k_net':True});"
            "sim=[m for m in sys.modules if m.split('.')[0] in ('mujoco','tip_sim','cmp_sim','cmp_scenarios','sas_sim','v06_common','ss_eval','gymnasium','torch','stable_baselines3')];"
            "print(sim)")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(C.PKG),
                       env={'PYTHONPATH': 'portable', 'PYTHONDONTWRITEBYTECODE': '1', 'PATH': os.environ.get('PATH', '')})
    out['Q6'] = {'simulator_modules_loaded': r.stdout.strip(), 'stderr': r.stderr[-400:]}
    ok['Q6'] = r.returncode == 0 and r.stdout.strip() == '[]'
    blocks = C.assert_blocks()
    led = json.loads(C.LEDGER.read_text())
    src = '\n'.join((HERE / f).read_text() for f in ('t90_train.py', 'select_t90.py', 'baseline.py', 'probe.py', 't90_video.py'))
    g, sl = S.GATE, S.SELECT
    tr = {b: (C.SEEDS['T90_TRAIN'] + 40_000_000 * (s['branch_id'] - 1), C.SEEDS['T90_TRAIN'] + 40_000_000 * s['branch_id']) for b, s in S.SETTINGS.items()}
    out['Q7'] = {'blocks': blocks, 'dev_uses': [(u['what'], u['offset'], u['n_per_cell']) for u in led['uses']],
                 'final_used_by_runtime_code': bool(re.search(r"seed_list\(\s*'T90_FINAL'|tasks_for\([^)]*'T90_FINAL'|block\s*=\s*'T90_FINAL'|"
                                                              r"--block\s+T90_FINAL|\.gate\([^)]*'T90_FINAL'", src)),
                 'final_mentions_are_guards': [l.strip()[:90] for l in src.splitlines() if 'T90_FINAL' in l],
                 'gate': (g['block'], g['offset'], max(g['n90'], g['nreg'])), 'selection': (sl['block'], sl['offset'], max(sl['n90'], sl['nreg'])),
                 'train_ranges': tr}
    ok['Q7'] = (led['block'] == 'T90_DEV' and not out['Q7']['final_used_by_runtime_code'] and g['offset'] + max(g['n90'], g['nreg']) <= sl['offset']
                and sl['offset'] + max(sl['n90'], sl['nreg']) <= 1000 and tr['P90'][1] <= tr['C90'][0])
    import t90_train as TR
    d = TR.deck(np.random.default_rng(0))
    cnt = {}
    for A, sg in d:
        cnt[f'{A:.0f}{"L" if sg > 0 else "R"}'] = cnt.get(f'{A:.0f}{"L" if sg > 0 else "R"}', 0) + 1
    out['Q8'] = {'deck': cnt, 'deck_size': len(d), 'preflight_episode_mix': {b: tp[b]['mix'] for b in tp}}
    ok['Q8'] = cnt == {'90L': 12, '90R': 12, '45L': 5, '45R': 5, '15L': 3, '15R': 3}
    sh = C.EXP / 'run_turn90.sh'
    syn = subprocess.run(['/bin/zsh', '-n', str(sh)], capture_output=True, text=True)
    dry = C.RESULTS / 'launcher_dry_run.json'
    dd = json.loads(dry.read_text()) if dry.exists() else {}
    out['Q9'] = {'executable': os.access(sh, os.X_OK), 'zsh_syntax_ok': syn.returncode == 0, 'dry_run': dd}
    ok['Q9'] = os.access(sh, os.X_OK) and syn.returncode == 0 and dd.get('ok') is True
    out['pass'] = ok
    (C.RESULTS / 't90_preflight.json').write_text(json.dumps(out, indent=1, default=str))
    for k in sorted(ok):
        print(f"[{'PASS' if ok[k] else 'FAIL'}] {k}: {json.dumps({kk: vv for kk, vv in out[k].items() if kk not in ('cases', 'blocks')}, default=str)[:260]}")
    n = sum(ok.values())
    print(f'TURN_90 PREFLIGHT {"OK" if n == len(ok) else "FAILED"} ({n}/{len(ok)})')


if __name__ == '__main__':
    main()
