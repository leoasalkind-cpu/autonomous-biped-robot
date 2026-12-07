#!/usr/bin/env python3
"""Phase 2 preflight (SIMULATION ONLY): everything A2 / B2 / C2 training and evaluation depend on, checked before launch.

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/phase2_preflight.py
  P1 protected files (362), the 8 frozen Phase 1 training modules, the frozen Phase 2 code and the three Phase 1 base checkpoints match
  P2 safety limits unchanged: stop_and_stand_v1 tilt 15 deg / rotation 3 rad/s / heading 20 deg; no Phase 2 setting names a safety,
     joint-limit, ankle-floor or stall parameter; the plant's stop rules are protected files (P1)
  P3 with every Phase 2 setting at its default the Phase 2 controllers reproduce the Phase 1 episodes exactly (A1, B1, C1; 15 and 45 deg)
  P4 B2 and C2 are identical except the radius (same settings object, same trainer, reward, PPO, curriculum, budget; warm start = own Phase 1)
  P5 the Phase 2 controllers are Pi-portable: importing them pulls in no simulator module
  P6 seeds: CMP_FINAL never used; CMP_VALID used once (Phase 1); Phase 2 DEV uses inside the Phase 2 ranges; training seeds new
  P7 the evaluation path builds Phase 2 controllers in pool workers (cmp_scenarios.run_many) and passes registered settings (cmp_candidates)
  P8 the three trainer preflights (p2_train.py --preflight) passed on the frozen code
OUTPUT results/phase2/p2_preflight.json; prints PHASE 2 PREFLIGHT OK (8/8) or the failures.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMP = HERE.parent
for _p in (str(CMP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cmp_sim as CS  # noqa: E402
import p2_settings as PS  # noqa: E402
import p2_train as PT  # noqa: E402
import controllers_v2 as V2  # noqa: E402

KEYS = ('unsafe', 'unsafe_reason', 'completed', 'turn_s', 'heading_err_deg', 'overshoot_deg', 'end_err_mm', 'arc_dev_max_mm', 'max_dist_mm',
        'hold_foot_slide_mm', 'hold_drift_mm', 'hold_yaw_drift_deg', 'hold_tilt_deg', 'slip_turn_mm')
SAFETY = ('tilt_max_deg', 'gyro_max', 'heading_max_deg', 'watchdog_s', 'stand_limit', 'max_angle_deg', 'lead_max_deg')


def same(a, b):
    return all(a[k] == b[k] or (isinstance(a[k], float) and isinstance(b[k], float) and math.isnan(a[k]) and math.isnan(b[k])) for k in KEYS)


def main():
    out, ok = {}, {}
    out['P1'] = PT.integrity()
    ok['P1'] = True
    from sas_controller import DEFAULTS as SD
    bad = [k for v in PS.SETTINGS.values() for part in v['v2'].values() for k in part if k in SAFETY or 'ankle' in k or 'stall' in k or 'limit' in k]
    out['P2'] = {'sas_safety': {k: SD[k] for k in ('tilt_max_deg', 'gyro_max', 'heading_max_deg')}, 'phase2_keys': sorted({k for v in PS.SETTINGS.values()
                                                                                                                       for p in v['v2'].values() for k in p}),
                 'safety_keys_touched': bad}
    ok['P2'] = (SD['tilt_max_deg'], SD['gyro_max'], SD['heading_max_deg']) == (15.0, 3.0, 20.0) and not bad
    import cmp_scenarios as SC
    import cmp_candidates as CC
    eq = []
    for base, over in (('A1', {'pivot': {}}), ('B1', {'arc': {}}), ('C1', {'arc': {}}), ('B1', {'arc': {'steer_delay_s': 0.0, 'steer_ramp_s': 0.0}}),
                       ('A1', {'pivot': {'reset_settle_s': 0.0}})):
        for cell, seed, ang in (('nominal', 300000450, 15), ('soft', 300005451, -15), ('grip_high', 300003452, 45), ('stiff_slow', 300004453, -45)):
            t = dict(cell=cell, seed=seed, angle_deg=ang, post_hold_s=5.0, sweep=False)
            r1 = SC.run_episode({**t, 'cand': CC.get(base)})
            r2 = SC.run_episode({**t, 'cand': V2.with_settings(CC.get(base), **over)})
            eq.append({'base': base, 'settings': over, 'case': [cell, seed, ang], 'identical': same(r1, r2)})
    out['P3'] = {'episodes': len(eq), 'identical': sum(e['identical'] for e in eq), 'cases': eq}
    ok['P3'] = all(e['identical'] for e in eq)
    b, c = PS.SETTINGS['B2'], PS.SETTINGS['C2']
    out['P4'] = {'same_settings_object': b['v2'] is c['v2'], 'settings': b['v2'], 'radius': {'B2': CS.RADII[b['branch']], 'C2': CS.RADII[c['branch']]},
                 'warm_start': {'B2': str(b['init'].relative_to(CS.EXP)), 'C2': str(c['init'].relative_to(CS.EXP))},
                 'trainer': 'p2_train.py with arc_train.PPO_CFG / PLAN / REWARD / STAGES / GATE for both'}
    ok['P4'] = b['v2'] is c['v2'] and b['kind'] == c['kind'] == 'arc' and b['branch'] == 'B' and c['branch'] == 'C'
    code = ("import sys; sys.path[:0]=['experiments/turn_compare_v1/cmp/phase2','experiments/turn_compare_v1/cmp'];"
            "import turn_v2 as V; c=V.ArcTurnV2(0.2, {}, {'inplace_s':0.3}); p=V.make_pivot_v2({'fade_s':0.6});"
            "sim=[m for m in sys.modules if m.split('.')[0] in ('mujoco','tip_sim','cmp_sim','cmp_scenarios','sas_sim','v06_common','ss_eval','gymnasium','torch')];"
            "print(sim)")
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, cwd=str(CS.PKG), env={'PYTHONPATH': 'portable', 'PYTHONDONTWRITEBYTECODE': '1'})
    sim = r.stdout.strip()
    out['P5'] = {'simulator_modules_loaded_by_import': sim, 'stderr': r.stderr[-500:]}
    ok['P5'] = r.returncode == 0 and sim == '[]'
    led = json.loads((CS.EXP / 'results' / 'seed_ledger.json').read_text())
    blocks = [u['block'] for u in led['uses']]
    p2l = json.loads((CS.EXP / 'results' / 'phase2' / 'dev_seed_ledger.json').read_text())
    inside = all(any(lo <= u['offset'] and u['offset'] + u['n_per_cell'] <= hi for lo, hi in p2l['ranges']) for u in p2l['uses'])
    out['P6'] = {'cmp_seed_ledger_blocks': blocks, 'phase2_dev_uses': len(p2l['uses']), 'all_inside_phase2_ranges': inside,
                 'train_seed_offset': PS.SEED_OFFSET, 'gate_block': PS.GATE_BLOCK}
    ok['P6'] = 'CMP_FINAL' not in blocks and blocks.count('CMP_VALID') == 1 and inside and PS.SEED_OFFSET >= 1 and PS.GATE_BLOCK == 'CMP_SELECT'
    cand = V2.with_settings(CC.get('B1'), **PS.SETTINGS['B2']['v2'])
    rows = SC.run_many(SC.matched_tasks(cand, 'CMP_DEV', 1, 15.0, cells=['nominal'], offset=899, post_hold_s=1.0, sweep=False), 2)
    out['P7'] = {'run_many_is_phase2': SC.run_many is V2.run_many_v2, 'worker_rows_marked': [r.get('controller') for r in rows],
                 'registry_passes_v2': 'v2' in CC.get.__code__.co_names or "d.get('v2')" in Path(CC.__file__).read_text()}
    ok['P7'] = out['P7']['run_many_is_phase2'] and all(m == V2.VERSION for m in out['P7']['worker_rows_marked']) and out['P7']['registry_passes_v2']
    fz = json.loads(PT.FROZEN_P2.read_text())
    tp = {}
    for nm in ('A2', 'B2', 'C2'):
        f = CS.EXP / 'results' / 'phase2' / f'p2_preflight_{nm}.json'
        d = json.loads(f.read_text()) if f.exists() else {}
        tp[nm] = {'exists': f.exists(), 'newer_than_freeze': f.exists() and f.stat().st_mtime > PT.FROZEN_P2.stat().st_mtime,
                  'init_actor_max_abs_diff': d.get('init_check', {}).get('init_actor_max_abs_diff'),
                  'torch_vs_numpy_max_abs': d.get('torch_vs_numpy_max_abs'), 'policy_moved_from_init': d.get('policy_moved_from_init'),
                  'mastery_stage_after': d.get('mastery_path', {}).get('stage_after'), 'start_gate_controller': d.get('start_gate', {}).get('controller')}
    out['P8'] = {'freeze_time': fz['time'], 'runs': tp}
    ok['P8'] = all(v['exists'] and v['newer_than_freeze'] and v['init_actor_max_abs_diff'] < 1e-4 and v['torch_vs_numpy_max_abs'] < 1e-4
                   and v['policy_moved_from_init'] > 0 and v['mastery_stage_after'] == 45.0 and v['start_gate_controller'] == V2.VERSION for v in tp.values())
    out['pass'] = ok
    (CS.EXP / 'results' / 'phase2' / 'p2_preflight.json').write_text(json.dumps(out, indent=1, default=str))
    for k in sorted(ok):
        print(f"[{'PASS' if ok[k] else 'FAIL'}] {k}: {json.dumps({kk: vv for kk, vv in out[k].items() if kk != 'cases'}, default=str)[:300]}")
    n = sum(ok.values())
    print(f'PHASE 2 PREFLIGHT {"OK" if n == len(ok) else "FAILED"} ({n}/{len(ok)})')


if __name__ == '__main__':
    main()
