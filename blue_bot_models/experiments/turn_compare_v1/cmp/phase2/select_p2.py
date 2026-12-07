#!/usr/bin/env python3
"""Select and register A2 / B2 / C2 on DEVELOPMENT data only (SIMULATION ONLY; evaluation only). The Phase 1 rules, unchanged:
B2 / C2 exactly as select_ckpt.py (B1 / C1), A2 exactly as a1_select.py (A1); every checkpoint is run with its Phase 2 controller.

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/select_p2.py --name A2 --run experiments/turn_compare_v1/runs/A2
STAGE 1 (the run's own CMP_SELECT gate log, 15 deg gates only): score = 100 x stop rate (pooled) + failed gate criteria (left + right)
  + worse-direction endpoint-error p95 / 100 mm (B/C) or max-torso-distance p95 / 100 mm (A); the 6 best, plus every 250K checkpoint
  from 1.5M on, plus the last 15 deg checkpoint, plus any checkpoint copied to mastered/<..>_15deg/.
STAGE 2 (decision, CMP_DEV offset 100, n per cell x 6 cells x left/right at 15 deg: the pairs A1 / B1 / C1 were chosen on):
  1) lowest protective-stop rate, 2) fewest failed criteria (arc criteria / turn_in_place_v1 T1-T6, left + right),
  3) lowest worse-direction heading p95. CMP_VALID and CMP_FINAL are never read.
OUTPUT candidates/<name>/ (checkpoint copy + <name>.json with the Phase 2 controller settings, which cmp_candidates.get() passes on)
and results/<name>_selection.json. A candidate is fixed once registered (an existing folder is never overwritten).
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CMP = HERE.parent
for _p in (str(CMP), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cmp_sim as CS  # noqa: E402
import controllers_v2 as V2  # noqa: E402
import p2_settings as PS  # noqa: E402
import select_ckpt as SK  # noqa: E402   (B1/C1 rule: stage1 / summarize)
import a1_select as A1S  # noqa: E402   (A1 rule: summarize)


def stage1_pivot(run):
    out = []
    for l in (run / 'gates.jsonl').read_text().splitlines():
        g = json.loads(l)
        if g.get('baseline') or abs(g['angle'] - 15.0) > 1e-6:
            continue
        v, f = g['values'], g['fails']
        unsafe = (v['left']['T5_unsafe_rate'] * g['n_left'] + v['right']['T5_unsafe_rate'] * g['n_right']) / max(g['n_left'] + g['n_right'], 1)
        dist = max(v['left']['T3_max_dist_p95_mm'], v['right']['T3_max_dist_p95_mm'])
        out.append({'checkpoint': g['checkpoint'], 'steps': g['steps'], 'unsafe_pooled': unsafe, 'n_fail': len(f['left']) + len(f['right']),
                    'dist_p95_mm': dist, 'score': 100 * unsafe + len(f['left']) + len(f['right']) + dist / 100.0})
    return sorted(out, key=lambda r: r['score'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True, choices=sorted(PS.SETTINGS))
    ap.add_argument('--run', required=True)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--shortlist', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--candidates-root', default=str(CS.EXP / 'candidates'))
    ap.add_argument('--results', default=str(CS.EXP / 'results'))
    a = ap.parse_args()
    import cmp_scenarios as SC
    spec = PS.SETTINGS[a.name]
    run = Path(a.run).resolve()
    cfg = json.loads((run / 'config.json').read_text())
    assert cfg['cand'] == a.name and cfg['phase2_settings'] == json.loads(json.dumps(spec['v2'])), 'run / settings mismatch'
    kind = spec['kind']
    R = cfg.get('radius_m')
    s1 = SK.stage1(run) if kind == 'arc' else stage1_pivot(run)
    if not s1:
        raise SystemExit(f'{run}: no 15 deg gate records yet')
    late = [r['checkpoint'] for r in sorted(s1, key=lambda r: r['steps']) if r['steps'] >= 1_500_000 and (r['steps'] // 1000) % 250 < 1]
    last = max(s1, key=lambda r: r['steps'])['checkpoint']
    mdir = run / 'mastered' / ('arc_15deg' if kind == 'arc' else 'turn_15deg')
    mast = [p.name.replace('.actor.npz', '') for p in mdir.glob('*.actor.npz')] if mdir.exists() else []
    names = list(dict.fromkeys([r['checkpoint'] for r in s1[:a.shortlist]] + late + [last] + mast))
    tasks = []
    for nm in names:
        cand = {'name': nm, 'kind': kind, 'policy': str(run / 'checkpoints' / f'{nm}.actor.npz'), 'v2': spec['v2']}
        if kind == 'arc':
            cand['radius'] = R
        tasks += SC.matched_tasks(cand, 'CMP_DEV', a.n, 15.0, offset=100, post_hold_s=5.0, sweep=False)
    t0 = time.time()
    rows = SC.run_many(tasks, a.workers, label=f'{a.name} stage 2')
    ok = [r for r in rows if 'error' not in r]
    assert ok and all(r.get('controller') == V2.VERSION for r in ok), 'a selection episode was not run by the Phase 2 controller'
    if kind == 'arc':
        s2 = {nm: SK.summarize([r for r in rows if r['cand'] == nm], R) for nm in names}
        crit = 'arc criteria'
    else:
        s2 = {nm: A1S.summarize([r for r in rows if r['cand'] == nm]) for nm in names}
        crit = 'T1-T6 criteria'
    ranked = sorted(names, key=lambda n: (round(s2[n]['unsafe_pooled'], 4), s2[n]['n_fail'], s2[n]['heading_p95_worse']))
    pick = ranked[0]
    why = (f"{pick}: lowest protective-stop rate on the CMP_DEV selection pairs ({100 * s2[pick]['unsafe_pooled']:.1f} %, last checkpoint {last}: "
           f"{100 * s2[last]['unsafe_pooled']:.1f} %), {s2[pick]['n_fail']} failed {crit} (left + right), worse-direction heading p95 "
           f"{s2[pick]['heading_p95_worse']:.1f} deg. Phase 2 controller {json.dumps(spec['v2'])}.")
    Path(a.results).mkdir(parents=True, exist_ok=True)
    dst = Path(a.candidates_root) / a.name
    if dst.exists():
        raise SystemExit(f'{dst} exists: {a.name} is already registered (candidates are fixed once chosen)')
    (Path(a.results) / f'{a.name}_selection.json').write_text(json.dumps({'chosen': pick, 'why': why, 'rule': __doc__, 'run': str(run),
                                                                          'radius_m': R, 'phase2_settings': spec['v2'], 'stage1': s1, 'stage2': s2,
                                                                          'ranked': ranked, 'wall_s': time.time() - t0,
                                                                          'seeds': f'CMP_DEV offset 100, n={a.n} per cell, 6 cells, left/right, 15 deg'},
                                                                         indent=1, default=float))
    dst.mkdir(parents=True)
    for ext in ('.zip', '.actor.npz', '.json'):
        src = run / 'checkpoints' / f'{pick}{ext}'
        if src.exists():
            shutil.copy2(src, dst / src.name)
    rec = {'candidate': a.name, 'kind': kind, 'source_run': str(run.relative_to(CS.EXP)) if str(run).startswith(str(CS.EXP)) else str(run),
           'checkpoint': pick, 'policy': f'{pick}.actor.npz', 'v2': spec['v2'], 'controller': V2.VERSION, 'warm_start': cfg['init_from'], 'why': why}
    if kind == 'arc':
        rec['radius_m'] = R
    (dst / f'{a.name}.json').write_text(json.dumps(rec, indent=1))
    for nm in ranked:
        s = s2[nm]
        print(f"{nm:16s} stops {100 * s['unsafe_pooled']:5.1f} %  fails {s['n_fail']:2d}  heading p95 {s['heading_p95_worse']:5.1f}  n {s['n']}")
    print(f'{a.name} =', why)


if __name__ == '__main__':
    main()
