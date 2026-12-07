#!/usr/bin/env python3
"""turn_90_v1 controller probes (SIMULATION ONLY, T90_DEV seeds, the parent policies unchanged): each candidate change alone, then
combined. Every variant runs on the same matched (cell, seed, direction) list; traced read-only for the phase breakdown.

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v1/t90/probe.py --set pivot --angle 90 --offset 200 --n 10
    sets: pivot | arc | pivot_combo | arc_combo | pivot_reg | arc_reg  (VARIANTS below)
OUTPUT results/probe_<set>_<angle>deg.json and a printed table (left / right separately).
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t90_common as C  # noqa: E402
import baseline as BL  # noqa: E402

C2_SAS = {'inplace_s': 0.3, 'fade_after_brake': True, 'settle_hold_s': 1.0}       # C2's registered Phase 2 settings (checked below)
PIV = lambda pivot=None, t90=None: {'arc': {}, 'sas': {}, 'pivot': dict(pivot or {}), 't90': dict(t90 or {})}
ARC = lambda t90=None: {'arc': {}, 'sas': dict(C2_SAS), 'pivot': {}, 't90': dict(t90 or {})}
VARIANTS = {
    'pivot': [('A1', None), ('A1 t90 defaults', PIV()), ('pace guard', PIV(t90={'pace_guard': True})),
              ('return step 0.6/0.4', PIV({'fade_s': 0.6, 'blend_s': 0.4})), ('settle hold 1.0 s', PIV({'settle_hold_s': 1.0})),
              ('net step gain', PIV(t90={'k_net': True}))],
    'arc': [('C2', None), ('C2 t90 defaults', ARC()), ('heading brake tau 0.3', ARC({'brake_on_heading': True, 'brake_tau_s': 0.3})),
            ('heading brake tau 0.5', ARC({'brake_on_heading': True, 'brake_tau_s': 0.5})),
            ('heading brake tau 0.7', ARC({'brake_on_heading': True, 'brake_tau_s': 0.7}))],
}


def variants(name):
    if name in VARIANTS:
        return VARIANTS[name]
    f = C.RESULTS / f'probe_sets.json'
    return [(k, v) for k, v in json.loads(f.read_text())[name]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--angle', type=float, default=90.0)
    ap.add_argument('--offset', type=int, default=200)
    ap.add_argument('--n', type=int, default=10)
    ap.add_argument('--cells', default='')
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    vs = variants(a.set)
    base = 'A1' if a.set.startswith('pivot') else 'C2'
    bc = C.cand(base)
    if base == 'C2':
        assert bc['v2']['sas'] == C2_SAS and not bc['v2']['arc'], bc['v2']
    C.book_dev('controller probes', a.offset, a.n, [base], [a.angle])
    cands = []
    for lab, s in vs:
        c = copy.deepcopy(bc) if s is None else C.with_t90(bc, s)
        c['name'] = lab
        cands.append(c)
    cells = a.cells.split(',') if a.cells else None
    t0 = time.time()
    rows = BL.run(BL.tasks_for(cands, 'T90_DEV', a.n, a.offset, a.angle, cells), a.workers, a.set)
    out = {'set': a.set, 'angle': a.angle, 'offset': a.offset, 'n_per_cell': a.n, 'base': base, 'variants': {}, 'wall_s': time.time() - t0}
    for lab, s in vs:
        rr = [r for r in rows if r.get('cand') == lab]
        out['variants'][lab] = {'settings': s, 'summary': C.summarise([r for r in rr if 'error' not in r]), 'phases': BL.phase_table(rr),
                                'errors': [r.get('tb', '')[-400:] for r in rr if 'error' in r][:2]}
    (C.RESULTS / f'probe_{a.set}_{a.angle:.0f}deg.json').write_text(json.dumps(out, indent=1, default=float))
    (C.RESULTS / f'probe_{a.set}_{a.angle:.0f}deg_rows.json').write_text(json.dumps(rows, default=float))
    print(f"\n{a.set} at {a.angle:.0f} deg, T90_DEV offset {a.offset}, n {a.n}/cell, {time.time() - t0:.0f} s")
    for lab, _ in vs:
        v = out['variants'][lab]
        for d in ('left', 'right'):
            s, p = v['summary'][d], v['phases'][d]
            hb = p['at_braking']['heading_deg']
            print(f"{lab:24s} {d:5s} succ {s['success']:3d}/{s['n']:3d} stops {s['stops']:2d} {s['stop_reasons']} miss {s['heading_miss']:2d} "
                  f"holdfail {s['hold_fail']:2d} {s['hold_fail_limits']} |err|p95 {s['heading_abs_err_p95_deg']:5.1f} over {s['overshoot_p95_deg']:4.1f} "
                  f"turn {s['turn_s_median']:5.1f}/{s['turn_s_p95']:5.1f} tq {s['time_to_qualified_s_median']:5.1f} slide {s['hold_foot_slide_p95_mm']:4.1f} "
                  f"swept {s['swept_area_cm2_p95']:5.0f} clr {s['clearance_radius_p95_mm']:4.0f}"
                  + (f" end {s['end_err_mm_median']:4.0f}/{s['end_err_mm_p95']:4.0f}" if 'end_err_mm_median' in s else '')
                  + f" | wrong {p['first_wrong_phase']}" + (f" brake@{hb['median']:.0f}" if hb else '') + (f" ERR {len(v['errors'])}" if v['errors'] else ''))


if __name__ == '__main__':
    main()
