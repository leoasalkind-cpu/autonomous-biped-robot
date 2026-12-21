#!/usr/bin/env python3
"""Diagnosis for the 2026-12-09 campaign from the overnight rows at 1.839 kg (overnight_20261208/results/final_*_rows.json; those FINAL seeds
are spent: diagnosis only, never used for the comparison below). Writes results/diag_c3.json."""
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OVN = HERE.parent / 'overnight_20261208' / 'results'
FOOT = ('stance_share', 'step_mm', 'lift_mm', 'slip_mmps')


def tbin(t):
    return 'first 1 s' if t < 1 else 'startup 1-3 s' if t < 3 else 'steady 3-10 s'


def corr(a, b):
    n = len(a)
    if n < 3:
        return None
    ma, mb = sum(a) / n, sum(b) / n
    sa, sb = math.sqrt(sum((x - ma) ** 2 for x in a)), math.sqrt(sum((y - mb) ** 2 for y in b))
    return round(sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb), 3) if sa and sb else None


def asym(r, k):
    return (r['foot']['phys_left'].get(k) or 0) - (r['foot']['phys_right'].get(k) or 0)


def main():
    out = {'source': str(OVN), 'mass': '1.839', 'families': {}}
    for fam in ('v13', 'v19'):
        R = [r for r in json.loads((OVN / f'final_{fam}_rows.json').read_text()) if r['mass'] == '1.839']
        F = {}
        for lbl in sorted({r['label'] for r in R}):
            X = [r for r in R if r['label'] == lbl]
            walk_fail = [r for r in X if r['stop'] and r['stop_t'] <= 10.02]
            d = {'by_cond_reason_phase': Counter(f"{r['cond']}|{r['stop']}|{tbin(r['stop_t'])}" for r in walk_fail),
                 'tilt_stop_peaks': [{'cond': r['cond'], 't': round(r['stop_t'], 2), 'pitch_max': round(r['pitch_raw']['max'], 1),
                                      'roll_extremes': [round(v, 1) for v in r['roll_signed_extremes']], 'seed': r['seed']} for r in walk_fail if 'tilt' in r['stop']]}
            if fam == 'v19':
                N = [r for r in X if r['cond'] == 'nominal']
                walked = [r for r in N if not (r['stop'] and r['stop_t'] <= 10.02)]
                br = [r for r in walked if r.get('brake')]
                rr = [r for r in N if r.get('restart_reached')]
                rs = [r['restart'] for r in rr]
                d['phases_nominal'] = {'walk': f'{len(walked)}/{len(N)} completed', 'brake_hold_ok': f"{sum(1 for r in br if r['brake'].get('hold_ok'))}/{len(walked)}",
                                       'restart_walk': f"{sum(1 for s in rs if s.get('walk_completed'))}/{len(rr)}",
                                       'restart_failures': Counter(f"{s.get('stop')}@{'first 1 s' if (s.get('stop_t_rel') or 9) < 1 else 'later'}" for s in rs
                                                                   if s.get('stop') and not s.get('walk_completed')),
                                       'restart_hold_ok': f"{sum(1 for s in rs if s.get('hold_ok'))}/{len(rr)}"}
            C = [r for r in X if r['completed'] and min(r['foot']['phys_left'].get('n_steps', 0), r['foot']['phys_right'].get('n_steps', 0)) >= 5]
            lat = [100 * r['lat_end_m'] for r in C]
            head = [r['head_end_deg'] for r in C]
            d['foot_asym_L_minus_R'] = {k: {'mean': round(sum(asym(r, k) for r in C) / len(C), 4), 'corr_signed_lateral': corr([asym(r, k) for r in C], lat),
                                            'corr_heading': corr([asym(r, k) for r in C], head)} for k in FOOT}
            S = [r for r in X if r['stop'] and 3 <= r['stop_t'] <= 10.02]
            d['abs_asym_failed_steady_vs_completed'] = {k: {'failed': round(sum(abs(asym(r, k)) for r in S) / len(S), 3) if S else None, 'n_failed': len(S),
                                                            'completed': round(sum(abs(asym(r, k)) for r in C) / len(C), 3)} for k in FOOT}
            d['lat_signed_mean_cm_by_cond'] = {c: round(sum(100 * r['lat_end_m'] for r in X if r['cond'] == c and r['completed']) /
                                                        max(1, sum(1 for r in X if r['cond'] == c and r['completed'])), 2) for c in sorted({r['cond'] for r in X})}
            F[lbl] = d
        out['families'][fam] = F
    (HERE / 'results' / 'diag_c3.json').write_text(json.dumps(out, indent=1, default=dict) + '\n')
    print('written results/diag_c3.json')


if __name__ == '__main__':
    main()
