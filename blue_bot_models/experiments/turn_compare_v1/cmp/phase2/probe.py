#!/usr/bin/env python3
"""Phase 2 DEV change probes (SIMULATION ONLY, evaluation only, CMP_DEV only; CMP_VALID / CMP_FINAL never read).

    PYTHONPATH=portable .venv/bin/python experiments/turn_compare_v1/cmp/phase2/probe.py --set onset --angle 15 --offset 400
    sets: onset | brake | combo (B1 and C1 policies with the IDENTICAL setting for both radii) ; areturn | acombo (A1 policy)

Each variant runs the selected Phase 1 checkpoint (the warm start of the matching Phase 2 run) with one Phase 2 controller setting,
on the SAME matched (cell, seed, left/right) pairs as every other variant of the set. Every episode is the scored episode, traced
(motion_trace) so that the first weight transfer (first foot unloaded below the airborne threshold after the command), the steering
onset, the stance at HOLD_HOME and the 5 s hold are measured. Output: results/phase2/probe_<set>_<A>deg.json, printed table.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import cmp_sim as CS  # noqa: E402
import p2_common as P2  # noqa: E402

T6 = dict(yaw=0.5, drift=5.0, slide=3.0, loaded=0.99, tilt=3.0)
SETS = {
    # B2 / C2 steering onset (the walker's heading target held at the start heading until steer_delay_s after the command).
    # The first weight transfer is measured in every episode; delays are reported relative to it.
    'onset': {'P1': {}, 'd0.20': {'arc': {'steer_delay_s': 0.20}}, 'd0.38': {'arc': {'steer_delay_s': 0.38}},
              'd0.55': {'arc': {'steer_delay_s': 0.55}}, 'd0.75': {'arc': {'steer_delay_s': 0.75}},
              'd0.38r0.3': {'arc': {'steer_delay_s': 0.38, 'steer_ramp_s': 0.3}}, 'r0.4': {'arc': {'steer_ramp_s': 0.4}}},
    # B2 / C2 braking / settling (stop_and_stand_v1 parameters; Phase 1 = the frozen baseline: fade at once, fade 0.45 s)
    'brake': {'P1': {}, 'align': {'sas': {'fade_align': True}}, 'align_f0.6': {'sas': {'fade_align': True, 'fade_s': 0.6}},
              'align_inplace0.3': {'sas': {'fade_align': True, 'inplace_s': 0.3, 'fade_after_brake': True}},
              'inplace0.3': {'sas': {'inplace_s': 0.3, 'fade_after_brake': True}},
              'settle1.0': {'sas': {'settle_hold_s': 1.0}}, 'kd_roll0.02': {'sas': {'stand_kd_roll': 0.02}}},
    # A2 return step after the pivot (turn_in_place_v1 parameters; Phase 1 = ramp 0.6 s, fade 0.35 s, blend 0.3 s, reset amp 0.35)
    'areturn': {'P1': {}, 'fade0.6': {'pivot': {'fade_s': 0.6, 'blend_s': 0.4}}, 'ramp1.0': {'pivot': {'ramp_s': 1.0}},
                'resetamp0.5': {'pivot': {'reset_min_amp': 0.5}}, 'resetamp0.2': {'pivot': {'reset_min_amp': 0.2}},
                'settle0.5': {'pivot': {'reset_settle_s': 0.5}}, 'ramp0.8_fade0.6': {'pivot': {'ramp_s': 0.8, 'fade_s': 0.6, 'blend_s': 0.4}}},
}


def worker(task):
    import motion_trace as MT
    cand = task['cand']
    row, rows, plant = MT.trace(cand, task['cell'], task['seed'], task['angle_deg'], post_hold_s=5.0)
    out = {k: row.get(k) for k in ('cell', 'seed', 'angle_deg', 'direction', 'standable', 'unsafe', 'unsafe_reason', 'unsafe_t', 'completed',
                                   'turn_s', 'heading_err_deg', 'overshoot_deg', 'end_err_mm', 'arc_dev_max_mm', 'max_dist_mm', 'final_disp_mm',
                                   'hold_yaw_drift_deg', 'hold_drift_mm', 'hold_foot_slide_mm', 'hold_both_loaded', 'hold_liftoffs',
                                   'hold_tilt_deg', 'stayed_hold', 'slip_turn_mm', 'footprint_err_mm', 'reached_hold')}
    out['variant'], out['branch'] = task['variant'], task['branch']
    out['row'] = {k: v for k, v in row.items() if k not in ('trace', 'plant', 'sweep_mask', 'start', 'events')}
    if not row.get('standable'):
        return out
    A = MT.analyse(row, rows)
    i0 = A['i0']
    t = np.array([r['t'] for r in rows]) - rows[i0]['t']
    lift = next((float(t[i]) for i in range(i0, len(rows)) if min(rows[i]['load_l'], rows[i]['load_r']) < rows[i]['air_thr']), None)
    st = next((float(t[i]) for i in range(i0, len(rows)) if np.isfinite(rows[i]['h_steer_rel']) and abs(rows[i]['h_steer_rel']) > 1e-6), None)
    out['first_lift_s'], out['steer_onset_s'] = lift, st
    app = np.array([r['applied'] for r in rows])
    qs = np.array([r['q_servo'] for r in rows])
    n15 = min(len(rows), i0 + 75)
    out['servo_lag_max_1p5s'] = float(np.abs(app[i0:n15] - qs[i0:n15]).max())
    out['tilt_max_turn'] = float(max(r['tilt_deg'] for r in rows[i0:(A['i_hold'] or len(rows))]))
    out['gyro_max_turn'] = float(max(r['gyro'] for r in rows[i0:(A['i_hold'] or len(rows))]))
    if A['i_hold'] is not None:
        ih = A['i_hold']
        from hold_study import stance
        ft = lambda r: np.array([np.asarray(p, float).reshape(-1, 2).mean(axis=0) for p in r['soles']])
        out['track_narrow_mm'] = stance(ft(rows[i0]), rows[i0]['yaw'])[1] - stance(ft(rows[ih]), rows[ih]['yaw'])[1]
    return out


def hold_ok(r):
    return (r['completed'] and r['stayed_hold'] and abs(r['hold_yaw_drift_deg']) <= T6['yaw'] and r['hold_drift_mm'] <= T6['drift']
            and r['hold_foot_slide_mm'] <= T6['slide'] and r['hold_both_loaded'] >= T6['loaded'] and r['hold_liftoffs'] == 0
            and r['hold_tilt_deg'] <= T6['tilt'])


def stats(rr, kind, A, R=None):
    med = lambda xs: float(np.median(xs)) if len(xs) else float('nan')
    p95 = lambda xs: float(np.percentile(xs, 95)) if len(xs) else float('nan')
    done = [r for r in rr if r['completed'] and not r['unsafe']]
    sg = lambda r: 1.0 if r['angle_deg'] > 0 else -1.0
    err = [sg(r) * r['heading_err_deg'] for r in done]
    s = {'n': len(rr), 'completed': len(done), 'stops': sum(r['unsafe'] for r in rr),
         'stop_reasons': {k: sum(r['unsafe_reason'] == k for r in rr if r['unsafe']) for k in {r['unsafe_reason'] for r in rr if r['unsafe']}},
         'heading_err_mean': float(np.mean(err)) if err else float('nan'), 'heading_abs_p95': p95([abs(e) for e in err]),
         'overshoot_p95': p95([r['overshoot_deg'] for r in done]), 'turn_s_med': med([r['turn_s'] for r in done]),
         'hold_still_rate': float(np.mean([hold_ok(r) for r in rr])) if rr else float('nan'),
         'slide_fail': sum(r['hold_foot_slide_mm'] > 3 for r in done), 'slide_p95': p95([r['hold_foot_slide_mm'] for r in done]),
         'track_narrow_med_mm': med([r['track_narrow_mm'] for r in done if r.get('track_narrow_mm') is not None]),
         'first_lift_med_s': med([r['first_lift_s'] for r in rr if r.get('first_lift_s') is not None]),
         'steer_onset_med_s': med([r['steer_onset_s'] for r in rr if r.get('steer_onset_s') is not None]),
         'onset_minus_lift_med_s': med([r['steer_onset_s'] - r['first_lift_s'] for r in rr if r.get('steer_onset_s') is not None and r.get('first_lift_s') is not None]),
         'servo_lag_max_1p5s_med': med([r['servo_lag_max_1p5s'] for r in rr if 'servo_lag_max_1p5s' in r]),
         'tilt_max_turn_p95': p95([r['tilt_max_turn'] for r in rr if 'tilt_max_turn' in r]),
         'gyro_max_turn_p95': p95([r['gyro_max_turn'] for r in rr if 'gyro_max_turn' in r])}
    if kind == 'arc':
        s.update(end_p95=p95([r['end_err_mm'] for r in done]), end_med=med([r['end_err_mm'] for r in done]),
                 dev_p95=p95([r['arc_dev_max_mm'] for r in done]))
        import arc_criteria as AC
        res = AC.evaluate([r['row'] for r in rr], A, R)
        s['criteria_fails'] = {d: [k for k, v in res[d].items() if not k.startswith('_') and not v['pass']] for d in ('left', 'right')}
    else:
        s.update(max_dist_p95=p95([r['max_dist_mm'] for r in done]), slip_p95=p95([r['slip_turn_mm'] for r in done]),
                 footprint_p95=p95([r['footprint_err_mm'] for r in done]))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--angle', type=float, default=15.0)
    ap.add_argument('--offset', type=int, default=400)
    ap.add_argument('--n', type=int, default=6)
    ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--variants', nargs='*', default=None, help='subset of the set (default all)')
    ap.add_argument('--extra', default=None, help='JSON {name: settings} added to the set (combinations)')
    a = ap.parse_args()
    V = dict(SETS.get(a.set, {}))
    if a.extra:
        V.update(json.loads(a.extra))
    if a.variants:
        V = {k: V[k] for k in a.variants}
    kind = 'pivot' if a.set.startswith('a') else 'arc'
    bases = {'A': 'A1'} if kind == 'pivot' else {'B': 'B1', 'C': 'C1'}
    P2.log_dev_use(f'probe {a.set} {list(V)}', a.offset, a.n, list(bases.values()), a.angle)
    tasks = []
    for v, setting in V.items():
        for br, base in bases.items():
            c = P2.cand(base, name=f'{base}+{v}', **setting) if setting else P2.cand(base, name=f'{base}+{v}', arc={} if kind == 'arc' else None,
                                                                                         pivot={} if kind == 'pivot' else None)
            for cl in CS.CELL_NAMES:
                for s in CS.seed_list('CMP_DEV', cl, a.n, a.offset):
                    for sg in (1, -1):
                        tasks.append({'cand': c, 'cell': cl, 'seed': s, 'angle_deg': sg * a.angle, 'variant': v, 'branch': br})
    t0 = time.time()
    rows = P2.pool_map(worker, tasks, a.workers)
    errs = [r for r in rows if 'error' in r]
    rows = [r for r in rows if 'error' not in r and r.get('standable')]
    res = {}
    for v in V:
        res[v] = {}
        for br in bases:
            rr = [r for r in rows if r['variant'] == v and r['branch'] == br]
            R = CS.RADII.get(br)
            res[v][br] = {'all': stats(rr, kind, a.angle, R), 'left': stats([r for r in rr if r['direction'] == 'left'], kind, a.angle, R),
                          'right': stats([r for r in rr if r['direction'] == 'right'], kind, a.angle, R)}
    out = P2.OUT / f'probe_{a.set}_{a.angle:.0f}deg.json'
    out.write_text(json.dumps({'set': a.set, 'angle': a.angle, 'variants': V, 'results': res, 'errors': errs, 'wall_s': time.time() - t0,
                               'seeds': f'CMP_DEV offset {a.offset}, n={a.n} per cell, 6 cells, left/right', 'rows': rows, 'doc': __doc__},
                              indent=1, default=float))
    print(f'{a.set} {a.angle:.0f} deg, {len(rows)} episodes, {len(errs)} errors, {time.time() - t0:.0f} s')
    for v in V:
        for br in bases:
            s = res[v][br]['all']
            L, Rr = res[v][br]['left'], res[v][br]['right']
            extra = (f"end p95 {s['end_p95']:.0f} dev p95 {s['dev_p95']:.0f} | fails L{len(s['criteria_fails']['left'])} R{len(s['criteria_fails']['right'])}"
                     if kind == 'arc' else f"maxd p95 {s['max_dist_p95']:.0f} slip p95 {s['slip_p95']:.0f}")
            print(f"{v:16s} {br} stops {s['stops']:2d} {s['stop_reasons']} | err mean L {L['heading_err_mean']:+.1f} R {Rr['heading_err_mean']:+.1f} "
                  f"p95 {s['heading_abs_p95']:.1f} ovs {s['overshoot_p95']:.1f} | still {100 * s['hold_still_rate']:.0f}% slide>3 {s['slide_fail']} "
                  f"p95 {s['slide_p95']:.1f} narrow {s['track_narrow_med_mm']:.1f} | t {s['turn_s_med']:.1f} | onset-lift {s['onset_minus_lift_med_s']:+.2f} "
                  f"(lift {s['first_lift_med_s']:.2f}) lag {s['servo_lag_max_1p5s_med']:.1f} tilt95 {s['tilt_max_turn_p95']:.1f} | {extra}")


if __name__ == '__main__':
    main()
