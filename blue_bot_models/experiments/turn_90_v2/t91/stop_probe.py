#!/usr/bin/env python3
"""Stop-phase probe on the frozen c91_0k arc controller (SIMULATION ONLY; evaluation only; nothing trains; T90_FINAL unread).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/stop_probe.py screen     # T91_DEV offset 500 (n 20 at +-90, 6 at 45 / 15)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/stop_probe.py confirm    # T91_DEV offset 600 (n 30 at +-90, 10 at 45 / 15)
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/stop_probe.py videos
WHAT CHANGES: only stop_and_stand_v1's stop sequence AFTER braking starts (the policy, walker, arc controller, braking rule, settle test
  and every protective limit are unchanged):
    inplace_s         step in place this long after the speed command reaches 0 (current 1.0 s)
    fade (fade_s)     the reference-amplitude fade, 0.6 s from the next double-support crossing (current); 'nofade' = fade_s 0.02 s
                      (amplitude cut within one tick at the same crossing)
    fade_after_brake  only matters when inplace_s = 0: True (current) waits for the speed to reach 0 before the fade; False lets the fade
                      begin during braking. For inplace_s > 0 the two are identical by construction (checked on matched seeds).
  The reference variant is the exact current controller (c91_0k = c90_0k policy + the turn_90_v1 C90 controller).
SAME BRAKING STATE: every variant runs the same pair in the same worker; the full simulator state (qpos) must be identical to the
  reference up to and including the braking-start tick (or the protective stop, if that comes first).
SIGN: heading in degrees toward the commanded direction (positive = farther in the commanded direction, negative = rotated back).
OUTPUT results/stop_probe/: screen.json (+ _rows.json), confirm.json (+ _rows.json), arc_geometry.json + arc_geometry.png, videos/.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import postmortem_c91 as PM  # noqa: E402

OUT = C.RESULTS / 'stop_probe'
NPZ = str(C.RUNS / 'C91' / 'checkpoints' / 'c91_0k.actor.npz')
DT = 0.02
NF = 0.02
VARIANTS = {'ref_in1.0_fade': {},
            'in0.6_fade': {'inplace_s': 0.6}, 'in0.3_fade': {'inplace_s': 0.3},
            'in0_fade_after_stop': {'inplace_s': 0.0}, 'in0_fade_during_brake': {'inplace_s': 0.0, 'fade_after_brake': False},
            'in1.0_nofade': {'fade_s': NF}, 'in0.6_nofade': {'inplace_s': 0.6, 'fade_s': NF}, 'in0.3_nofade': {'inplace_s': 0.3, 'fade_s': NF},
            'in0_nofade_after_stop': {'inplace_s': 0.0, 'fade_s': NF},
            'in0_nofade_during_brake': {'inplace_s': 0.0, 'fade_after_brake': False, 'fade_s': NF}}
REF = 'ref_in1.0_fade'
IDENTITY_CHECK = {'in0.3_fade_fabF': {'inplace_s': 0.3, 'fade_after_brake': False}}       # must equal in0.3_fade


def spec_for(over):
    import t91_sim as M
    s = M.spec_for('C90', {})
    s['settings']['sas'] = {**s['settings']['sas'], **over}
    s['policy'], s['name'] = NPZ, 'c91_0k'
    return s


def trace(spec, cell, seed, angle_deg, post_hold_s=C.HOLD_S, keep_qpos=True):
    """official scoring + per-tick Pi signals / simulator truth (postmortem_c91.trace with an explicit controller spec + odometry)."""
    import cmp_scenarios as SC
    import cmp_sim as CS
    import t91_sim as M
    from sas_controller import I_GRAV, I_GYRO, I_Q
    C.assert_not_final(seed)
    rows, box = [], {}
    base = CS.TurnPlant

    class P(base):
        def __init__(self, cell, seed):
            super().__init__(cell, seed)
            self._ys = None
            box['home'] = np.asarray(self.env.home_joint, float).copy()
            S0 = self.sim_state()
            box['ref'] = (S0['pitch'], S0['roll'])

        def yaw(self):
            self._ys = super().yaw()
            return self._ys

        def step(self, out):
            r = super().step(out)
            e, d = self.env, self.env.data
            S = self.sim_state()
            ctl = box['ctl']
            T = getattr(ctl, 'turn', None)
            o = np.asarray(self.obs, float)
            rel = out.get('heading_rel')
            q = np.asarray(d.qpos[e.qpos_idx], float)
            rows.append({'t': float(e.episode.t), 'status': ctl.status(), 'sas_mode': ctl.sas.mode, 'odo': float(ctl.sas.est), 'amp': float(out.get('amp', 0.0)),
                         'yaw_true': float(self.yaw_true), 'yaw_sensed': self._ys,
                         'h_cmd': (self.anchor + rel) if (rel is not None and self.anchor is not None) else float('nan'),
                         'h_steer_rel': float(T['h_plan'] + T.get('steer', 0.0)) if (T is not None and 'h_plan' in T) else float('nan'),
                         'gyro_pi': o[I_GYRO].copy(), 'grav_pi': o[I_GRAV].copy(), 'q_pi': o[I_Q] + box['home'],
                         'target': np.asarray(e.episode.target, float).copy(), 'applied': np.asarray(getattr(e, 'applied', e.episode.target), float).copy(),
                         'q_servo': q - np.asarray(e.servo.joint_offset, float), 'feet': S['feet_xy'].copy(), 'xy': S['xy'].copy(),
                         'load_l': S['load_l'], 'load_r': S['load_r'], 'loaded_thr': S['loaded_thr'], 'air_thr': S['air_thr'],
                         'tilt': math.hypot(S['pitch'] - box['ref'][0], S['roll'] - box['ref'][1]), 'body_w': float(np.linalg.norm(d.qvel[3:6])),
                         'new_step': bool(S['new_step']), 'qpos': d.qpos.copy() if keep_qpos else None})
            return r

    def mk(cand, walker=None):
        c = M.build(spec, walker)
        box['ctl'] = c
        return c
    old = CS.TurnPlant, SC.make_controller
    CS.TurnPlant, SC.make_controller = P, mk
    try:
        cand = {'name': spec['name'], 'kind': 'arc', 'radius': spec['radius'], 'policy': spec['policy'], 't90': spec['settings']}
        row = SC.run_episode(dict(cand=cand, cell=cell, seed=seed, angle_deg=angle_deg, post_hold_s=post_hold_s, sweep=abs(angle_deg) == 90.0),
                             trace=keep_qpos)
    finally:
        CS.TurnPlant, SC.make_controller = old
    plant = row.pop('plant', None)
    row.pop('trace', None)
    row.pop('events', None)
    row['outcome'], row['hold_failed'] = C.outcome(row)
    return row, rows, plant


def geometry(rows, m, A):
    """arc geometry in the START frame (x = initial forward, y = left), mm. Torso path also low-passed over one gait cycle (26 ticks)
    to separate travel from the per-step lateral sway."""
    import cmp_sim as CS
    i0 = m['i0']
    y0, xy0 = rows[i0 - 1]['yaw_true'], rows[i0 - 1]['xy']
    end_i = m['i_h'] if m['i_h'] is not None else len(rows) - 1
    P = np.array([CS.to_start_frame(r['xy'], xy0, y0) for r in rows[i0 - 1:end_i + 1]])
    k = 26
    Ps = np.array([P[max(0, i - k // 2):i + k // 2 + 1].mean(0) for i in range(len(P))])
    ib = m['i_b']
    out = {'end_mm': (1000 * P[-1]).tolist(), 'displacement_mm': 1000 * float(np.linalg.norm(P[-1])),
           'path_raw_mm': 1000 * float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()),
           'path_smoothed_mm': 1000 * float(np.linalg.norm(np.diff(Ps, axis=0), axis=1).sum()),
           'odometry_at_brake_mm': None if ib is None else 1000 * rows[ib]['odo'], 'odometry_end_mm': 1000 * rows[end_i]['odo'],
           'path_smoothed_at_brake_mm': None if ib is None else 1000 * float(np.linalg.norm(np.diff(Ps[:ib - i0 + 2], axis=0), axis=1).sum()),
           'displacement_at_brake_mm': None if ib is None else 1000 * float(np.linalg.norm(P[ib - i0 + 1]))}
    sg = 1.0 if A > 0 else -1.0
    a = math.radians(abs(A))
    end = np.array([0.30 * math.sin(a), sg * 0.30 * (1 - math.cos(a))])
    out['endpoint_err_mm'] = 1000 * float(np.linalg.norm(P[-1] - end))
    out['path_xy_mm_every_5'] = (1000 * P[::5]).round(1).tolist()
    return out


def episode(var, over, cell, seed, A):
    row, rows, _ = trace(spec_for(over), cell, seed, A)
    out = {'variant': var, 'cell': cell, 'seed': seed, 'angle_deg': A, 'direction': 'left' if A > 0 else 'right', 'standable': row['standable'],
           'outcome': row['outcome'], 'hold_failed': row['hold_failed'], 'unsafe_reason': row['unsafe_reason'] if row['unsafe'] else None}
    if not row['standable'] or not rows:
        return out, rows, None
    m = PM.marks(row, rows, A)
    o = PM.run_metrics(row, rows, m, abs(A))
    o.pop('feet_at_touchdown', None)
    h = m['h']
    if m['i_b'] is not None:
        o['heading_at_brake_deg'] = float(h[m['i_b']])
    if m['i_td'] is not None:
        o['heading_at_touchdown_deg'] = float(h[m['i_td']])
    if m['i_h'] is not None:
        o['heading_at_hold_deg'] = float(h[m['i_h']])
        o['final_abs_err_deg'] = abs(float(h[m['i_h']]) - abs(A))
    o['geometry'] = geometry(rows, m, A) if abs(A) == 90 else None
    out.update(o)
    return out, rows, m


def _pair(task):
    try:
        res, ref = [], None
        for var, over in task['variants'].items():
            o, rows, m = episode(var, over, task['cell'], task['seed'], task['angle_deg'])
            if var == REF or ref is None and var == list(task['variants'])[0]:
                ref = (rows, m)
            elif rows and ref[0]:
                rr, mr = ref
                ib = mr['i_b'] if mr is not None and mr['i_b'] is not None else len(rr) - 1
                same = len(rows) > ib and all(np.array_equal(rows[i]['qpos'], rr[i]['qpos']) for i in range(ib + 1))
                o['identical_to_ref_through_brake'] = bool(same and (m is None or m['i_b'] == mr['i_b']))
                o['identical_to_ref_full'] = bool(len(rows) == len(rr) and all(np.array_equal(a['qpos'], b['qpos']) for a, b in zip(rows, rr)))
            res.append(o)
        return res
    except Exception as ex:
        import traceback
        return [{'cell': task['cell'], 'seed': task['seed'], 'angle_deg': task['angle_deg'], 'error': repr(ex), 'tb': traceback.format_exc()}]


def run(variants, offset, n90, nreg, workers, label):
    import multiprocessing as mp
    tasks = [dict(variants=variants, cell=cl, seed=s, angle_deg=sg * A) for A, n in ((90.0, n90), (45.0, nreg), (15.0, nreg))
             for cl in C.CS.CELL_NAMES for s in C.seed_list('T91_DEV', cl, n, offset) for sg in (+1, -1)]
    out, t0 = [], time.time()
    with mp.get_context('spawn').Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_pair, tasks, chunksize=1)):
            out += r
            if (i + 1) % max(1, len(tasks) // 10) == 0:
                print(f'  [{label}] {i + 1}/{len(tasks)} pairs, {time.time() - t0:.0f} s', flush=True)
    return out, time.time() - t0


# ------------------------------------------------------------------------------------------------ summaries
def q(v, p):
    return float(np.percentile(v, p)) if v else None


def summ(rows):
    out = {}
    for d in ('left', 'right', 'both'):
        rr = [r for r in rows if 'error' not in r and r.get('standable') and (d == 'both' or r['direction'] == d)]
        o = lambda k: sum(r['outcome'] == k for r in rr)
        def dist(key):
            v = [r[key] for r in rr if r.get(key) is not None]
            return {'n': len(v), 'median': q(v, 50), 'p10': q(v, 10), 'p90': q(v, 90), 'iqr': (q(v, 75) - q(v, 25)) if v else None,
                    'sd': float(np.std(v)) if v else None}
        miss = [r for r in rr if r['outcome'] == 'heading_miss']
        out[d] = {'scored': len(rr), 'success': o('success'), 'success_rate': o('success') / max(len(rr), 1), 'stops': o('stop'),
                  'stop_reasons': {k: sum(r.get('unsafe_reason') == k for r in rr) for k in sorted({r.get('unsafe_reason') for r in rr if r['outcome'] == 'stop'})},
                  'heading_miss': len(miss), 'undershoot_miss': sum((r.get('heading_err_deg') or 0) < 0 for r in miss),
                  'overshoot_miss': sum((r.get('heading_err_deg') or 0) > 0 for r in miss), 'hold_fail': o('hold_fail'), 'no_hold': o('no_hold'),
                  'excluded': sum(1 for r in rows if 'error' not in r and not r.get('standable') and (d == 'both' or r['direction'] == d)),
                  'heading_at_brake': dist('heading_at_brake_deg'), 'heading_at_touchdown': dist('heading_at_touchdown_deg'),
                  'heading_at_hold': dist('heading_at_hold_deg'), 'rot_brake_to_touchdown': dist('turned_brake_to_touchdown_deg'),
                  'rot_touchdown_to_hold': dist('turned_touchdown_to_hold_deg'), 'rot_brake_to_hold': dist('turned_brake_to_hold_deg'),
                  'final_abs_err_p95_deg': q([r['final_abs_err_deg'] for r in rr if r.get('final_abs_err_deg') is not None], 95),
                  'slide_from_touchdown_mm': dist('slide_from_touchdown_mm'), 'hold_foot_slide_mm': dist('hold_foot_slide_mm'),
                  'torso_drift_from_touchdown_mm': dist('torso_drift_from_touchdown_mm'), 'turn_s': dist('turn_s'),
                  'endpoint_err_mm': dist('end_err_mm')}
    return out


def by_angle(rows):
    return {str(A): summ([r for r in rows if abs(r['angle_deg']) == A]) for A in (90, 45, 15) if any(abs(r['angle_deg']) == A for r in rows)}


def paired(rows, a, b, A):
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    ra = {key(r): r for r in rows if r.get('variant') == a and abs(r['angle_deg']) == A and r.get('standable')}
    tr, g, l = {}, 0, 0
    for r in rows:
        if r.get('variant') != b or abs(r['angle_deg']) != A or key(r) not in ra:
            continue
        x = ra[key(r)]
        k = f"{x['outcome']}->{r['outcome']}"
        tr[k] = tr.get(k, 0) + 1
        g += x['outcome'] != 'success' and r['outcome'] == 'success'
        l += x['outcome'] == 'success' and r['outcome'] != 'success'
    return {'gained': g, 'lost': l, 'mcnemar_one_sided_p': PM_mcnemar(g, l), 'transitions': dict(sorted(tr.items(), key=lambda kv: -kv[1]))}


def PM_mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(b, n + 1)) / 2 ** n)


def screen(workers):
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('stop-phase probe screen', 500, 20, list(VARIANTS), [90, 45, 15])
    rows, wall = run(VARIANTS, 500, 20, 6, workers, 'screen')
    idr, _ = run({'in0.3_fade': VARIANTS['in0.3_fade'], **IDENTITY_CHECK}, 500, 2, 0, workers, 'identity')
    res = {'variants': VARIANTS, 'reference': REF, 'dev_offset': 500, 'n90_per_cell': 20, 'nreg_per_cell': 6, 'wall_s': wall,
           'errors': sum('error' in r for r in rows),
           'same_braking_state': {v: {'checked': sum('identical_to_ref_through_brake' in r for r in rows if r.get('variant') == v),
                                      'identical': sum(bool(r.get('identical_to_ref_through_brake')) for r in rows if r.get('variant') == v)}
                                  for v in VARIANTS if v != REF},
           'fade_after_brake_irrelevant_when_inplace_gt_0': {'pairs': sum(1 for r in idr if r.get('variant') == 'in0.3_fade_fabF' and r.get('standable')),
                                                             'identical_full_episode': sum(bool(r.get('identical_to_ref_full')) for r in idr if r.get('variant') == 'in0.3_fade_fabF')},
           'by_variant': {v: by_angle([r for r in rows if r.get('variant') == v]) for v in VARIANTS},
           'paired_vs_ref_90': {v: paired(rows, REF, v, 90) for v in VARIANTS if v != REF}}
    ref = res['by_variant'][REF]
    def eligible(v):
        b = res['by_variant'][v]
        why = []
        if b['90']['both']['stops'] > ref['90']['both']['stops'] + 2:
            why.append('more +-90 stops')
        for A in ('45', '15'):
            if b[A]['both']['success'] < ref[A]['both']['success'] - 3:
                why.append(f'{A} deg success')
            if b[A]['both']['stops'] > ref[A]['both']['stops'] + 1:
                why.append(f'{A} deg stops')
        if (b['90']['both']['slide_from_touchdown_mm']['median'] or 0) > (ref['90']['both']['slide_from_touchdown_mm']['median'] or 0) + 0.5:
            why.append('more slide from touchdown')
        return why
    res['eligibility'] = {v: eligible(v) for v in VARIANTS if v != REF}
    cands = [v for v in VARIANTS if v != REF and not res['eligibility'][v]]
    best = max(cands, key=lambda v: (res['by_variant'][v]['90']['both']['success'], -res['by_variant'][v]['90']['both']['stops'])) if cands else None
    res['chosen_for_confirmation'] = best
    res['promising'] = bool(best and (res['by_variant'][best]['90']['both']['success'] - ref['90']['both']['success'] >= 5 or
                                      (res['by_variant'][best]['90']['both']['rot_brake_to_hold']['sd'] or 99) <= 0.8 * ref['90']['both']['rot_brake_to_hold']['sd']))
    res['rule'] = ('confirm the eligible variant with the most +-90 successes (eligible: +-90 stops <= ref + 2; 45 / 15 success >= ref - 3 and stops <= '
                   'ref + 1; median slide from touchdown <= ref + 0.5 mm). Promising = >= 5 more +-90 successes than ref, or a >= 20 % smaller spread (SD) '
                   'of the rotation from braking to hold entry. Fixed before the screen ran.')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'screen_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'screen.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def strongest(scr):
    return max([v for v in VARIANTS if v != REF], key=lambda v: (scr['by_variant'][v]['90']['both']['success'], -scr['by_variant'][v]['90']['both']['stops']))


def confirm(workers):
    C.assert_blocks()
    C.assert_baseline_hardware()
    scr = json.loads((OUT / 'screen.json').read_text())
    v = scr['chosen_for_confirmation'] or strongest(scr)          # no eligible variant: the strongest one, as an independent check
    V = {REF: VARIANTS[REF], v: VARIANTS[v]}
    C.book_dev('stop-phase probe confirmation', 600, 30, list(V), [90, 45, 15])
    rows, wall = run(V, 600, 30, 10, workers, 'confirm')
    res = {'purpose': 'confirmation of the chosen variant' if scr['chosen_for_confirmation'] else
           'no variant was eligible / promising: independent second-block check of the strongest screen variant against the baseline',
           'variants': V, 'dev_offset': 600, 'n90_per_cell': 30, 'nreg_per_cell': 10, 'wall_s': wall, 'errors': sum('error' in r for r in rows),
           'same_braking_state': {'checked': sum('identical_to_ref_through_brake' in r for r in rows), 'identical': sum(bool(r.get('identical_to_ref_through_brake')) for r in rows)},
           'by_variant': {k: by_angle([r for r in rows if r.get('variant') == k]) for k in V},
           'paired': {str(A): paired(rows, REF, v, A) for A in (90, 45, 15)}}
    (OUT / 'confirm_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'confirm.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def show(res):
    for v, x in res['by_variant'].items():
        b = x['90']
        print(f"{v:24s} +-90 L {b['left']['success']}/{b['left']['scored']} R {b['right']['success']}/{b['right']['scored']} stops {b['both']['stops']} "
              f"miss u/o {b['both']['undershoot_miss']}/{b['both']['overshoot_miss']} hf {b['both']['hold_fail']} | rot b->hold med {b['both']['rot_brake_to_hold']['median']:.2f} "
              f"sd {b['both']['rot_brake_to_hold']['sd']:.2f} | |err| p95 {b['both']['final_abs_err_p95_deg']:.2f} | slide td med {b['both']['slide_from_touchdown_mm']['median']:.2f} | "
              f"45 {x['45']['both']['success']}/{x['45']['both']['scored']} st {x['45']['both']['stops']} 15 {x['15']['both']['success']}/{x['15']['both']['scored']} st {x['15']['both']['stops']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['screen', 'confirm', 'geometry', 'videos'])
    ap.add_argument('--workers', type=int, default=7)
    a = ap.parse_args()
    if a.mode == 'screen':
        r = screen(a.workers)
        show(r)
        print('same braking state', r['same_braking_state'])
        print('fade_after_brake identity', r['fade_after_brake_irrelevant_when_inplace_gt_0'])
        print('eligibility', r['eligibility'], 'chosen', r['chosen_for_confirmation'], 'promising', r['promising'])
    elif a.mode == 'confirm':
        r = confirm(a.workers)
        show(r)
        print(r['same_braking_state'], json.dumps(r['paired'], indent=0)[:1500])
    elif a.mode == 'geometry':
        import stop_geometry
        stop_geometry.main()
    else:
        import stop_videos
        stop_videos.main()


if __name__ == '__main__':
    main()
