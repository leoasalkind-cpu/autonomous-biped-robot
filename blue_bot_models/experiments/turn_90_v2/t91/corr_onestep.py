#!/usr/bin/env python3
"""One-step corrective pivot vs multi-step vs wait only (SIMULATION ONLY; evaluation only; nothing trains; T90_FINAL unread).

    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/corr_onestep.py compare   # fresh T91_DEV offset 400
    PYTHONPATH=portable .venv/bin/python experiments/turn_90_v2/t91/corr_onestep.py videos
VERSIONS (all built from frozen parts by t91/corr_probe.py; the arc, wait and trigger are identical):
  wait   arc settle, wait 1.0 s, HOLD_HOME (never pivots)
  multi  corr_probe 'pivot': the P90 pivot steps until |remaining| <= 1 deg
  one    the same P90 pivot with its existing max_steps setting = 1: ONE pivot, its normal foot-return step cycle and quiet,
         then settle and HOLD_HOME. No second pivot, whatever error remains.
Pass rules: results/corr_onestep/pass_rules.json (frozen before the first run; its sha256 is stored in compare.json).
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t91_common as C  # noqa: E402
import corr_probe as CP  # noqa: E402

OUT = C.RESULTS / 'corr_onestep'
RULES = OUT / 'pass_rules.json'
MODE = {'wait': 'wait', 'multi': 'pivot', 'one': 'pivot1'}
VERS = ('wait', 'multi', 'one')
OFFSET, N90, N_SMALL = 400, 40, 20
_Base = CP.__dict__.setdefault('_ORIG_ARC_PIVOT_CORRECT', CP.ArcPivotCorrect)   # idempotent if this module is imported twice (__main__ + by name)


class ArcPivotCorrectSteps(_Base):
    """corr_probe's composite + a per-tick log of the pivot's sub-phase (pivot / reset / quiet / settle) and step number;
    mode 'pivot1' = 'pivot' with the P90 pivot's max_steps = 1."""

    def __init__(self, arc, mode, force_deg=None, p=None):
        self.one_step = mode == 'pivot1'
        super().__init__(arc, 'pivot' if self.one_step else mode, force_deg, p)
        self.info.update(mode=mode, sub_log=[])
        self._last_sub = None

    def tick(self, obs, yaw, dt):
        out = super().tick(obs, yaw, dt)
        T = self.piv.turn if self.piv is not None else None
        key = (T['sub'], T['n']) if T is not None else (('hold_home', None) if self.piv is not None else None)
        if key is not None and key != self._last_sub:
            self.info['sub_log'].append((self.t, key[0], key[1]))
            self._last_sub = key
        return out

    def _start_pivot(self, obs, yaw, req):
        import t90_controllers as TC
        import t90_settings as S90
        import tip_policy as TP
        s = S90.SETTINGS['P90']['controller']
        prm = {**s['pivot'], **({'max_steps': 1} if self.one_step else {})}
        self.piv = TC.make_pivot90(prm, s['sas'], s['t90'], turn_policy=TP.load_turn_policy(CP.PIV_NPZ))
        self.piv.begin(obs, yaw)
        ccw = req * self.info['sign']
        e = (self.piv.turn_left if ccw > 0 else self.piv.turn_right)(abs(req), command_id='CORR')
        self.info.update(triggered=True, request_deg=req, t_trigger=self.t, pivot_accepted=bool(e['accepted']), yaw_at_trigger=yaw,
                         pivot_max_steps=self.piv.p['max_steps'])
        self.extra_events.append({'t': round(self.t, 4), 'kind': 'correction_trigger', 'request_deg_toward_command': req, 'accepted': bool(e['accepted'])})
        self.active, self.phase = self.piv, 'pivot'
        if not e['accepted']:
            self.active, self.phase = self.arc, 'done'


CP.ArcPivotCorrect = ArcPivotCorrectSteps          # corr_probe.install() builds whatever this name holds (worker-local)


def episode(ver, cell, seed, A, keep=False):
    o, row, rows = CP.episode(MODE[ver], cell, seed, A, keep=keep)
    info = CP.LAST.get('info', {})
    o['version'] = ver
    if not o.get('standable') or not rows:
        return o, row, rows
    import postmortem_c91 as PM
    m = PM.marks(row, rows, A)
    base_t = rows[0]['t'] - 0.02
    log = [(base_t + t - m['t_cmd'], sub, n) for t, sub, n in info.get('sub_log', [])]
    o['sub_log'] = log
    o['pivot_steps'] = sorted({n for _, sub, n in log if sub == 'pivot'})
    o['n_pivots'] = len(o['pivot_steps'])
    o['pivot_starts_s'] = [t for t, sub, _ in log if sub == 'pivot']
    o['pivot_max_steps'] = info.get('pivot_max_steps')
    tt = o.get('t_trigger')
    o['correction_touchdowns_s'] = [] if tt is None else [round(rows[i]['t'] - m['t_cmd'], 3) for i, k in m['td'] if rows[i]['t'] - m['t_cmd'] >= tt]
    o['correction_completed'] = bool(o.get('triggered')) and o.get('t_pivot_done') is not None
    ts = o.get('t_stop')
    o['stop_after_trigger'] = bool(o['outcome'] == 'stop' and tt is not None and ts is not None and ts >= tt)
    o['stop_before_trigger'] = bool(o['outcome'] == 'stop' and not o['stop_after_trigger'])
    return o, row, rows


def _w(task):
    try:
        return [episode(v, task['cell'], task['seed'], task['angle_deg'])[0] for v in VERS]
    except Exception as ex:
        import traceback
        return [{**task, 'error': repr(ex), 'tb': traceback.format_exc()}]


def summ(rows):
    q = CP.q
    rr = [r for r in rows if 'error' not in r and r.get('standable')]
    o = {}
    for d in ('left', 'right', 'both'):
        x = [r for r in rr if d == 'both' or r['direction'] == d]
        o[d] = {'scored': len(x), 'success': sum(r['outcome'] == 'success' for r in x)}
    fe = [r['final_true_err_deg'] for r in rr if r.get('final_true_err_deg') is not None]
    sl = [r['slide_from_touchdown_mm'] for r in rr if r.get('slide_from_touchdown_mm') is not None]
    tm = [r['time_to_still_hold_done_s'] for r in rr if r.get('time_to_still_hold_done_s') is not None]
    trig = [r for r in rr if r.get('triggered')]
    o['both'].update({
        'heading_miss': sum(r['outcome'] == 'heading_miss' for r in rr), 'hold_fail': sum(r['outcome'] == 'hold_fail' for r in rr),
        'hold_fail_slide': sum(r['outcome'] == 'hold_fail' and 'slide' in r['hold_failed'] for r in rr),
        'stops': sum(r['outcome'] == 'stop' for r in rr), 'stops_before_trigger': sum(r['stop_before_trigger'] for r in rr),
        'stops_after_trigger': sum(r['stop_after_trigger'] for r in rr),
        'stops_after_trigger_reasons': {k: sum(r['stop_after_trigger'] and r.get('unsafe_reason') == k for r in rr) for k in sorted({r.get('unsafe_reason') for r in rr if r['stop_after_trigger']})},
        'would_trigger': sum(bool(r.get('outside_band')) for r in rr),
        'trigger_attempts': len(trig), 'corrections_completed': sum(r['correction_completed'] for r in trig),
        'trigger_stops': sum(r['stop_after_trigger'] for r in trig),
        'trigger_outcomes': {k: sum(r['outcome'] == k for r in trig) for k in ('success', 'heading_miss', 'hold_fail', 'stop', 'no_hold')},
        'pivots_per_trigger': {str(k): sum(r['n_pivots'] == k for r in trig) for k in sorted({r['n_pivots'] for r in trig})},
        'residual_abs_err_after_trigger_median': q([abs(r['final_true_err_deg']) for r in trig if r.get('final_true_err_deg') is not None], 50),
        'residual_outside_3_after_trigger': sum(abs(r['final_true_err_deg']) > 3 for r in trig if r.get('final_true_err_deg') is not None),
        'final_abs_err_median': q([abs(x) for x in fe], 50), 'final_abs_err_p95': q([abs(x) for x in fe], 95),
        'slide_from_touchdown_median': q(sl, 50), 'slide_from_touchdown_p90': q(sl, 90),
        'time_median_s': q(tm, 50), 'time_p95_s': q(tm, 95),
        'time_triggered_median_s': q([r['time_to_still_hold_done_s'] for r in trig if r.get('time_to_still_hold_done_s') is not None], 50)})
    return o


def key(r):
    return (r['cell'], r['seed'], r['angle_deg'])


def paired(rows, a, b, A):
    ra = {key(r): r for r in rows if r.get('version') == a and abs(r['angle_deg']) == A and r.get('standable')}
    tr, dt = {}, []
    for r in rows:
        if r.get('version') != b or abs(r['angle_deg']) != A or key(r) not in ra:
            continue
        x = ra[key(r)]
        k = f"{x['outcome']}->{r['outcome']}"
        tr[k] = tr.get(k, 0) + 1
        if r.get('triggered') and r.get('time_to_still_hold_done_s') is not None and x.get('time_to_still_hold_done_s') is not None:
            dt.append(r['time_to_still_hold_done_s'] - x['time_to_still_hold_done_s'])
    g = sum(v for k, v in tr.items() if not k.startswith('success') and k.endswith('->success'))
    l = sum(v for k, v in tr.items() if k.startswith('success->') and not k.endswith('success'))
    n = g + l
    p = 1.0 if n == 0 else float(sum(math.comb(n, k) for k in range(g, n + 1)) / 2 ** n)
    return {'gained': g, 'lost': l, 'net': g - l, 'one_sided_p': p, 'transitions': dict(sorted(tr.items(), key=lambda kv: -kv[1])),
            'added_time_triggered_median_s': CP.q(dt, 50), 'added_time_triggered_p90_s': CP.q(dt, 90), 'n_time_pairs': len(dt)}


def rules(res):
    b = {v: res['by_version'][v]['90']['both'] for v in VERS}
    po, pm = res['paired']['wait->one']['90'], res['paired']['wait->multi']['90']
    nt = b['one']['trigger_attempts']
    R = {'R1_benefit': po['net'] >= 1 and po['one_sided_p'] <= 0.05,
         'R2_not_worse_than_multi': b['one']['success'] >= b['multi']['success'] - 0.02 * b['one']['scored'],
         'R3_safety': b['one']['stops_after_trigger'] <= max(1, 0.03 * nt) and b['one']['stops_after_trigger'] <= b['multi']['stops_after_trigger'],
         'R4_time': (po['added_time_triggered_median_s'] or 0) <= (pm['added_time_triggered_median_s'] or 0) and b['one']['time_p95_s'] <= b['multi']['time_p95_s'],
         'R5_landing': b['one']['slide_from_touchdown_median'] <= b['wait']['slide_from_touchdown_median'] + 1.0}
    S = {}
    for A in ('45', '15'):
        o, w = res['by_version']['one'][A]['both'], res['by_version']['wait'][A]['both']
        S[A] = {'S1_tilt_stops_removed': o['stops_after_trigger'] <= 1, 'S2_no_regression': o['success'] >= w['success'] - 0.05 * o['scored']}
    return {'primary_90': R, 'enable_90_only': all(R.values()), 'secondary': S}


def compare(workers):
    assert RULES.exists(), 'pass rules must be frozen first'
    C.assert_blocks()
    C.assert_baseline_hardware()
    C.book_dev('one-step corrective pivot: wait / multi / one', OFFSET, N90, list(VERS), [90, 45, 15])
    tasks = [dict(cell=cl, seed=s, angle_deg=sg * A) for A, n in ((90.0, N90), (45.0, N_SMALL), (15.0, N_SMALL)) for cl in C.CS.CELL_NAMES
             for s in C.seed_list('T91_DEV', cl, n, OFFSET) for sg in (+1, -1)]
    rows, wall = CP.pool(_w, tasks, workers, 'onestep')
    # identical up to the trigger: the trigger decision must agree across versions on every matched attempt
    by = {}
    for r in rows:
        if 'error' not in r and r.get('standable'):
            by.setdefault(key(r), {})[r['version']] = r
    mism = [k for k, d in by.items() if len({bool(x.get('outside_band')) for x in d.values()}) > 1 or
            len({round(x.get('err_sensed_at_decision') or 0, 6) for x in d.values()}) > 1]
    res = {'rules_sha256': C.sha(RULES), 'offset': OFFSET, 'n_per_cell': {'90': N90, '45': N_SMALL, '15': N_SMALL}, 'wall_s': wall,
           'errors': sum('error' in r for r in rows), 'trigger_decision_mismatches': len(mism), 'mismatch_keys': [list(k) for k in mism[:20]],
           'by_version': {v: {str(A): summ([r for r in rows if r.get('version') == v and abs(r['angle_deg']) == A]) for A in (90, 45, 15)} for v in VERS},
           'paired': {f'{a}->{b}': {str(A): paired(rows, a, b, A) for A in (90, 45, 15)} for a, b in (('wait', 'multi'), ('wait', 'one'), ('multi', 'one'))}}
    res['rules'] = rules(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'compare_rows.json').write_text(json.dumps(rows, default=float))
    (OUT / 'compare.json').write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['compare', 'videos'])
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if a.mode == 'compare':
        r = compare(a.workers)
        print('errors', r['errors'], 'trigger mismatches', r['trigger_decision_mismatches'], 'wall', round(r['wall_s']))
        for A in ('90', '45', '15'):
            for v in VERS:
                b = r['by_version'][v][A]
                x = b['both']
                print(A, v, 'succ L/R', b['left']['success'], b['right']['success'], 'tot', x['success'], '/', x['scored'], 'stops pre/post', x['stops_before_trigger'], x['stops_after_trigger'],
                      'miss', x['heading_miss'], 'hf', x['hold_fail'], 'trig att/done/stop', x['trigger_attempts'], x['corrections_completed'], x['trigger_stops'],
                      'piv/trig', x['pivots_per_trigger'], '|err| med/p95', x['final_abs_err_median'], x['final_abs_err_p95'], 'slide', x['slide_from_touchdown_median'],
                      't med/p95', x['time_median_s'], x['time_p95_s'])
            for k, p in r['paired'].items():
                p = p[A]
                print('  ', k, 'g/l', p['gained'], p['lost'], 'p', p['one_sided_p'], 'dt', p['added_time_triggered_median_s'], p['transitions'])
        print(json.dumps(r['rules'], indent=1))
    else:
        import corr_onestep_videos
        corr_onestep_videos.main()


if __name__ == '__main__':
    main()
