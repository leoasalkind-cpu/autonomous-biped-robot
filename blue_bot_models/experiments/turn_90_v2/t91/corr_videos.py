"""Corrective-pivot videos (SIMULATION ONLY): 'wait' (blue: the same wait, no pivot) vs 'wait + pivot' (orange) on matched episodes;
identical up to the trigger. The correction trigger is marked (magenta) next to braking, final touchdown, HOLD_HOME and stops.
  helped  a +-90 heading miss under 'wait' that the correction turns into a full success (closest to the median request)
  hurt    the most common harmful pattern: a pivot that ends in a protective (tilt) stop
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import corr_probe as CP  # noqa: E402
import postmortem_c91 as PM  # noqa: E402
import postmortem_video as V  # noqa: E402

ROLE = {'s0': 'wait', 'c91': 'pivot'}


def setup():
    orig_marks = PM.marks

    def tr(role, cell, seed, A, keep_qpos=True, post_hold_s=None):
        import stop_probe as SP
        CP.install()
        CP.LAST.clear()
        row, rows, plant = SP.trace(CP.spec(ROLE[role]), cell, seed, A, keep_qpos=True)
        info = dict(CP.LAST.get('info', {}))
        m = orig_marks(row, rows, A)
        row['t_trigger'] = None if info.get('t_trigger') is None else rows[0]['t'] - 0.02 + info['t_trigger'] - m['t_cmd']
        return row, rows, plant

    def marks(row, rows, A):
        m = orig_marks(row, rows, A)
        m['t_trigger'] = row.get('t_trigger')
        return m
    V.PM.trace = tr
    V.PM.marks = marks
    orig_mo = V.marks_of
    V.marks_of = lambda S: orig_mo(S) + [(S['m'].get('t_trigger'), 'trigger')]
    V.EVC['trigger'] = (210, 0, 160)
    V.LAB.update({'s0': 'WAIT only (no pivot)', 'c91': 'WAIT + one corrective pivot'})
    V.SHORT.update({'s0': 'wait', 'c91': 'pivot'})


def pick():
    R = [r for r in json.loads((CP.OUT / 'compare_rows.json').read_text()) if 'error' not in r and r.get('standable')]
    key = lambda r: (r['cell'], r['seed'], r['angle_deg'])
    W = {key(r): r for r in R if r['mode'] == 'wait'}
    piv = [r for r in R if r['mode'] == 'pivot' and r.get('triggered')]
    helped = [r for r in piv if abs(r['angle_deg']) == 90 and W[key(r)]['outcome'] == 'heading_miss' and r['outcome'] == 'success']
    hurt = [r for r in piv if r['outcome'] == 'stop']
    cases = []
    for name, g in (('helped', helped), ('hurt', hurt)):
        if not g:
            continue
        med = float(np.median([abs(r['request_deg']) for r in g]))
        r = min(g, key=lambda r: (abs(abs(r['request_deg']) - med), r['seed']))
        w = W[key(r)]
        cases.append({'name': name, 'group_size': len(g), 'cell': r['cell'], 'seed': r['seed'], 'angle_deg': r['angle_deg'],
                      'outcome_s0': w['outcome'], 'outcome_c91': r['outcome'], 'watch_t': r['t_trigger'], 'first_joint': None,
                      'request_deg_toward_command': r['request_deg'], 'sensed_err_at_decision_deg': r['err_sensed_at_decision'],
                      'true_err_at_trigger_deg': r['heading_at_trigger_deg'] - abs(r['angle_deg']),
                      'wait_final_true_err_deg': w.get('final_true_err_deg'), 'pivot_final_true_err_deg': r.get('final_true_err_deg'),
                      'pivot_achieved_true_deg': r.get('pivot_achieved_true_deg'), 'stop_reason': r.get('unsafe_reason'),
                      't_brake': r.get('t_brake'), 't_arc_settled': r.get('t_arc_settled'), 't_trigger': r['t_trigger'],
                      'roles': {'s0 (blue)': 'wait', 'c91 (orange)': 'wait + pivot'}})
    (CP.OUT / 'video_cases.json').write_text(json.dumps(cases, indent=1, default=float))
    return cases


def main():
    setup()
    for c in pick():
        out = CP.OUT / 'videos' / c['name']
        if out.exists() and any(out.glob('*.mp4')):
            print('exists, skipped', out)
            continue
        V.render_case(c, out)
        print('rendered', out, c['watch_t'], flush=True)


if __name__ == '__main__':
    main()
